"""Provider-free, validator-gated continuation of one saved blueprint repair pair.

This measures the local effect of an already recorded patch. It is not a new
end-to-end no-repair run, and never supplies the repaired artifact to the control.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "backend"))

from app.agents import SQLGenerationAgent  # noqa: E402
from app.config import load_environment  # noqa: E402
from app.datasets.manager import DatasetManager  # noqa: E402
from app.domain.models import (  # noqa: E402
    ExtractionBlueprint,
    RepairAttempt,
    WorkflowRunState,
)
from app.evidence.models import EvidencePolicy  # noqa: E402
from app.evidence.registry import (  # noqa: E402
    REGISTRY_KEY,
    _linked_directories,
    completed_probe_outcomes,
)
from app.ocel.builder import intermediate_tables_from_sql_execution_results  # noqa: E402
from app.ocel.exporters import OCELExporter  # noqa: E402
from app.validation import (  # noqa: E402
    BlueprintLifecycleCoverageValidator,
    MaterializedDataValidator,
    SQLExecutionTool,
    SQLPreviewExecutor,
    ValidationPipeline,
    stable_artifact_signature,
)
from app.validation.local_clocks import apply_local_clock_policy  # noqa: E402
from app.validation.verified_associations import (  # noqa: E402
    apply_verified_occurrence_associations,
)
from experiments.evaluation.quality_metrics import inspect_export  # noqa: E402


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def _sha(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _code_signature():
    digest = hashlib.sha256()
    files = [*sorted((CODE / "backend" / "app").rglob("*.py")), Path(__file__)]
    for path in files:
        digest.update(str(path.relative_to(CODE)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return "sha256:" + digest.hexdigest()


def _facts(results):
    return Counter(
        (result.intermediate_table_name, json.dumps(row, sort_keys=True, default=str))
        for result in results
        if result.success
        for row in result.materialized_rows
    )


def _freeze_boundary_outcomes(state, run_dir, output):
    """Copy only verified outcomes registered before the patch, not later probes."""
    schema = state.schema_context.model_copy(deep=True)
    entries = schema.metadata.get(REGISTRY_KEY, {})
    if not isinstance(entries, dict):
        raise ValueError("Boundary probe registry is malformed.")
    frozen, seen = [], set()
    # Hydrate each verified source-owned directory separately. The general
    # loader deduplicates across children/parents; a later child copy must not
    # hide the exact parent outcome registered at this repair boundary.
    for directory in _linked_directories(
        run_dir, state.dataset_id, state.dataset_provenance.sha256
    ):
        pairs = completed_probe_outcomes(
            directory,
            schema=schema,
            dataset_id=state.dataset_id,
            dataset_hash=state.dataset_provenance.sha256,
            include_linked_parents=False,
        )
        for request, outcome in pairs:
            identifier = outcome.summary.evidence_id
            entry = entries.get(identifier)
            if (
                identifier not in seen
                and entry is not None
                and (
                    entry.get("request_signature")
                    == outcome.execution.request_signature
                    and entry.get("result_digest") == outcome.summary.raw_result_digest
                    and entry.get("run_id", request.run_id) == request.run_id
                )
            ):
                frozen.append((request, outcome))
                seen.add(identifier)
    actual = {o.summary.evidence_id for _, o in frozen}
    if actual != set(entries):
        raise ValueError(
            "Boundary registered probe artifacts are missing or changed; paired continuation is ineligible."
        )
    identifiers = [state.run_id]
    for request, _ in frozen:
        if request.run_id not in identifiers:
            identifiers.append(request.run_id)
    if len(identifiers) > 3:
        raise ValueError("Boundary evidence exceeds the supported recovery lineage.")
    root = output / "common_evidence"
    for index, identifier in enumerate(identifiers):
        directory = root / identifier
        directory.mkdir(parents=True)
        _write(
            directory / "metadata.json",
            {
                "run_id": identifier,
                "dataset_id": state.dataset_id,
                "dataset_provenance": {"sha256": state.dataset_provenance.sha256},
                "recovery_parent_run_id": identifiers[index + 1]
                if index + 1 < len(identifiers)
                else None,
            },
        )
    for request, outcome in frozen:
        directory = (
            root / request.run_id / "evidence" / "probes" / outcome.summary.evidence_id
        )
        directory.mkdir(parents=True)
        request.to_json_file(directory / "request.json")
        outcome.execution.to_json_file(directory / "execution.json")
        outcome.summary.to_json_file(directory / "summary.json")
        if outcome.raw_result is not None:
            outcome.raw_result.to_json_file(directory / "raw_result.json")
    return root / state.run_id, sorted(actual)


def _continue(manager, state, blueprint, output, evidence_directory):
    """Run identical deterministic checks; never call repair or a provider."""
    output.mkdir()
    state = state.model_copy(deep=True)
    blueprint = blueprint.model_copy(deep=True)
    blueprint.to_json_file(output / "blueprint.json")
    pipeline = ValidationPipeline()
    issues = [
        *pipeline.blueprint_consistency_validator.validate(
            state.schema_context, blueprint, state.process_selection
        ),
        *pipeline.information_loss_validator.validate(
            state.process_selection, blueprint
        ),
        *BlueprintLifecycleCoverageValidator()
        .validate(
            state.schema_context,
            blueprint,
            state.process_selection,
            evidence_catalog=state.schema_evidence_catalog,
        )
        .issues,
    ]
    results = []
    row = {"status": "blocked", "stage": "blueprint", "valid_export": False}

    def finish():
        row["blocking_codes"] = sorted({i.code for i in issues if i.blocking})
        row["warning_codes"] = sorted({i.code for i in issues if not i.blocking})
        row["materialized_row_counts"] = {
            r.intermediate_table_name: r.row_count for r in results
        }
        _write(
            output / "validation_issues.json",
            [i.model_dump(mode="json") for i in issues],
        )
        _write(output / "outcome.json", row)
        return row, _facts(results)

    if any(i.blocking for i in issues):
        return finish()
    try:
        row["stage"] = "sql_compilation"
        blueprint, association_audit = apply_verified_occurrence_associations(
            state, blueprint, evidence_directory
        )
        _write(output / "occurrence_associations.json", association_audit)
        blueprint, clock_audit = apply_local_clock_policy(
            state.schema_context, blueprint, state.local_clock_policy
        )
        _write(output / "clock_policy_before_compilation.json", clock_audit)
        blueprint.to_json_file(output / "effective_blueprint.json")
        sql = SQLGenerationAgent().run(state.schema_context, blueprint)
        sql.to_json_file(output / "sql_generation_result.json")
        policy = EvidencePolicy.model_validate(state.config.get("evidence", {}))
        if policy.sql_preview_enabled:
            row["stage"] = "sql_preview"
            preview = SQLPreviewExecutor(manager).run(
                state.dataset_id,
                state.schema_context,
                sql,
                policy,
                fanout_ratio_threshold=state.materialized_fanout_ratio_threshold,
                blueprint_signature=stable_artifact_signature(blueprint),
            )
            preview.to_json_file(output / "sql_preview.json")
            issues.extend(preview.issues)
            if any(i.blocking for i in issues):
                return finish()
        row["stage"] = "materialization"
        results = SQLExecutionTool(manager).execute_generated_sql(state.dataset_id, sql)
        _write(
            output / "sql_execution_results.json",
            [r.model_dump(mode="json") for r in results],
        )
        issues.extend(
            pipeline.validate(
                state.schema_context, blueprint, sql, results, state.process_selection
            ).all_issues
        )
        materialized_validator = MaterializedDataValidator(
                state.materialized_fanout_ratio_threshold,
                enforce_semantic_expectations=state.enable_post_sql_repair,
                source_manager=manager,
                source_dataset_id=state.dataset_id,
                source_sha256=state.dataset_provenance.sha256 if state.dataset_provenance else None,
            )
        issues.extend(materialized_validator.validate(
            state.schema_context, blueprint, sql, results, state.process_selection
        ))
        _write(output / "source_cohort_audit.json", materialized_validator.source_proof_audit)
        if any(i.blocking for i in issues) or not all(r.success for r in results):
            return finish()
        row["stage"] = "export"
        target = output / "ocel2.sqlite"
        OCELExporter().export_ocel2_sqlite(
            intermediate_tables_from_sql_execution_results(results), target
        )
        row["export"] = inspect_export(target)
        row["valid_export"] = row["export"]["stored_valid"]
        row["status"] = "completed" if row["valid_export"] else "blocked"
    except Exception as exc:
        # An engineering replay failure stays in the report and is never retried.
        row.update(status="error", error_type=type(exc).__name__, error=str(exc)[:1000])
    return finish()


def replay_pair(run_dir: Path, attempt_dir: Path, output: Path, workspace=CODE):
    run_dir, attempt_dir, output = (p.resolve() for p in (run_dir, attempt_dir, output))
    if not attempt_dir.is_relative_to(run_dir / "repair"):
        raise ValueError(
            "The attempt must belong to the selected run's repair directory."
        )
    if output.is_relative_to(run_dir):
        raise ValueError("Replay outputs must be outside the original saved run.")
    paths = [
        run_dir / "workflow_state.json",
        attempt_dir / "input_artifact.json",
        attempt_dir / "output_artifact.json",
        attempt_dir / "attempt_metadata.json",
    ]
    state = WorkflowRunState.from_json_file(paths[0])
    context_path = attempt_dir / "context_state.json"
    immutable_context = context_path.is_file()
    if immutable_context:
        context = WorkflowRunState.from_json_file(context_path)
        if (context.run_id, context.dataset_id) != (state.run_id, state.dataset_id):
            raise ValueError("Repair context does not belong to this run and source.")
        state = context
        paths.append(context_path)
    input_hashes = {str(p.relative_to(run_dir)): _sha(p) for p in paths}
    attempt = RepairAttempt.from_json_file(paths[3])
    if attempt.input_artifact_type != "extraction_blueprint":
        raise ValueError(
            "Only blueprint-boundary repairs are supported; candidate repair needs upstream replay."
        )
    before, after = (ExtractionBlueprint.from_json_file(p) for p in paths[1:3])
    if state.schema_context is None or state.dataset_provenance is None:
        raise ValueError(
            "Saved schema and source provenance are required for a paired replay."
        )
    for artifact, signature in (
        (before, attempt.input_artifact_signature),
        (after, attempt.output_artifact_signature),
    ):
        if not signature or stable_artifact_signature(artifact) != signature:
            raise ValueError(
                "Saved repair artifact signature is absent or does not match."
            )
    manager = DatasetManager(datasets_root=Path(workspace) / "datasets")
    source = manager.source_provenance(state.dataset_id)
    if source.sha256 != state.dataset_provenance.sha256:
        raise ValueError(
            "Current source differs from the source recorded by the live run."
        )
    code_signature = _code_signature()
    # Never overwrite a run or an earlier replay, including partial reports.
    output.mkdir(parents=True, exist_ok=False)
    evidence_directory, frozen_probe_ids = _freeze_boundary_outcomes(
        state, run_dir, output
    )
    before_row, before_facts = _continue(
        manager, state, before, output / "no_repair", evidence_directory
    )
    after_row, after_facts = _continue(
        manager, state, after, output / "saved_patch", evidence_directory
    )
    current_source = manager.source_provenance(state.dataset_id)
    if current_source.sha256 != source.sha256:
        raise RuntimeError("Source changed during replay; do not use this pair.")
    if input_hashes != {str(p.relative_to(run_dir)): _sha(p) for p in paths}:
        raise RuntimeError(
            "Saved run inputs changed during replay; do not use this pair."
        )
    if code_signature != _code_signature():
        raise RuntimeError(
            "Replay code changed between branches; do not use this pair."
        )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=CODE,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    report = {
        "design": "local_saved_blueprint_patch_continuation",
        "run_id": state.run_id,
        "attempt": str(attempt_dir.relative_to(run_dir)),
        "accepted_patch": bool(attempt.patch_applied),
        "context_kind": "immutable_pre_patch"
        if immutable_context
        else "final_run_context",
        "interpretation": "Accepted patches estimate local downstream effect; rejected proposals are diagnostic only. Not an end-to-end no-repair counterfactual.",
        "llm_calls": 0,
        "replay_commit": commit,
        "replay_code_signature": code_signature,
        "source": source.model_dump(mode="json"),
        "input_files": input_hashes,
        "schema_signature": stable_artifact_signature(state.schema_context),
        "frozen_probe_ids": frozen_probe_ids,
        "config": state.config,
        "branches": {"no_repair": before_row, "saved_patch": after_row},
        "raw_materialized_row_difference": {
            "basis": "Complete raw rows including source_table/source_pk provenance; not semantic fact loss or F1.",
            "removed": sum((before_facts - after_facts).values()),
            "added": sum((after_facts - before_facts).values()),
            "reference_accuracy": "not_assessed",
            "comparable": before_row["stage"] in {"materialization", "export"}
            and after_row["stage"] in {"materialization", "export"},
        },
        "limits": [
            "Same saved schema, selection, source and deterministic checks in both branches; no additional planning, evidence acquisition or repair.",
            "Current replay code is used. Freeze it before measurements; historical run outcomes need not reproduce after code changes.",
            "Immutable context isolates the saved patch's downstream effect. Legacy attempts lacking context_state.json use final-run context and cannot support that causal claim.",
            "Clock-policy and occurrence-association enrichment use cloned branch states and only common boundary-registered saved outcomes; no new evidence is acquired.",
        ],
    }
    _write(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=CODE)
    args = parser.parse_args()
    load_environment()
    report = replay_pair(args.run_dir, args.attempt_dir, args.output, args.workspace)
    print(json.dumps({k: v["status"] for k, v in report["branches"].items()}))


if __name__ == "__main__":
    main()
