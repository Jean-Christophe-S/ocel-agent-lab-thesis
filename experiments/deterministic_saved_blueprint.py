"""Provider-free dependent engineering continuation of an accepted saved Blueprint.

This never completes the original pipeline, opens a native recovery child, or
resets its resource allowance. Partial planner boundaries require --allow-partial.
"""

import argparse
import hashlib
import json
import socket
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(directory, pattern="*"):
    return {p.relative_to(directory).as_posix(): sha(p)
            for p in sorted(directory.rglob(pattern)) if p.is_file()}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def require_pins(root, pins):
    if not isinstance(pins, dict) or not pins:
        raise ValueError("Nonempty implementation hashes required")
    for rel, digest in pins.items():
        path = (root / rel).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Implementation pin outside workspace or missing: {rel}")
        if sha(path) != digest.removeprefix("sha256:"):
            raise ValueError(f"Implementation pin mismatch: {rel}")


def require_output(run_dir, primary, output):
    for immutable in (run_dir, primary):
        if output.is_relative_to(immutable) or immutable.is_relative_to(output):
            raise ValueError("Output must be separate from immutable run and primary directory")
    if output.exists():
        raise ValueError("Output must be a new directory")
    # Native A5 creates deeply nested per-attempt artifacts; fail before writes.
    if len(str(output)) > 120:
        raise ValueError("Use a short output path (at most 120 characters) for native repair artifacts")


def accepted_boundary(state, recovery, allow_partial):
    if state.status not in {"failed", "waiting_for_review"}:
        raise ValueError("Only a stopped failed/review state is eligible")
    blueprint = state.extraction_blueprint
    if (blueprint is None or not blueprint.object_mappings or not blueprint.event_mappings
            or state.schema_context is None or state.process_selection is None
            or state.dataset_provenance is None):
        raise ValueError("Saved typed nonempty Blueprint, schema, selection and provenance required")
    checkpoint = state.agent_3_evidence_checkpoint or {}
    envelope = checkpoint.get("blueprint_planning_envelope") or {}
    exact = envelope.get("executable_blueprint") == blueprint.model_dump(mode="json")
    native_accepted = (
        recovery.get("checkpoint") == "blueprint"
        and recovery.get("proposal_application") == "autonomous"
        and bool(recovery.get("approved_proposal"))
        and recovery.get("source_sha256") == state.dataset_provenance.sha256
    )
    if not exact and not native_accepted:
        raise ValueError("Blueprint is neither exact planner executable nor native accepted recovery artifact")
    partial = (not exact or checkpoint.get("status") != "completed"
               or checkpoint.get("stop_reason") == "unknown_provider_outcome")
    if partial and not allow_partial:
        raise ValueError("Nonfinalized planner requires explicit --allow-partial")
    return partial, checkpoint, envelope


def require_source(state, manifest, source):
    if manifest["dataset"] != state.dataset_id:
        raise ValueError("Primary manifest dataset differs")
    for key in ("sha256", "source_identifier", "source_type", "storage", "size_bytes"):
        expected = manifest["source"][key]
        if getattr(source, key) != expected or getattr(state.dataset_provenance, key) != expected:
            raise ValueError(f"Source provenance differs: {key}")


def accepted_planning_draft(state, allow_partial, allow_draft):
    """Inspect a persisted accepted plan; this does not grant native recovery."""
    if not (allow_partial and allow_draft):
        raise ValueError("Typed planning inspection requires --allow-partial and --allow-accepted-planning-draft")
    if state.status not in {"failed", "waiting_for_review"}:
        raise ValueError("Planning draft inspection requires a stopped state")
    from app.evidence.agent1_loop import artifact_signature
    from app.evidence.models import BlueprintPlanningEnvelope
    from app.domain.models import ExtractionBlueprint
    checkpoint = state.agent_3_evidence_checkpoint or {}
    envelope = checkpoint.get("blueprint_planning_envelope")
    signatures = checkpoint.get("artifact_signatures") or []
    if not envelope or not signatures:
        raise ValueError("Persisted accepted planning envelope and signature required")
    typed = BlueprintPlanningEnvelope.model_validate(envelope)
    if signatures[-1] != artifact_signature(typed):
        raise ValueError("Persisted planning envelope signature mismatch")
    # Explicit diagnostic mode always inspects the latest authenticated accepted
    # plan. A saved recovery Blueprint may be older; never choose by GT scores.
    # This does not promote the draft to a native approved/executable checkpoint.
    data = typed.partial_blueprint_proposal.model_dump(mode="json") if typed.partial_blueprint_proposal else None
    if data is not None and not data.get("extraction_scope") and state.process_selection:
        data["extraction_scope"] = state.process_selection.selected_candidate.description
    blueprint = ExtractionBlueprint.model_validate(data) if data is not None else None
    if (blueprint is None or not blueprint.object_mappings or not blueprint.event_mappings
            or state.schema_context is None or state.process_selection is None
            or state.dataset_provenance is None):
        raise ValueError("Accepted typed planning artifact lacks required source context or mappings")
    return blueprint, checkpoint, envelope


class NoProvider:
    provider_name = "deterministic_no_provider"
    model = "none"
    temperature = None
    max_tokens = 0

    def __init__(self):
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        raise RuntimeError("Deterministic continuation forbids ALL provider dispatch")


@contextmanager
def offline():
    def deny(*args, **kwargs):
        raise RuntimeError("Network forbidden for deterministic continuation")
    original = socket.socket, socket.create_connection
    socket.socket = socket.create_connection = deny
    try:
        yield
    finally:
        socket.socket, socket.create_connection = original


def continue_registered(runner, manager, state, run_dir, output, remaining,
                        freeze, continuation, provider=None):
    """Native A5 inventory, then unchanged deterministic SQL/materialized/export gates."""
    from app.workflow.runner import _blueprint_validation_issues
    issues = [*_blueprint_validation_issues(
        runner.validation_pipeline, state.schema_context, state.extraction_blueprint,
        state.process_selection), *runner.blueprint_lifecycle_coverage_validator.validate(
            state.schema_context, state.extraction_blueprint, state.process_selection).issues]
    if any(issue.blocking for issue in issues):
        repair = runner._run_agent_3_blueprint_repair_loop(
            schema_context=state.schema_context, process_selection=state.process_selection,
            extraction_blueprint=state.extraction_blueprint, validation_issues=issues,
            max_repair_attempts=remaining, blueprint_repair_strategy=state.blueprint_repair_strategy,
            agent_traces=[], run_dir=output / "repair")
    else:
        from types import SimpleNamespace
        from app.domain.models import RepairHistory
        # A diagnostic continuation needs no optional semantic enhancement.
        # All warnings remain in the ordinary downstream validator inventory.
        repair = SimpleNamespace(blueprint=state.extraction_blueprint,
                                 validation_issues=issues, history=RepairHistory())
    repair.history.to_json_file(output / "repair_history.json")
    repair.blueprint.to_json_file(output / "repaired_blueprint.json")
    attempts = len(repair.history.attempts)
    if attempts > remaining:
        raise RuntimeError("Native repair exceeded saved remaining allowance")
    if provider is not None and provider.requests:
        raise RuntimeError("Provider dispatch attempted; downstream continuation forbidden")
    result = {"repair_skipped_no_blocking_issues": not any(i.blocking for i in issues),
              "repair_attempts_used": attempts,
              "original_repair_history": state.repair_history.model_dump(mode="json"),
              "repair_attempts_total": len(state.repair_history.attempts) + attempts,
              "remaining_blueprint_repairs_after": remaining - attempts,
              "repair_blocking_codes": sorted({i.code for i in repair.validation_issues if i.blocking})}
    if result["repair_blocking_codes"]:
        result["status"] = "blocked_at_blueprint"
        return result
    evidence_directory, identifiers = freeze(state, run_dir, output)
    row, _ = continuation(manager, state, repair.blueprint, output / "continuation", evidence_directory)
    result.update(status=row["status"], continuation=row, frozen_probe_ids=identifiers)
    target = output / "continuation/ocel2.sqlite"
    result["export"] = str(target.resolve()) if row.get("valid_export") and target.is_file() else None
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-dir", "primary-directory", "output", "implementation-receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-state-sha256", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--allow-accepted-planning-draft", action="store_true")
    args = parser.parse_args(argv)
    if not args.execute:
        raise ValueError("Explicit --execute required")
    run_dir, primary, output = (p.resolve() for p in
                                (args.run_dir, args.primary_directory, args.output))
    require_output(run_dir, primary, output)
    receipt_path = args.implementation_receipt.resolve()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("approved") is not True or receipt.get("tests_passed") is not True:
        raise ValueError("Root approved, tested implementation receipt required")
    pins = receipt.get("implementation_sha256")
    require_pins(ROOT, pins)
    app_snapshot = snapshot(ROOT / "backend/app", "*.py")
    if not {"backend/app/" + rel for rel in app_snapshot} <= pins.keys():
        raise ValueError("Receipt must bind the complete active backend implementation")
    state_path = run_dir / "workflow_state.json"
    if sha(state_path) != args.expected_state_sha256.removeprefix("sha256:"):
        raise ValueError("Saved accepted state changed")
    manifest_path, config_path = primary / "manifest.json", primary / "config.yaml"
    sys.path[:0] = [str(ROOT), str(ROOT / "backend")]
    from experiments.subscription_pipeline import load_manifest
    manifest = load_manifest(primary)
    if sha(config_path) != manifest["config_sha256"].removeprefix("sha256:"):
        raise ValueError("Primary config hash differs")
    sys.path[:0] = [str(ROOT), str(ROOT / "backend")]
    from app.domain.models import WorkflowRunState
    from app.workflow.recovery import _remaining_repair_budgets
    from app.workflow.runner import WorkflowRunner
    from experiments.evaluation.source_context import SourceOnlyEvaluationDatasetManager
    from experiments.replay_saved_repair_pair import _continue, _freeze_boundary_outcomes
    state = WorkflowRunState.from_json_file(state_path)
    recovery_path = run_dir / "recovery.json"
    recovery = json.loads(recovery_path.read_text()) if recovery_path.exists() else {}
    planning_draft = args.allow_accepted_planning_draft or state.extraction_blueprint is None
    if planning_draft:
        blueprint, checkpoint, envelope = accepted_planning_draft(
            state, args.allow_partial, args.allow_accepted_planning_draft)
        state = state.model_copy(deep=True, update={"extraction_blueprint": blueprint})
        partial = True
    else:
        partial, checkpoint, envelope = accepted_boundary(state, recovery, args.allow_partial)
    remaining, post_remaining = _remaining_repair_budgets(state)
    manager = SourceOnlyEvaluationDatasetManager(
        datasets_root=manifest["datasets_root"], external_datasets_root=manifest["external_datasets_root"])
    source = manager.source_provenance(state.dataset_id)
    require_source(state, manifest, source)
    original_snapshot = snapshot(run_dir)
    helper_paths = [Path(__file__), receipt_path, manifest_path, config_path,
                    ROOT / "experiments/replay_saved_repair_pair.py",
                    ROOT / "experiments/evaluation/source_context.py"]
    helpers = {str(p): sha(p) for p in helper_paths}
    output.mkdir(parents=True)
    started = time.monotonic()
    report = dict(design="dependent_deterministic_saved_blueprint_continuation",
                  artifact_label="diagnostic.partial_typed_planning_artifact" if planning_draft else
                  "PARTIAL engineering artifact" if partial else "engineering artifact",
                  accepted_executable=not planning_draft,
                  source_scope_partial=partial, evaluation_primary_success=False,
                  original_pipeline_completed=False, original_pipeline_status=state.status,
                  new_native_child=False, native_depth_unchanged=state.recovery_depth,
                  logical_parent_run_id=state.run_id, input_run=str(run_dir), output=str(output),
                  started_at=datetime.now(UTC).isoformat(), status="started", export=None,
                  original_artifacts_sha256=original_snapshot, implementation_sha256=app_snapshot,
                  original_primary_implementation_sha256=manifest.get("implementation_sha256"),
                  helper_sha256=helpers, source=source.model_dump(mode="json"),
                  original_config=state.config, original_evidence_checkpoint=checkpoint,
                  original_uncertainties=state.extraction_blueprint.uncertainties,
                  original_coverage_decisions=[c.model_dump(mode="json") for c in state.extraction_blueprint.coverage_decisions],
                  original_unresolved_decisions=envelope.get("unresolved_decisions"),
                  original_warnings=[i.model_dump(mode="json") for i in state.validation_report.all_issues if not i.blocking]
                  if state.validation_report else [],
                  remaining_blueprint_repairs_before=remaining,
                  remaining_post_sql_repairs_unchanged=post_remaining,
                  historical_actual_token_usage="unknown")
    write(output / "declaration.json", report)
    write(output / "uncertainties.json", {
        "uncertainties": state.extraction_blueprint.uncertainties,
        "unresolved_decisions": envelope.get("unresolved_decisions", []),
        "pending_evidence_needs": checkpoint.get("pending_evidence_needs", []),
        "envelope_evidence_needs": envelope.get("evidence_needs", []),
        "stop_reason": checkpoint.get("stop_reason"),
    })
    provider = NoProvider()
    try:
        with offline():
            runner = WorkflowRunner(dataset_manager=manager, config_path=config_path,
                                    output_root=output / "storage", llm_provider=provider)
            report.update(continue_registered(runner, manager, state, run_dir, output, remaining,
                                              _freeze_boundary_outcomes, _continue, provider))
    except Exception as exc:
        (output / "error_traceback.txt").write_text(traceback.format_exc())
        report.update(status="error", error_type=type(exc).__name__, error=str(exc))
    finally:
        report.update(new_provider_requests=len(provider.requests),
                      new_llm_inference_calls=0, blocked_provider_dispatch_attempts=len(provider.requests),
                      added_walltime_seconds=time.monotonic() - started,
                      finished_at=datetime.now(UTC).isoformat(),
                      original_artifacts_unchanged=original_snapshot == snapshot(run_dir),
                      implementation_unchanged=app_snapshot == snapshot(ROOT / "backend/app", "*.py")
                      and all(sha(Path(p)) == digest for p, digest in helpers.items()),
                      source_unchanged=manager.source_provenance(state.dataset_id).sha256 == source.sha256)
        if provider.requests or not all(report[k] for k in (
                "original_artifacts_unchanged", "implementation_unchanged", "source_unchanged")):
            report.update(status="invalidated_audit", export=None)
        write(output / "result.json", report)
    print(json.dumps({k: report[k] for k in ("status", "source_scope_partial", "new_provider_requests", "added_walltime_seconds", "export")}))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
