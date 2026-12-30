"""Provider-free paired repair acceptance: labelled mutations, never new databases.

Same saved blueprint, source, compiler and checks for off/deterministic/hybrid.
Hybrid dispatches these allowlisted cases deterministically; this suite does not
claim an LLM repair benefit. Natural saved checkpoints can be included separately.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "backend"))

from app.agents import SQLGenerationAgent  # noqa: E402
from app.datasets.manager import DatasetManager  # noqa: E402
from app.domain.models import TimeContract, WorkflowRunState  # noqa: E402
from app.evidence.signatures import stable_signature  # noqa: E402
from app.ocel.builder import intermediate_tables_from_sql_execution_results  # noqa: E402
from app.ocel.exporters import OCELExporter  # noqa: E402
from app.validation import (  # noqa: E402
    MaterializedDataValidator,
    SQLExecutionTool,
    apply_blueprint_repair_plan,
    deterministic_evidence_guided_repair_plan,
)
from app.validation.fact_preservation import compare_repair_facts  # noqa: E402
from app.validation.validators import BlueprintConsistencyValidator  # noqa: E402
from app.workflow.runner import WorkflowRunner  # noqa: E402
from app.workflow.schemas import WorkflowRunRequest  # noqa: E402
from experiments.evaluation.quality_metrics import inspect_export  # noqa: E402


def facts(results):
    return Counter(
        (r.intermediate_table_name, json.dumps(row, sort_keys=True))
        for r in results
        if r.success
        for row in r.materialized_rows
    )


def evaluate(manager, dataset, schema, blueprint):
    issues = BlueprintConsistencyValidator().validate(schema, blueprint)
    try:
        sql = SQLGenerationAgent().run(schema, blueprint)
        results = SQLExecutionTool(manager).execute_generated_sql(dataset, sql)
        issues += MaterializedDataValidator().validate(schema, blueprint, sql, results)
        valid = all(r.success for r in results) and not any(i.blocking for i in issues)
        return valid, results, sorted({i.code for i in issues if i.blocking})
    except (ValueError, RuntimeError) as exc:
        return False, [], [type(exc).__name__ + ":" + str(exc)[:200]]


def paired_case(manager, dataset, schema, before, expected, case_id, origin, directory):
    _, expected_results, _ = evaluate(manager, dataset, schema, expected)
    expected_facts = facts(expected_results)
    original = stable_signature(before.model_dump(mode="json"))
    baseline_valid, baseline_results, _ = evaluate(manager, dataset, schema, before)
    rows = []
    for mode in ("off", "deterministic", "hybrid"):
        (directory / mode).mkdir(parents=True, exist_ok=True)
        candidate = before.model_copy(deep=True)
        operations = []
        if mode != "off":
            for _ in range(3):
                issues = BlueprintConsistencyValidator().validate(schema, candidate)
                plan = deterministic_evidence_guided_repair_plan(
                    schema, candidate, issues
                )
                if not plan.operations:
                    break
                candidate, _ = apply_blueprint_repair_plan(candidate, plan)
                operations.extend(op.operation for op in plan.operations)
        valid, results, codes = evaluate(manager, dataset, schema, candidate)
        export = {"stored_valid": False, "reason": "Materialization did not validate"}
        if valid:
            try:
                target = directory / mode / "ocel2.sqlite"
                OCELExporter().export_ocel2_sqlite(
                    intermediate_tables_from_sql_execution_results(results), target
                )
                export = inspect_export(target)
                valid = export["stored_valid"]
            except (ValueError, RuntimeError) as exc:
                valid = False
                codes.append(type(exc).__name__ + ":" + str(exc)[:200])
        candidate.to_json_file(directory / mode / "blueprint.json")
        obtained = facts(results)
        overlap = sum((expected_facts & obtained).values())
        denominator = sum(expected_facts.values()) + sum(obtained.values())
        preservation = compare_repair_facts(
            baseline_results, results, before, candidate
        )
        rows.append(
            {
                "case_id": case_id,
                "origin": origin,
                "mode": mode,
                "input_signature": original,
                "valid": valid,
                "export": export,
                "blocking_codes": codes,
                "operations": operations,
                "llm_calls": 0,
                "exact_fact_f1": 2 * overlap / denominator if denominator else 1.0,
                "fact_preservation": preservation,
                "control_harmed": origin == "correct_control"
                and (not valid or obtained != expected_facts),
                "baseline_valid": baseline_valid,
            }
        )
    assert stable_signature(before.model_dump(mode="json")) == original
    return rows


def run(output: Path, workspace: Path):
    output.mkdir(parents=True, exist_ok=False)
    manager = DatasetManager(datasets_root=workspace / "datasets")
    state = WorkflowRunner(
        dataset_manager=manager, output_root=output / "fixture_runs"
    ).create_run(
        WorkflowRunRequest(
            dataset_id="mock_order_to_cash",
            manual_process_selection=False,
            enable_repair=False,
            agent_1_mode="mock",
            agent_3_mode="deterministic",
        )
    )
    if state.status != "completed":
        raise RuntimeError(state.failure_reason)
    schema, correct = state.schema_context, state.extraction_blueprint
    contracts = {}
    for event in correct.event_mappings:
        event.time_contract = TimeContract(
            encoding="iso8601",
            timezone="UTC",
            justification="Existing mock fixture stores UTC ISO dates; source values checked by the normalizer.",
        )
        contracts[event.timestamp_expression] = event.time_contract.model_dump(
            mode="json"
        )
    schema.metadata["declared_time_contracts"] = contracts
    # Normalize existing typed semantics once before creating labelled faults.
    for _ in range(3):
        plan = deterministic_evidence_guided_repair_plan(
            schema, correct, BlueprintConsistencyValidator().validate(schema, correct)
        )
        if not plan.operations:
            break
        correct, _ = apply_blueprint_repair_plan(correct, plan)
    if not evaluate(manager, state.dataset_id, schema, correct)[0]:
        raise RuntimeError("Canonical control must validate before creating mutations.")
    cases = []
    for family in (
        "wrong_clock_encoding",
        "missing_clock_contract",
        "missing_source_key",
        "missing_role_key",
    ):
        for index in range(5):
            candidate = correct.model_copy(deep=True)
            event = candidate.event_mappings[index % len(candidate.event_mappings)]
            if family == "wrong_clock_encoding":
                event.time_contract.encoding = "epoch_milliseconds"
            elif family == "missing_clock_contract":
                event.time_contract = None
            elif family == "missing_source_key":
                event.event_source_key_expression = None
            else:
                candidate.event_to_object_mappings[
                    index % len(candidate.event_to_object_mappings)
                ].role_key = None
            cases.append(
                (f"{family}-{index + 1}", "injected_artifact_fault", candidate)
            )
    # Ten order permutations, not ten independent datasets. Reordering a mapping
    # list must neither trigger semantic repair nor alter materialized facts.
    for index in range(10):
        control = correct.model_copy(deep=True)
        name = "event_mappings" if index < 5 else "object_mappings"
        values = getattr(control, name)
        shift = (index % 5 + 1) % len(values)
        setattr(control, name, values[shift:] + values[:shift])
        cases.append(
            (
                f"order-invariance-control-{index + 1}",
                "correct_control",
                control,
            )
        )
    rows = []
    for case_id, origin, blueprint in cases:
        directory = output / "cases" / case_id
        directory.mkdir(parents=True)
        blueprint.to_json_file(directory / "before.json")
        correct.to_json_file(directory / "expected.json")
        rows.extend(
            paired_case(
                manager,
                state.dataset_id,
                schema,
                blueprint,
                correct,
                case_id,
                origin,
                directory,
            )
        )
    schema.to_json_file(output / "schema.json")
    summary = {
        mode: {
            "faults_valid": sum(
                r["valid"]
                for r in rows
                if r["mode"] == mode and r["origin"] == "injected_artifact_fault"
            ),
            "faults": 20,
            "controls_harmed": sum(
                r["control_harmed"] for r in rows if r["mode"] == mode
            ),
            "controls": 10,
            "llm_calls": 0,
        }
        for mode in ("off", "deterministic", "hybrid")
    }
    report = {
        "design": "Paired engineering acceptance, one existing source, 20 labelled artifact mutations and ten order-invariance controls; not a generalization estimate. Exact fact F1 compares the unmodified control, not an independent semantic ground truth.",
        "source": manager.source_provenance(state.dataset_id).model_dump(mode="json"),
        "summary": summary,
        "cases": rows,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)
    return report


def natural_replay(state_path: Path, output: Path, workspace: Path):
    """Replay a real stopped artifact without another provider call or ground truth."""
    output.mkdir(parents=True, exist_ok=False)
    state = WorkflowRunState.model_validate_json(state_path.read_text(encoding="utf-8"))
    if state.extraction_blueprint is None or state.schema_context is None:
        raise ValueError("A saved blueprint and schema are required.")
    manager = DatasetManager(datasets_root=workspace / "datasets")
    # There is no independent expected semantic log. Self-comparison F1 is omitted.
    rows = paired_case(
        manager,
        state.dataset_id,
        state.schema_context,
        state.extraction_blueprint,
        state.extraction_blueprint,
        state.run_id,
        "natural_saved_checkpoint",
        output,
    )
    for row in rows:
        row.pop("exact_fact_f1")
    report = {
        "run_id": state.run_id,
        "llm_calls": 0,
        "cases": rows,
        "scope": "Identical saved artifact, current validator/compiler; repair effect only.",
    }
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps([{k: r[k] for k in ("mode", "valid", "operations")} for r in rows])
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=CODE)
    parser.add_argument("--saved-state", type=Path)
    args = parser.parse_args()
    if args.saved_state:
        natural_replay(args.saved_state, args.output, args.workspace)
    else:
        run(args.output, args.workspace)


if __name__ == "__main__":
    main()
