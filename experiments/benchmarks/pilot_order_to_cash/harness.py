"""Reproducible execution and offline scoring entry point for the pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.agents import BlueprintAgent, SQLGenerationAgent  # noqa: E402
from app.config import (  # noqa: E402
    AppConfig,
    DEFAULT_CONFIG_PATH,
    LLMConfig,
    load_config,
    load_environment,
)
from app.datasets.manager import DatasetManager  # noqa: E402
from app.llm.factory import create_llm_provider  # noqa: E402
from app.ocel import (  # noqa: E402
    OCELBuilder,
    OCELExporter,
    intermediate_tables_from_sql_execution_results,
)
from app.validation import SQLExecutionTool, ValidationPipeline  # noqa: E402
from app.workflow.runner import WorkflowRunner  # noqa: E402
from app.workflow.schemas import WorkflowRunRequest  # noqa: E402

from .generator import BENCHMARK_ROOT  # noqa: E402
from .scoring import (  # noqa: E402
    ReferenceBundle,
    RunEvaluation,
    score_run_directory,
    write_evaluation_reports,
)
from .scoring_v2 import (  # noqa: E402
    RunEvaluationV2,
    score_run_directory_v2,
    write_evaluation_reports_v2,
)
from .scoring_v3 import (  # noqa: E402
    RunEvaluationV3,
    score_run_directory_v3,
    write_evaluation_reports_v3,
)

Condition = Literal["conditional-agent3", "end-to-end"]
DATASET_ID = "pilot_order_to_cash"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiments" / "pilot_evaluation"


class EvaluationRunConfig(BaseModel):
    """Explicit, serializable configuration for a repeated pilot condition."""

    evaluation_id: str = Field(default="pilot-o2c", min_length=1)
    condition: Condition
    repetitions: int = Field(default=5, ge=1, le=100)
    output_root: Path = DEFAULT_OUTPUT_ROOT
    model_config_path: Path = DEFAULT_CONFIG_PATH
    allow_real_llm: bool = False
    seed: int = 20260818
    prompt_version: str | None = None
    enable_candidate_repair: bool = False
    enable_blueprint_repair: bool = False
    enable_post_sql_repair: bool = False
    sample_limit: int = Field(default=3, ge=0, le=25)

    @model_validator(mode="after")
    def validate_execution_safety(self) -> EvaluationRunConfig:
        if not self.allow_real_llm:
            raise ValueError(
                "Pilot condition execution can call a provider. Pass "
                "--allow-real-llm explicitly. Offline scoring and smoke testing "
                "never require this flag."
            )
        if self.condition == "conditional-agent3" and self.enable_candidate_repair:
            raise ValueError(
                "Candidate repair is not applicable to conditional Agent-3 runs."
            )
        return self

    @property
    def configuration_id(self) -> str:
        payload = self.model_dump(mode="json", exclude={"output_root"})
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return digest[:12]


def run_evaluation(config: EvaluationRunConfig) -> list[RunEvaluation]:
    """Execute all repetitions, then load references and score every run."""

    load_environment()
    app_config = load_config(config.model_config_path)
    _validate_intended_llm_modes(config.condition, app_config)
    output_root = config.output_root.resolve()
    runs_root = output_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    evaluations: list[RunEvaluation] = []
    for repetition in range(1, config.repetitions + 1):
        run_id = (
            f"{_slug(config.evaluation_id)}-{_slug(config.condition)}-"
            f"r{repetition:02d}-{config.configuration_id}"
        )
        run_dir = runs_root / run_id
        if run_dir.exists():
            raise FileExistsError(
                f"Evaluation run directory already exists and is preserved: {run_dir}"
            )
        started = perf_counter()
        fallback_detected = False
        execution_error: str | None = None
        try:
            if config.condition == "conditional-agent3":
                fallback_detected = _run_conditional_agent3(
                    run_dir,
                    app_config,
                    sample_limit=config.sample_limit,
                    enable_blueprint_repair=config.enable_blueprint_repair,
                )
            else:
                _run_end_to_end(
                    runs_root,
                    run_id,
                    config,
                )
        except Exception as exc:  # noqa: BLE001 - preserve every failed run
            execution_error = f"{type(exc).__name__}: {exc}"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "evaluation_execution_error.json").write_text(
                json.dumps({"error": execution_error}, indent=2) + "\n",
                encoding="utf-8",
            )
        runtime = perf_counter() - started

        # Except for the reviewed conditional ProcessSelection, no reference is
        # loaded before workflow execution has returned or failed.
        evaluation = score_run_directory(
            run_dir,
            metadata_overrides={
                "evaluation_id": config.evaluation_id,
                "condition": config.condition,
                "repetition": repetition,
                "seed": config.seed,
                "runtime_seconds": runtime,
                "prompt_version": config.prompt_version
                or _prompt_version(config.condition),
                "workflow_configuration": config.model_dump(mode="json"),
                "model_configuration": {
                    "agent_1": asdict(app_config.agents.agent_1),
                    "agent_3": asdict(app_config.agents.agent_3),
                    "agent_4": {
                        "provider": None,
                        "model": "blueprint-to-sql-compiler",
                        "mode": "deterministic",
                    },
                    "llm_transport": {
                        "request_timeout_seconds": (
                            app_config.llm.request_timeout_seconds
                        ),
                        "max_retries": app_config.llm.max_retries,
                    },
                    "configuration_id": config.configuration_id,
                },
            }
            | _conditional_trace_metadata(run_dir, config.condition),
        )
        if fallback_detected:
            evaluation.intended_llm_fallback_detected = True
            evaluation.run_success = False
            evaluation.failure_stage = "agent_3_blueprint"
            evaluation.failure_reason = (
                "Intended LLM run used the deterministic Agent-3 fallback."
            )
        if execution_error:
            evaluation.run_success = False
            evaluation.failure_reason = execution_error
            evaluation.failure_stage = evaluation.failure_stage or "execution"
        evaluations.append(evaluation)
    _write_config_snapshot(config, output_root)
    write_evaluation_reports(evaluations, output_root)
    return evaluations


def run_reference_smoke(output_root: Path) -> RunEvaluation:
    """Exercise the perfect-reference scorer path with no provider calls."""

    output_root = output_root.resolve()
    run_dir = output_root / "runs" / "reference-smoke"
    if run_dir.exists():
        raise FileExistsError(
            f"Smoke run directory already exists and is preserved: {run_dir}"
        )
    run_dir.mkdir(parents=True)
    reference = ReferenceBundle.load()
    manager = DatasetManager()
    schema = manager.inspect_schema(DATASET_ID, sample_limit=3)
    sql_result = SQLGenerationAgent().run(schema, reference.blueprint)
    sql_results = SQLExecutionTool(manager).execute_generated_sql(
        DATASET_ID,
        sql_result,
        preview_limit=2000,
    )
    validation = ValidationPipeline().validate(
        schema,
        reference.blueprint,
        sql_result,
        sql_results,
        process_selection=reference.process,
    )
    _write_json(run_dir / "process_selection.json", reference.process)
    _write_json(run_dir / "extraction_blueprint.json", reference.blueprint)
    _write_json(run_dir / "sql_generation_result.json", sql_result)
    _write_json(run_dir / "sql_execution_results.json", sql_results)
    _write_json(run_dir / "validation_report.json", validation)
    if validation.has_blocking_issues:
        raise RuntimeError("Reference smoke Blueprint failed production validation.")
    # Score the independent reference OCEL against the expected facts.
    # The compiler run above checks SQL generation and execution separately.
    (run_dir / "ocel").mkdir()
    shutil.copy2(
        BENCHMARK_ROOT / "reference" / "ocel" / "reference_ocel.sqlite",
        run_dir / "ocel" / "ocel2.sqlite",
    )
    evaluation = score_run_directory(
        run_dir,
        reference=reference,
        metadata_overrides={
            "evaluation_id": "reference-smoke",
            "condition": "reference-smoke",
            "model_configuration": {
                "agent_1": None,
                "agent_3": None,
                "agent_4": {
                    "provider": None,
                    "model": "blueprint-to-sql-compiler",
                    "mode": "deterministic",
                },
            },
        },
    )
    write_evaluation_reports([evaluation], output_root)
    return evaluation


def run_reference_smoke_v2(output_root: Path) -> RunEvaluationV2:
    """Run the provider-free reference path and score it with protocol v2."""

    run_reference_smoke(output_root)
    run_dir = output_root.resolve() / "runs" / "reference-smoke"
    evaluation = score_run_directory_v2(
        run_dir,
        metadata_overrides={
            "evaluation_id": "reference-smoke-v2",
            "condition": "reference-smoke",
        },
    )
    write_evaluation_reports_v2([evaluation], output_root.resolve())
    return evaluation


def run_reference_smoke_v3(output_root: Path) -> RunEvaluationV3:
    """Run the provider-free reference path and score protocol v3."""

    run_reference_smoke(output_root)
    run_dir = output_root.resolve() / "runs" / "reference-smoke"
    evaluation = score_run_directory_v3(
        run_dir,
        metadata_overrides={
            "evaluation_id": "reference-smoke-v3",
            "condition": "reference-smoke",
        },
    )
    write_evaluation_reports_v3([evaluation], output_root.resolve())
    return evaluation


def rescore_run(run_dir: Path, output_root: Path) -> RunEvaluation:
    """Re-evaluate preserved artifacts without invoking the workflow or agents."""

    evaluation = score_run_directory(run_dir)
    write_evaluation_reports([evaluation], output_root.resolve())
    return evaluation


def rescore_run_v2(run_dir: Path, output_root: Path) -> RunEvaluationV2:
    """Re-evaluate preserved artifacts with protocol v2 and no provider call."""

    evaluation = score_run_directory_v2(run_dir)
    write_evaluation_reports_v2([evaluation], output_root.resolve())
    return evaluation


def rescore_run_v3(run_dir: Path, output_root: Path) -> RunEvaluationV3:
    """Re-evaluate preserved artifacts with protocol v3 and no provider call."""

    evaluation = score_run_directory_v3(run_dir)
    write_evaluation_reports_v3([evaluation], output_root.resolve())
    return evaluation


def _run_conditional_agent3(
    run_dir: Path,
    app_config: AppConfig,
    *,
    sample_limit: int,
    enable_blueprint_repair: bool = False,
) -> bool:
    run_dir.mkdir(parents=True)
    manager = DatasetManager()
    schema = manager.inspect_schema(DATASET_ID, sample_limit=sample_limit)
    # This reviewed selection is the sole pre-execution reference allowed in the
    # conditional condition. Blueprint, aliases, facts, and manifest stay unloaded.
    process_path = BENCHMARK_ROOT / "reference" / "process.json"
    from app.domain.models import ProcessSelection

    process = ProcessSelection.from_json(process_path.read_text(encoding="utf-8"))
    agent_config = app_config.agents.agent_3
    provider = create_llm_provider(
        LLMConfig(
            default_provider=agent_config.provider,
            default_model=agent_config.model,
            temperature=agent_config.temperature,
            max_tokens=agent_config.max_tokens,
            available_models=(agent_config.model,),
            max_retries=app_config.llm.max_retries,
            request_timeout_seconds=(
                app_config.llm.request_timeout_seconds
            ),
        ),
        provider_name=agent_config.provider,
    )
    agent = BlueprintAgent(provider, execution_mode="llm")
    _write_json(run_dir / "schema_context.json", schema)
    _write_json(run_dir / "process_selection.json", process)
    blueprint = agent.run(schema, process)
    agent_traces = [agent.last_trace] if agent.last_trace is not None else []
    _write_json(run_dir / "extraction_blueprint.json", blueprint)
    if enable_blueprint_repair:
        if app_config.workflow.blueprint_repair_strategy != "deterministic_only":
            raise ValueError(
                "Reviewed-selection repair-on currently requires the explicit "
                "deterministic_only Blueprint repair strategy."
            )
        repair_runner = WorkflowRunner(output_root=run_dir.parent)
        coverage = repair_runner.blueprint_lifecycle_coverage_validator.validate(
            schema,
            blueprint,
            process,
        )
        validation_issues = [
            *repair_runner.validation_pipeline.blueprint_consistency_validator.validate(
                schema,
                blueprint,
                process,
            ),
            *repair_runner.validation_pipeline.information_loss_validator.validate(
                process,
                blueprint,
            ),
            *coverage.issues,
        ]
        original_blueprint = blueprint
        blueprint, repair_history, _ = (
            repair_runner._run_agent_3_blueprint_repair_loop(
                schema_context=schema,
                process_selection=process,
                extraction_blueprint=blueprint,
                validation_issues=validation_issues,
                max_repair_attempts=app_config.workflow.max_repair_attempts,
                blueprint_repair_strategy="deterministic_only",
                agent_traces=agent_traces,
                run_dir=run_dir,
            )
        )
        _write_json(run_dir / "original_extraction_blueprint.json", original_blueprint)
        if blueprint != original_blueprint:
            _write_json(run_dir / "repaired_extraction_blueprint.json", blueprint)
        _write_json(run_dir / "final_extraction_blueprint.json", blueprint)
        _write_json(run_dir / "extraction_blueprint.json", blueprint)
        _write_json(run_dir / "repair_history.json", repair_history)
    if agent_traces:
        _write_json(run_dir / "agent_traces.json", agent_traces)

    sql_result = SQLGenerationAgent().run(schema, blueprint)
    sql_results = SQLExecutionTool(manager).execute_generated_sql(
        DATASET_ID,
        sql_result,
        preview_limit=2000,
    )
    validation = ValidationPipeline().validate(
        schema,
        blueprint,
        sql_result,
        sql_results,
        process_selection=process,
    )
    _write_json(run_dir / "sql_generation_result.json", sql_result)
    _write_json(run_dir / "sql_execution_results.json", sql_results)
    _write_json(run_dir / "validation_report.json", validation)
    if not validation.has_blocking_issues:
        tables = intermediate_tables_from_sql_execution_results(sql_results)
        log = OCELBuilder().build(tables)
        OCELExporter().export_all(log, run_dir / "ocel", intermediate_tables=tables)
    return bool(agent.last_trace and agent.last_trace.fallback_used)


def _run_end_to_end(
    runs_root: Path,
    run_id: str,
    config: EvaluationRunConfig,
) -> None:
    runner = WorkflowRunner(
        output_root=runs_root,
        config_path=config.model_config_path,
    )
    runner.create_run(
        WorkflowRunRequest(
            dataset_id=DATASET_ID,
            human_in_the_loop=False,
            manual_process_selection=False,
            agent_1_mode="llm",
            agent_3_mode="llm",
            enable_candidate_repair=config.enable_candidate_repair,
            enable_repair=config.enable_blueprint_repair,
            enable_post_sql_repair=config.enable_post_sql_repair,
            run_id=run_id,
            sample_limit=config.sample_limit,
        )
    )


def _validate_intended_llm_modes(condition: Condition, app_config: object) -> None:
    if app_config.agents.agent_3.mode != "llm":
        raise ValueError("Canonical pilot execution requires agents.agent_3.mode=llm.")
    if condition == "end-to-end" and app_config.agents.agent_1.mode != "llm":
        raise ValueError("End-to-end pilot execution requires agents.agent_1.mode=llm.")
    if app_config.agents.agent_3.provider == "mock":
        raise ValueError(
            "The intended LLM evaluation condition cannot use the mock provider."
        )
    if condition == "end-to-end" and app_config.agents.agent_1.provider == "mock":
        raise ValueError(
            "The end-to-end LLM evaluation condition cannot use the mock provider."
        )


def _write_config_snapshot(config: EvaluationRunConfig, output_root: Path) -> None:
    payload = config.model_dump(mode="json") | {
        "configuration_id": config.configuration_id,
        "agent_4": {
            "mode": "deterministic",
            "provider": None,
            "model": "blueprint-to-sql-compiler",
        },
    }
    (output_root / "evaluation_config.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _conditional_trace_metadata(
    run_dir: Path,
    condition: Condition,
) -> dict[str, int | float | None]:
    if condition != "conditional-agent3":
        return {}
    path = run_dir / "agent_traces.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    traces = payload if isinstance(payload, list) else []
    usage = [
        item.get("token_usage") or {}
        for item in traces
        if isinstance(item, dict)
    ]
    costs = [
        item.get("estimated_cost_usd")
        for item in traces
        if isinstance(item, dict) and item.get("estimated_cost_usd") is not None
    ]
    return {
        "prompt_tokens": sum(int(item.get("prompt_tokens", 0)) for item in usage),
        "completion_tokens": sum(
            int(item.get("completion_tokens", 0)) for item in usage
        ),
        "reasoning_tokens": sum(
            int(item.get("reasoning_tokens", 0)) for item in usage
        ),
        "total_tokens": sum(int(item.get("total_tokens", 0)) for item in usage),
        "estimated_cost_usd": sum(float(value) for value in costs) if costs else None,
        "repair_attempts": 0,
    }


def _write_json(path: Path, value: object) -> None:
    if isinstance(value, list):
        payload = [
            item.model_dump(mode="json") if hasattr(item, "model_dump") else item
            for item in value
        ]
    elif hasattr(value, "model_dump"):
        payload = value.model_dump(mode="json")
    else:
        payload = value
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _slug(value: str) -> str:
    return "-".join(value.lower().replace("_", "-").split())


def _prompt_version(condition: Condition) -> str:
    names = ["agent_3_blueprint.md"]
    if condition == "end-to-end":
        names.insert(0, "agent_1_candidate_processes.md")
    digest = hashlib.sha256()
    for name in names:
        path = REPO_ROOT / "prompts" / name
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return f"sha256:{digest.hexdigest()}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run or rescore the canonical pilot evaluation."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    smoke = commands.add_parser("smoke", help="Provider-free reference self-test.")
    smoke.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    smoke.add_argument(
        "--protocol-version",
        choices=("1.0-rc1", "2.0-rc1", "3.0-rc1"),
        default="1.0-rc1",
    )

    score = commands.add_parser("score", help="Offline scoring of one run directory.")
    score.add_argument("--run-dir", type=Path, required=True)
    score.add_argument("--output-root", type=Path, required=True)
    score.add_argument(
        "--protocol-version",
        choices=("1.0-rc1", "2.0-rc1", "3.0-rc1"),
        default="1.0-rc1",
    )

    run = commands.add_parser("run", help="Execute repeated intended LLM conditions.")
    run.add_argument(
        "--condition",
        choices=("conditional-agent3", "end-to-end"),
        required=True,
    )
    run.add_argument("--repetitions", type=int, default=5)
    run.add_argument("--evaluation-id", default="pilot-o2c")
    run.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    run.add_argument("--model-config", type=Path, default=DEFAULT_CONFIG_PATH)
    run.add_argument("--seed", type=int, default=20260818)
    run.add_argument("--prompt-version")
    run.add_argument("--allow-real-llm", action="store_true")
    run.add_argument("--enable-candidate-repair", action="store_true")
    run.add_argument("--enable-blueprint-repair", action="store_true")
    run.add_argument("--enable-post-sql-repair", action="store_true")
    run.add_argument(
        "--protocol-version",
        choices=("1.0-rc1", "2.0-rc1", "3.0-rc1"),
        default="1.0-rc1",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "smoke":
        result = (
            run_reference_smoke_v3(args.output_root)
            if args.protocol_version == "3.0-rc1"
            else run_reference_smoke_v2(args.output_root)
            if args.protocol_version == "2.0-rc1"
            else run_reference_smoke(args.output_root)
        )
        _print_compact_result(result)
        return
    if args.command == "score":
        result = (
            rescore_run_v3(args.run_dir, args.output_root)
            if args.protocol_version == "3.0-rc1"
            else rescore_run_v2(args.run_dir, args.output_root)
            if args.protocol_version == "2.0-rc1"
            else rescore_run(args.run_dir, args.output_root)
        )
        _print_compact_result(result)
        return
    config = EvaluationRunConfig(
        evaluation_id=args.evaluation_id,
        condition=args.condition,
        repetitions=args.repetitions,
        output_root=args.output_root,
        model_config_path=args.model_config,
        allow_real_llm=args.allow_real_llm,
        seed=args.seed,
        prompt_version=args.prompt_version,
        enable_candidate_repair=args.enable_candidate_repair,
        enable_blueprint_repair=args.enable_blueprint_repair,
        enable_post_sql_repair=args.enable_post_sql_repair,
    )
    results: list[RunEvaluation] | list[RunEvaluationV2] | list[RunEvaluationV3]
    results = run_evaluation(config)
    if args.protocol_version == "3.0-rc1":
        v3_results = [
            score_run_directory_v3(
                config.output_root.resolve() / "runs" / result.metadata.run_id,
                metadata_overrides=result.metadata.model_dump(mode="json"),
            )
            for result in results
        ]
        write_evaluation_reports_v3(v3_results, config.output_root.resolve())
        results = v3_results
    elif args.protocol_version == "2.0-rc1":
        v2_results = [
            score_run_directory_v2(
                config.output_root.resolve() / "runs" / result.metadata.run_id,
                metadata_overrides=result.metadata.model_dump(mode="json"),
            )
            for result in results
        ]
        write_evaluation_reports_v2(v2_results, config.output_root.resolve())
        results = v2_results
    print(
        json.dumps(
            {
                "runs": len(results),
                "successful_runs": sum(item.run_success for item in results),
                "output_root": str(config.output_root.resolve()),
            },
            indent=2,
        )
    )


def _print_compact_result(
    result: RunEvaluation | RunEvaluationV2 | RunEvaluationV3,
) -> None:
    if isinstance(result, RunEvaluationV3):
        payload = {
            "run_id": result.metadata.run_id,
            "run_success": result.run_success,
            "failure_stage": result.failure_stage,
            "semantic_blueprint_macro_f1": (result.primary_semantic.blueprint.macro_f1),
            "semantic_fact_macro_f1": (
                result.primary_semantic.extracted_facts.macro_f1
            ),
            "exact_blueprint_macro_f1": (result.exact_blueprint_diagnostics.macro_f1),
            "exact_fact_macro_f1": result.exact_fact_diagnostics.macro_f1,
        }
        print(json.dumps(payload, indent=2))
        return
    print(
        json.dumps(
            {
                "run_id": result.metadata.run_id,
                "run_success": result.run_success,
                "failure_stage": result.failure_stage,
                "blueprint_macro_f1": result.blueprint_aggregate.macro_f1,
                "blueprint_micro_f1": result.blueprint_aggregate.micro.f1,
                "fact_macro_f1": result.extracted_fact_aggregate.macro_f1,
                "fact_micro_f1": result.extracted_fact_aggregate.micro.f1,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
