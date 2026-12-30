from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from app.domain.models import WorkflowRunState  # noqa: E402
from app.workflow.runner import WorkflowRunner  # noqa: E402
from app.workflow.schemas import WorkflowRunRequest  # noqa: E402

ExperimentMode = Literal["A", "B", "C", "D", "E"]
DEFAULT_MODES: list[ExperimentMode] = ["A", "B", "E"]
LLM_REPAIR_MODES = {"C", "D"}


class ExperimentConfig(BaseModel):
    dataset_id: str = Field(min_length=1)
    modes: list[ExperimentMode] = Field(default_factory=lambda: list(DEFAULT_MODES))
    repetitions: int = Field(default=1, ge=1, le=100)
    output_root: Path
    experiment_id: str = Field(default="ablation", min_length=1)
    config_path: Path = DEFAULT_CONFIG_PATH
    allow_real_llm: bool = False
    random_seed: int = 0
    temperature_metadata: float | None = Field(default=None, ge=0.0)
    ground_truth_path: Path | None = None

    @model_validator(mode="after")
    def validate_modes_and_ground_truth(self) -> ExperimentConfig:
        if len(set(self.modes)) != len(self.modes):
            raise ValueError("Experiment modes must be unique.")
        paid_modes = sorted(set(self.modes) & LLM_REPAIR_MODES)
        if paid_modes and not self.allow_real_llm:
            raise ValueError(
                "Modes C/D can invoke targeted repair providers. Pass "
                "allow_real_llm=true explicitly or select only A/B/E."
            )
        if self.ground_truth_path is not None and not self.ground_truth_path.is_file():
            raise ValueError("ground_truth_path must point to an existing JSON file.")
        return self


class ExperimentRunSummary(BaseModel):
    run_id: str
    dataset_id: str
    mode: ExperimentMode
    repetition: int
    success: bool
    status: str
    failure_reason: str | None = None
    issue_detection_counts: dict[str, int] = Field(default_factory=dict)
    routed_root_causes: dict[str, int] = Field(default_factory=dict)
    repair_attempts: int = 0
    successful_repairs: int = 0
    failed_repairs: int = 0
    no_op_repairs: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None
    total_cost_usd: float | None = None
    actual_cost_usd: float = 0.0
    runtime_seconds: float = Field(ge=0.0)
    final_counts: dict[str, int] = Field(default_factory=dict)
    quality_report_metrics: dict = Field(default_factory=dict)
    ground_truth_comparison: dict | None = None
    random_seed: int
    temperature_metadata: float | None = None
    model_configuration: dict[str, str | None] = Field(default_factory=dict)
    provider_calls: list[dict] = Field(default_factory=list)


class ExperimentSummary(BaseModel):
    experiment_id: str
    config: dict
    runs: list[ExperimentRunSummary]


def run_experiment(config: ExperimentConfig) -> ExperimentSummary:
    output_root = config.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    runs_root = output_root / "runs"
    ground_truth = _load_ground_truth(config.ground_truth_path)
    configured = load_config(config.config_path)
    summaries = []
    for mode in config.modes:
        for repetition in range(1, config.repetitions + 1):
            run_id = (
                f"{_slug(config.experiment_id)}-"
                f"{config.dataset_id}-{mode.lower()}-r{repetition:02d}"
            )
            runner = WorkflowRunner(
                output_root=runs_root,
                config_path=config.config_path,
            )
            started = perf_counter()
            state = runner.create_run(
                _request_for_mode(
                    config,
                    mode,
                    run_id,
                )
            )
            runtime = perf_counter() - started
            summaries.append(
                _summarize_run(
                    state,
                    mode,
                    repetition,
                    runtime,
                    config,
                    configured.agents.agent_1.model,
                    configured.agents.agent_3.model,
                    ground_truth,
                )
            )
    summary = ExperimentSummary(
        experiment_id=config.experiment_id,
        config=config.model_dump(mode="json"),
        runs=summaries,
    )
    (output_root / "experiment_config.json").write_text(
        json.dumps(config.model_dump(mode="json"), indent=2) + "\n",
        encoding="utf-8",
    )
    (output_root / "experiment_summary.json").write_text(
        summary.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def _request_for_mode(
    config: ExperimentConfig,
    mode: ExperimentMode,
    run_id: str,
) -> WorkflowRunRequest:
    common = {
        "dataset_id": config.dataset_id,
        "human_in_the_loop": False,
        "run_id": run_id,
        "enable_candidate_repair": False,
        "enable_repair": False,
        "enable_post_sql_repair": False,
        "max_candidate_repair_attempts": 1,
        "max_repair_attempts": 1,
        "max_post_sql_repair_attempts": 1,
    }
    if mode == "B":
        common.update(
            {
                "enable_repair": True,
                "blueprint_repair_strategy": "deterministic_only",
            }
        )
    elif mode == "C":
        common["enable_candidate_repair"] = True
    elif mode == "D":
        common.update(
            {
                "enable_repair": True,
                "blueprint_repair_strategy": "hybrid",
            }
        )
    elif mode == "E":
        common["enable_post_sql_repair"] = True
    return WorkflowRunRequest.model_validate(common)


def _summarize_run(
    state: WorkflowRunState,
    mode: ExperimentMode,
    repetition: int,
    runtime: float,
    config: ExperimentConfig,
    configured_agent_1_model: str,
    configured_agent_3_model: str,
    ground_truth: dict | None,
) -> ExperimentRunSummary:
    validation_issues = (
        state.validation_report.all_issues
        if state.validation_report is not None
        else []
    )
    quality_issues = (
        state.ocel_quality_report.issues
        if state.ocel_quality_report is not None
        else []
    )
    issues = [*validation_issues, *quality_issues]
    attempts = [
        *state.candidate_repair_history.attempts,
        *state.repair_history.attempts,
    ]
    final_counts = (
        {
            "events": state.ocel_quality_report.counts.total_events,
            "objects": state.ocel_quality_report.counts.total_objects,
            "e2o": state.ocel_quality_report.counts.total_e2o,
            "o2o": state.ocel_quality_report.counts.total_o2o,
        }
        if state.ocel_quality_report is not None
        else {}
    )
    quality_metrics = (
        {
            "structural": state.ocel_quality_report.structural.model_dump(
                mode="json"
            ),
            "counts": state.ocel_quality_report.counts.model_dump(mode="json"),
            "coverage": state.ocel_quality_report.coverage.model_dump(mode="json"),
            "runtime_layers": {
                name: getattr(state.ocel_quality_report, name).model_dump(
                    mode="json"
                )
                for name in (
                    "structural_validity",
                    "schema_grounding",
                    "mapping_completeness",
                    "semantic_plausibility",
                    "ambiguity_and_uncertainty",
                )
            },
            "issue_counts": state.ocel_quality_report.issue_counts.model_dump(
                mode="json"
            ),
            "unassessed_dimensions": (
                state.ocel_quality_report.unassessed_dimensions
            ),
        }
        if state.ocel_quality_report is not None
        else {}
    )
    return ExperimentRunSummary(
        run_id=state.run_id,
        dataset_id=state.dataset_id,
        mode=mode,
        repetition=repetition,
        success=state.status == "completed",
        status=state.status,
        failure_reason=state.failure_reason,
        issue_detection_counts=dict(
            sorted(Counter(issue.code for issue in issues).items())
        ),
        routed_root_causes=dict(
            sorted(Counter(issue.likely_root_cause.value for issue in issues).items())
        ),
        repair_attempts=len(attempts),
        successful_repairs=sum(attempt.success for attempt in attempts),
        failed_repairs=sum(not attempt.success for attempt in attempts),
        no_op_repairs=sum(attempt.no_op for attempt in attempts),
        llm_calls=sum(trace.llm_call_attempted for trace in state.agent_traces),
        prompt_tokens=state.total_prompt_tokens,
        completion_tokens=state.total_completion_tokens,
        reasoning_tokens=state.total_reasoning_tokens,
        cached_tokens=state.total_cached_tokens,
        cache_write_tokens=state.total_cache_write_tokens,
        total_tokens=state.total_tokens,
        estimated_cost_usd=state.total_estimated_cost_usd,
        total_cost_usd=state.total_cost_usd,
        actual_cost_usd=state.total_actual_cost_usd,
        runtime_seconds=runtime,
        final_counts=final_counts,
        quality_report_metrics=quality_metrics,
        ground_truth_comparison=_compare_ground_truth(final_counts, ground_truth),
        random_seed=config.random_seed,
        temperature_metadata=config.temperature_metadata,
        model_configuration={
            "agent_1": configured_agent_1_model,
            "agent_3": configured_agent_3_model,
        },
        provider_calls=[
            {
                "stage": trace.step_name,
                "provider": trace.provider,
                "requested_model": trace.requested_model or trace.model,
                "actual_model": trace.actual_model,
                "model_provider": trace.model_provider,
                "upstream_provider": trace.upstream_provider,
                "token_usage": trace.token_usage,
                "cost_usd": trace.cost_usd,
                "cost_source": trace.cost_source,
                "response_id": trace.provider_response_id,
            }
            for trace in state.agent_traces
            if trace.llm_call_attempted
        ],
    )


def _load_ground_truth(path: Path | None) -> dict | None:
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Ground truth JSON must contain an object.")
    return payload


def _compare_ground_truth(
    final_counts: dict[str, int],
    ground_truth: dict | None,
) -> dict | None:
    if ground_truth is None:
        return None
    expected_counts = ground_truth.get("final_counts")
    if not isinstance(expected_counts, dict):
        return {
            "available": True,
            "compared": False,
            "reason": "Ground truth has no final_counts object.",
        }
    return {
        "available": True,
        "compared": True,
        "count_deltas": {
            key: final_counts.get(key, 0) - int(expected)
            for key, expected in expected_counts.items()
        },
        "note": "Count comparison only; no precision/recall is inferred.",
    }


def _slug(value: str) -> str:
    return "-".join(value.lower().replace("_", "-").split())


def _parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description="Run the OCEL repair ablation matrix reproducibly."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["A", "B", "C", "D", "E"],
        default=DEFAULT_MODES,
    )
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--experiment-id", default="ablation")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--allow-real-llm", action="store_true")
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--ground-truth", type=Path)
    args = parser.parse_args()
    return ExperimentConfig(
        dataset_id=args.dataset,
        modes=args.modes,
        repetitions=args.repetitions,
        output_root=args.output_root,
        experiment_id=args.experiment_id,
        config_path=args.config,
        allow_real_llm=args.allow_real_llm,
        random_seed=args.random_seed,
        temperature_metadata=args.temperature,
        ground_truth_path=args.ground_truth,
    )


def main() -> int:
    config = _parse_args()
    summary = run_experiment(config)
    print(
        json.dumps(
            {
                "experiment_id": summary.experiment_id,
                "runs": len(summary.runs),
                "successful_runs": sum(run.success for run in summary.runs),
                "summary_path": str(
                    (config.output_root / "experiment_summary.json").resolve()
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
