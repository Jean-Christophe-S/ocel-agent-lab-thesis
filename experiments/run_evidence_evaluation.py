"""Reproducible, oracle-isolated evaluation of evidence exploration modes.

The default execution mode is provider-free. Reference artifacts are imported
only by the optional offline scorer after a workflow run has terminated; they
are never accepted by, or forwarded to, the workflow request.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from app.domain.models import WorkflowRunState  # noqa: E402
from app.evidence.models import (  # noqa: E402
    EvidenceLoopCheckpoint,
    EvidenceResourceUsage,
)
from app.workflow.runner import WorkflowRunner  # noqa: E402
from app.workflow.schemas import WorkflowRunRequest  # noqa: E402

PROTOCOL_VERSION = "adaptive-evidence-evaluation@1.0-rc1"

Condition = Literal["static", "enhanced", "adaptive", "codex"]
RepairCondition = Literal["off", "deterministic"]
ExecutionMode = Literal["provider_free", "configured_llm"]


class EvidenceEvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1)
    conditions: list[Condition] = Field(
        default_factory=lambda: ["static", "enhanced", "adaptive"]
    )
    repair_conditions: list[RepairCondition] = Field(default_factory=lambda: ["off"])
    repetitions: int = Field(default=1, ge=1, le=100)
    output_root: Path
    experiment_id: str = Field(default="adaptive-evidence", min_length=1)
    config_path: Path = DEFAULT_CONFIG_PATH
    execution_mode: ExecutionMode = "provider_free"
    allow_real_llm: bool = False
    seed: int = 2026
    sample_limit: int = Field(default=5, ge=0, le=25)
    enable_sql_preview_in_adaptive: bool = True
    codex_run_directories: list[Path] = Field(default_factory=list)
    offline_pilot_scoring: bool = False
    baseline_code_version: str = "unspecified"
    protocol_version: Literal["adaptive-evidence-evaluation@1.0-rc1"] = (
        PROTOCOL_VERSION
    )

    @model_validator(mode="after")
    def validate_protocol(self) -> "EvidenceEvaluationConfig":
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("conditions must be unique")
        if len(set(self.repair_conditions)) != len(self.repair_conditions):
            raise ValueError("repair_conditions must be unique")
        if self.execution_mode == "configured_llm" and not self.allow_real_llm:
            raise ValueError(
                "configured_llm requires allow_real_llm=true; provider-free is the default"
            )
        if not self.config_path.is_file():
            raise ValueError("config_path must point to an existing model configuration")
        if "codex" in self.conditions and not self.codex_run_directories:
            raise ValueError("codex is import-only and requires codex_run_directories")
        missing = [str(path) for path in self.codex_run_directories if not path.is_dir()]
        if missing:
            raise ValueError(f"Codex run directories do not exist: {', '.join(missing)}")
        if self.offline_pilot_scoring and self.dataset_id != "pilot_order_to_cash":
            raise ValueError("offline_pilot_scoring is available only for pilot_order_to_cash")
        return self


class EvidenceUsageMetrics(BaseModel):
    rounds: int = 0
    requests: int = 0
    queries: int = 0
    database_milliseconds: int = 0
    rows: int = 0
    bytes: int = 0
    cells: int = 0
    prompt_tokens: int = 0
    provider_calls: int = 0
    provider_actual_cost_usd: float = 0.0
    cache_hits: int = 0
    cache_misses: int = 0
    resolved_decisions: int = 0
    changed_revisions: int = 0
    stop_reasons: list[str] = Field(default_factory=list)
    resolved_decisions_per_query: float | None = None
    changed_revisions_per_query: float | None = None


class RepairOutcomeMetrics(BaseModel):
    attempts: int = 0
    patches_applied: int = 0
    triggers_resolved: int = 0
    quality_gates_passed: int = 0
    stages_completed: int = 0
    human_reviews_required: int = 0
    no_ops: int = 0


class EvidenceEvaluationRun(BaseModel):
    run_id: str
    dataset_id: str
    condition: Condition
    repair_condition: str
    repetition: int
    success: bool
    status: str
    failure_stage: str | None = None
    failure_reason: str | None = None
    runtime_seconds: float = Field(ge=0)
    seed: int
    protocol_version: str
    baseline_code_version: str
    run_git_commit: str | None = None
    source_digest: str | None = None
    prompt_digests: dict[str, str] = Field(default_factory=dict)
    model_configuration: dict[str, Any] = Field(default_factory=dict)
    total_provider_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_reasoning_tokens: int = 0
    total_tokens: int = 0
    total_actual_cost_usd: float = 0.0
    evidence: EvidenceUsageMetrics = Field(default_factory=EvidenceUsageMetrics)
    repair: RepairOutcomeMetrics = Field(default_factory=RepairOutcomeMetrics)
    issue_counts: dict[str, int] = Field(default_factory=dict)
    final_counts: dict[str, int] = Field(default_factory=dict)
    quality_layers: dict[str, str] = Field(default_factory=dict)
    offline_scores: dict[str, float | None] | None = None
    unassessed: list[str] = Field(default_factory=list)


class PopulationSummary(BaseModel):
    run_count: int
    success_rate: float | None
    failure_stages: dict[str, int]
    stop_reasons: dict[str, int]
    metrics: dict[str, dict[str, float | int | None]]
    efficiency_micro: dict[str, float | None]
    aggregation_note: str = (
        "Metric means are macro-across-runs. Efficiency micro ratios pool "
        "decision/revision numerators and query denominators across the population."
    )


class ConditionSummary(BaseModel):
    condition: Condition
    repair_condition: str
    all_runs_primary: PopulationSummary
    successful_runs_supplementary: PopulationSummary | None
    repair_outcomes: dict[str, int]


class EvidenceEvaluationReport(BaseModel):
    protocol_version: str
    experiment_id: str
    config: dict[str, Any]
    aggregation_rule: str = (
        "All-run results are primary. Successful-only results are supplementary; "
        "quality, reliability, efficiency, and repair outcomes are not collapsed "
        "into a single score."
    )
    runs: list[EvidenceEvaluationRun]
    conditions: list[ConditionSummary]


def run_evidence_evaluation(
    config: EvidenceEvaluationConfig,
) -> EvidenceEvaluationReport:
    output_root = config.output_root.resolve()
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            "output_root must be empty so repetitions cannot mix with prior results"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    runs_root = output_root / "runs"
    records: list[EvidenceEvaluationRun] = []

    for condition in config.conditions:
        if condition == "codex":
            for repetition, run_dir in enumerate(config.codex_run_directories, start=1):
                records.append(_summarize_imported_run(run_dir, repetition, config))
            continue
        for repair_condition in config.repair_conditions:
            for repetition in range(1, config.repetitions + 1):
                run_id = _run_id(config, condition, repair_condition, repetition)
                runner = WorkflowRunner(
                    output_root=runs_root,
                    config_path=config.config_path,
                )
                started = perf_counter()
                try:
                    state = runner.create_run(
                        _request(config, condition, repair_condition, run_id)
                    )
                    records.append(
                        _summarize_state(
                            state,
                            condition,
                            repair_condition,
                            repetition,
                            perf_counter() - started,
                            config,
                            runs_root / run_id,
                        )
                    )
                except Exception as exc:
                    records.append(
                        _failed_execution_record(
                            run_id,
                            condition,
                            repair_condition,
                            repetition,
                            perf_counter() - started,
                            config,
                            exc,
                        )
                    )

    report = EvidenceEvaluationReport(
        protocol_version=config.protocol_version,
        experiment_id=config.experiment_id,
        config=config.model_dump(mode="json"),
        runs=records,
        conditions=_condition_summaries(records),
    )
    _write_outputs(output_root, config, report)
    return report


def _request(
    config: EvidenceEvaluationConfig,
    condition: Condition,
    repair_condition: RepairCondition,
    run_id: str,
) -> WorkflowRunRequest:
    flags = {
        "static": (False, False, False, False),
        "enhanced": (True, True, False, False),
        "adaptive": (True, True, True, config.enable_sql_preview_in_adaptive),
    }[condition]
    evidence, enhanced, adaptive, sql_preview = flags
    provider_free = config.execution_mode == "provider_free"
    return WorkflowRunRequest.model_validate(
        {
            "dataset_id": config.dataset_id,
            "run_id": run_id,
            "sample_limit": config.sample_limit,
            "human_in_the_loop": False,
            "manual_process_selection": False,
            "agent_1_mode": "mock" if provider_free else "llm",
            "agent_3_mode": "deterministic" if provider_free else "llm",
            "enable_evidence": evidence,
            "enable_enhanced_profiling": enhanced,
            "enable_adaptive_evidence": adaptive,
            "enable_sql_preview": sql_preview,
            "enable_candidate_repair": False,
            "max_candidate_repair_attempts": 0,
            "enable_repair": repair_condition == "deterministic",
            "max_repair_attempts": 1 if repair_condition == "deterministic" else 0,
            "blueprint_repair_strategy": "deterministic_only",
            "enable_post_sql_repair": False,
            "max_post_sql_repair_attempts": 0,
        }
    )


def _summarize_imported_run(
    run_dir: Path,
    repetition: int,
    config: EvidenceEvaluationConfig,
) -> EvidenceEvaluationRun:
    state_path = run_dir.resolve() / "workflow_state.json"
    if not state_path.is_file():
        return EvidenceEvaluationRun(
            run_id=run_dir.name,
            dataset_id=config.dataset_id,
            condition="codex",
            repair_condition="external",
            repetition=repetition,
            success=False,
            status="missing_artifact",
            failure_stage="artifact_loading",
            failure_reason="workflow_state.json is missing",
            runtime_seconds=0,
            seed=config.seed,
            protocol_version=config.protocol_version,
            baseline_code_version=config.baseline_code_version,
            unassessed=["workflow", "quality", "evidence_efficiency"],
        )
    state = WorkflowRunState.from_json_file(state_path)
    if state.dataset_id != config.dataset_id:
        return EvidenceEvaluationRun(
            run_id=state.run_id,
            dataset_id=state.dataset_id,
            condition="codex",
            repair_condition="external",
            repetition=repetition,
            success=False,
            status="dataset_mismatch",
            failure_stage="artifact_loading",
            failure_reason="Imported run dataset does not match experiment dataset",
            runtime_seconds=0,
            seed=config.seed,
            protocol_version=config.protocol_version,
            baseline_code_version=config.baseline_code_version,
            unassessed=["workflow", "quality", "evidence_efficiency"],
        )
    runtime = max(0.0, (state.updated_at - state.created_at).total_seconds())
    return _summarize_state(
        state,
        "codex",
        "external",
        repetition,
        runtime,
        config,
        run_dir.resolve(),
    )


def _failed_execution_record(
    run_id: str,
    condition: Condition,
    repair_condition: str,
    repetition: int,
    runtime: float,
    config: EvidenceEvaluationConfig,
    error: Exception,
) -> EvidenceEvaluationRun:
    return EvidenceEvaluationRun(
        run_id=run_id,
        dataset_id=config.dataset_id,
        condition=condition,
        repair_condition=repair_condition,
        repetition=repetition,
        success=False,
        status="execution_error",
        failure_stage="run_creation_or_execution",
        failure_reason=type(error).__name__,
        runtime_seconds=runtime,
        seed=config.seed,
        protocol_version=config.protocol_version,
        baseline_code_version=config.baseline_code_version,
        unassessed=["workflow", "quality", "evidence_efficiency"],
    )


def _summarize_state(
    state: WorkflowRunState,
    condition: Condition,
    repair_condition: str,
    repetition: int,
    runtime: float,
    config: EvidenceEvaluationConfig,
    run_dir: Path,
) -> EvidenceEvaluationRun:
    checkpoints = [
        _checkpoint(state.agent_1_evidence_checkpoint),
        _checkpoint(state.agent_3_evidence_checkpoint),
    ]
    evidence = _evidence_usage([item for item in checkpoints if item is not None])
    attempts = [*state.candidate_repair_history.attempts, *state.repair_history.attempts]
    traces = state.agent_traces
    provider_calls = sum(trace.provider_attempt_count for trace in traces)
    prompt_digests = {
        f"{index:02d}:{trace.step_name}": "sha256:"
        + hashlib.sha256(trace.rendered_prompt.encode("utf-8")).hexdigest()
        for index, trace in enumerate(traces, start=1)
    }
    issues = []
    if state.validation_report:
        issues.extend(state.validation_report.all_issues)
    if state.ocel_quality_report:
        issues.extend(state.ocel_quality_report.issues)
    final_counts = {}
    quality_layers = {}
    unassessed = []
    if state.ocel_quality_report:
        quality = state.ocel_quality_report
        counts = quality.counts
        final_counts = {
            "events": counts.total_events,
            "objects": counts.total_objects,
            "e2o": counts.total_e2o,
            "o2o": counts.total_o2o,
        }
        quality_layers = {
            name: getattr(quality, name).status
            for name in (
                "structural_validity",
                "schema_grounding",
                "mapping_completeness",
                "semantic_plausibility",
                "ambiguity_and_uncertainty",
            )
        }
        unassessed.extend(quality.unassessed_dimensions)
    if not config.offline_pilot_scoring:
        unassessed.append("reference_based_semantic_quality")
    source_digest = None
    if state.dataset_provenance:
        source_digest = state.dataset_provenance.sha256
    model_configuration = {
        "workflow_variant": state.workflow_variant,
        "agent_1": _trace_models(traces, "agent_1"),
        "agent_3": _trace_models(traces, "agent_3"),
        "config_snapshot": state.config_snapshot,
    }
    record = EvidenceEvaluationRun(
        run_id=state.run_id,
        dataset_id=state.dataset_id,
        condition=condition,
        repair_condition=repair_condition,
        repetition=repetition,
        success=state.status == "completed",
        status=state.status,
        failure_stage=_failure_stage(state),
        failure_reason=state.failure_reason,
        runtime_seconds=runtime,
        seed=config.seed,
        protocol_version=config.protocol_version,
        baseline_code_version=config.baseline_code_version,
        run_git_commit=state.git_commit_hash,
        source_digest=source_digest,
        prompt_digests=prompt_digests,
        model_configuration=model_configuration,
        total_provider_calls=provider_calls,
        total_prompt_tokens=state.total_prompt_tokens,
        total_completion_tokens=state.total_completion_tokens,
        total_reasoning_tokens=state.total_reasoning_tokens,
        total_tokens=state.total_tokens,
        total_actual_cost_usd=state.total_actual_cost_usd,
        evidence=evidence,
        repair=RepairOutcomeMetrics(
            attempts=len(attempts),
            patches_applied=sum(bool(item.patch_applied) for item in attempts),
            triggers_resolved=sum(bool(item.trigger_issue_resolved) for item in attempts),
            quality_gates_passed=sum(bool(item.quality_gate_passed) for item in attempts),
            stages_completed=sum(bool(item.stage_completed) for item in attempts),
            human_reviews_required=sum(
                bool(item.human_review_required) for item in attempts
            ),
            no_ops=sum(item.no_op for item in attempts),
        ),
        issue_counts=dict(sorted(Counter(item.code for item in issues).items())),
        final_counts=final_counts,
        quality_layers=quality_layers,
        unassessed=sorted(set(unassessed)),
    )
    if config.offline_pilot_scoring:
        try:
            record.offline_scores = _offline_pilot_scores(run_dir)
        except Exception as exc:
            record.unassessed.append(f"offline_scoring:{type(exc).__name__}")
    return record


def _checkpoint(payload: dict[str, Any] | None) -> EvidenceLoopCheckpoint | None:
    return EvidenceLoopCheckpoint.model_validate(payload) if payload else None


def _evidence_usage(checkpoints: list[EvidenceLoopCheckpoint]) -> EvidenceUsageMetrics:
    usage = EvidenceResourceUsage()
    provider_cost = 0.0
    rounds = requests = resolved = changed = cache_hits = cache_misses = 0
    stop_reasons: list[str] = []
    for checkpoint in checkpoints:
        rounds += len(checkpoint.rounds)
        requests += sum(len(item.request_ids) for item in checkpoint.rounds)
        resolved += sum(item.resolved for item in checkpoint.decisions)
        changed += sum(item.changed for item in checkpoint.candidate_lineage)
        changed += sum(item.changed for item in checkpoint.blueprint_lineage)
        ledger = checkpoint.budget_ledger
        # Agent 1 and Agent 3 checkpoints share a cumulative run ledger.
        # Taking the maximum avoids counting inherited usage twice.
        cache_hits = max(cache_hits, ledger.cache_hits)
        cache_misses = max(cache_misses, ledger.cache_misses)
        provider_cost = max(provider_cost, ledger.provider_actual_usd)
        if checkpoint.stop_reason:
            stop_reasons.append(checkpoint.stop_reason)
        for invocation in checkpoint.invocations:
            current = invocation.actual_usage
            usage = EvidenceResourceUsage(
                **{
                    name: getattr(usage, name) + getattr(current, name)
                    for name in EvidenceResourceUsage.model_fields
                }
            )
    return EvidenceUsageMetrics(
        rounds=rounds,
        requests=requests,
        queries=usage.queries,
        database_milliseconds=usage.database_milliseconds,
        rows=usage.rows,
        bytes=usage.bytes,
        cells=usage.cells,
        prompt_tokens=usage.prompt_tokens,
        provider_calls=usage.provider_calls,
        provider_actual_cost_usd=provider_cost,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        resolved_decisions=resolved,
        changed_revisions=changed,
        stop_reasons=stop_reasons,
        resolved_decisions_per_query=(resolved / usage.queries if usage.queries else None),
        changed_revisions_per_query=(changed / usage.queries if usage.queries else None),
    )


def _trace_models(traces: list[Any], agent_name: str) -> list[dict[str, Any]]:
    return [
        {
            "step": trace.step_name,
            "provider": trace.provider,
            "requested_model": trace.requested_model or trace.model,
            "actual_model": trace.actual_model,
            "execution_mode": trace.execution_mode,
        }
        for trace in traces
        if trace.agent_name == agent_name
    ]


def _failure_stage(state: WorkflowRunState) -> str | None:
    if state.status == "completed":
        return None
    if state.failure_details and state.failure_details.get("stage"):
        return str(state.failure_details["stage"])
    return state.current_step


def _offline_pilot_scores(run_dir: Path) -> dict[str, float | None]:
    # Lazy import is an enforceable oracle boundary: workflow execution above has
    # already terminated before versioned reference artifacts can be loaded.
    from experiments.benchmarks.pilot_order_to_cash.scoring_v3 import (
        score_run_directory_v3,
    )

    score = score_run_directory_v3(run_dir)
    return {
        "process_selection_f1": score.primary_semantic.process_selection.f1,
        "semantic_blueprint_macro_f1": score.primary_semantic.blueprint.macro_f1,
        "semantic_fact_macro_f1": score.primary_semantic.extracted_facts.macro_f1,
    }


def _condition_summaries(
    records: list[EvidenceEvaluationRun],
) -> list[ConditionSummary]:
    groups: dict[tuple[Condition, str], list[EvidenceEvaluationRun]] = {}
    for record in records:
        groups.setdefault((record.condition, record.repair_condition), []).append(record)
    summaries = []
    for (condition, repair), group in sorted(groups.items()):
        successful = [item for item in group if item.success]
        summaries.append(
            ConditionSummary(
                condition=condition,
                repair_condition=repair,
                all_runs_primary=_population(group),
                successful_runs_supplementary=(
                    _population(successful) if successful else None
                ),
                repair_outcomes={
                    name: sum(getattr(item.repair, name) for item in group)
                    for name in RepairOutcomeMetrics.model_fields
                },
            )
        )
    return summaries


def _population(records: list[EvidenceEvaluationRun]) -> PopulationSummary:
    fields = {
        "runtime_seconds": [item.runtime_seconds for item in records],
        "evidence_queries": [item.evidence.queries for item in records],
        "database_milliseconds": [
            item.evidence.database_milliseconds for item in records
        ],
        "evidence_rows": [item.evidence.rows for item in records],
        "evidence_bytes": [item.evidence.bytes for item in records],
        "total_tokens": [item.total_tokens for item in records],
        "actual_cost_usd": [item.total_actual_cost_usd for item in records],
        "resolved_decisions_per_query": [
            item.evidence.resolved_decisions_per_query
            for item in records
            if item.evidence.resolved_decisions_per_query is not None
        ],
        "semantic_blueprint_macro_f1": [
            item.offline_scores["semantic_blueprint_macro_f1"]
            for item in records
            if item.offline_scores
            and item.offline_scores.get("semantic_blueprint_macro_f1") is not None
        ],
        "semantic_fact_macro_f1": [
            item.offline_scores["semantic_fact_macro_f1"]
            for item in records
            if item.offline_scores
            and item.offline_scores.get("semantic_fact_macro_f1") is not None
        ],
    }
    total_queries = sum(item.evidence.queries for item in records)
    total_resolved = sum(item.evidence.resolved_decisions for item in records)
    total_changed = sum(item.evidence.changed_revisions for item in records)
    return PopulationSummary(
        run_count=len(records),
        success_rate=(sum(item.success for item in records) / len(records) if records else None),
        failure_stages=dict(
            sorted(Counter(item.failure_stage for item in records if item.failure_stage).items())
        ),
        stop_reasons=dict(
            sorted(
                Counter(
                    reason for item in records for reason in item.evidence.stop_reasons
                ).items()
            )
        ),
        metrics={name: _aggregate(values) for name, values in fields.items()},
        efficiency_micro={
            "resolved_decisions_per_query": (
                total_resolved / total_queries if total_queries else None
            ),
            "changed_revisions_per_query": (
                total_changed / total_queries if total_queries else None
            ),
        },
    )


def _aggregate(values: list[float | int]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "population_stddev": None}
    numeric = [float(value) for value in values]
    return {
        "n": len(numeric),
        "mean": statistics.fmean(numeric),
        "median": statistics.median(numeric),
        "population_stddev": statistics.pstdev(numeric),
    }


def _write_outputs(
    output_root: Path,
    config: EvidenceEvaluationConfig,
    report: EvidenceEvaluationReport,
) -> None:
    (output_root / "experiment_config.json").write_text(
        json.dumps(config.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    (output_root / "adaptive_evidence_detail.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    columns = [
        "condition",
        "repair_condition",
        "population",
        "run_count",
        "success_rate",
        "runtime_seconds_mean",
        "evidence_queries_mean",
        "database_milliseconds_mean",
        "total_tokens_mean",
        "actual_cost_usd_mean",
        "semantic_blueprint_macro_f1_mean",
        "semantic_fact_macro_f1_mean",
    ]
    with (output_root / "adaptive_evidence_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for item in report.conditions:
            populations = [("all_runs_primary", item.all_runs_primary)]
            if item.successful_runs_supplementary:
                populations.append(
                    ("successful_runs_supplementary", item.successful_runs_supplementary)
                )
            for population_name, population in populations:
                writer.writerow(
                    {
                        "condition": item.condition,
                        "repair_condition": item.repair_condition,
                        "population": population_name,
                        "run_count": population.run_count,
                        "success_rate": population.success_rate,
                        **{
                            f"{name}_mean": population.metrics[name]["mean"]
                            for name in (
                                "runtime_seconds",
                                "evidence_queries",
                                "database_milliseconds",
                                "total_tokens",
                                "actual_cost_usd",
                                "semantic_blueprint_macro_f1",
                                "semantic_fact_macro_f1",
                            )
                        },
                    }
                )


def _run_id(
    config: EvidenceEvaluationConfig,
    condition: Condition,
    repair: RepairCondition,
    repetition: int,
) -> str:
    slug = "-".join(part for part in config.experiment_id.lower().split() if part)
    return f"{slug}-{config.dataset_id}-{condition}-{repair}-r{repetition:02d}"


def _load_config(path: Path) -> EvidenceEvaluationConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return EvidenceEvaluationConfig.model_validate(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = _load_config(args.config)
    configured = load_config(config.config_path)
    if config.execution_mode == "configured_llm":
        print(
            "Explicit real-provider mode selected: "
            f"Agent 1={configured.agents.agent_1.provider}/"
            f"{configured.agents.agent_1.model}, "
            f"Agent 3={configured.agents.agent_3.provider}/"
            f"{configured.agents.agent_3.model}"
        )
    report = run_evidence_evaluation(config)
    print(
        json.dumps(
            {
                "protocol_version": report.protocol_version,
                "runs": len(report.runs),
                "output_root": str(config.output_root.resolve()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
