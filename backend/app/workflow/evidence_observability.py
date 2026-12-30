"""Read-only, privacy-bounded views over persisted evidence rounds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, cast

from app.evidence.models import EvidenceLoopCheckpoint, EvidenceResourceUsage
from app.workflow.schemas import (
    EvidenceOverviewResponse,
    EvidenceRoundDetailResponse,
    EvidenceRoundOverview,
    EvidenceStageOverview,
)

EvidenceStageName = Literal["agent_1", "agent_3"]
_STAGES: tuple[EvidenceStageName, ...] = ("agent_1", "agent_3")
_ROUND_SUPPORT_FILES = {
    "candidate_output.json",
    "decision.json",
    "evidence_bundle.json",
    "evidence_needs.json",
    "interpretation.json",
    "lineage.json",
    "planning_envelope.json",
    "revision_envelope.json",
    "association_proof_queue.json",
    "controller_evidence_bundle.json",
}


class EvidenceObservabilityError(ValueError):
    pass


def evidence_overview(run_id: str, run_directory: Path) -> EvidenceOverviewResponse:
    stages: list[EvidenceStageOverview] = []
    for stage in _STAGES:
        checkpoint = _checkpoint(run_directory, stage)
        if checkpoint is None:
            continue
        stages.append(
            EvidenceStageOverview(
                stage=stage,
                status=checkpoint.status.value,
                stop_reason=checkpoint.stop_reason,
                policy_snapshot=checkpoint.policy_snapshot.model_dump(mode="json"),
                budget_ledger=checkpoint.budget_ledger.model_dump(mode="json"),
                rounds=[_round_overview(stage, item) for item in checkpoint.rounds],
            )
        )
    return EvidenceOverviewResponse(run_id=run_id, stages=stages)


def evidence_round_detail(
    run_id: str,
    run_directory: Path,
    stage: str,
    round_id: str,
) -> EvidenceRoundDetailResponse:
    if stage not in _STAGES:
        raise EvidenceObservabilityError(f"Unknown evidence stage: {stage}")
    typed_stage = cast(EvidenceStageName, stage)
    checkpoint = _checkpoint(run_directory, typed_stage)
    if checkpoint is None:
        raise EvidenceObservabilityError(
            f"Evidence stage is not available for run {run_id}: {stage}"
        )
    evidence_round = next(
        (item for item in checkpoint.rounds if item.round_id == round_id),
        None,
    )
    if evidence_round is None:
        raise EvidenceObservabilityError(
            f"Evidence round is not available for run {run_id}: {round_id}"
        )
    round_directory = (
        run_directory
        / "evidence"
        / typed_stage
        / _round_directory_name(evidence_round.round_number, evidence_round.round_id)
    )
    questions = _questions(round_directory)
    plans = _profiling_plans(round_directory)
    if not questions:
        questions = _fallback_questions(plans)
    probes = [
        {
            "request_id": request.get("request_id"),
            "need_id": request.get("need_id"),
            "probe_type": request.get("probe_type"),
            "tier": request.get("tier"),
            "tables": request.get("tables", []),
            "columns": request.get("columns", {}),
            "expected_result_shape": request.get("expected_result_shape"),
        }
        for plan in plans
        for request in _list_of_dicts(plan.get("requests"))
        if request.get("request_id") in evidence_round.request_ids
    ]
    bundle = _read_json(round_directory / "evidence_bundle.json", missing={})
    controller_bundle = _read_json(
        round_directory / "controller_evidence_bundle.json", missing={}
    )
    summary_items = [
        *_list_of_dicts(bundle.get("items") if isinstance(bundle, dict) else None),
        *_list_of_dicts(
            controller_bundle.get("items")
            if isinstance(controller_bundle, dict) else None
        ),
    ]
    summaries = [
        {
            "summary_id": item.get("summary_id"),
            "evidence_id": item.get("evidence_id"),
            "probe_type": item.get("probe_type"),
            "tables": item.get("tables", []),
            "columns": item.get("columns", {}),
            "metrics": item.get("metrics", {}),
        }
        for item in summary_items
        if item.get("summary_id") in evidence_round.summary_ids
    ]
    assessments = _round_assessments(round_directory, evidence_round.assessment_ids)
    interpretations = [
        item.model_dump(mode="json")
        for item in checkpoint.interpretations
        if item.interpretation_id in evidence_round.interpretation_ids
    ]
    decisions = [
        item.model_dump(mode="json")
        for item in checkpoint.decisions
        if item.decision_id in evidence_round.decision_ids
    ]
    invocations = [
        item
        for item in checkpoint.invocations
        if item.round_number == evidence_round.round_number
    ]
    usage = _sum_usage([item.actual_usage for item in invocations])
    executions = _probe_executions(run_directory, evidence_round.request_ids)
    cache_hits = sum(item.get("cache_status") == "hit" for item in executions)
    cache_misses = sum(
        item.get("cache_status") in {"miss", "stored"} for item in executions
    )
    cache_disabled = sum(
        item.get("cache_status") == "disabled" for item in executions
    )
    provider_invocations = [item for item in invocations if item.kind == "provider"]
    provider_usage = _sum_usage(
        [item.actual_usage for item in provider_invocations]
    )
    return EvidenceRoundDetailResponse(
        run_id=run_id,
        stage=typed_stage,
        round=_round_overview(typed_stage, evidence_round),
        questions=questions,
        probes=probes,
        controller_proofs=_controller_proofs(round_directory, executions),
        statistical_summaries=summaries,
        assessments=assessments,
        interpretations=interpretations,
        decisions=decisions,
        resource_usage=usage.model_dump(mode="json"),
        cache={
            "hits": cache_hits,
            "misses": cache_misses,
            "disabled": cache_disabled,
            "not_recorded": max(0, len(evidence_round.request_ids) - len(executions)),
        },
        provider={
            "invocations": len(provider_invocations),
            "calls": provider_usage.provider_calls,
            "prompt_tokens": provider_usage.prompt_tokens,
            "actual_cost_usd": sum(
                item.actual_cost_usd for item in provider_invocations
            ),
            "models": sorted(
                {
                    f"{item.provider}: {item.model}"
                    for item in provider_invocations
                    if item.provider and item.model
                }
            ),
        },
        policy_snapshot=evidence_round.policy_snapshot.model_dump(mode="json"),
        budget_ledger=evidence_round.budget_ledger.model_dump(mode="json"),
    )


def _checkpoint(
    run_directory: Path,
    stage: EvidenceStageName,
) -> EvidenceLoopCheckpoint | None:
    path = run_directory / "evidence" / stage / "checkpoint.json"
    if not path.is_file():
        return None
    try:
        return EvidenceLoopCheckpoint.from_json_file(path)
    except (OSError, ValueError) as exc:
        raise EvidenceObservabilityError(
            f"Persisted evidence checkpoint is invalid: {stage}"
        ) from exc


def _round_overview(stage: EvidenceStageName, item) -> EvidenceRoundOverview:
    return EvidenceRoundOverview(
        stage=stage,
        round_id=item.round_id,
        round_number=item.round_number,
        status=item.status,
        stop_reason=item.stop_reason,
        need_count=len(item.need_ids),
        request_count=len(item.request_ids),
        evidence_count=len(item.evidence_ids),
        started_at=item.started_at,
        completed_at=item.completed_at,
    )


def _round_directory_name(round_number: int, round_id: str) -> str:
    marker = "-resume-"
    if marker not in round_id:
        return f"round_{round_number:02d}"
    suffix = round_id.rsplit(marker, 1)[1]
    if not suffix.isdigit():
        raise EvidenceObservabilityError("Evidence round resume ID is invalid.")
    return f"round_{round_number:02d}_resume_{suffix}"


def _questions(round_directory: Path) -> list[dict[str, Any]]:
    value = _read_json(round_directory / "evidence_needs.json", missing={})
    if not isinstance(value, dict):
        return []
    return [
        {
            "need_id": item.get("need_id"),
            "requesting_component": item.get("requesting_component"),
            "question": item.get("question"),
            "rationale": item.get("rationale"),
            "triggering_issue_ids": item.get("triggering_issue_ids", []),
            "decision_to_support": item.get("decision_to_support"),
            "blocking": item.get("blocking", False),
        }
        for item in _list_of_dicts(value.get("needs"))
    ]


def _controller_proofs(round_directory, executions) -> list[dict[str, Any]]:
    """Expose bounded queue metadata only, never source rows or certified claims."""
    value = _read_json(round_directory / "association_proof_queue.json", missing={})
    if not isinstance(value, dict):
        return []
    statuses = {item.get("request_id"): item.get("status") for item in executions}
    fields = (
        "origin",
        "need_id",
        "request_id",
        "canonical_source_table",
        "association_source_table",
        "probe_type",
        "status",
        "unmet_reason",
        "error_code",
    )
    results = []
    for item in _list_of_dicts(value.get("obligations"))[:64]:
        entry = {field: item.get(field) for field in fields}
        if item.get("request_id") in statuses:
            entry["execution_status"] = statuses[item["request_id"]]
            if entry["execution_status"] in {"completed", "cache_hit"}:
                entry["unmet_reason"] = (
                    "Acquired; the separate controller still requires complete, "
                    "unambiguous source proof before adding an association."
                )
        results.append(entry)
    return results


def _profiling_plans(round_directory: Path) -> list[dict[str, Any]]:
    if not round_directory.is_dir():
        return []
    plans: list[dict[str, Any]] = []
    for path in sorted(round_directory.glob("*.json")):
        if path.name in _ROUND_SUPPORT_FILES:
            continue
        value = _read_json(path, missing={})
        if isinstance(value, dict) and isinstance(value.get("requests"), list):
            plans.append(value)
    return plans


def _fallback_questions(plans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "need_id": request.get("need_id"),
            "question": (
                "Collect deterministic candidate-relevant evidence for "
                f"{request.get('probe_type', 'the unresolved question')}."
            ),
            "rationale": plan.get(
                "rationale",
                "Tier-1 profiling selected this request from candidate scope.",
            ),
            "triggering_issue_ids": [],
            "decision_to_support": "Candidate or Blueprint revision",
            "blocking": False,
        }
        for plan in plans
        for request in _list_of_dicts(plan.get("requests"))
    ]


def _round_assessments(
    round_directory: Path,
    assessment_ids: list[str],
) -> list[dict[str, Any]]:
    if not assessment_ids or not round_directory.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for path in sorted(round_directory.glob("*assessment*.json")):
        value = _read_json(path, missing={})
        values = value if isinstance(value, list) else [value]
        found.extend(
            item
            for item in values
            if isinstance(item, dict) and item.get("assessment_id") in assessment_ids
        )
    return found


def _probe_executions(
    run_directory: Path,
    request_ids: list[str],
) -> list[dict[str, Any]]:
    wanted = set(request_ids)
    executions: list[dict[str, Any]] = []
    probes_directory = run_directory / "evidence" / "probes"
    if not probes_directory.is_dir():
        return executions
    for path in sorted(probes_directory.glob("*/execution.json")):
        value = _read_json(path, missing={})
        if isinstance(value, dict) and value.get("request_id") in wanted:
            executions.append(value)
    return executions


def _sum_usage(values: list[EvidenceResourceUsage]) -> EvidenceResourceUsage:
    return EvidenceResourceUsage(
        queries=sum(item.queries for item in values),
        database_milliseconds=sum(item.database_milliseconds for item in values),
        rows=sum(item.rows for item in values),
        bytes=sum(item.bytes for item in values),
        cells=sum(item.cells for item in values),
        prompt_tokens=sum(item.prompt_tokens for item in values),
        provider_calls=sum(item.provider_calls for item in values),
    )


def _read_json(path: Path, *, missing: Any) -> Any:
    if not path.is_file():
        return missing
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceObservabilityError(
            f"Persisted evidence artifact is invalid: {path.name}"
        ) from exc


def _list_of_dicts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]
