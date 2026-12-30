"""Explicit recovery into a new run; failed attempts and source files are immutable."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from app.agents.base import BaseAgent
from app.config import load_config
from app.domain.models import (
    BlueprintComponentPatch,
    ExtractionBlueprint,
    JsonValue,
    RepairAttempt,
    RepairHistory,
    RepairPlan,
    ReviseBlueprintComponentsOperation,
    UpdateEventFieldsOperation,
)
from app.evidence.signatures import stable_signature
from app.reproducibility import get_git_commit_hash
from app.validation.blueprint_repair import apply_blueprint_repair_plan
from app.workflow.storage import atomic_write_text


class ReviewChange(BaseModel):
    event_type: str
    changes: dict[str, JsonValue]
    evidence_ids: list[str] = Field(min_length=1)
    reason: str = Field(min_length=1)


class ReviewProposal(BaseModel):
    changes: list[ReviewChange] = Field(default_factory=list, max_length=3)
    explanation: str
    component_patch: BlueprintComponentPatch | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class ReviewAgent(BaseAgent):
    agent_name = "review_proposal"
    prompt_file = "review_proposal.md"


def _repair_attempt_budget_stage(
    attempt: RepairAttempt,
) -> Literal["blueprint", "post_sql", "unknown"]:
    """Use persisted stage provenance, never infer a budget from issue codes."""
    raw_path = attempt.attempt_artifact_paths.get("input_artifact")
    if not raw_path:
        return "unknown"
    path = PurePosixPath(raw_path.replace("\\", "/"))
    if path.is_absolute() or ".." in path.parts or len(path.parts) < 3:
        return "unknown"
    if path.parts[:2] in {
        ("repair", "agent3_blueprint"),
        ("repair", "sql_preview"),
    }:
        return "blueprint"
    if path.parts[:2] == ("repair", "post_sql"):
        return "post_sql"
    return "unknown"


def _remaining_repair_budgets(parent) -> tuple[int, int]:
    """Subtract this attempt's charges from budgets already reduced by ancestors."""
    stages = [_repair_attempt_budget_stage(a) for a in parent.repair_history.attempts]
    # Unknown legacy provenance is charged to both paths, never granted anew.
    blueprint_used = sum(stage != "post_sql" for stage in stages)
    post_sql_used = sum(stage != "blueprint" for stage in stages)
    return (
        max(0, parent.max_repair_attempts - blueprint_used),
        max(0, parent.max_post_sql_repair_attempts - post_sql_used),
    )


def _restore_saved_llm_transport(runner, state):
    """Keep the stopped run's transport settings when deployment defaults change."""
    from app.workflow.runner import WorkflowConfigurationError

    transport = load_config(runner.config_path).llm
    overrides = {}
    fields = {
        "llm_reasoning_effort": "reasoning_effort",
        "llm_native_structured_output": "native_structured_output",
        "llm_max_retries": "max_retries",
        "llm_request_timeout_seconds": "request_timeout_seconds",
    }
    for saved, field in fields.items():
        if saved not in state.config:
            continue  # Older runs did not persist every transport option.
        value = state.config[saved]
        if field == "reasoning_effort":
            valid = value is None or (
                isinstance(value, str)
                and value in {"none", "minimal", "low", "medium", "high", "xhigh"}
            )
        elif field == "native_structured_output":
            valid = isinstance(value, bool)
        elif field == "max_retries":
            valid = type(value) is int and 0 <= value <= 3
        else:
            valid = type(value) is int and 30 <= value <= 3600
        if not valid:
            raise WorkflowConfigurationError(
                f"Persisted workflow run has invalid {saved} configuration."
            )
        overrides[field] = value
    if overrides:
        transport = replace(transport, **overrides)
    runner._llm_options = transport
    runner._llm_max_retries = getattr(transport, "max_retries", 1)
    runner._llm_request_timeout_seconds = transport.request_timeout_seconds
    return transport


def review_blueprint(state):
    """A typed review draft is not an executable/approved workflow checkpoint."""
    if state.extraction_blueprint is not None:
        return state.extraction_blueprint
    checkpoint = state.agent_3_evidence_checkpoint or {}
    envelope = checkpoint.get("blueprint_planning_envelope") or {}
    draft = envelope.get("partial_blueprint_proposal")
    if not draft:
        return None
    data = dict(draft)
    if not data.get("extraction_scope") and state.process_selection:
        data["extraction_scope"] = (
            state.process_selection.selected_candidate.description
        )
    try:
        return ExtractionBlueprint.model_validate(data)
    except ValueError:
        return None


def _review_evidence_context(runner, state):
    """Admit runtime citations from verified source/run-owned artifacts only."""
    from app.evidence.registry import completed_probe_outcomes
    from app.validation.schema_evidence import build_schema_evidence_catalog
    from app.workflow.runner import WorkflowConfigurationError

    schema = state.schema_context
    catalog = build_schema_evidence_catalog(schema)
    # Raw runtime IDs must not be promoted by an old registry/profile string.
    # Static schema citations retain their existing contract; changed components
    # still pass selected-source scope and downstream artifact validation.
    evidence_ids = {
        citation
        for citation in catalog.available_evidence_ids | catalog.available_summary_ids
        if not citation.startswith(("evidence-", "summary-"))
    }
    evidence_ids.update(
        f"column:{table.name}.{column.name}"
        for table in schema.tables
        for column in table.columns
    )
    evidence_ids.update(
        "source-time:" + key
        for key in schema.metadata.get("declared_time_contracts", {})
    )
    pairs = []
    if state.dataset_provenance is not None and state.process_selection is not None:
        selected_tables = set(
            state.process_selection.selected_candidate.relevant_tables
        )
        try:
            pairs = [
                (request, outcome)
                for request, outcome in completed_probe_outcomes(
                    runner._run_dir(state.run_id),
                    schema=schema,
                    dataset_id=state.dataset_id,
                    dataset_hash=state.dataset_provenance.sha256,
                    include_linked_parents=True,
                )
                if set(request.tables) <= selected_tables
            ]
        except ValueError as exc:
            raise WorkflowConfigurationError(
                "Saved review evidence does not match the source checkpoint."
            ) from exc
        evidence_ids.update(
            citation
            for _, outcome in pairs
            for citation in (outcome.summary.evidence_id, outcome.summary.summary_id)
        )
    return evidence_ids, pairs


def propose_review(runner, run_id, feedback):
    from app.workflow.runner import WorkflowConfigurationError, _agent_config_from_run

    state = runner.get_run(run_id)
    blueprint = review_blueprint(state)
    if state.status not in {"failed", "waiting_for_review"} or blueprint is None:
        raise WorkflowConfigurationError(
            "Review requires a stopped run with a saved blueprint "
            "or typed planning draft."
        )
    evidence_ids, pairs = _review_evidence_context(runner, state)
    _restore_saved_llm_transport(runner, state)
    # A review proposal remains one explicit request, without transport retries.
    runner._llm_max_retries = 0
    provider = runner._create_agent_3_llm_provider(
        _agent_config_from_run(state, "agent_3")
    )
    agent = ReviewAgent(provider, prompt_loader=runner.prompt_loader)
    schema = state.schema_context
    from app.evidence.agent3_loop import _component_payloads
    from app.evidence.models import PartialBlueprintProposal

    if feedback.strip():
        evidence_ids.add(
            "human-feedback:" + stable_signature(feedback).removeprefix("sha256:")
        )
    proposal = _request_review_with_audit(
        runner,
        run_id,
        agent,
        {
            "feedback": feedback
            or (
                "Diagnose the saved technical failure and propose an "
                "evidence-grounded correction. Do not ask the user to write SQL "
                "or identify internal mapping fields."
            ),
            "failure_reason": state.failure_reason,
            "failure_details": state.failure_details,
            "sql_preview_report": state.sql_preview_report,
            "sql_generation_result": state.sql_generation_result,
            "evidence_resolution_report": state.evidence_resolution_report,
            "blueprint": blueprint,
            "current_components": _component_payloads(
                PartialBlueprintProposal.from_blueprint(blueprint)
            ),
            "unresolved_decisions": (
                (state.agent_3_evidence_checkpoint or {})
                .get("blueprint_planning_envelope", {})
                .get("unresolved_decisions", [])
            ),
            "schema": schema,
            "allowed_evidence_ids": sorted(evidence_ids),
            "verified_probe_evidence": [
                {
                    "evidence_id": outcome.summary.evidence_id,
                    "summary_id": outcome.summary.summary_id,
                    "tables": request.tables,
                    "columns": request.columns,
                    "probe_type": request.probe_type.value,
                }
                for request, outcome in pairs
            ],
            "issues": state.validation_report.all_issues
            if state.validation_report
            else [],
        },
    )
    if proposal is None:
        raise WorkflowConfigurationError(
            "Review response did not satisfy the patch contract."
        )
    mappings = {m.event_type: m for m in blueprint.event_mappings}
    operations = []
    for change in proposal.changes:
        if (
            change.event_type not in mappings
            or not set(change.evidence_ids) <= evidence_ids
        ):
            raise WorkflowConfigurationError(
                "Review used an unknown mapping or evidence ID."
            )
        operations.append(
            UpdateEventFieldsOperation(
                operation="update_event_fields",
                event_type=change.event_type,
                before_signature=stable_signature(
                    mappings[change.event_type].model_dump(mode="json")
                ),
                changes=change.changes,
                evidence_ids=change.evidence_ids,
                reason=change.reason,
            )
        )
    if proposal.component_patch is not None:
        if operations:
            raise WorkflowConfigurationError(
                "Use either component changes or legacy event changes."
            )
        if not proposal.evidence_ids or not set(proposal.evidence_ids) <= evidence_ids:
            raise WorkflowConfigurationError(
                "Review patch cites unknown or missing evidence."
            )
        patch = proposal.component_patch
        if patch.replacements or patch.additions or patch.removals:
            operations.append(
                ReviseBlueprintComponentsOperation(
                    operation="revise_blueprint_components",
                    before_signature=stable_signature(
                        blueprint.model_dump(mode="json")
                    ),
                    evidence_ids=proposal.evidence_ids,
                    reason=proposal.explanation,
                    **patch.model_dump(),
                )
            )
    plan = RepairPlan(
        target_artifact="extraction_blueprint",
        reason=proposal.explanation,
        operations=operations,
    )
    # Validate operation allowlist, signatures and the resulting typed artifact now.
    revised, _ = apply_blueprint_repair_plan(blueprint, plan)
    validate_review_change(state, blueprint, revised, plan)
    proposal_id = uuid4().hex
    result = {
        "proposal_id": proposal_id,
        "feedback": feedback,
        "blueprint_signature": stable_signature(blueprint.model_dump(mode="json")),
        "plan": plan.model_dump(mode="json"),
        "explanation": proposal.explanation,
        "trace": agent.last_trace.model_dump(mode="json"),
        "approved": False,
    }
    directory = runner._run_dir(run_id) / "review"
    directory.mkdir(exist_ok=True)
    atomic_write_text(directory / f"{proposal_id}.json", json.dumps(result, indent=2))
    return {key: value for key, value in result.items() if key != "trace"}


def validate_review_change(state, before, after, plan):
    from app.validation.blueprint_repair import validate_component_scope
    from app.workflow.runner import WorkflowConfigurationError

    if not plan.operations or stable_signature(before) == stable_signature(after):
        raise WorkflowConfigurationError(
            "Review must propose a concrete correction. " + plan.reason
        )
    validate_component_scope(after, state.process_selection)


def interrupted_planning_checkpoint(state, *, interrupted=False):
    """Recognize authenticated orphan or provider-interrupted A3 investigation."""
    if not state.process_selection:
        return None
    from app.evidence.agent1_loop import artifact_signature
    from app.evidence.models import EvidenceLoopCheckpoint

    try:
        checkpoint = EvidenceLoopCheckpoint.model_validate(
            state.agent_3_evidence_checkpoint
        )
    except (TypeError, ValueError):
        return None
    envelope = checkpoint.blueprint_planning_envelope
    orphan = (
        interrupted
        and state.status == "running"
        and checkpoint.status == "running"
        and checkpoint.stop_reason is None
    )
    failure = getattr(state, "failure_details", None) or {}
    invocation = checkpoint.invocations[-1] if checkpoint.invocations else None
    evidence_round = checkpoint.rounds[-1] if checkpoint.rounds else None
    provider_timeout = (
        state.status == "failed"
        and getattr(state, "current_step", None) == "agent_3_evidence"
        and failure.get("type") == "workflow_execution_error"
        and failure.get("stage") == "agent_3_evidence"
        and checkpoint.status == "interrupted"
        and checkpoint.stop_reason == "TimeoutError"
        and invocation is not None
        and invocation.kind == "provider"
        and invocation.status == "failed"
        and invocation.error_code == "TimeoutError"
        and invocation.completed_at is not None
        and evidence_round is not None
        and evidence_round.round_number == invocation.round_number
        and evidence_round.status == "interrupted"
        and evidence_round.stop_reason == "TimeoutError"
    )
    report = getattr(state, "validation_report", None)
    if (
        checkpoint.stage != "agent_3"
        or not (orphan or provider_timeout)
        or checkpoint.loop_id != f"agent3-evidence-{state.run_id}"
        or envelope is None
        or not checkpoint.artifact_signatures
        or checkpoint.artifact_signatures[-1] != artifact_signature(envelope)
        or review_blueprint(state) is None
        or (report is not None and report.has_blocking_issues)
        or any(
            decision.action == "terminal_blocker" and not decision.resolved
            for decision in checkpoint.decisions
        )
    ):
        return None
    return checkpoint


def controller_interrupted_checkpoint(runner, state):
    """Authenticate a failed call with no accepted reply, then only bookkeeping."""
    from app.evidence.agent1_loop import artifact_signature
    from app.evidence.models import EvidenceLoopCheckpoint

    if (
        state.status not in {"failed", "waiting_for_review"}
        or state.recovery_depth != 1
        or not state.recovery_parent_run_id
        or not state.process_selection
    ):
        return None
    try:
        ancestor = runner.get_run(state.recovery_parent_run_id)
        old = interrupted_planning_checkpoint(ancestor)
        current = EvidenceLoopCheckpoint.model_validate(
            state.agent_3_evidence_checkpoint
        )
    except (TypeError, ValueError, FileNotFoundError):
        return None
    if old is None:
        return None
    plan, previous = (
        current.blueprint_planning_envelope,
        old.blueprint_planning_envelope,
    )
    extra_rounds = current.rounds[len(old.rounds) :]
    extra_calls = current.invocations[len(old.invocations) :]
    current_plan = plan.model_dump(mode="json") if plan else {}
    previous_plan = previous.model_dump(mode="json") if previous else {}
    current_plan.pop("input_artifact_signature", None)
    previous_plan.pop("input_artifact_signature", None)
    if (
        current.loop_id != f"agent3-evidence-{state.run_id}"
        or current.status != "stopped"
        or current.stop_reason != "no_new_evidence"
        or current.stage != "agent_3"
        or current.policy_snapshot != old.policy_snapshot
        or state.dataset_provenance != ancestor.dataset_provenance
        or artifact_signature(state.process_selection)
        != artifact_signature(ancestor.process_selection)
        or plan is None
        or previous is None
        or current_plan != previous_plan
        or current.blueprint_evidence_manifest != old.blueprint_evidence_manifest
        or plan.partial_blueprint_proposal != previous.partial_blueprint_proposal
        or plan.unresolved_decisions != previous.unresolved_decisions
        or plan.evidence_needs != previous.evidence_needs
        or current.pending_evidence_needs != old.pending_evidence_needs
        or not current.artifact_signatures
        or current.artifact_signatures[-1] != artifact_signature(plan)
        or current.rounds[: len(old.rounds)] != old.rounds
        or current.invocations[: len(old.invocations)] != old.invocations
        or len(extra_rounds) != 1
        or extra_rounds[0].status != "completed"
        or extra_rounds[0].stop_reason != "no_new_evidence"
        or any(
            item.kind != "probe"
            or item.status != "completed"
            or item.completed_at is None
            for item in extra_calls
        )
        or any(
            getattr(current, field) != getattr(old, field)
            for field in (
                "decisions",
                "interpretations",
                "blueprint_lineage",
                "candidate_lineage",
                "seen_decision_signatures",
                "seen_triples",
            )
        )
        or current.budget_ledger.stop_reason is not None
        or current.budget_ledger.policy_version != old.budget_ledger.policy_version
        or any(
            getattr(current.budget_ledger, key) < getattr(old.budget_ledger, key)
            for key in (
                "provider_estimated_usd",
                "provider_actual_usd",
                "total_run_actual_usd",
                "cache_hits",
                "cache_misses",
            )
        )
        or not set(old.seen_request_signatures) <= set(current.seen_request_signatures)
        or not set(old.seen_result_digests) <= set(current.seen_result_digests)
        or current.budget_ledger.reservations != old.budget_ledger.reservations
        or any(
            value < old.budget_ledger.consumed.model_dump()[key]
            for key, value in current.budget_ledger.consumed.model_dump().items()
        )
    ):
        return None
    controller_round = extra_rounds[0]
    if any(
        item.round_number != controller_round.round_number
        or item.request_id not in controller_round.request_ids
        or item.evidence_id not in controller_round.evidence_ids
        for item in extra_calls
    ):
        return None
    from app.evidence.registry import completed_probe_outcomes
    from app.evidence.signatures import evidence_request_signature

    verified = completed_probe_outcomes(
        runner._run_dir(state.run_id),
        schema=state.schema_context.model_copy(deep=True),
        dataset_id=state.dataset_id,
        dataset_hash=state.dataset_provenance.sha256,
        include_linked_parents=False,
    )
    proofs = {
        (
            request.request_id,
            outcome.summary.evidence_id,
            evidence_request_signature(request),
        )
        for request, outcome in verified
    }
    if any(
        (item.request_id, item.evidence_id, item.signature) not in proofs
        for item in extra_calls
    ):
        return None
    return current


def validate_planning_recovery(
    state, request, *, interrupted=False, controller_interrupted=False
):
    from app.workflow.runner import WorkflowConfigurationError

    if (
        state.extraction_blueprint is None
        and review_blueprint(state) is not None
        and not request.proposal_id
        and not request.auto_diagnose
        and not controller_interrupted
        and interrupted_planning_checkpoint(state, interrupted=interrupted) is None
    ):
        raise WorkflowConfigurationError(
            "The saved planning draft needs a reviewed correction; "
            "retrying the same process would repeat unresolved decisions."
        )

def _request_review_with_audit(runner, run_id, agent, payload):
    """Retain cost/response evidence even if parsing or patch validation fails."""
    request_id = uuid4().hex
    directory = runner._run_dir(run_id) / "review" / "requests"
    directory.mkdir(parents=True, exist_ok=True)
    try:
        return agent._request_structured_output(
            payload, ReviewProposal, retry_on_parse_failure=True
        )
    finally:
        trace = agent.last_trace
        atomic_write_text(
            directory / f"{request_id}.json",
            json.dumps(
                {
                    "request_id": request_id,
                    "trace": trace.model_dump(mode="json") if trace else None,
                    "approved": False,
                },
                indent=2,
            ),
        )


def recover(runner, parent_id, request):
    from app.workflow.runner import WorkflowConfigurationError

    with runner._selection_lock(parent_id):
        parent = runner.get_run(parent_id)
        if not request.acknowledge_new_attempt:
            raise WorkflowConfigurationError(
                "Acknowledge a new attempt and possible provider cost."
            )
        from app.workflow.jobs import jobs

        interrupted = parent.status == "running" and jobs.is_interrupted(
            runner.output_root, parent_id
        )
        if (
            parent.status not in {"failed", "waiting_for_review", "cancelled"}
            and not interrupted
        ):
            raise WorkflowConfigurationError("Recovery requires a stopped run.")
        if parent.recovery_depth >= 2:
            raise WorkflowConfigurationError(
                "The limit of two explicit recovery attempts was reached."
            )
        if (
            not parent.schema_context
            or not parent.process_candidates
            or not parent.process_selection
        ):
            raise WorkflowConfigurationError(
                "No accepted process checkpoint exists; start a new run."
            )
        source = runner.dataset_manager.source_provenance(parent.dataset_id)
        if (
            parent.dataset_provenance is None
            or source.sha256 != parent.dataset_provenance.sha256
        ):
            raise WorkflowConfigurationError(
                "Source changed since the checkpoint; start a new run."
            )
        blueprint = parent.extraction_blueprint
        review_draft = review_blueprint(parent)
        controller_retry = controller_interrupted_checkpoint(runner, parent) is not None
        validate_planning_recovery(
            parent, request, interrupted=interrupted,
            controller_interrupted=controller_retry,
        )
        if (
            blueprint is None
            and (
                controller_retry
                or interrupted_planning_checkpoint(parent, interrupted=interrupted)
                is not None
            )
        ):
            blueprint = review_draft
        autonomous_proposal = request.auto_diagnose and not request.proposal_id
        if autonomous_proposal:
            result = propose_review(runner, parent_id, request.feedback)
            request = request.model_copy(update={"proposal_id": result["proposal_id"]})
        proposal = None
        if request.proposal_id:
            if not request.proposal_id.isalnum() or len(request.proposal_id) != 32:
                raise WorkflowConfigurationError("Invalid proposal ID.")
            path = runner._run_dir(parent_id) / "review" / f"{request.proposal_id}.json"
            if not path.is_file() or review_draft is None:
                raise WorkflowConfigurationError(
                    "Saved review proposal is unavailable."
                )
            blueprint = review_draft
            proposal = json.loads(path.read_text(encoding="utf-8"))
            if proposal["blueprint_signature"] != stable_signature(
                blueprint.model_dump(mode="json")
            ):
                raise WorkflowConfigurationError(
                    "Stale review proposal: blueprint has changed."
                )
            plan = RepairPlan.model_validate(proposal["plan"])
            revised, _ = apply_blueprint_repair_plan(blueprint, plan)
            validate_review_change(parent, blueprint, revised, plan)
            blueprint = revised
        now = datetime.now(UTC)
        child_id = request.run_id or f"recovery-{uuid4().hex}"
        directory = runner._run_dir(child_id)
        directory.mkdir(parents=True, exist_ok=False)
        state = parent.model_copy(deep=True)
        state.run_id = child_id
        state.recovery_parent_run_id = parent_id
        state.recovery_depth += 1
        state.human_reviewed = (
            bool(proposal) and not autonomous_proposal
        ) or parent.human_reviewed
        state.updated_at = now
        state.created_at = now
        state.git_commit_hash = get_git_commit_hash()
        state.display_name = f"Recovery of {parent.display_name or parent_id}"
        state.status = "running"
        state.failure_reason = state.failure_details = None
        state.agent_traces = []
        if autonomous_proposal and proposal and proposal.get("trace"):
            from app.domain.models import AgentStepTrace

            state.agent_traces.append(AgentStepTrace.model_validate(proposal["trace"]))
        state.output_paths = {}
        state.sql_generation_result = None
        state.sql_execution_results = []
        state.validation_report = None
        state.ocel_quality_report = None
        state.sql_preview_report = None
        state.repair_history = RepairHistory()
        state.candidate_repair_history = RepairHistory()
        # Recovery must not reset the automatic repair budget in a lineage.
        state.max_repair_attempts, state.max_post_sql_repair_attempts = (
            _remaining_repair_budgets(parent)
        )
        state.enable_candidate_repair = False  # accepted candidate checkpoint is reused
        state.extraction_blueprint = blueprint
        # Keep charged evidence history and pending investigation for continuation.
        state.agent_3_evidence_checkpoint = parent.agent_3_evidence_checkpoint
        state.config["run_id"] = child_id
        state.config["recovery_parent_run_id"] = parent_id
        state.config["review_feedback"] = request.feedback
        state.config["approved_proposal_id"] = request.proposal_id
        transport = _restore_saved_llm_transport(runner, state)
        state.config["llm_native_structured_output"] = (
            transport.native_structured_output
        )
        state.config["llm_reasoning_effort"] = transport.reasoning_effort
        if state.progress:
            state.progress = state.progress.model_copy(
                deep=True,
                update={
                    "workflow_status": "running",
                    "finished_at": None,
                    "current_stage_id": None,
                    "stages": [
                        stage.model_copy(update={"status": "pending"})
                        if stage.status in {"running", "failed", "waiting"}
                        else stage
                        for stage in state.progress.stages
                    ],
                },
            )
        runner._register_run_cancellation(child_id)
        audit = {
            "parent_run_id": parent_id,
            "parent_status": parent.status,
            "parent_failure": parent.failure_details,
            "source_sha256": source.sha256,
            "approved_proposal": proposal,
            "proposal_application": "autonomous"
            if autonomous_proposal
            else "user_reviewed"
            if proposal
            else "none",
            "checkpoint": "blueprint" if blueprint else "process_selection",
            "created_at": now.isoformat(),
            "new_attempt": True,
        }
        atomic_write_text(directory / "recovery.json", json.dumps(audit, indent=2))
        runner._finalize_and_write_state(directory, state.config, state)
    return runner._continue_run_safely(
        state=state,
        run_dir=directory,
        selected_process_name=state.process_selection.selected_process_name,
        selection_is_manual=True,
        accepted_process_selection=state.process_selection,
        resume_blueprint=blueprint,
    )
