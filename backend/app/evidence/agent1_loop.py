import json
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from app.agents.base import AgentExecutionError, BaseAgent
from app.agents.candidate_process import CandidateProcessAgent
from app.domain.models import (
    AgentStepTrace,
    ArtifactModel,
    ProcessCandidate,
    ProcessCandidateList,
    ProcessEventHint,
    SchemaContext,
    SchemaEvidenceCatalog,
    TimestampDisposition,
)
from app.evidence.budget import EvidenceBudgetExceeded, EvidenceBudgetTracker
from app.evidence.models import (
    CandidateEvidenceRevisionEnvelope,
    CandidateRevisionLineage,
    CandidateRevisionOperation,
    CompactEvidenceBundle,
    EvidenceBudgetRequest,
    EvidenceBundleItem,
    EvidenceDecision,
    EvidenceInterpretation,
    EvidenceInvocationRecord,
    EvidenceInvocationStatus,
    EvidenceLoopCheckpoint,
    EvidenceLoopStatus,
    EvidencePolicy,
    EvidenceProbeExecution,
    EvidenceProbeStatus,
    EvidenceQuestionType,
    EvidenceRequest,
    EvidenceResourceUsage,
    EvidenceRound,
    EvidenceStage,
)
from app.evidence.probes import EvidenceProbeCompilerError
from app.evidence.profiling import (
    SUPPORTED_PROBES,
    EvidenceProfiler,
    EvidenceProfilingError,
)
from app.evidence.service import (
    EvidenceProbeOutcome,
    EvidenceProbeService,
    is_recoverable_probe_failure,
)
from app.evidence.signatures import evidence_request_signature, stable_signature
from app.validation.discovery_scope import (
    occupancy,
    scope_gaps,
    validate_scope_addition,
)
from app.workflow.storage import atomic_write_text


class Agent1EvidenceLoopError(RuntimeError):
    pass


@dataclass(frozen=True)
class Agent1EvidenceLoopResult:
    candidates: ProcessCandidateList
    checkpoint: EvidenceLoopCheckpoint
    traces: list[AgentStepTrace]


class CandidateEvidenceSelector:
    """Select generic candidate-relevant columns without process semantics."""

    def relevant_columns(
        self,
        schema: SchemaContext,
        candidates: ProcessCandidateList,
    ) -> dict[str, list[str]]:
        known_tables = set(schema.table_names)
        selected_tables = sorted(
            {
                table_name
                for candidate in candidates.candidates
                for table_name in candidate.relevant_tables
                if table_name in known_tables
            }
        )
        # Exploration must be able to recover tables omitted by initial semantics.
        selected_tables = sorted(
            set(selected_tables)
            | {table.name for table in schema.tables if occupancy(table) == "populated"}
        )
        result: dict[str, list[str]] = {}
        for table_name in selected_tables:
            table = schema.get_table(table_name)
            selected = set(table.primary_key)
            selected.update(
                column
                for foreign_key in table.foreign_keys
                for column in foreign_key.source_columns
            )
            selected.update(
                hint.timestamp_column
                for candidate in candidates.candidates
                for hint in candidate.event_hints
                if hint.source_table == table_name
            )
            selected.update(
                column.name
                for column in table.columns
                if _enhanced_profile_candidate(column.name, column.data_type)
            )
            if not selected and table.columns:
                selected.add(sorted(column.name for column in table.columns)[0])
            known_columns = set(schema.column_names(table_name))
            bounded = sorted(selected & known_columns)
            if bounded:
                result[table_name] = bounded
        if not result:
            raise EvidenceProfilingError(
                "No schema-valid candidate-relevant columns are available."
            )
        return result


class CandidateRevisionApplicator:
    """Validate and apply additive Agent-1 patches without list regeneration."""

    def apply(
        self,
        *,
        candidates: ProcessCandidateList,
        envelope: CandidateEvidenceRevisionEnvelope,
        schema: SchemaContext,
        catalog: SchemaEvidenceCatalog,
        requests: list[EvidenceRequest],
        outcomes: list[EvidenceProbeOutcome],
        policy: EvidencePolicy,
    ) -> tuple[ProcessCandidateList, list[str]]:
        input_signature = artifact_signature(candidates)
        plan = envelope.revision_plan
        if plan.input_artifact_signature != input_signature:
            raise Agent1EvidenceLoopError(
                "Candidate revision plan does not target the current artifact."
            )
        if len(plan.operations) > policy.max_candidate_revision_operations:
            raise Agent1EvidenceLoopError(
                "Candidate revision plan exceeds the operation limit."
            )
        operation_ids = [operation.operation_id for operation in plan.operations]
        if len(operation_ids) != len(set(operation_ids)):
            raise Agent1EvidenceLoopError(
                "Candidate revision operation IDs must be unique."
            )

        candidates_by_id = {
            candidate.candidate_id: candidate for candidate in candidates.candidates
        }
        request_by_summary = {
            outcome.summary.summary_id: request
            for request, outcome in zip(requests, outcomes, strict=True)
        }
        evidence_by_summary = {
            outcome.summary.summary_id: outcome.summary.evidence_id
            for outcome in outcomes
        }
        known_evidence = {outcome.summary.evidence_id for outcome in outcomes}
        known_summaries = set(request_by_summary)
        if not set(plan.triggering_evidence_ids) <= known_evidence:
            raise Agent1EvidenceLoopError(
                "Candidate revision plan references unavailable raw evidence."
            )
        if not set(plan.triggering_summary_ids) <= known_summaries:
            raise Agent1EvidenceLoopError(
                "Candidate revision plan references unavailable statistics."
            )
        payloads = {
            candidate.candidate_id: candidate.model_dump(mode="json")
            for candidate in candidates.candidates
        }
        changed_operations: list[str] = []
        for operation in plan.operations:
            candidate = candidates_by_id.get(operation.candidate_id)
            if candidate is None:
                raise Agent1EvidenceLoopError(
                    "Candidate revision references an unknown candidate ID."
                )
            if not set(operation.evidence_ids) <= known_evidence:
                raise Agent1EvidenceLoopError(
                    "Candidate revision references unavailable raw evidence."
                )
            if not set(operation.summary_ids) <= known_summaries:
                raise Agent1EvidenceLoopError(
                    "Candidate revision references unavailable statistics."
                )
            if not {
                evidence_by_summary[summary_id] for summary_id in operation.summary_ids
            } <= set(operation.evidence_ids):
                raise Agent1EvidenceLoopError(
                    "Candidate revision evidence and summary references do not match."
                )
            payload = payloads[operation.candidate_id]
            changed = self._apply_operation(
                operation,
                candidate,
                payload,
                schema,
                catalog,
                request_by_summary,
            )
            if changed:
                changed_operations.append(operation.operation_id)

        revised_by_original_id = {
            candidate_id: ProcessCandidate.model_validate(payload)
            for candidate_id, payload in payloads.items()
        }
        revised = ProcessCandidateList(
            candidates=[
                revised_by_original_id[candidate.candidate_id]
                for candidate in candidates.candidates
            ]
        )
        for candidate in envelope.additional_candidates:
            try:
                validate_scope_addition(candidate, schema, catalog, revised)
            except ValueError as exc:
                raise Agent1EvidenceLoopError(str(exc)) from exc
            revised = ProcessCandidateList(candidates=[*revised.candidates, candidate])
            changed_operations.append(f"append-scope:{candidate.candidate_id}")
        return revised, changed_operations

    def _apply_operation(
        self,
        operation: CandidateRevisionOperation,
        candidate: ProcessCandidate,
        payload: dict,
        schema: SchemaContext,
        catalog: SchemaEvidenceCatalog,
        request_by_summary: dict[str, EvidenceRequest],
    ) -> bool:
        if operation.action == "accept_no_change":
            return False
        if operation.action == "add_assumption":
            return _append_unique(payload["assumptions"], operation.text)
        if operation.action == "add_risk":
            return _append_unique(payload["risks"], operation.text)
        if operation.action == "add_event_hint":
            return self._add_event_hint(
                operation,
                candidate,
                payload,
                schema,
                request_by_summary,
            )
        if operation.action == "set_timestamp_disposition":
            return self._set_timestamp_disposition(
                operation,
                payload,
                catalog,
            )
        raise Agent1EvidenceLoopError(
            f"Unsupported candidate revision action: {operation.action}."
        )

    @staticmethod
    def _add_event_hint(
        operation: CandidateRevisionOperation,
        candidate: ProcessCandidate,
        payload: dict,
        schema: SchemaContext,
        request_by_summary: dict[str, EvidenceRequest],
    ) -> bool:
        source_table = operation.source_table or ""
        timestamp_column = operation.timestamp_column or ""
        event_type = operation.event_type or ""
        if source_table not in candidate.relevant_tables:
            raise Agent1EvidenceLoopError(
                "Event revisions cannot silently expand candidate table scope."
            )
        if source_table not in schema.table_names or timestamp_column not in (
            schema.column_names(source_table)
        ):
            raise Agent1EvidenceLoopError(
                "Event revision references an unknown source column."
            )
        supporting_requests = [
            request_by_summary[summary_id] for summary_id in operation.summary_ids
        ]
        if not any(
            request.probe_type is EvidenceQuestionType.TIMESTAMP_PROFILE
            and request.columns.get(source_table) == [timestamp_column]
            for request in supporting_requests
        ):
            raise Agent1EvidenceLoopError(
                "Event revision requires timestamp-profile evidence for its column."
            )
        normalized_event = event_type.casefold()
        existing_events = {
            str(value).casefold() for value in payload["possible_event_types"]
        }
        changed = False
        if normalized_event not in existing_events:
            payload["possible_event_types"].append(event_type)
            changed = True
        existing_hints = {
            str(hint["event_type"]).casefold(): hint for hint in payload["event_hints"]
        }
        if normalized_event in existing_hints:
            existing = existing_hints[normalized_event]
            if (
                existing["source_table"] != source_table
                or existing["timestamp_column"] != timestamp_column
            ):
                raise Agent1EvidenceLoopError(
                    "Event revision conflicts with an existing event hint."
                )
            return changed
        hint = ProcessEventHint(
            event_type=event_type,
            source_table=source_table,
            timestamp_column=timestamp_column,
            confidence=operation.confidence or 0.0,
            rationale=operation.rationale,
            originating_issue_ids=[],
        )
        payload["event_hints"].append(hint.model_dump(mode="json"))
        return True

    @staticmethod
    def _set_timestamp_disposition(
        operation: CandidateRevisionOperation,
        payload: dict,
        catalog: SchemaEvidenceCatalog,
    ) -> bool:
        evidence = next(
            (
                item
                for item in catalog.timestamp_evidence
                if item.evidence_id == operation.timestamp_evidence_id
            ),
            None,
        )
        if evidence is None:
            raise Agent1EvidenceLoopError(
                "Timestamp disposition references unknown catalog evidence."
            )
        if (
            operation.timestamp_disposition == "mapped_to_event"
            and operation.event_type not in payload["possible_event_types"]
        ):
            raise Agent1EvidenceLoopError(
                "Mapped timestamp disposition references an unknown candidate event."
            )
        disposition = TimestampDisposition(
            evidence_id=evidence.evidence_id,
            disposition=operation.timestamp_disposition or "unresolved",
            event_type=(
                operation.event_type
                if operation.timestamp_disposition == "mapped_to_event"
                else None
            ),
            rationale=operation.rationale,
            evidence_level=evidence.evidence_level,
        )
        existing = {
            item["evidence_id"]: item for item in payload["timestamp_dispositions"]
        }
        serialized = disposition.model_dump(mode="json")
        if existing.get(evidence.evidence_id) == serialized:
            return False
        payload["timestamp_dispositions"] = [
            item
            for item in payload["timestamp_dispositions"]
            if item["evidence_id"] != evidence.evidence_id
        ]
        payload["timestamp_dispositions"].append(serialized)
        return True


class Agent1EvidenceCoordinator:
    """Run at most two evidence/revision rounds with durable guard state."""

    def __init__(
        self,
        *,
        profiler: EvidenceProfiler,
        probe_service: EvidenceProbeService,
        selector: CandidateEvidenceSelector | None = None,
        applicator: CandidateRevisionApplicator | None = None,
    ) -> None:
        self.profiler = profiler
        self.probe_service = probe_service
        self.selector = selector or CandidateEvidenceSelector()
        self.applicator = applicator or CandidateRevisionApplicator()

    def run(
        self,
        *,
        schema: SchemaContext,
        catalog: SchemaEvidenceCatalog,
        initial_candidates: ProcessCandidateList,
        agent: CandidateProcessAgent,
        policy: EvidencePolicy,
        run_id: str,
        dataset_id: str,
        dataset_hash: str,
        run_directory: Path,
        checkpoint: EvidenceLoopCheckpoint | None = None,
        on_checkpoint=None,
        total_run_actual_usd: float = 0.0,
    ) -> Agent1EvidenceLoopResult:
        if isinstance(agent, CandidateProcessAgent):
            # Restore prompt context from persisted inputs even after a restart.
            agent.discovery_context = (schema, catalog)
        checkpoint = checkpoint or _new_checkpoint(
            policy,
            initial_candidates,
            run_id=run_id,
            total_run_actual_usd=total_run_actual_usd,
        )
        _validate_checkpoint(checkpoint, policy)
        current = _resume_candidates(
            run_directory,
            checkpoint,
            initial_candidates,
        )
        traces: list[AgentStepTrace] = []
        budget = EvidenceBudgetTracker(policy, checkpoint.budget_ledger)

        def persist() -> None:
            self._persist_checkpoint(
                run_directory,
                checkpoint,
                budget,
                on_checkpoint,
            )

        evidence_directory = run_directory / "evidence" / "agent_1"
        if not checkpoint.candidate_lineage:
            _write_artifact(
                evidence_directory / "original_candidates.json",
                initial_candidates,
            )

        if any(
            invocation.kind == "provider"
            and invocation.status is EvidenceInvocationStatus.IN_FLIGHT
            for invocation in checkpoint.invocations
        ):
            _stop(checkpoint, "unknown_provider_outcome")
            persist()
            return Agent1EvidenceLoopResult(current, checkpoint, traces)

        resume_stop = _prepare_deterministic_probe_resume(checkpoint)
        if resume_stop is not None:
            _stop(checkpoint, resume_stop)
            persist()
            return Agent1EvidenceLoopResult(current, checkpoint, traces)

        checkpoint.status = EvidenceLoopStatus.RUNNING
        persist()
        pending_needs = list(checkpoint.pending_evidence_needs)
        max_rounds = min(
            2,
            policy.max_rounds_per_stage,
            policy.max_rounds_per_run,
        )
        start_round = len(checkpoint.candidate_lineage) + 1
        for round_number in range(start_round, max_rounds + 1):
            if round_number > 1 and not policy.adaptive_evidence_enabled:
                _stop(checkpoint, "adaptive_evidence_disabled")
                persist()
                break
            try:
                if round_number == 1 and not pending_needs:
                    relevant = self.selector.relevant_columns(schema, current)
                    plans = [
                        self.profiler.plan_tier1(
                            schema=schema,
                            run_id=run_id,
                            dataset_id=dataset_id,
                            dataset_hash=dataset_hash,
                            relevant_columns=relevant,
                            policy=policy,
                        )
                    ]
                else:
                    if not pending_needs:
                        _stop(checkpoint, "no_evidence_needs")
                        persist()
                        break
                    plans = [
                        self.profiler.plan_tier2(
                            need=need,
                            catalog=catalog,
                            run_id=run_id,
                            dataset_id=dataset_id,
                            dataset_hash=dataset_hash,
                            policy=policy,
                        )
                        for need in pending_needs[: policy.max_requests_per_round]
                    ]
            except EvidenceProfilingError:
                _stop(checkpoint, "no_permitted_probe")
                persist()
                break
            requests = [request for plan in plans for request in plan.requests]
            requests = self._new_requests(requests, checkpoint)
            if not requests:
                _stop(checkpoint, "identical_request_signature")
                persist()
                break

            evidence_round = EvidenceRound(
                round_id=_round_id(checkpoint, round_number),
                stage=EvidenceStage.AGENT_1,
                round_number=round_number,
                status="executing",
                request_ids=[request.request_id for request in requests],
                policy_snapshot=policy,
                budget_ledger=budget.snapshot(),
            )
            checkpoint.rounds.append(evidence_round)
            round_needs = list(pending_needs)
            checkpoint.pending_evidence_needs = []
            round_directory = (
                run_directory
                / "evidence"
                / "agent_1"
                / _round_directory_name(checkpoint, round_number)
            )
            round_directory.mkdir(parents=True, exist_ok=True)
            for plan in plans:
                _write_artifact(round_directory / f"{plan.plan_id}.json", plan)
            atomic_write_text(
                round_directory / "evidence_needs.json",
                json.dumps(
                    {"needs": [need.model_dump(mode="json") for need in round_needs]},
                    indent=2,
                )
                + "\n",
            )
            persist()

            outcomes: list[EvidenceProbeOutcome] = []
            try:
                for request in requests:
                    request_signature = evidence_request_signature(request)
                    if request_signature not in checkpoint.seen_request_signatures:
                        checkpoint.seen_request_signatures.append(request_signature)
                    invocation = _probe_invocation(
                        request,
                        round_number,
                        ordinal=(
                            sum(
                                item.kind == "probe"
                                and item.signature == request_signature
                                for item in checkpoint.invocations
                            )
                            + 1
                        ),
                    )
                    checkpoint.invocations.append(invocation)
                    persist()
                    outcome = self.probe_service.execute(
                        request,
                        schema=schema,
                        policy=policy,
                        budget=budget,
                        run_directory=run_directory,
                    )
                    invocation.status = EvidenceInvocationStatus.COMPLETED
                    invocation.evidence_id = outcome.summary.evidence_id
                    invocation.actual_usage = outcome.execution.actual_usage
                    invocation.completed_at = datetime.now(UTC)
                    outcomes.append(outcome)
                    persist()
            except (EvidenceBudgetExceeded, EvidenceProbeCompilerError) as exc:
                evidence_round.completed_at = datetime.now(UTC)
                evidence_round.status = "stopped"
                evidence_round.stop_reason = _error_code(exc)
                _fail_active_invocation(checkpoint, exc)
                _stop(checkpoint, _error_code(exc))
                _snapshot_failed_probe_execution(
                    run_directory, round_directory, checkpoint
                )
                persist()
                break
            except Exception as exc:
                evidence_round.completed_at = datetime.now(UTC)
                recoverable = is_recoverable_probe_failure(exc)
                evidence_round.status = "stopped" if recoverable else "interrupted"
                evidence_round.stop_reason = _error_code(exc)
                evidence_round.evidence_ids = [
                    item.summary.evidence_id for item in outcomes
                ]
                evidence_round.summary_ids = [
                    item.summary.summary_id for item in outcomes
                ]
                evidence_round.budget_ledger = budget.snapshot()
                checkpoint.pending_evidence_needs = round_needs
                if recoverable:
                    _stop(checkpoint, f"optional_probe_failed:{_error_code(exc)}")
                else:
                    checkpoint.status = EvidenceLoopStatus.INTERRUPTED
                    checkpoint.stop_reason = _error_code(exc)
                _fail_active_invocation(checkpoint, exc)
                _snapshot_failed_probe_execution(
                    run_directory,
                    round_directory,
                    checkpoint,
                )
                persist()
                if recoverable:
                    # Candidate enrichment is optional. Keep the saved candidates
                    # and unresolved needs; a failed query supplies no new facts.
                    break
                raise

            result_digests = [
                stable_signature(
                    {
                        "request": evidence_request_signature(request),
                        "method": outcome.summary.method,
                        "metrics": outcome.summary.metrics,
                        "raw_result_digest": outcome.summary.raw_result_digest,
                    }
                )
                for request, outcome in zip(requests, outcomes, strict=True)
            ]
            if result_digests and all(
                digest in checkpoint.seen_result_digests for digest in result_digests
            ):
                _complete_round(
                    evidence_round,
                    budget,
                    outcomes,
                    stop_reason="no_new_evidence",
                )
                _stop(checkpoint, "no_new_evidence")
                persist()
                break
            _extend_unique(checkpoint.seen_result_digests, result_digests)
            bundle = compact_evidence_bundle(
                round_number,
                requests,
                outcomes,
                policy,
                stage=EvidenceStage.AGENT_1,
                bundle_prefix="agent1",
            )
            _write_artifact(round_directory / "evidence_bundle.json", bundle)

            input_signature = artifact_signature(current)
            provider_invocation: EvidenceInvocationRecord | None = None
            reservation_id: str | None = None
            try:
                if agent.execution_mode != "mock":
                    prompt_estimate = _prompt_token_estimate(
                        agent.evidence_revision_prompt_upper_bound(
                            current,
                            bundle,
                            input_artifact_signature=input_signature,
                            round_number=round_number,
                        )
                    )
                    provider_estimate = _provider_worst_case_usd(
                        agent,
                        prompt_estimate,
                    )
                    if (
                        policy.soft_max_total_cost_usd is not None
                        and provider_estimate is None
                    ):
                        raise EvidenceBudgetExceeded(
                            "soft_provider_cost_estimate_unavailable"
                        )
                    provider_calls = _maximum_provider_attempts(agent)
                    evidence_prompt_tokens = _prompt_token_estimate(
                        len(bundle.to_json().encode("utf-8"))
                    )
                    provider_signature = stable_signature(
                        {
                            "stage": "agent_1_evidence_revision",
                            "artifact": input_signature,
                            "bundle": bundle.selection_digest,
                            "round": round_number,
                        }
                    )
                    reservation_id = (
                        "provider-reservation-"
                        f"{provider_signature.removeprefix('sha256:')[:20]}"
                    )
                    budget.reserve(
                        reservation_id,
                        provider_signature,
                        EvidenceBudgetRequest(
                            prompt_tokens=evidence_prompt_tokens * provider_calls,
                            provider_calls=provider_calls,
                            provider_worst_case_usd=provider_estimate or 0.0,
                        ),
                    )
                    provider_invocation = EvidenceInvocationRecord(
                        invocation_id=(
                            "provider-invocation-"
                            f"{provider_signature.removeprefix('sha256:')[:20]}"
                        ),
                        kind="provider",
                        signature=provider_signature,
                        status=EvidenceInvocationStatus.IN_FLIGHT,
                        round_number=round_number,
                        provider=_provider_name(agent),
                        model=_provider_model(agent),
                        prompt_selection_digest=bundle.selection_digest,
                    )
                    checkpoint.invocations.append(provider_invocation)
                    persist()
            except EvidenceBudgetExceeded as exc:
                _complete_round(
                    evidence_round,
                    budget,
                    outcomes,
                    stop_reason=_error_code(exc),
                )
                _stop(checkpoint, _error_code(exc))
                persist()
                break

            try:
                envelope = agent.propose_evidence_revision(
                    current,
                    bundle,
                    input_artifact_signature=input_signature,
                    round_number=round_number,
                )
                trace = agent.last_trace
                if trace is not None:
                    traces.append(trace)
                if provider_invocation is not None and reservation_id is not None:
                    usage = _provider_usage(trace, bundle)
                    budget.consume(
                        reservation_id,
                        usage,
                        provider_actual_usd=_trace_cost(trace),
                    )
                    provider_invocation.status = EvidenceInvocationStatus.COMPLETED
                    provider_invocation.actual_usage = usage
                    provider_invocation.actual_cost_usd = _trace_cost(trace)
                    provider_invocation.completed_at = datetime.now(UTC)
                    persist()
            except AgentExecutionError as exc:
                trace = agent.last_trace
                if trace is not None:
                    traces.append(trace)
                if provider_invocation is not None and reservation_id is not None:
                    _settle_failed_provider_invocation(
                        provider_invocation,
                        reservation_id,
                        budget,
                        trace,
                        bundle,
                        exc,
                    )
                evidence_round.completed_at = datetime.now(UTC)
                evidence_round.status = "stopped"
                evidence_round.stop_reason = "invalid_candidate_revision"
                _stop(checkpoint, "invalid_candidate_revision")
                persist()
                break
            except Exception as exc:
                trace = agent.last_trace
                if trace is not None:
                    traces.append(trace)
                if provider_invocation is not None and reservation_id is not None:
                    _settle_failed_provider_invocation(
                        provider_invocation,
                        reservation_id,
                        budget,
                        trace,
                        bundle,
                        exc,
                    )
                evidence_round.completed_at = datetime.now(UTC)
                evidence_round.status = "interrupted"
                evidence_round.stop_reason = _error_code(exc)
                checkpoint.status = EvidenceLoopStatus.INTERRUPTED
                checkpoint.stop_reason = _error_code(exc)
                persist()
                raise

            try:
                self._validate_evidence_needs(
                    envelope,
                    schema,
                    catalog,
                    current,
                    policy,
                )
                revised, changed_operation_ids = self.applicator.apply(
                    candidates=current,
                    envelope=envelope,
                    schema=schema,
                    catalog=catalog,
                    requests=requests,
                    outcomes=outcomes,
                    policy=policy,
                )
            except Agent1EvidenceLoopError:
                evidence_round.completed_at = datetime.now(UTC)
                evidence_round.status = "stopped"
                evidence_round.stop_reason = "invalid_candidate_revision"
                _stop(checkpoint, "invalid_candidate_revision")
                persist()
                break
            except Exception as exc:
                evidence_round.completed_at = datetime.now(UTC)
                evidence_round.status = "interrupted"
                evidence_round.stop_reason = _error_code(exc)
                checkpoint.status = EvidenceLoopStatus.INTERRUPTED
                checkpoint.stop_reason = _error_code(exc)
                persist()
                raise
            output_signature = artifact_signature(revised)
            interpretation = _interpretation(agent, envelope, outcomes)
            if interpretation is not None:
                checkpoint.interpretations.append(interpretation)
            decision = _decision(
                envelope,
                outcomes,
                interpretation,
                changed=bool(changed_operation_ids),
            )
            checkpoint.decisions.append(decision)
            decision_signature = _decision_signature(envelope)
            triple = stable_signature(
                {
                    "requests": [
                        evidence_request_signature(request) for request in requests
                    ],
                    "results": result_digests,
                    "decision": decision_signature,
                }
            )
            stop_reason = _guard_stop_reason(
                checkpoint,
                input_signature=input_signature,
                output_signature=output_signature,
                decision_signature=decision_signature,
                triple=triple,
                changed=bool(changed_operation_ids),
                has_needs=bool(envelope.evidence_needs),
            )
            if scope_gaps(schema, catalog, revised):
                decision.resolved = False
                if stop_reason in {
                    "issue_resolved",
                    "no_evidence_needs",
                    "no_op_revision",
                }:
                    stop_reason = "scope_coverage_unresolved"
            lineage = CandidateRevisionLineage(
                revision_id=f"agent1-candidate-revision-{round_number:02d}",
                round_number=round_number,
                input_artifact_signature=input_signature,
                output_artifact_signature=output_signature,
                supersedes_artifact_signature=input_signature,
                evidence_ids=[outcome.summary.evidence_id for outcome in outcomes],
                summary_ids=[outcome.summary.summary_id for outcome in outcomes],
                interpretation_id=(
                    interpretation.interpretation_id
                    if interpretation is not None
                    else None
                ),
                decision_id=decision.decision_id,
                operation_ids=changed_operation_ids,
                quality_gate_passed=True,
                changed=bool(changed_operation_ids),
                stop_reason=stop_reason,
            )
            checkpoint.candidate_lineage.append(lineage)
            _extend_unique(
                checkpoint.seen_decision_signatures,
                [decision_signature],
            )
            _extend_unique(checkpoint.seen_triples, [triple])
            checkpoint.artifact_signatures.append(output_signature)
            _write_artifact(round_directory / "revision_envelope.json", envelope)
            _write_artifact(round_directory / "decision.json", decision)
            _write_artifact(round_directory / "lineage.json", lineage)
            _write_artifact(round_directory / "candidate_output.json", revised)
            if interpretation is not None:
                _write_artifact(
                    round_directory / "interpretation.json",
                    interpretation,
                )
            _complete_round(
                evidence_round,
                budget,
                outcomes,
                decision=decision,
                interpretation=interpretation,
                stop_reason=stop_reason,
            )
            current = revised
            pending_needs = list(envelope.evidence_needs)
            checkpoint.pending_evidence_needs = pending_needs
            persist()
            if stop_reason is not None:
                _stop(checkpoint, stop_reason)
                persist()
                break
        else:
            _stop(checkpoint, "max_rounds_reached")
            persist()

        if checkpoint.status is EvidenceLoopStatus.RUNNING:
            checkpoint.status = EvidenceLoopStatus.COMPLETED
            checkpoint.stop_reason = checkpoint.stop_reason or "completed"
            checkpoint.updated_at = datetime.now(UTC)
            persist()
        _write_artifact(
            run_directory / "evidence" / "agent_1" / "final_candidates.json",
            current,
        )
        return Agent1EvidenceLoopResult(current, checkpoint, traces)

    @staticmethod
    def _new_requests(
        requests: list[EvidenceRequest],
        checkpoint: EvidenceLoopCheckpoint,
    ) -> list[EvidenceRequest]:
        selected = []
        selected_signatures: set[str] = set()
        for request in requests:
            signature = evidence_request_signature(request)
            if (
                signature in checkpoint.seen_request_signatures
                or signature in selected_signatures
            ):
                continue
            selected_signatures.add(signature)
            selected.append(request)
        return selected

    @staticmethod
    def _validate_evidence_needs(
        envelope: CandidateEvidenceRevisionEnvelope,
        schema: SchemaContext,
        catalog: SchemaEvidenceCatalog,
        candidates: ProcessCandidateList,
        policy: EvidencePolicy,
    ) -> None:
        if len(envelope.evidence_needs) > policy.max_requests_per_round:
            raise Agent1EvidenceLoopError("Too many Agent-1 evidence needs.")
        need_ids = [need.need_id for need in envelope.evidence_needs]
        if len(need_ids) != len(set(need_ids)):
            raise Agent1EvidenceLoopError("Agent-1 evidence need IDs must be unique.")
        candidate_tables = {
            table
            for candidate in candidates.candidates
            for table in candidate.relevant_tables
        }
        candidate_tables.update(
            table.name for table in schema.tables if occupancy(table) == "populated"
        )
        path_ids = {item.evidence_id for item in catalog.path_candidates}
        for need in envelope.evidence_needs:
            if need.stage is not EvidenceStage.AGENT_1:
                raise Agent1EvidenceLoopError(
                    "Agent-1 revisions can request only Agent-1 evidence."
                )
            if need.question_type not in SUPPORTED_PROBES:
                raise Agent1EvidenceLoopError(
                    "Agent-1 requested an unsupported deterministic probe."
                )
            if not set(need.tables) <= candidate_tables:
                raise Agent1EvidenceLoopError(
                    "Agent-1 evidence cannot silently expand candidate scope."
                )
            for table_name, columns in need.columns.items():
                if table_name not in schema.table_names or not set(columns) <= set(
                    schema.column_names(table_name)
                ):
                    raise Agent1EvidenceLoopError(
                        "Agent-1 evidence need references an unknown source column."
                    )
            if not set(need.join_path_candidate_ids) <= path_ids:
                raise Agent1EvidenceLoopError(
                    "Agent-1 evidence need references unknown path evidence."
                )

    @staticmethod
    def _persist_checkpoint(
        run_directory: Path,
        checkpoint: EvidenceLoopCheckpoint,
        budget: EvidenceBudgetTracker,
        on_checkpoint,
    ) -> None:
        checkpoint.budget_ledger = budget.snapshot()
        checkpoint.updated_at = datetime.now(UTC)
        path = run_directory / "evidence" / "agent_1" / "checkpoint.json"
        _write_artifact(path, checkpoint)
        if on_checkpoint is not None:
            on_checkpoint(checkpoint)


def artifact_signature(artifact: ArtifactModel) -> str:
    return stable_signature(artifact.model_dump(mode="python"))


def _new_checkpoint(
    policy: EvidencePolicy,
    candidates: ProcessCandidateList,
    *,
    run_id: str,
    total_run_actual_usd: float,
) -> EvidenceLoopCheckpoint:
    signature = artifact_signature(candidates)
    ledger = EvidenceBudgetTracker(policy).snapshot()
    ledger.total_run_actual_usd = max(0.0, total_run_actual_usd)
    return EvidenceLoopCheckpoint(
        loop_id=f"agent1-evidence-{run_id}",
        stage=EvidenceStage.AGENT_1,
        status=EvidenceLoopStatus.NOT_STARTED,
        policy_snapshot=policy,
        budget_ledger=ledger,
        artifact_signatures=[signature],
    )


def _validate_checkpoint(
    checkpoint: EvidenceLoopCheckpoint,
    policy: EvidencePolicy,
) -> None:
    if checkpoint.stage is not EvidenceStage.AGENT_1:
        raise Agent1EvidenceLoopError("Evidence checkpoint belongs to another stage.")
    if checkpoint.policy_snapshot != policy:
        raise Agent1EvidenceLoopError("Evidence checkpoint policy does not match.")


def _resume_candidates(
    run_directory: Path,
    checkpoint: EvidenceLoopCheckpoint,
    initial_candidates: ProcessCandidateList,
) -> ProcessCandidateList:
    if not checkpoint.candidate_lineage:
        if checkpoint.artifact_signatures != [artifact_signature(initial_candidates)]:
            raise Agent1EvidenceLoopError(
                "Initial candidates do not match the evidence checkpoint."
            )
        return initial_candidates
    lineage = checkpoint.candidate_lineage[-1]
    completed_round = next(
        (
            item
            for item in reversed(checkpoint.rounds)
            if item.round_number == lineage.round_number and item.status == "completed"
        ),
        None,
    )
    if completed_round is None:
        raise Agent1EvidenceLoopError(
            "Candidate lineage has no completed evidence round."
        )
    path = (
        run_directory
        / "evidence"
        / "agent_1"
        / _directory_for_round_record(completed_round)
        / "candidate_output.json"
    )
    if not path.is_file():
        raise Agent1EvidenceLoopError(
            "The last completed candidate revision artifact is unavailable."
        )
    resumed = ProcessCandidateList.from_json_file(path)
    if artifact_signature(resumed) != lineage.output_artifact_signature:
        raise Agent1EvidenceLoopError(
            "The persisted candidate revision does not match its lineage."
        )
    return resumed


def _prepare_deterministic_probe_resume(
    checkpoint: EvidenceLoopCheckpoint,
    *,
    fresh_child_provider_retry: bool = False,
) -> str | None:
    if not checkpoint.rounds or checkpoint.rounds[-1].status != "interrupted":
        return None
    interrupted_round = checkpoint.rounds[-1]
    invocations = [
        invocation
        for invocation in checkpoint.invocations
        if invocation.round_number == interrupted_round.round_number
    ]
    providers = [item for item in invocations if item.kind == "provider"]
    if providers:
        if not (
            fresh_child_provider_retry
            and len(providers) == 1
            and interrupted_round.stop_reason == "TimeoutError"
            and all(
                item.status == "failed"
                and item.completed_at is not None
                and item.error_code == "TimeoutError"
                for item in providers
            )
        ):
            return "provider_retry_requires_new_run"
    failed_codes = {
        invocation.error_code
        for invocation in invocations
        if invocation.kind == "probe" and invocation.error_code is not None
    }
    retryable_codes = {"query_execution_failed", "query_timeout"}
    if failed_codes and not failed_codes <= retryable_codes:
        return "unsafe_probe_resume"
    for invocation in invocations:
        if (
            invocation.kind == "probe"
            and invocation.signature in checkpoint.seen_request_signatures
        ):
            checkpoint.seen_request_signatures.remove(invocation.signature)
    return None


def _round_id(checkpoint: EvidenceLoopCheckpoint, round_number: int) -> str:
    attempt = sum(item.round_number == round_number for item in checkpoint.rounds) + 1
    suffix = "" if attempt == 1 else f"-resume-{attempt:02d}"
    return f"agent1-evidence-round-{round_number:02d}{suffix}"


def _round_directory_name(
    checkpoint: EvidenceLoopCheckpoint,
    round_number: int,
) -> str:
    attempt = sum(item.round_number == round_number for item in checkpoint.rounds)
    return (
        f"round_{round_number:02d}"
        if attempt <= 1
        else f"round_{round_number:02d}_resume_{attempt:02d}"
    )


def _directory_for_round_record(evidence_round: EvidenceRound) -> str:
    marker = "-resume-"
    if marker not in evidence_round.round_id:
        return f"round_{evidence_round.round_number:02d}"
    attempt = evidence_round.round_id.rsplit(marker, 1)[1]
    return f"round_{evidence_round.round_number:02d}_resume_{attempt}"


def compact_evidence_bundle(
    round_number: int,
    requests: list[EvidenceRequest],
    outcomes: list[EvidenceProbeOutcome],
    policy: EvidencePolicy,
    *,
    stage: EvidenceStage,
    bundle_prefix: str,
) -> CompactEvidenceBundle:
    pairs = sorted(
        zip(requests, outcomes, strict=True),
        key=lambda pair: pair[1].summary.summary_id,
    )
    selected = pairs[: policy.max_evidence_bundle_summaries]
    items = [
        EvidenceBundleItem(
            request_id=request.request_id,
            evidence_id=outcome.summary.evidence_id,
            summary_id=outcome.summary.summary_id,
            probe_type=request.probe_type,
            tables=request.tables,
            columns=request.columns,
            metrics=outcome.summary.metrics,
            bounded_samples=(
                outcome.raw_result.rows[: policy.max_evidence_bundle_samples]
                if outcome.raw_result is not None
                else []
            ),
        )
        for request, outcome in selected
    ]
    omitted = [outcome.summary.summary_id for _, outcome in pairs[len(selected) :]]
    payload = {
        "round": round_number,
        "items": items,
        "omitted": omitted,
    }
    digest = stable_signature(payload)
    return CompactEvidenceBundle(
        bundle_id=f"{bundle_prefix}-bundle-{digest.removeprefix('sha256:')[:24]}",
        stage=stage,
        round_number=round_number,
        items=items,
        omitted_summary_ids=omitted,
        selection_digest=digest,
    )


def _interpretation(
    agent: CandidateProcessAgent,
    envelope: CandidateEvidenceRevisionEnvelope,
    outcomes: list[EvidenceProbeOutcome],
) -> EvidenceInterpretation | None:
    trace = agent.last_trace
    if trace is None or not trace.llm_call_attempted:
        return None
    payload = {
        "trace": trace.started_at.isoformat(),
        "rationale": envelope.rationale,
        "plan": envelope.revision_plan.plan_id,
    }
    digest = stable_signature(payload)
    return EvidenceInterpretation(
        interpretation_id=f"interpretation-{digest.removeprefix('sha256:')[:24]}",
        evidence_ids=[outcome.summary.evidence_id for outcome in outcomes],
        summary_ids=[outcome.summary.summary_id for outcome in outcomes],
        provider=trace.provider,
        model=trace.model,
        claims=[envelope.rationale],
        uncertainties=envelope.unresolved_decisions,
        trace_id=f"trace-{digest.removeprefix('sha256:')[:24]}",
    )


def _decision(
    envelope: CandidateEvidenceRevisionEnvelope,
    outcomes: list[EvidenceProbeOutcome],
    interpretation: EvidenceInterpretation | None,
    *,
    changed: bool,
) -> EvidenceDecision:
    payload = {
        "plan": _decision_signature(envelope),
        "changed": changed,
        "needs": [need.question for need in envelope.evidence_needs],
    }
    digest = stable_signature(payload)
    return EvidenceDecision(
        decision_id=f"decision-{digest.removeprefix('sha256:')[:24]}",
        need_id=(
            envelope.evidence_needs[0].need_id
            if envelope.evidence_needs
            else "agent1-candidate-revision"
        ),
        evidence_ids=[outcome.summary.evidence_id for outcome in outcomes],
        interpretation_ids=(
            [interpretation.interpretation_id] if interpretation is not None else []
        ),
        action="revise_candidate" if changed else "continue",
        rationale=envelope.rationale,
        resolved=not envelope.evidence_needs,
    )


def _decision_signature(envelope: CandidateEvidenceRevisionEnvelope) -> str:
    return stable_signature(
        {
            "operations": [
                operation.model_dump(
                    mode="python",
                    exclude={"operation_id"},
                )
                for operation in envelope.revision_plan.operations
            ],
            "needs": [
                need.model_dump(mode="python", exclude={"need_id"})
                for need in envelope.evidence_needs
            ],
            "additional_candidates": [
                candidate.model_dump(mode="python")
                for candidate in envelope.additional_candidates
            ],
            "unresolved": envelope.unresolved_decisions,
            "rationale": envelope.rationale,
        }
    )


def _guard_stop_reason(
    checkpoint: EvidenceLoopCheckpoint,
    *,
    input_signature: str,
    output_signature: str,
    decision_signature: str,
    triple: str,
    changed: bool,
    has_needs: bool,
) -> str | None:
    if triple in checkpoint.seen_triples:
        return "repeated_request_result_decision"
    if decision_signature in checkpoint.seen_decision_signatures:
        return "repeated_decision_signature"
    if changed and output_signature in checkpoint.artifact_signatures[:-1]:
        return "artifact_oscillation"
    if output_signature == input_signature and not has_needs:
        return "no_op_revision"
    if not has_needs:
        return "issue_resolved" if changed else "no_evidence_needs"
    return None


def _complete_round(
    evidence_round: EvidenceRound,
    budget: EvidenceBudgetTracker,
    outcomes: list[EvidenceProbeOutcome],
    *,
    decision: EvidenceDecision | None = None,
    interpretation: EvidenceInterpretation | None = None,
    stop_reason: str | None = None,
) -> None:
    evidence_round.evidence_ids = [outcome.summary.evidence_id for outcome in outcomes]
    evidence_round.summary_ids = [outcome.summary.summary_id for outcome in outcomes]
    evidence_round.decision_ids = [decision.decision_id] if decision else []
    evidence_round.interpretation_ids = (
        [interpretation.interpretation_id] if interpretation else []
    )
    evidence_round.budget_ledger = budget.snapshot()
    evidence_round.stop_reason = stop_reason
    evidence_round.completed_at = datetime.now(UTC)
    evidence_round.status = "completed"


def _probe_invocation(
    request: EvidenceRequest,
    round_number: int,
    ordinal: int,
) -> EvidenceInvocationRecord:
    signature = evidence_request_signature(request)
    return EvidenceInvocationRecord(
        invocation_id=(
            f"probe-invocation-{signature.removeprefix('sha256:')[:20]}-{ordinal:02d}"
        ),
        kind="probe",
        signature=signature,
        status=EvidenceInvocationStatus.IN_FLIGHT,
        round_number=round_number,
        request_id=request.request_id,
    )


def _provider_usage(
    trace: AgentStepTrace | None,
    bundle: CompactEvidenceBundle,
) -> EvidenceResourceUsage:
    if trace is None:
        return EvidenceResourceUsage()
    attempts = max(1, trace.provider_attempt_count)
    return EvidenceResourceUsage(
        # Count only the selected evidence contribution here. Full prompt/provider
        # tokens remain authoritative in AgentStepTrace and overall run accounting.
        prompt_tokens=(
            _prompt_token_estimate(len(bundle.to_json().encode("utf-8"))) * attempts
        ),
        provider_calls=attempts,
    )


def _settle_failed_provider_invocation(
    invocation: EvidenceInvocationRecord,
    reservation_id: str,
    budget: EvidenceBudgetTracker,
    trace: AgentStepTrace | None,
    bundle: CompactEvidenceBundle,
    exc: Exception,
) -> None:
    usage = _provider_usage(trace, bundle)
    invocation.actual_usage = usage
    invocation.actual_cost_usd = _trace_cost(trace)
    try:
        budget.consume(
            reservation_id,
            usage,
            provider_actual_usd=invocation.actual_cost_usd,
        )
    except EvidenceBudgetExceeded as budget_error:
        budget.release(reservation_id)
        budget.ledger.stop_reason = _error_code(budget_error)
    invocation.status = EvidenceInvocationStatus.FAILED
    invocation.error_code = _error_code(exc)
    invocation.completed_at = datetime.now(UTC)


def _provider_worst_case_usd(
    agent: BaseAgent,
    prompt_tokens: int,
) -> float | None:
    provider = agent.llm_provider
    if _provider_name(agent) == "mock":
        return 0.0
    catalog = getattr(provider, "catalog", None)
    model_name = getattr(provider, "model", None)
    if catalog is None or not isinstance(model_name, str):
        return None
    try:
        model = catalog.require_compatible_model(model_name)
        prompt_price = Decimal(model.input_price_per_token)
        output_price = Decimal(model.output_price_per_token)
        request_price = Decimal(model.request_price or "0")
    except (AttributeError, InvalidOperation, TypeError, ValueError):
        return None
    max_tokens = int(getattr(provider, "max_tokens", 0) or 0)
    attempts = _maximum_provider_attempts(agent)
    estimate = (
        Decimal(prompt_tokens) * prompt_price
        + Decimal(max_tokens) * output_price
        + request_price
    ) * attempts
    return float(estimate)


def _maximum_provider_attempts(agent: BaseAgent) -> int:
    config = getattr(agent.llm_provider, "config", None)
    transport_retries = int(getattr(config, "max_retries", 0) or 0)
    # One initial structured response and at most one JSON-format repair.
    return 2 * (transport_retries + 1)


def _prompt_token_estimate(utf8_bytes: int) -> int:
    # Without a provider tokenizer, one token per UTF-8 byte is a deliberately
    # conservative admission bound. It may reject work early but cannot hide an
    # obvious token-budget overrun behind a language-specific average.
    return max(1, utf8_bytes)


def _trace_cost(trace: AgentStepTrace | None) -> float:
    if trace is None:
        return 0.0
    value = trace.cost_usd
    if value is None:
        value = trace.estimated_cost_usd
    return float(value or 0.0)


def _provider_name(agent: BaseAgent) -> str:
    return str(getattr(agent.llm_provider, "provider_name", "unknown"))


def _provider_model(agent: BaseAgent) -> str:
    return str(getattr(agent.llm_provider, "model", "unknown"))


def _append_unique(values: list, value: str | None) -> bool:
    if value is None or value in values:
        return False
    values.append(value)
    return True


def _extend_unique(target: list[str], values: list[str]) -> None:
    for value in values:
        if value not in target:
            target.append(value)


def _enhanced_profile_candidate(name: str, data_type: str) -> bool:
    text = f"{name} {data_type}".casefold()
    return name.casefold().endswith("_at") or any(
        token in text
        for token in (
            "date",
            "time",
            "timestamp",
            "status",
            "state",
            "type",
            "kind",
            "category",
            "json",
            "payload",
        )
    )


def _stop(checkpoint: EvidenceLoopCheckpoint, reason: str) -> None:
    checkpoint.status = EvidenceLoopStatus.STOPPED
    checkpoint.stop_reason = reason
    checkpoint.updated_at = datetime.now(UTC)


def _fail_active_invocation(
    checkpoint: EvidenceLoopCheckpoint,
    exc: Exception,
) -> None:
    for invocation in reversed(checkpoint.invocations):
        if invocation.status is EvidenceInvocationStatus.IN_FLIGHT:
            invocation.status = EvidenceInvocationStatus.FAILED
            invocation.error_code = _error_code(exc)
            invocation.completed_at = datetime.now(UTC)
            return


def _snapshot_failed_probe_execution(
    run_directory: Path,
    round_directory: Path,
    checkpoint: EvidenceLoopCheckpoint,
) -> None:
    invocation = next(
        (
            item
            for item in reversed(checkpoint.invocations)
            if item.kind == "probe" and item.status is EvidenceInvocationStatus.FAILED
        ),
        None,
    )
    if invocation is None:
        return
    source = (
        run_directory
        / "evidence"
        / "probes"
        / invocation.signature.removeprefix("sha256:")[:24]
        / "execution.json"
    )
    if source.is_file():
        execution = EvidenceProbeExecution.model_validate_json(
            source.read_text(encoding="utf-8")
        )
        if (
            execution.request_signature != invocation.signature
            or execution.status is not EvidenceProbeStatus.FAILED
        ):
            return
        invocation.actual_usage = execution.actual_usage
        atomic_write_text(
            round_directory / f"{invocation.invocation_id}-failed-execution.json",
            source.read_text(encoding="utf-8"),
        )


def _error_code(exc: Exception) -> str:
    resource = getattr(exc, "resource", None)
    if isinstance(resource, str):
        return f"budget_{resource}"
    code = getattr(exc, "code", None)
    if isinstance(code, str):
        return code
    return type(exc).__name__


def _write_artifact(path: Path, artifact: ArtifactModel) -> None:
    atomic_write_text(path, artifact.to_json() + "\n")
