import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from app.agents.base import AgentExecutionError
from app.agents.blueprint import BlueprintAgent
from app.domain.models import (
    AgentStepTrace,
    ExtractionBlueprint,
    ProcessSelection,
    SchemaContext,
    SchemaEvidenceCatalog,
)
from app.evidence.agent1_loop import (
    _error_code,
    _maximum_provider_attempts,
    _prepare_deterministic_probe_resume,
    _prompt_token_estimate,
    _provider_model,
    _provider_name,
    _provider_usage,
    _provider_worst_case_usd,
    _round_directory_name,
    _round_id,
    _settle_failed_provider_invocation,
    _snapshot_failed_probe_execution,
    _trace_cost,
    artifact_signature,
    compact_evidence_bundle,
)
from app.evidence.budget import EvidenceBudgetExceeded, EvidenceBudgetTracker
from app.evidence.models import (
    BlueprintEvidenceManifest,
    BlueprintEvidenceManifestEntry,
    BlueprintPlanningEnvelope,
    BlueprintRevisionLineage,
    EvidenceBudgetLedger,
    EvidenceBudgetRequest,
    EvidenceDecision,
    EvidenceInterpretation,
    EvidenceInvocationRecord,
    EvidenceInvocationStatus,
    EvidenceLoopCheckpoint,
    EvidenceLoopStatus,
    EvidenceNeed,
    EvidencePolicy,
    EvidenceProbeFailure,
    EvidenceProbeStatus,
    EvidenceQuestionType,
    EvidenceRequest,
    EvidenceResultShape,
    EvidenceRound,
    EvidenceStage,
    PartialBlueprintProposal,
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
from app.evidence.sql_sandbox import (
    EvidenceDatasetChangedError,
    EvidenceExecutionError,
    EvidenceSecurityError,
)
from app.llm.types import LLMProviderError
from app.workflow.storage import atomic_write_text


class Agent3EvidenceLoopError(RuntimeError):
    def __init__(self, message: str, *, code: str = "agent3_evidence_loop_error"):
        super().__init__(message)
        self.code = code


class Agent3ComponentConflictError(Agent3EvidenceLoopError):
    """All duplicate component identities, without accepting a partial inventory."""

    def __init__(self, conflicts: dict[str, str]) -> None:
        self.component_keys = tuple(sorted(conflicts))
        self.messages = tuple(conflicts[key] for key in self.component_keys)
        super().__init__("\n".join(self.messages), code="duplicate_blueprint_component")


class Agent3PlanValidationError(Agent3EvidenceLoopError):
    """A typed initial/revision plan contract failure.

    Optional evidence metadata may be rejected without discarding a complete
    executable Blueprint. Core artifact-integrity failures are never eligible
    for that fallback.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str,
        optional_evidence_contract: bool = False,
    ) -> None:
        super().__init__(message, code=code)
        self.optional_evidence_contract = optional_evidence_contract


@dataclass(frozen=True)
class Agent3EvidenceLoopResult:
    planning_envelope: BlueprintPlanningEnvelope
    executable_blueprint: ExtractionBlueprint | None
    checkpoint: EvidenceLoopCheckpoint
    traces: list[AgentStepTrace]


class Agent3EvidenceCoordinator:
    """Acquire typed evidence and preserve unaffected Blueprint components."""

    def __init__(
        self,
        *,
        profiler: EvidenceProfiler,
        probe_service: EvidenceProbeService,
    ) -> None:
        self.profiler = profiler
        self.probe_service = probe_service

    def run(
        self,
        *,
        schema: SchemaContext,
        catalog: SchemaEvidenceCatalog,
        process_selection: ProcessSelection,
        initial_plan: BlueprintPlanningEnvelope,
        agent: BlueprintAgent,
        policy: EvidencePolicy,
        run_id: str,
        dataset_id: str,
        dataset_hash: str,
        run_directory: Path,
        initial_budget_ledger: EvidenceBudgetLedger | None = None,
        prior_round_count: int = 0,
        checkpoint: EvidenceLoopCheckpoint | None = None,
        on_checkpoint=None,
        fresh_child_provider_retry: bool = False,
    ) -> Agent3EvidenceLoopResult:
        selection_signature = artifact_signature(process_selection)
        evidence_directory = run_directory / "evidence" / "agent_3"
        _write_artifact(evidence_directory / "initial_plan.json", initial_plan)
        checkpoint = checkpoint or _new_checkpoint(
            policy,
            initial_plan,
            run_id=run_id,
            initial_budget_ledger=initial_budget_ledger,
        )
        _validate_checkpoint(
            checkpoint,
            policy,
            initial_plan=initial_plan,
        )
        current = checkpoint.blueprint_planning_envelope or initial_plan
        traces: list[AgentStepTrace] = []
        budget = EvidenceBudgetTracker(policy, checkpoint.budget_ledger)
        inherited_pairs = _trusted_a1_handoff(
            run_directory,
            schema=schema,
            process_selection=process_selection,
            dataset_id=dataset_id,
            dataset_hash=dataset_hash,
        )
        inherited_outcomes = [outcome for _, outcome in inherited_pairs]
        atomic_write_text(
            evidence_directory / "prior_stage_evidence.json",
            json.dumps(
                {
                    "source": "verified_completed_agent_1_probes",
                    "dataset_id": dataset_id,
                    "dataset_hash": dataset_hash,
                    "items": [
                        {
                            "evidence_id": outcome.summary.evidence_id,
                            "summary_id": outcome.summary.summary_id,
                            "run_id": request.run_id,
                            "tables": request.tables,
                            "columns": request.columns,
                        }
                        for request, outcome in inherited_pairs
                    ],
                    "semantic_correctness": "not_established_by_acquisition",
                },
                indent=2,
            )
            + "\n",
        )

        def persist() -> None:
            checkpoint.budget_ledger = budget.snapshot()
            checkpoint.blueprint_planning_envelope = current
            from app.validation.semantic_coverage import source_coverage

            report = source_coverage(
                schema, current.partial_blueprint_proposal, process_selection
            )
            core = [
                item
                for item in report["items"]
                if item["kind"]
                in {"table", "reference", "event", "relation", "attribute"}
            ]
            unresolved = [
                item["item_id"] for item in core if item["status"] == "unresolved"
            ]
            from app.validation.activity_granularity import activity_preservation_issues

            activity_issues = activity_preservation_issues(
                schema, current.partial_blueprint_proposal
            )
            checkpoint.pending_evidence_needs = list(current.evidence_needs)
            checkpoint.investigation_summary = {
                "status": "partial"
                if unresolved or current.evidence_needs or activity_issues
                else "accounted",
                "unresolved_item_ids": unresolved,
                "excluded_item_ids": [
                    item["item_id"] for item in core if item["status"] == "excluded"
                ],
                "pending_need_ids": [need.need_id for need in current.evidence_needs],
                "awaiting_decision_item_ids": [
                    item["item_id"]
                    for item in core
                    if item["status"] == "unresolved"
                    and (
                        not item.get("rationale")
                        or item.get("needs_identity_decision")
                        or item.get("needs_focused_identity_probe")
                        or item.get("needs_association_decision")
                    )
                ],
                "phase": "checking_plan_completion"
                if _is_finalization_pass(current)
                else "interpreting_saved_evidence"
                if current.evidence_needs
                and all(
                    need.requesting_component
                    in {
                        "source_coverage_decision",
                        "source_payload_decision",
                        "source_o2o_decision",
                    }
                    for need in current.evidence_needs
                )
                else "acquiring_evidence",
                "cached_interpretation_rounds": sum(
                    bool(r.evidence_ids) and not r.request_ids
                    for r in checkpoint.rounds
                ),
                "attempted_decision_item_count": len(
                    {
                        item_id
                        for r in checkpoint.rounds
                        if not r.request_ids
                        for item_id in r.decision_item_ids
                    }
                ),
                "activity_preservation_issues": [i.code for i in activity_issues],
                "attribute_accounting": report["counts"]["attribute"],
                "payload_review_attempted_item_ids": sorted(
                    {
                        item_id
                        for r in checkpoint.rounds
                        if not r.request_ids and r.status == "completed"
                        for item_id in r.decision_item_ids
                        if item_id.startswith("attribute:")
                    }
                ),
                "payload_deferred_core_need_ids": checkpoint.investigation_summary.get(
                    "payload_deferred_core_need_ids", []
                ),
                "finalization_deferred_core_need_ids": (
                    checkpoint.investigation_summary.get(
                        "finalization_deferred_core_need_ids", []
                    )
                ),
                "association_proof_queue": checkpoint.investigation_summary.get(
                    "association_proof_queue", {}
                ),
                "o2o_accounting": report.get("o2o_inventory_summary", {}),
                "o2o_review_batches": checkpoint.investigation_summary.get(
                    "o2o_review_batches", {}
                ),
                "o2o_review_binding_signatures": (
                    checkpoint.investigation_summary.get(
                        "o2o_review_binding_signatures", {}
                    )
                ),
                "o2o_review_maximum_attempts_per_item": 2,
                "o2o_review_attempted_item_ids": sorted(
                    _o2o_review_attempted_items(checkpoint)
                ),
                "semantic_correctness": "not_established_by_source_accounting",
                "pending_rare_reference_item_ids": [
                    item["item_id"]
                    for item in core
                    if item.get("needs_focused_identity_probe")
                ],
            }
            if (
                unresolved or activity_issues
            ) and checkpoint.stop_reason == "executable_blueprint_ready":
                checkpoint.stop_reason = "executable_blueprint_ready_partial"
            checkpoint.updated_at = datetime.now(UTC)
            _write_artifact(
                run_directory / "evidence" / "agent_3" / "checkpoint.json",
                checkpoint,
            )
            if on_checkpoint is not None:
                on_checkpoint(checkpoint)

        try:
            self._validate_plan(
                initial_plan,
                expected_input_signature=selection_signature,
                previous=None,
                schema=schema,
                catalog=catalog,
                process_selection=process_selection,
                outcomes=inherited_outcomes,
                prior_evidence_ids={
                    e for r in checkpoint.rounds for e in r.evidence_ids
                },
                prior_summary_ids={s for r in checkpoint.rounds for s in r.summary_ids},
                verified_prior_pairs=_verified_checkpoint_probe_pairs(
                    checkpoint,
                    run_directory,
                    schema=schema,
                    process_selection=process_selection,
                    dataset_id=dataset_id,
                    dataset_hash=dataset_hash,
                ),
            )
        except Agent3PlanValidationError as exc:
            fallback_used = _can_preserve_executable_blueprint(initial_plan, exc)
            _write_plan_validation_failure(
                evidence_directory,
                initial_plan,
                exc,
                fallback_used=fallback_used,
            )
            if fallback_used:
                if (
                    getattr(agent, "execution_mode", None) == "llm"
                    and policy.enabled
                    and policy.adaptive_evidence_enabled
                ):
                    # A rejected optional request/citation is not a completed
                    # relation review. Keep the exact core artifact and original
                    # rejection, then let source accounting seed valid work.
                    current = _core_after_optional_contract_rejection(
                        initial_plan, schema, catalog, inherited_outcomes
                    )
                    checkpoint.artifact_signatures.append(artifact_signature(current))
                    checkpoint.blueprint_state_signatures.append(
                        _planning_state_signature(current)
                    )
                    _write_artifact(
                        evidence_directory / "optional_contract_core_resume.json",
                        current,
                    )
                else:
                    _stop(
                        checkpoint,
                        f"optional_evidence_contract_rejected:{exc.code}",
                    )
                    persist()
                    _write_final_artifacts(evidence_directory, current, checkpoint)
                    return _result(current, checkpoint, traces)
            else:
                checkpoint.status = EvidenceLoopStatus.INTERRUPTED
                checkpoint.stop_reason = f"invalid_initial_plan:{exc.code}"
                persist()
                raise

        current = _complete_source_key_references(
            current, schema, catalog, process_selection, evidence_directory
        )

        if any(
            invocation.kind == "provider"
            and invocation.status is EvidenceInvocationStatus.IN_FLIGHT
            for invocation in checkpoint.invocations
        ):
            _stop(checkpoint, "unknown_provider_outcome")
            persist()
            _write_final_artifacts(evidence_directory, current, checkpoint)
            return _result(current, checkpoint, traces)

        resume_stop = _prepare_deterministic_probe_resume(
            checkpoint, fresh_child_provider_retry=fresh_child_provider_retry
        )
        if resume_stop is not None:
            _stop(checkpoint, resume_stop)
            persist()
            _write_final_artifacts(evidence_directory, current, checkpoint)
            return _result(current, checkpoint, traces)

        provider_retry_round_number = (
            len(checkpoint.rounds) + 1 if fresh_child_provider_retry else None
        )

        seeded = self._coverage_plan(
            current,
            schema,
            catalog,
            process_selection,
            checkpoint,
            policy,
            agent,
            run_id,
            dataset_id,
            dataset_hash,
        )
        if seeded is not current:
            current = seeded
            checkpoint.artifact_signatures.append(artifact_signature(current))
            checkpoint.blueprint_state_signatures.append(
                _planning_state_signature(current)
            )
            persist()
        if not current.evidence_needs:
            _stop(
                checkpoint,
                "executable_blueprint_ready"
                if current.executable_blueprint is not None
                else "incomplete_blueprint_without_evidence_need",
            )
            persist()
            _write_final_artifacts(evidence_directory, current, checkpoint)
            return _result(current, checkpoint, traces)

        checkpoint.status = EvidenceLoopStatus.RUNNING
        persist()
        max_rounds = min(
            policy.max_rounds_per_stage,
            max(0, policy.max_rounds_per_run - prior_round_count),
        )
        start_round = len(checkpoint.rounds) + 1
        for round_number in range(start_round, max_rounds + 1):
            current, finalization_schedule = _reserve_final_blueprint_finalization(
                current,
                round_number=round_number,
                maximum_rounds=max_rounds,
            )
            if finalization_schedule is not None:
                checkpoint.investigation_summary[
                    "finalization_deferred_core_need_ids"
                ] = finalization_schedule["deferred_core_need_ids"]
                atomic_write_text(
                    evidence_directory
                    / _round_directory_name(checkpoint, round_number)
                    / "finalization_scheduler.json",
                    json.dumps(finalization_schedule, indent=2) + "\n",
                )
                persist()
            current, payload_schedule = _reserve_final_payload_review(
                current,
                schema,
                process_selection,
                checkpoint,
                round_number=round_number,
                maximum_rounds=max_rounds,
            )
            if payload_schedule is not None:
                checkpoint.investigation_summary["payload_deferred_core_need_ids"] = (
                    payload_schedule["deferred_core_need_ids"]
                )
                atomic_write_text(
                    evidence_directory
                    / _round_directory_name(checkpoint, round_number)
                    / "payload_scheduler.json",
                    json.dumps(payload_schedule, indent=2) + "\n",
                )
                persist()
            cached_pairs = []
            finalization_pass = _is_finalization_pass(current)
            payload_pass = _is_payload_review_pass(current)
            o2o_pass = _is_o2o_review_pass(current)
            try:
                plans = [
                    self.profiler.plan_tier2(
                        need=need,
                        catalog=catalog,
                        run_id=run_id,
                        dataset_id=dataset_id,
                        dataset_hash=dataset_hash,
                        policy=policy,
                    )
                    for need in current.evidence_needs[: policy.max_requests_per_round]
                    if need.requesting_component
                    not in {
                        "blueprint_finalization",
                        "source_payload_decision",
                        "source_o2o_decision",
                    }
                ]
            except EvidenceProfilingError:
                _stop(checkpoint, "no_permitted_probe")
                persist()
                break
            requests = _new_requests(
                [request for plan in plans for request in plan.requests],
                checkpoint,
            )[: policy.max_requests_per_round]
            from app.evidence.association_proofs import supplement_association_proofs

            proof_plans, proof_needs, proof_schedule = supplement_association_proofs(
                schema=schema,
                selection=process_selection,
                proposal=current.partial_blueprint_proposal,
                profiler=self.profiler,
                catalog=catalog,
                policy=policy,
                checkpoint=checkpoint,
                budget=budget,
                ordinary_requests=requests,
                run_id=run_id,
                dataset_id=dataset_id,
                dataset_hash=dataset_hash,
            )
            plans.extend(proof_plans)
            supplemental_request_ids = {
                request.request_id for plan in proof_plans for request in plan.requests
            }
            requests.extend(
                request for plan in proof_plans for request in plan.requests
            )
            checkpoint.investigation_summary["association_proof_queue"] = proof_schedule
            atomic_write_text(
                evidence_directory
                / _round_directory_name(checkpoint, round_number)
                / "association_proof_queue.json",
                json.dumps(proof_schedule, indent=2) + "\n",
            )
            if not requests:
                cached_pairs = _cached_decision_evidence(
                    current,
                    checkpoint,
                    run_directory,
                    schema,
                    dataset_id,
                    dataset_hash,
                    policy,
                )
                if (
                    not cached_pairs
                    and not finalization_pass
                    and not payload_pass
                    and not o2o_pass
                ):
                    _stop(checkpoint, "identical_request_signature")
                    persist()
                    break

            evidence_round = EvidenceRound(
                round_id=_round_id(checkpoint, round_number).replace(
                    "agent1-",
                    "agent3-",
                    1,
                ),
                stage=EvidenceStage.AGENT_3,
                round_number=round_number,
                status="executing",
                need_ids=[
                    need.need_id for need in [*current.evidence_needs, *proof_needs]
                ],
                decision_item_ids=list(
                    dict.fromkeys(
                        item_id
                        for need in current.evidence_needs
                        for item_id in need.decision_item_ids
                    )
                )[:24],
                request_ids=[request.request_id for request in requests],
                policy_snapshot=policy,
                budget_ledger=budget.snapshot(),
            )
            review_batches = checkpoint.investigation_summary.setdefault(
                "o2o_review_batches", {}
            )
            for need in current.evidence_needs:
                if need.requesting_component == "source_o2o_decision":
                    review_batches[need.need_id] = list(need.decision_item_ids)
            _record_o2o_review_bindings(
                schema,
                current.partial_blueprint_proposal,
                process_selection,
                checkpoint,
                current.evidence_needs,
            )
            checkpoint.rounds.append(evidence_round)
            round_directory = evidence_directory / _round_directory_name(
                checkpoint,
                round_number,
            )
            for plan in plans:
                _write_artifact(round_directory / f"{plan.plan_id}.json", plan)
            atomic_write_text(
                round_directory / "evidence_needs.json",
                json.dumps(
                    {
                        "needs": [
                            need.model_dump(mode="json")
                            for need in [*current.evidence_needs, *proof_needs]
                        ]
                    },
                    indent=2,
                )
                + "\n",
            )
            persist()

            outcomes: list[EvidenceProbeOutcome] = [o for _, o in cached_pairs]
            successful_requests: list[EvidenceRequest] = [r for r, _ in cached_pairs]
            probe_failures: list[EvidenceProbeFailure] = []
            try:
                for request in requests:
                    signature = evidence_request_signature(request)
                    checkpoint.seen_request_signatures.append(signature)
                    invocation = _probe_invocation(
                        request,
                        round_number,
                        ordinal=(
                            sum(
                                item.kind == "probe" and item.signature == signature
                                for item in checkpoint.invocations
                            )
                            + 1
                        ),
                    )
                    checkpoint.invocations.append(invocation)
                    persist()
                    try:
                        outcome = self.probe_service.execute(
                            request,
                            schema=schema,
                            policy=policy,
                            budget=budget,
                            run_directory=run_directory,
                        )
                    except (
                        EvidenceProbeCompilerError,
                        EvidenceExecutionError,
                        EvidenceSecurityError,
                    ) as exc:
                        supplemental = request.request_id in supplemental_request_ids
                        if isinstance(exc, EvidenceDatasetChangedError):
                            raise  # A source change must abort the entire round.
                        if isinstance(exc, EvidenceExecutionError) and not (
                            is_recoverable_probe_failure(exc)
                        ):
                            raise  # Unknown failures cannot become optional feedback.
                        if isinstance(exc, EvidenceSecurityError) and (
                            not supplemental
                            or exc.code
                            not in {
                                "ast_complexity_exceeded",
                                "cte_limit_exceeded",
                                "join_limit_exceeded",
                                "subquery_depth_exceeded",
                            }
                        ):
                            raise  # Permissions and SQL safety gates remain fatal.
                        if (
                            not supplemental
                            and current.executable_blueprint is not None
                        ):
                            raise  # Preserve the optional executable fallback.
                        _fail_active_invocation(checkpoint, exc)
                        _snapshot_failed_probe_execution(
                            run_directory, round_directory, checkpoint
                        )
                        probe_failures.append(
                            EvidenceProbeFailure(
                                request_id=request.request_id,
                                need_id=request.need_id,
                                code=exc.code,
                                message=str(exc),
                            )
                        )
                        if supplemental:
                            proof_schedule["status"] = "proof_failed"
                            proof_schedule["failed_request_count"] = (
                                proof_schedule.get("failed_request_count", 0) + 1
                            )
                            for entry in proof_schedule["obligations"]:
                                if entry.get("request_id") == request.request_id:
                                    entry["status"] = "probe_failed"
                                    entry["error_code"] = exc.code
                                    entry["unmet_reason"] = (
                                        "Supplemental proof failed; association "
                                        "remains uncertified. Ordinary work continues."
                                    )
                            atomic_write_text(
                                round_directory / "association_proof_queue.json",
                                json.dumps(proof_schedule, indent=2) + "\n",
                            )
                        persist()
                        continue
                    invocation.evidence_id = outcome.summary.evidence_id
                    invocation.actual_usage = outcome.execution.actual_usage
                    invocation.completed_at = datetime.now(UTC)
                    invocation.status = EvidenceInvocationStatus.COMPLETED
                    outcomes.append(outcome)
                    successful_requests.append(request)
                    persist()
            except EvidenceBudgetExceeded as exc:
                _finish_round(
                    evidence_round,
                    budget,
                    outcomes,
                    status="stopped",
                    stop_reason=_error_code(exc),
                )
                _fail_active_invocation(checkpoint, exc)
                _stop(checkpoint, _error_code(exc))
                persist()
                break
            except (EvidenceExecutionError, EvidenceProbeCompilerError) as exc:
                stop_reason = _error_code(exc)
                fallback_used = current.executable_blueprint is not None and (
                    isinstance(exc, EvidenceProbeCompilerError)
                    or is_recoverable_probe_failure(exc)
                )
                _finish_round(
                    evidence_round,
                    budget,
                    outcomes,
                    status="stopped" if fallback_used else "interrupted",
                    stop_reason=stop_reason,
                )
                _fail_active_invocation(checkpoint, exc)
                _snapshot_failed_probe_execution(
                    run_directory, round_directory, checkpoint
                )
                if fallback_used:
                    _stop(checkpoint, f"optional_probe_failed:{stop_reason}")
                    persist()
                    break
                checkpoint.status = EvidenceLoopStatus.INTERRUPTED
                checkpoint.stop_reason = stop_reason
                persist()
                raise
            except Exception as exc:
                _finish_round(
                    evidence_round,
                    budget,
                    outcomes,
                    status="interrupted",
                    stop_reason=_error_code(exc),
                )
                _fail_active_invocation(checkpoint, exc)
                checkpoint.status = EvidenceLoopStatus.INTERRUPTED
                checkpoint.stop_reason = _error_code(exc)
                persist()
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
                for request, outcome in zip(successful_requests, outcomes, strict=True)
            ]
            ordinary_result_digests = [
                digest
                for request, digest in zip(
                    successful_requests, result_digests, strict=True
                )
                if request.request_id not in supplemental_request_ids
            ]
            ordinary_failures = [
                item
                for item in probe_failures
                if item.request_id not in supplemental_request_ids
            ]
            # Save controller statistics even when ordinary progress has stopped.
            # They never enter the provider bundle or its admission estimate.
            controller_pairs = [
                (request, outcome)
                for request, outcome in zip(successful_requests, outcomes, strict=True)
                if request.request_id in supplemental_request_ids
            ]
            if controller_pairs:
                _write_artifact(
                    round_directory / "controller_evidence_bundle.json",
                    compact_evidence_bundle(
                        round_number,
                        [request for request, _ in controller_pairs],
                        [outcome for _, outcome in controller_pairs],
                        policy,
                        stage=EvidenceStage.AGENT_3,
                        bundle_prefix="agent3-controller",
                    ),
                )
            if (
                not cached_pairs
                and round_number != provider_retry_round_number
                and not ordinary_failures
                and ordinary_result_digests
                and all(
                    digest in checkpoint.seen_result_digests
                    for digest in ordinary_result_digests
                )
            ):
                _extend_unique(checkpoint.seen_result_digests, result_digests)
                _finish_round(
                    evidence_round,
                    budget,
                    outcomes,
                    status="completed",
                    stop_reason="no_new_evidence",
                )
                _stop(checkpoint, "no_new_evidence")
                persist()
                break
            _extend_unique(checkpoint.seen_result_digests, result_digests)
            ordinary_pairs = [
                (request, outcome)
                for request, outcome in zip(successful_requests, outcomes, strict=True)
                if request.request_id not in supplemental_request_ids
            ]
            if finalization_pass and not cached_pairs:
                bundle_prefix = "agent3-finalization"
            elif cached_pairs or payload_pass or o2o_pass:
                bundle_prefix = "agent3-decision"
            else:
                bundle_prefix = "agent3"
            bundle = compact_evidence_bundle(
                round_number,
                [request for request, _ in ordinary_pairs],
                [outcome for _, outcome in ordinary_pairs],
                policy,
                stage=EvidenceStage.AGENT_3,
                bundle_prefix=bundle_prefix,
            )
            if ordinary_failures:
                # Contract errors are feedback, never fabricated database evidence.
                # The normal revision path retains provider/round budgets and
                # rejects repeated identical requests.
                digest = stable_signature(
                    {
                        "evidence_digest": bundle.selection_digest,
                        "probe_failures": [
                            item.model_dump(mode="json") for item in ordinary_failures
                        ],
                    }
                )
                bundle = bundle.model_copy(
                    update={
                        "probe_failures": ordinary_failures,
                        "selection_digest": digest,
                    }
                )
            # Also expose the real remaining budget after a blocking query. The
            # optional-only finalization scheduler cannot cover that path.
            remaining_rounds = max_rounds - round_number
            digest = stable_signature({
                "evidence_digest": bundle.selection_digest,
                "remaining_evidence_rounds": remaining_rounds,
            })
            bundle = bundle.model_copy(update={
                "remaining_evidence_rounds": remaining_rounds,
                "selection_digest": digest,
                "bundle_id": (
                    f"{bundle_prefix}-bundle-{digest.removeprefix('sha256:')[:24]}"
                ),
            })
            _write_artifact(round_directory / "evidence_bundle.json", bundle)
            input_signature = artifact_signature(current)
            provider_invocation: EvidenceInvocationRecord | None = None
            reservation_id: str | None = None
            if agent.execution_mode == "llm":
                try:
                    prompt_bytes = agent.evidence_revision_prompt_upper_bound(
                        current,
                        bundle,
                        schema,
                        catalog,
                        process_selection,
                        input_artifact_signature=input_signature,
                        round_number=round_number,
                    )
                    prompt_estimate = _prompt_token_estimate(prompt_bytes)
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
                    evidence_tokens = _prompt_token_estimate(
                        len(bundle.to_json().encode("utf-8"))
                    )
                    provider_signature = stable_signature(
                        {
                            "stage": "agent_3_evidence_revision",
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
                            prompt_tokens=evidence_tokens * provider_calls,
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
                    _finish_round(
                        evidence_round,
                        budget,
                        outcomes,
                        status="stopped",
                        stop_reason=_error_code(exc),
                    )
                    _stop(checkpoint, _error_code(exc))
                    persist()
                    break

            try:
                revised = agent.revise_evidence_plan(
                    current,
                    bundle,
                    schema,
                    catalog,
                    process_selection,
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
                    provider_invocation.actual_usage = usage
                    provider_invocation.actual_cost_usd = _trace_cost(trace)
                    provider_invocation.completed_at = datetime.now(UTC)
                    provider_invocation.status = EvidenceInvocationStatus.COMPLETED
                    persist()
            except (AgentExecutionError, LLMProviderError) as exc:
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
                provider_failure = isinstance(exc, LLMProviderError)
                fallback_used = current.executable_blueprint is not None
                recoverable_stop = not provider_failure or fallback_used
                failure_code = exc.category if provider_failure else _error_code(exc)
                stop_reason = (
                    f"optional_revision_provider_failed:{failure_code}"
                    if provider_failure and fallback_used
                    else "invalid_blueprint_revision"
                )
                _finish_round(
                    evidence_round,
                    budget,
                    outcomes,
                    status="stopped" if recoverable_stop else "interrupted",
                    stop_reason=stop_reason,
                )
                if provider_failure and not fallback_used:
                    checkpoint.status = EvidenceLoopStatus.INTERRUPTED
                    checkpoint.stop_reason = _error_code(exc)
                    persist()
                    raise
                _stop(checkpoint, stop_reason)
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
                _finish_round(
                    evidence_round,
                    budget,
                    outcomes,
                    status="interrupted",
                    stop_reason=_error_code(exc),
                )
                checkpoint.status = EvidenceLoopStatus.INTERRUPTED
                checkpoint.stop_reason = _error_code(exc)
                persist()
                raise

            try:
                revised, verified_citation_outcomes, completion_audit = (
                    _complete_verified_summary_links(
                        revised,
                        run_directory,
                        previous=current,
                        schema=schema,
                        process_selection=process_selection,
                        dataset_id=dataset_id,
                        dataset_hash=dataset_hash,
                    )
                )
                atomic_write_text(
                    round_directory / "provenance_completion.json",
                    json.dumps(completion_audit, indent=2) + "\n",
                )
                self._validate_plan(
                    revised,
                    expected_input_signature=input_signature,
                    previous=current,
                    schema=schema,
                    catalog=catalog,
                    process_selection=process_selection,
                    outcomes=[
                        *inherited_outcomes,
                        *outcomes,
                        *verified_citation_outcomes,
                    ],
                    prior_evidence_ids={
                        evidence_id
                        for item in checkpoint.rounds
                        for evidence_id in item.evidence_ids
                    },
                    prior_summary_ids={
                        summary_id
                        for item in checkpoint.rounds
                        for summary_id in item.summary_ids
                    },
                    verified_prior_pairs=_verified_checkpoint_probe_pairs(
                        checkpoint,
                        run_directory,
                        schema=schema,
                        process_selection=process_selection,
                        dataset_id=dataset_id,
                        dataset_hash=dataset_hash,
                    ),
                )
            except Agent3EvidenceLoopError as exc:
                atomic_write_text(
                    round_directory / "revision_validation.json",
                    json.dumps(
                        {"accepted": False, "code": exc.code, "message": str(exc)},
                        indent=2,
                    )
                    + "\n",
                )
                _finish_round(
                    evidence_round,
                    budget,
                    outcomes,
                    status="stopped",
                    stop_reason="invalid_blueprint_revision",
                )
                _stop(checkpoint, "invalid_blueprint_revision")
                persist()
                break

            revised = _complete_source_key_references(
                revised,
                schema,
                catalog,
                process_selection,
                round_directory,
                previous=current,
            )
            interpretation = _interpretation(agent, revised, outcomes)
            # A reserved last-round decision cannot be followed by automatic
            # optional re-probing. Only an explicitly finalized, fully validated
            # response with no pending need can finish; refusals still stay open.
            if not (
                (finalization_schedule is not None or round_number == max_rounds)
                and revised.executable_blueprint is not None
                and not revised.evidence_needs
            ):
                revised = self._coverage_plan(
                    revised,
                    schema,
                    catalog,
                    process_selection,
                    checkpoint,
                    policy,
                    agent,
                    run_id,
                    dataset_id,
                    dataset_hash,
                )
            if interpretation is not None:
                checkpoint.interpretations.append(interpretation)
            decision = _decision(
                revised,
                interpretation,
                triggering_need_id=(
                    evidence_round.need_ids[0]
                    if evidence_round.need_ids
                    else "agent3-blueprint-finalization"
                ),
            )
            checkpoint.decisions.append(decision)
            output_signature = artifact_signature(revised)
            state_signature = _planning_state_signature(revised)
            decision_signature = stable_signature(
                revised.model_dump(
                    mode="python",
                    exclude={"plan_id", "input_artifact_signature"},
                )
            )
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
                state_signature=state_signature,
                decision_signature=decision_signature,
                triple=triple,
                revised=revised,
            )
            lineage = BlueprintRevisionLineage(
                revision_id=f"agent3-blueprint-revision-{round_number:02d}",
                round_number=round_number,
                input_artifact_signature=input_signature,
                output_artifact_signature=output_signature,
                evidence_ids=list(revised.evidence_ids),
                summary_ids=list(revised.summary_ids),
                interpretation_id=(
                    interpretation.interpretation_id
                    if interpretation is not None
                    else None
                ),
                decision_id=decision.decision_id,
                revised_component_keys=revised.revised_component_keys,
                preserved_component_keys=revised.preserved_component_keys,
                executable=revised.executable_blueprint is not None,
                stop_reason=stop_reason,
            )
            checkpoint.blueprint_lineage.append(lineage)
            _extend_unique(
                checkpoint.seen_decision_signatures,
                [decision_signature],
            )
            _extend_unique(checkpoint.seen_triples, [triple])
            checkpoint.artifact_signatures.append(output_signature)
            checkpoint.blueprint_state_signatures.append(state_signature)
            checkpoint.blueprint_evidence_manifest = _update_manifest(
                checkpoint.blueprint_evidence_manifest,
                revised,
                interpretation,
                decision,
            )
            _write_artifact(round_directory / "planning_envelope.json", revised)
            _write_artifact(round_directory / "decision.json", decision)
            _write_artifact(round_directory / "lineage.json", lineage)
            if interpretation is not None:
                _write_artifact(
                    round_directory / "interpretation.json",
                    interpretation,
                )
            _finish_round(
                evidence_round,
                budget,
                outcomes,
                status="completed",
                stop_reason=stop_reason,
                decision=decision,
                interpretation=interpretation,
            )
            current = revised
            persist()
            if stop_reason is not None:
                _stop(checkpoint, stop_reason)
                persist()
                break
        else:
            _stop(checkpoint, "max_rounds_reached")
            persist()

        if checkpoint.status is EvidenceLoopStatus.RUNNING:
            _stop(checkpoint, "completed")
            persist()
        _write_final_artifacts(evidence_directory, current, checkpoint)
        return _result(current, checkpoint, traces)

    def _coverage_plan(
        self,
        plan,
        schema,
        catalog,
        selection,
        checkpoint,
        policy,
        agent,
        run_id,
        dataset_id,
        dataset_hash,
    ):
        # Provider-free agents cannot interpret new semantic observations. Respect
        # explicit pending needs first; only fill a premature finalization gap.
        if getattr(agent, "execution_mode", None) != "llm":
            return plan
        if not policy.enabled or not policy.adaptive_evidence_enabled:
            return plan
        # An unresolved annotation is not a completed identity decision.
        # Reuse a completed JSON profile before optional relation breadth; this
        # schedules interpretation only when every probe signature is already seen.
        if not any(need.blocking for need in plan.evidence_needs):
            from app.validation.activity_granularity import activity_preservation_issues
            from app.validation.semantic_coverage import source_coverage

            if not any(
                issue.blocking
                for issue in activity_preservation_issues(
                    schema, plan.partial_blueprint_proposal
                )
            ):
                identity_reviews = _cached_reference_identity_reviews(
                    source_coverage(schema, plan.partial_blueprint_proposal, selection),
                    schema,
                    checkpoint,
                    self.profiler,
                    catalog,
                    policy,
                    run_id=run_id,
                    dataset_id=dataset_id,
                    dataset_hash=dataset_hash,
                )
                if identity_reviews:
                    return plan.model_copy(update={"evidence_needs": identity_reviews})
        # Repeating an already attempted question must not starve other sources.
        for need in plan.evidence_needs:
            if need.requesting_component in {
                "source_payload_decision",
                "source_o2o_decision",
            }:
                continue  # Controller review uses inspected evidence, never new SQL.
            requests = self.profiler.plan_tier2(
                need=need,
                catalog=catalog,
                run_id=run_id,
                dataset_id=dataset_id,
                dataset_hash=dataset_hash,
                policy=policy,
            ).requests
            if any(
                evidence_request_signature(r) not in checkpoint.seen_request_signatures
                for r in requests
            ):
                mixed = _piggyback_o2o_needs(
                    plan.evidence_needs,
                    schema,
                    plan.partial_blueprint_proposal,
                    selection,
                    checkpoint,
                    maximum_needs=min(3, policy.max_requests_per_round),
                )
                return (
                    plan
                    if mixed == plan.evidence_needs
                    else plan.model_copy(update={"evidence_needs": mixed})
                )
        from app.validation.coverage_evidence import coverage_evidence_needs
        from app.validation.semantic_coverage import coverage_issues, source_coverage

        # An exclusion of a sampled reference family still needs investigation.
        # After its column has been probed, the justified exclusion is respected.
        investigation_proposal = plan.partial_blueprint_proposal.model_copy(
            update={
                "coverage_decisions": [
                    d
                    for d in plan.partial_blueprint_proposal.coverage_decisions
                    if not (
                        d.item_id.startswith("reference:")
                        and d.disposition == "excluded"
                        and d.basis != "insufficient_identity_evidence"
                    )
                ]
            }
        )
        report = source_coverage(schema, investigation_proposal, selection)
        # Presentation truncation must never truncate the controller's work queue.
        issues = coverage_issues(report, item_limit=None)
        # Opaque attributes alone need not restart an otherwise accounted mapping.
        issues = [
            i
            for code in (
                "semantic_reference_unaccounted",
                "semantic_relation_unaccounted",
                "semantic_table_unaccounted",
                "semantic_event_unaccounted",
            )
            for i in issues
            if i.code == code
        ]
        from app.validation.activity_granularity import activity_preservation_issues

        issues.extend(
            activity_preservation_issues(
                schema,
                plan.partial_blueprint_proposal,
            )
        )
        # Repair structural failures before optional source interpretation, even
        # when the required source probe is already present or needs no SQL.
        issues.sort(key=lambda issue: not issue.blocking)
        # Exhausting a request signature does not discharge an authored
        # blocking obligation. Keep it as saved-evidence/diagnostic work until
        # an explicit revised plan resolves it; never replace it with optional
        # review or nonblocking finalization merely because no new SQL is due.
        selected = [
            need.model_copy(
                update={
                    "requesting_component": "source_coverage_decision",
                    "decision_to_support": (
                        "Resolve this still-blocking authored need using saved "
                        "source evidence or its failed-probe diagnostic. A "
                        "consumed request signature is not a satisfied proof. "
                        "Retain the obligation or propose a different permitted "
                        "check; do not finalize solely to obtain an export."
                    ),
                }
            )
            for need in plan.evidence_needs
            if need.blocking
        ][: min(3, policy.max_requests_per_round)]
        local = set()
        for issue in issues:
            if len(selected) >= min(3, policy.max_requests_per_round):
                break
            for need in coverage_evidence_needs(
                issue, schema, stage=EvidenceStage.AGENT_3
            ):
                candidate = self.profiler.plan_tier2(
                    need=need,
                    catalog=catalog,
                    run_id=run_id,
                    dataset_id=dataset_id,
                    dataset_hash=dataset_hash,
                    policy=policy,
                )
                signatures = {evidence_request_signature(r) for r in candidate.requests}
                if signatures <= set(checkpoint.seen_request_signatures) | local:
                    if not need.blocking:
                        continue
                    need = need.model_copy(
                        update={
                            "requesting_component": "source_coverage_decision",
                            "decision_to_support": (
                                "Resolve the blocking validation finding using "
                                "the inspected source and any saved evidence. "
                                "Retain the failed structural obligation until "
                                "it is corrected; do not repeat its probe."
                            ),
                        }
                    )
                existing_index = next(
                    (
                        index
                        for index, existing in enumerate(selected)
                        if existing.need_id == need.need_id
                    ),
                    None,
                )
                if existing_index is None:
                    selected.append(need)
                else:
                    existing = selected[existing_index]
                    selected[existing_index] = existing.model_copy(
                        update={
                            "decision_item_ids": list(
                                dict.fromkeys(
                                    [
                                        *existing.decision_item_ids,
                                        *need.decision_item_ids,
                                    ]
                                )
                            ),
                            "triggering_issue_ids": list(
                                dict.fromkeys(
                                    [
                                        *existing.triggering_issue_ids,
                                        *need.triggering_issue_ids,
                                    ]
                                )
                            ),
                            "blocking": existing.blocking or need.blocking,
                        }
                    )
                local.update(signatures)
                if len(selected) >= min(3, policy.max_requests_per_round):
                    break
            if len(selected) >= min(3, policy.max_requests_per_round):
                break
        if selected:
            selected = _piggyback_o2o_needs(
                selected,
                schema,
                plan.partial_blueprint_proposal,
                selection,
                checkpoint,
                maximum_needs=min(3, policy.max_requests_per_round),
                automatic=True,
            )
        if not selected:
            # Profile missing identity/endpoint evidence first. The independent
            # inventory is already in every provider payload, and every observed
            # pair also gets one explicit decision before optional payload work
            # or finalization. This review adds no query or extra budget.
            relation_reviews = _o2o_review_needs(
                schema, plan.partial_blueprint_proposal, selection, checkpoint
            )[:1]
            if relation_reviews:
                if plan.evidence_needs == relation_reviews:
                    return plan
                return plan.model_copy(update={"evidence_needs": relation_reviews})
            # A completed profile is an observation, not an extraction decision.
            # Reuse its verified evidence once for every still-unconsidered item.
            # Explicit unresolved decisions remain partial but need not trigger
            # repeated paid interpretations of the same observations.
            decided = {
                d.item_id for d in plan.partial_blueprint_proposal.coverage_decisions
            }
            decided.difference_update(
                item["item_id"]
                for item in report["items"]
                if item.get("needs_identity_decision")
                or item.get("needs_association_decision")
            )
            # Completed no-query item reviews are bounded interpretation,
            # unlike a broad JSON acquisition that never supplied its recipe.
            # A still-unresolved decision remains in the full source ledger.
            decided.update(_reviewed_reference_identity_items(checkpoint))
            local.clear()
            cached_candidates = []
            item_attempts = {}
            for evidence_round in checkpoint.rounds:
                if not evidence_round.request_ids:
                    for item_id in evidence_round.decision_item_ids:
                        item_attempts[item_id] = item_attempts.get(item_id, 0) + 1
            for issue in issues:
                observed = issue.observed if isinstance(issue.observed, dict) else {}
                pending = [
                    item
                    for item in observed.get("items", [])
                    if item["item_id"] not in decided
                ]
                if not pending:
                    continue
                decision_issue = issue.model_copy(
                    update={"observed": {**observed, "items": pending}}
                )
                for need in coverage_evidence_needs(
                    decision_issue,
                    schema,
                    stage=EvidenceStage.AGENT_3,
                    item_attempts=item_attempts,
                ):
                    if need.need_id in local:
                        continue
                    local.add(need.need_id)
                    cached_candidates.append(
                        need.model_copy(
                            update={
                                "requesting_component": "source_coverage_decision",
                                "decision_to_support": (
                                    "Interpret saved evidence: add grounded mappings "
                                    "and E2O/O2O links, or record an "
                                    "evidence-backed decision for each listed item. "
                                    "Do not repeat its probe."
                                ),
                            }
                        )
                    )
            # Rotate source groups after each interpretation, including a
            # partial or no-change response. One difficult group must not
            # prevent another observed source from receiving a decision.
            attempts = {}
            for evidence_round in checkpoint.rounds:
                if not evidence_round.request_ids:
                    for need_id in evidence_round.need_ids:
                        attempts[need_id] = attempts.get(need_id, 0) + 1
            cached_candidates.extend(
                _payload_review_needs(
                    report, plan.partial_blueprint_proposal, checkpoint
                )
            )
            cached_candidates.sort(
                key=lambda n: (
                    attempts.get(n.need_id, 0),
                    n.requesting_component == "source_payload_decision",
                )
            )
            if cached_candidates:
                payload_first = (
                    cached_candidates[0].requesting_component
                    == "source_payload_decision"
                )
                selected = [
                    need
                    for need in cached_candidates
                    if (need.requesting_component == "source_payload_decision")
                    == payload_first
                ][: min(3, policy.max_requests_per_round)]
        if not selected:
            selected = _payload_review_needs(
                report, plan.partial_blueprint_proposal, checkpoint
            )[: min(3, policy.max_requests_per_round)]
        if not selected:
            cleaned = plan.model_copy(update={"evidence_needs": []})
            if cleaned.executable_blueprint is not None:
                return cleaned
            # A syntactically complete draft is not executable until the model
            # explicitly finalizes it. Ask for that decision once per unchanged
            # artifact rather than ending because no typed probe was supplied.
            # This is control feedback, never a new database observation.
            identifier = (
                "plan-completion-"
                + artifact_signature(cleaned.partial_blueprint_proposal).removeprefix(
                    "sha256:"
                )[:24]
            )
            if any(identifier in r.need_ids for r in checkpoint.rounds):
                return cleaned
            return cleaned.model_copy(
                update={
                    "evidence_needs": [
                        EvidenceNeed(
                            need_id=identifier,
                            stage=EvidenceStage.AGENT_3,
                            requesting_component="blueprint_finalization",
                            question_type=EvidenceQuestionType.REPRESENTATIVE_VALUES,
                            question=(
                                "The draft is not finalized and has no typed evidence "
                                "need. Can its supported extraction be finalized, or "
                                "what concrete permitted probe is still required?"
                            ),
                            rationale=(
                                "Unresolved optional interpretations must remain "
                                "visible; they are not by themselves a database "
                                "question or a reason to invent unsupported facts."
                            ),
                            decision_to_support=(
                                "Explicitly finalize the supported draft or supply "
                                "a typed evidence need. Retain uncertainties and "
                                "do not add guessed mappings to obtain an export."
                            ),
                            tables=list(selection.selected_candidate.relevant_tables),
                            expected_result_shape=EvidenceResultShape.ROWS,
                            blocking=False,
                        )
                    ]
                }
            )
        selected = _bounded_decision_batch(selected)
        selected = [
            need.model_copy(
                update={
                    "columns": {
                        table: [
                            column
                            for column in columns
                            if f"attribute:{table}.{column}" in need.decision_item_ids
                        ]
                        for table, columns in need.columns.items()
                    }
                }
            )
            if need.requesting_component == "source_payload_decision"
            else need
            for need in selected
        ]
        updates = {"evidence_needs": selected}
        if any(need.blocking for need in selected):
            # Keep the complete draft, but a controller-discovered activity
            # finding cannot coexist with an executable planning declaration.
            updates["executable_blueprint"] = None
        return plan.model_copy(update=updates)

    @staticmethod
    def _validate_plan(
        plan: BlueprintPlanningEnvelope,
        *,
        expected_input_signature: str,
        previous: BlueprintPlanningEnvelope | None,
        schema: SchemaContext,
        catalog: SchemaEvidenceCatalog,
        process_selection: ProcessSelection,
        outcomes: list[EvidenceProbeOutcome],
        prior_evidence_ids: set[str] | None = None,
        prior_summary_ids: set[str] | None = None,
        verified_prior_pairs: list[tuple[EvidenceRequest, EvidenceProbeOutcome]]
        | None = None,
    ) -> None:
        if plan.input_artifact_signature != expected_input_signature:
            raise Agent3PlanValidationError(
                "Blueprint plan does not target the current artifact.",
                code="input_artifact_signature_mismatch",
            )
        target = process_selection.selected_candidate.name
        if plan.partial_blueprint_proposal.target_process != target:
            raise Agent3PlanValidationError(
                "Blueprint plan changed the selected process.",
                code="selected_process_changed",
            )
        from app.validation.explicit_o2o import validate_explicit_relation_scope

        try:
            validate_explicit_relation_scope(
                plan.partial_blueprint_proposal, process_selection
            )
        except ValueError as exc:
            raise Agent3PlanValidationError(
                str(exc), code="selected_scope_expanded"
            ) from exc
        if previous is not None:
            from app.validation.blueprint_repair import validate_component_scope

            try:
                validate_component_scope(
                    plan.partial_blueprint_proposal, process_selection
                )
            except ValueError as exc:
                raise Agent3PlanValidationError(
                    str(exc), code="selected_scope_expanded"
                ) from exc
        if (
            plan.executable_blueprint is not None
            and plan.executable_blueprint.target_process != target
        ):
            raise Agent3PlanValidationError(
                "Executable Blueprint changed the selected process.",
                code="executable_selected_process_changed",
            )
        _validate_needs(plan, schema, catalog, process_selection)
        binding = schema.metadata.get("trusted_probe_source", {})
        selected_tables = set(process_selection.selected_candidate.relevant_tables)
        prior_outcomes = [
            outcome
            for request, outcome in (verified_prior_pairs or [])
            if request.dataset_id == binding.get("dataset_id")
            and request.dataset_hash == binding.get("dataset_hash")
            and set(request.tables) <= selected_tables
            and outcome.summary.evidence_id in (prior_evidence_ids or set())
            and outcome.summary.summary_id in (prior_summary_ids or set())
        ]
        known_evidence = {
            *catalog.available_evidence_ids,
            *(f"column:{t.name}.{c.name}" for t in schema.tables for c in t.columns),
            *(outcome.summary.evidence_id for outcome in prior_outcomes),
            *(outcome.summary.evidence_id for outcome in outcomes),
        }
        from app.evidence.schema_citations import schema_json_citation_aliases

        json_citations = schema_json_citation_aliases(schema, known_evidence)
        # A punctuation alias denotes the same inspected profile, never new
        # runtime proof. Do not mutate the authored plan or component signatures.
        known_evidence = {
            identifier
            for identifier in known_evidence
            if not identifier.startswith("json:") or identifier in json_citations
        } | set(json_citations)
        inspected_table_ids = {f"table:{table.name}" for table in schema.tables}
        known_evidence = {
            identifier
            for identifier in known_evidence
            if not identifier.startswith("table:") or identifier in inspected_table_ids
        }
        known_summaries = {
            *catalog.available_summary_ids,
            *(outcome.summary.summary_id for outcome in prior_outcomes),
            *(outcome.summary.summary_id for outcome in outcomes),
        }
        unknown_evidence = set(plan.evidence_ids) - known_evidence
        if unknown_evidence:
            raise Agent3PlanValidationError(
                "Blueprint plan references unavailable raw evidence: "
                f"{_display_identifiers(unknown_evidence)}.",
                code="unavailable_evidence_ids",
                optional_evidence_contract=True,
            )
        unknown_summaries = set(plan.summary_ids) - known_summaries
        if unknown_summaries:
            raise Agent3PlanValidationError(
                "Blueprint plan references unavailable statistics: "
                f"{_display_identifiers(unknown_summaries)}.",
                code="unavailable_summary_ids",
                optional_evidence_contract=True,
            )
        from app.evidence.citation_tokens import (
            component_citation_tokens,
            coverage_citation_allowlist,
            unresolved_citations,
        )

        coverage_known = coverage_citation_allowlist(
            schema, catalog, known_evidence | known_summaries
        )
        for decision in plan.partial_blueprint_proposal.coverage_decisions:
            unknown = unresolved_citations(decision.evidence_references, coverage_known)
            if unknown:
                raise Agent3PlanValidationError(
                    "Coverage omission cites unavailable evidence: "
                    f"{_display_identifiers(unknown)}.",
                    code="coverage_decision_evidence_unavailable",
                )
        proposal_components = _component_payloads(plan.partial_blueprint_proposal)
        if plan.executable_blueprint is not None:
            executable_components = _component_payloads(
                PartialBlueprintProposal.from_blueprint(plan.executable_blueprint)
            )
            if proposal_components != executable_components:
                raise Agent3PlanValidationError(
                    "Executable Blueprint does not match its partial proposal.",
                    code="executable_partial_mismatch",
                )
        if previous is None:
            return
        previous_components = _component_payloads(previous.partial_blueprint_proposal)
        revised_keys = set(plan.revised_component_keys)
        preserved_keys = set(plan.preserved_component_keys)
        changed_keys = {
            key
            for key in previous_components.keys() | proposal_components.keys()
            if previous_components.get(key) != proposal_components.get(key)
        }
        if not changed_keys <= revised_keys:
            raise Agent3PlanValidationError(
                "Blueprint revision changed undeclared components.",
                code="undeclared_component_change",
            )
        if not revised_keys <= proposal_components.keys() | previous_components.keys():
            raise Agent3PlanValidationError(
                "Blueprint revision names unknown component keys.",
                code="unknown_component_key",
            )
        expected_preserved = previous_components.keys() - revised_keys
        if preserved_keys != expected_preserved:
            raise Agent3PlanValidationError(
                "Blueprint revision must preserve every unaffected component.",
                code="incomplete_preserved_components",
            )
        if revised_keys and not plan.evidence_ids:
            raise Agent3PlanValidationError(
                "Blueprint component revisions require explicit evidence links.",
                code="revision_evidence_links_missing",
            )
        # Schema/catalog facts have no acquired statistical summary. Requiring
        # one would invite an unrelated or fabricated citation. Acquired data
        # still need their exact verified raw/summary pair, including citations
        # inside changed typed components rather than only envelope metadata.
        acquired_ids = {
            identifier
            for identifier in plan.evidence_ids
            if revised_keys and identifier.startswith("evidence-")
        }
        for key in revised_keys & proposal_components.keys():
            acquired_ids.update(
                identifier
                for identifier in component_citation_tokens(
                    key,
                    _component_evidence_references(proposal_components[key]),
                    coverage_known,
                )
                if identifier.startswith("evidence-")
            )
        if acquired_ids - known_evidence:
            raise Agent3PlanValidationError(
                "Blueprint revision cites unavailable acquired evidence.",
                code="unavailable_evidence_ids",
            )
        for evidence_id in acquired_ids:
            paired_summaries = {
                outcome.summary.summary_id
                for outcome in [*prior_outcomes, *outcomes]
                if outcome.summary.evidence_id == evidence_id
                and outcome.execution.status
                in {EvidenceProbeStatus.COMPLETED, EvidenceProbeStatus.CACHE_HIT}
                and outcome.execution.evidence_id == evidence_id
                and outcome.execution.summary_id == outcome.summary.summary_id
            }
            if len(paired_summaries) != 1 or not paired_summaries <= set(
                plan.summary_ids
            ):
                raise Agent3PlanValidationError(
                    "Acquired revision evidence requires its exact verified summary.",
                    code="revision_evidence_summary_pair_missing",
                )
        if any(
            previous_components.get(key) != proposal_components.get(key)
            for key in preserved_keys
        ):
            raise Agent3PlanValidationError(
                "Blueprint revision changed a preserved component.",
                code="preserved_component_changed",
            )


def _component_evidence_references(value):
    """Read explicit typed citation fields, never infer links from free text."""
    if isinstance(value, dict):
        for field, nested in value.items():
            if field == "evidence_references" and isinstance(nested, list):
                yield from (item for item in nested if isinstance(item, str))
            else:
                yield from _component_evidence_references(nested)
    elif isinstance(value, list):
        for item in value:
            yield from _component_evidence_references(item)


def _new_checkpoint(
    policy: EvidencePolicy,
    plan: BlueprintPlanningEnvelope,
    *,
    run_id: str,
    initial_budget_ledger: EvidenceBudgetLedger | None,
) -> EvidenceLoopCheckpoint:
    ledger = initial_budget_ledger or EvidenceBudgetTracker(policy).snapshot()
    return EvidenceLoopCheckpoint(
        loop_id=f"agent3-evidence-{run_id}",
        stage=EvidenceStage.AGENT_3,
        status=EvidenceLoopStatus.NOT_STARTED,
        policy_snapshot=policy,
        budget_ledger=ledger,
        artifact_signatures=[artifact_signature(plan)],
        blueprint_state_signatures=[_planning_state_signature(plan)],
        blueprint_planning_envelope=plan,
    )


def _validate_checkpoint(
    checkpoint: EvidenceLoopCheckpoint,
    policy: EvidencePolicy,
    *,
    initial_plan: BlueprintPlanningEnvelope,
) -> None:
    if checkpoint.stage is not EvidenceStage.AGENT_3:
        raise Agent3EvidenceLoopError("Evidence checkpoint belongs to another stage.")
    if checkpoint.policy_snapshot != policy:
        raise Agent3EvidenceLoopError("Evidence checkpoint policy does not match.")
    if checkpoint.blueprint_planning_envelope is None:
        raise Agent3EvidenceLoopError("Evidence checkpoint has no Blueprint plan.")
    if not checkpoint.artifact_signatures:
        raise Agent3EvidenceLoopError("Evidence checkpoint has no artifact signature.")
    if checkpoint.artifact_signatures[0] != artifact_signature(initial_plan):
        raise Agent3EvidenceLoopError(
            "Initial Blueprint plan does not match the evidence checkpoint."
        )
    current = checkpoint.blueprint_planning_envelope
    if checkpoint.artifact_signatures[-1] != artifact_signature(current):
        raise Agent3EvidenceLoopError(
            "Current Blueprint plan does not match its checkpoint signature."
        )
    state_signature = _planning_state_signature(current)
    if not checkpoint.blueprint_state_signatures:
        checkpoint.blueprint_state_signatures.append(state_signature)
    elif checkpoint.blueprint_state_signatures[-1] != state_signature:
        raise Agent3EvidenceLoopError(
            "Current Blueprint state does not match its checkpoint signature."
        )


def _validate_needs(
    plan: BlueprintPlanningEnvelope,
    schema: SchemaContext,
    catalog: SchemaEvidenceCatalog,
    selection: ProcessSelection | None = None,
) -> None:
    path_ids = {item.evidence_id for item in catalog.path_candidates}
    known_decision_items = None
    need_ids: set[str] = set()
    for need in plan.evidence_needs:
        if need.need_id in need_ids:
            raise Agent3PlanValidationError(
                "Blueprint evidence need IDs must be unique.",
                code="duplicate_evidence_need_id",
                optional_evidence_contract=True,
            )
        need_ids.add(need.need_id)
        if need.decision_item_ids:
            if known_decision_items is None:
                from app.validation.activity_granularity import (
                    activity_preservation_report,
                )
                from app.validation.semantic_coverage import source_coverage

                known_decision_items = {
                    i["item_id"]
                    for i in source_coverage(
                        schema,
                        plan.partial_blueprint_proposal,
                        selection,
                    )["items"]
                } | {
                    i["item_id"]
                    for i in activity_preservation_report(
                        schema,
                        plan.partial_blueprint_proposal,
                    )["items"]
                }
            if not set(need.decision_item_ids) <= known_decision_items:
                raise Agent3PlanValidationError(
                    "Coverage work batch references an unknown source item: "
                    + _display_identifiers(
                        set(need.decision_item_ids) - known_decision_items
                    ),
                    code="unknown_coverage_decision_item",
                    optional_evidence_contract=True,
                )
        if need.stage is not EvidenceStage.AGENT_3:
            raise Agent3PlanValidationError(
                "Blueprint planning can request only Agent-3 evidence.",
                code="wrong_evidence_stage",
                optional_evidence_contract=True,
            )
        if need.question_type not in SUPPORTED_PROBES:
            raise Agent3PlanValidationError(
                "Blueprint planning requested an unsupported probe.",
                code="unsupported_evidence_probe",
                optional_evidence_contract=True,
            )
        if not set(need.tables) <= set(schema.table_names):
            raise Agent3PlanValidationError(
                "Blueprint evidence need references an unknown table.",
                code="unknown_evidence_table",
                optional_evidence_contract=True,
            )
        for table_name, columns in need.columns.items():
            if not set(columns) <= set(schema.column_names(table_name)):
                raise Agent3PlanValidationError(
                    "Blueprint evidence need references an unknown column.",
                    code="unknown_evidence_column",
                    optional_evidence_contract=True,
                )
        if not set(need.join_path_candidate_ids) <= path_ids:
            raise Agent3PlanValidationError(
                "Blueprint evidence need references unknown path evidence.",
                code="unknown_path_evidence",
                optional_evidence_contract=True,
            )


def _component_payloads(proposal: PartialBlueprintProposal) -> dict[str, object]:
    result: dict[str, object] = {}
    conflicts: dict[str, str] = {}

    def add(key, value, *, relation=False):
        try:
            if relation:
                _add_relation_component(result, key, value)
            else:
                _add_component(result, key, value)
        except Agent3ComponentConflictError as exc:
            conflicts.update(zip(exc.component_keys, exc.messages, strict=True))

    for rule in proposal.event_identity_rules:
        add(
            "identity_rule:" + rule.canonical_event_type,
            rule.model_dump(mode="python"),
        )
    for decision in proposal.coverage_decisions:
        add(
            "coverage_decision:" + decision.item_id,
            decision.model_dump(mode="python"),
        )
    if proposal.extraction_scope is not None:
        add("scope", proposal.extraction_scope)
    for item in proposal.object_mappings:
        add(
            f"object:{item.object_type}",
            item.model_dump(mode="python"),
        )
    for item in proposal.event_mappings:
        add(
            f"event:{item.event_type}",
            item.model_dump(mode="python"),
        )
    for item in proposal.event_to_object_mappings:
        add(
            f"e2o:{item.event_type}:{item.object_type}",
            item.model_dump(mode="python"),
            relation=True,
        )
    for item in proposal.object_to_object_mappings:
        key = f"o2o:{item.source_object_type}:{item.target_object_type}"
        add(key, item.model_dump(mode="python"), relation=True)
    for item in proposal.attribute_mappings:
        key = f"attribute:{item.target_scope}:{item.target_type}:{item.attribute_name}"
        add(key, item.model_dump(mode="python"))
    for item in proposal.join_paths:
        add(
            f"join:{item.name}",
            item.model_dump(mode="python"),
        )
    for kind, values in (
        ("filter", proposal.filters),
        ("assumption", proposal.assumptions),
        ("uncertainty", proposal.uncertainties),
    ):
        for value in values:
            digest = stable_signature(value).removeprefix("sha256:")[:20]
            add(f"{kind}:{digest}", value)
    if conflicts:
        raise Agent3ComponentConflictError(conflicts)
    return result


def _can_preserve_executable_blueprint(
    plan: BlueprintPlanningEnvelope,
    exc: Agent3PlanValidationError,
) -> bool:
    return (
        exc.optional_evidence_contract
        and plan.executable_blueprint is not None
        and not any(need.blocking for need in plan.evidence_needs)
    )


def _core_after_optional_contract_rejection(plan, schema, catalog, outcomes):
    """Discard rejected envelope metadata, never rewrite core mapping evidence."""
    known_evidence = {
        *catalog.available_evidence_ids,
        *(f"column:{t.name}.{c.name}" for t in schema.tables for c in t.columns),
        *(outcome.summary.evidence_id for outcome in outcomes),
    }
    known_summaries = {
        *catalog.available_summary_ids,
        *(outcome.summary.summary_id for outcome in outcomes),
    }
    return plan.model_copy(
        update={
            "evidence_needs": [],
            "evidence_ids": [
                value for value in plan.evidence_ids if value in known_evidence
            ],
            "summary_ids": [
                value for value in plan.summary_ids if value in known_summaries
            ],
        }
    )


def _display_identifiers(values: set[str], *, maximum: int = 5) -> str:
    ordered = sorted(values)
    visible = ordered[:maximum]
    suffix = f", +{len(ordered) - maximum} more" if len(ordered) > maximum else ""
    return ", ".join(visible) + suffix


def _write_plan_validation_failure(
    evidence_directory: Path,
    plan: BlueprintPlanningEnvelope,
    exc: Agent3PlanValidationError,
    *,
    fallback_used: bool,
) -> None:
    atomic_write_text(
        evidence_directory / "initial_plan_validation.json",
        json.dumps(
            {
                "status": "rejected",
                "stage": EvidenceStage.AGENT_3,
                "error_code": exc.code,
                "message": str(exc),
                "optional_evidence_contract": exc.optional_evidence_contract,
                "executable_blueprint_preserved": fallback_used,
                "plan_id": plan.plan_id,
                "input_artifact_signature": plan.input_artifact_signature,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )


def _add_relation_component(result: dict[str, object], key: str, value: object) -> None:
    """Keep parallel relation mappings addressable (e.g. left/right daughters).

    Preserve the legacy key for the first mapping. Later mappings of the same
    type pair have positional suffixes. Reordering still counts as a component
    change and is checked by the existing targeted-revision contract.
    """
    candidate = key
    ordinal = 1
    while candidate in result:
        if result[candidate] == value:
            raise Agent3ComponentConflictError(
                {candidate: f"Duplicate Blueprint relation component: {candidate}."}
            )
        ordinal += 1
        candidate = f"{key}:{ordinal}"
    _add_component(result, candidate, value)


def _add_component(
    result: dict[str, object],
    key: str,
    value: object,
) -> None:
    if key in result:
        raise Agent3ComponentConflictError(
            {key: f"Blueprint component key is not unique: {key}."}
        )
    result[key] = value


def _component_kind(component_key: str) -> str:
    prefix = component_key.split(":", 1)[0]
    return {
        "identity_rule": "identity_rule",
        "coverage_decision": "coverage_decision",
        "scope": "scope",
        "object": "object_mapping",
        "event": "event_mapping",
        "e2o": "event_object_mapping",
        "o2o": "object_object_mapping",
        "attribute": "attribute_mapping",
        "join": "join_path",
        "filter": "filter",
        "assumption": "assumption",
        "uncertainty": "uncertainty",
    }[prefix]


def _update_manifest(
    current: BlueprintEvidenceManifest | None,
    plan: BlueprintPlanningEnvelope,
    interpretation: EvidenceInterpretation | None,
    decision: EvidenceDecision,
) -> BlueprintEvidenceManifest:
    live_keys = set(_component_payloads(plan.partial_blueprint_proposal))
    entries = {
        entry.component_key: entry.model_copy(deep=True)
        for entry in (current.entries if current is not None else [])
        if entry.component_key in live_keys
    }
    evidence_ids = list(plan.evidence_ids)
    summary_ids = list(plan.summary_ids)
    for key in set(plan.revised_component_keys) & live_keys:
        entries[key] = BlueprintEvidenceManifestEntry(
            component_key=key,
            component_kind=_component_kind(key),
            evidence_ids=evidence_ids,
            summary_ids=summary_ids,
            interpretation_ids=(
                [interpretation.interpretation_id] if interpretation is not None else []
            ),
            decision_ids=[decision.decision_id],
        )
    blueprint_signature = (
        artifact_signature(plan.executable_blueprint)
        if plan.executable_blueprint is not None
        else artifact_signature(plan)
    )
    digest = stable_signature(
        {
            "blueprint": blueprint_signature,
            "entries": entries,
        }
    )
    return BlueprintEvidenceManifest(
        manifest_id=f"blueprint-manifest-{digest.removeprefix('sha256:')[:24]}",
        blueprint_signature=blueprint_signature,
        entries=[entries[key] for key in sorted(entries)],
    )


def _interpretation(
    agent: BlueprintAgent,
    plan: BlueprintPlanningEnvelope,
    outcomes: list[EvidenceProbeOutcome],
) -> EvidenceInterpretation | None:
    trace = agent.last_trace
    if trace is None or not trace.llm_call_attempted:
        return None
    digest = stable_signature(
        {
            "trace": trace.started_at,
            "plan": plan.plan_id,
            "rationale": plan.rationale,
        }
    )
    return EvidenceInterpretation(
        interpretation_id=f"interpretation-{digest.removeprefix('sha256:')[:24]}",
        evidence_ids=[outcome.summary.evidence_id for outcome in outcomes],
        summary_ids=[outcome.summary.summary_id for outcome in outcomes],
        provider=trace.provider,
        model=trace.model,
        claims=[plan.rationale],
        uncertainties=plan.unresolved_decisions,
        trace_id=f"trace-{digest.removeprefix('sha256:')[:24]}",
    )


def _decision(
    plan: BlueprintPlanningEnvelope,
    interpretation: EvidenceInterpretation | None,
    *,
    triggering_need_id: str,
) -> EvidenceDecision:
    digest = stable_signature(
        {
            "plan": plan.plan_id,
            "executable": plan.executable_blueprint is not None,
            "needs": [need.need_id for need in plan.evidence_needs],
        }
    )
    return EvidenceDecision(
        decision_id=f"decision-{digest.removeprefix('sha256:')[:24]}",
        need_id=triggering_need_id,
        evidence_ids=list(plan.evidence_ids),
        interpretation_ids=(
            [interpretation.interpretation_id] if interpretation is not None else []
        ),
        action=(
            "revise_blueprint" if plan.executable_blueprint is not None else "continue"
        ),
        rationale=plan.rationale,
        resolved=plan.executable_blueprint is not None and not plan.evidence_needs,
    )


def _guard_stop_reason(
    checkpoint: EvidenceLoopCheckpoint,
    *,
    state_signature: str,
    decision_signature: str,
    triple: str,
    revised: BlueprintPlanningEnvelope,
) -> str | None:
    if (
        checkpoint.blueprint_planning_envelope is not None
        and (
            _is_payload_review_pass(checkpoint.blueprint_planning_envelope)
            or _is_finalization_pass(checkpoint.blueprint_planning_envelope)
        )
        and revised.executable_blueprint is not None
        and not revised.evidence_needs
    ):
        # An explicit completion/once-only optional review may return a formerly
        # executable state after validation. This is not artifact oscillation.
        return "executable_blueprint_ready"
    if (
        state_signature in checkpoint.blueprint_state_signatures
        and revised.evidence_needs
        and all(
            need.requesting_component == "source_coverage_decision"
            for need in revised.evidence_needs
        )
        and checkpoint.blueprint_planning_envelope is not None
        and _component_payloads(revised.partial_blueprint_proposal)
        == _component_payloads(
            checkpoint.blueprint_planning_envelope.partial_blueprint_proposal
        )
    ):
        return "coverage_decisions_stalled"
    if triple in checkpoint.seen_triples:
        return "repeated_request_result_decision"
    if decision_signature in checkpoint.seen_decision_signatures:
        return "repeated_decision_signature"
    if state_signature in checkpoint.blueprint_state_signatures[:-1]:
        return "artifact_oscillation"
    if (
        checkpoint.blueprint_state_signatures
        and state_signature == checkpoint.blueprint_state_signatures[-1]
    ):
        return "no_op_revision"
    if revised.executable_blueprint is not None and not revised.evidence_needs:
        return "executable_blueprint_ready"
    if not revised.evidence_needs:
        return "incomplete_blueprint_without_evidence_need"
    return None


def _complete_source_key_references(
    plan, schema, catalog, selection, directory, *, previous=None
):
    """Separate controller additions from the already validated provider edits."""
    from app.validation.source_reference_o2o import apply_source_reference_o2o

    proposal, audit = apply_source_reference_o2o(
        schema, plan.partial_blueprint_proposal, selection, catalog
    )
    atomic_write_text(
        directory / "source_reference_o2o_audit.json",
        json.dumps(audit, indent=2) + "\n",
    )
    if not audit["added_this_pass_count"] and not audit["annotation_restore_count"]:
        return plan
    updates = {"partial_blueprint_proposal": proposal}
    if plan.executable_blueprint is not None:
        updates["executable_blueprint"] = ExtractionBlueprint.model_validate(
            proposal.model_dump(mode="python")
        )
    updates["plan_id"] = (
        "source-reference-plan-"
        + stable_signature(proposal.model_dump(mode="json")).removeprefix("sha256:")[
            :20
        ]
    )
    if previous is not None:
        before = _component_payloads(previous.partial_blueprint_proposal)
        after = _component_payloads(proposal)
        revised = set(plan.revised_component_keys) | {
            key
            for key in before.keys() | after.keys()
            if before.get(key) != after.get(key)
        }
        updates["revised_component_keys"] = sorted(revised)
        updates["preserved_component_keys"] = sorted(before.keys() - revised)
    return plan.model_copy(update=updates)


def _planning_state_signature(plan: BlueprintPlanningEnvelope) -> str:
    return stable_signature(
        {
            "partial_blueprint_proposal": plan.partial_blueprint_proposal,
            "evidence_needs": plan.evidence_needs,
            "unresolved_decisions": plan.unresolved_decisions,
            "executable_blueprint": plan.executable_blueprint,
        }
    )


def _reviewed_reference_identity_items(checkpoint):
    """Only completed no-query interpretation rounds discharge this review."""
    return {
        item_id
        for evidence_round in checkpoint.rounds
        if not evidence_round.request_ids and evidence_round.status == "completed"
        for item_id in evidence_round.decision_item_ids
        if item_id.startswith("reference:")
    }


def _cached_reference_identity_reviews(
    report,
    schema,
    checkpoint,
    profiler,
    catalog,
    policy,
    *,
    run_id,
    dataset_id,
    dataset_hash,
):
    """At most eight observed families, using existing profiles without new SQL.

    Recipes remain proposals. This controller never adds mappings and never
    interprets sample completeness or an unknown business label as identity proof.
    """
    from app.validation.coverage_evidence import coverage_evidence_needs
    from app.validation.semantic_coverage import coverage_issues

    reviewed = _reviewed_reference_identity_items(checkpoint)
    families, items = set(), []
    for item in report["items"]:
        if (
            item["kind"] != "reference"
            or item["status"] != "unresolved"
            or item["item_id"] in reviewed
            or not item.get("identity_observation", {}).get(
                "literal_identity_candidate"
            )
            or not (item.get("needs_identity_decision") or not item.get("rationale"))
        ):
            continue
        family = item["value_prefix"]
        if family not in families and len(families) >= 8:
            continue
        families.add(family)
        if len(items) < 24:
            items.append(item)
    needs = []
    seen = set(checkpoint.seen_request_signatures)
    for issue in coverage_issues({**report, "items": items}, item_limit=None):
        for need in coverage_evidence_needs(issue, schema, stage=EvidenceStage.AGENT_3):
            candidate = profiler.plan_tier2(
                need=need, catalog=catalog, run_id=run_id,
                dataset_id=dataset_id, dataset_hash=dataset_hash, policy=policy,
            )
            signatures = {evidence_request_signature(r) for r in candidate.requests}
            if not signatures or not signatures <= seen:
                continue  # Ordinary bounded acquisition must finish first.
            needs.append(need.model_copy(update={
                "requesting_component": "source_coverage_decision",
                "decision_to_support": (
                    "Review the saved literal-identity observations and supplied typed "
                    "reference recipes. Add source-supported mappings and same-row "
                    "links, or name concrete identity counterevidence/outside scope. "
                    "Not yet mapped, unknown business meaning and no event clock "
                    "are not identity counterevidence. No new probe is supplied; "
                    "downstream full-result validation remains mandatory."
                ),
            }))
    return _bounded_decision_batch(needs[: min(3, policy.max_requests_per_round)])


def _bounded_decision_batch(needs, maximum_items=24):
    """Keep blocking items first; optional work remains in the complete ledger."""
    batches = {need.need_id: [] for need in needs}
    assigned = set()
    blocking = [need for need in needs if need.blocking]
    optional = [need for need in needs if not need.blocking]
    for group in (blocking, optional):
        for offset in range(
            max((len(need.decision_item_ids) for need in group), default=0)
        ):
            for need in group:
                if offset >= len(need.decision_item_ids):
                    continue
                item_id = need.decision_item_ids[offset]
                if item_id not in assigned and len(assigned) >= maximum_items:
                    continue
                batches[need.need_id].append(item_id)
                assigned.add(item_id)
    return [
        need.model_copy(update={"decision_item_ids": batches[need.need_id]})
        for need in needs
    ]


def _new_requests(
    requests: list[EvidenceRequest],
    checkpoint: EvidenceLoopCheckpoint,
) -> list[EvidenceRequest]:
    result = []
    local: set[str] = set()
    for request in requests:
        signature = evidence_request_signature(request)
        if signature in checkpoint.seen_request_signatures or signature in local:
            continue
        local.add(signature)
        result.append(request)
    return result


def _complete_verified_summary_links(
    plan: BlueprintPlanningEnvelope,
    run_directory: Path,
    *,
    previous: BlueprintPlanningEnvelope | None = None,
    schema: SchemaContext,
    process_selection: ProcessSelection,
    dataset_id: str,
    dataset_hash: str,
) -> tuple[BlueprintPlanningEnvelope, list[EvidenceProbeOutcome], dict]:
    """Complete citation metadata, never mappings or unsupported evidence.

    Only an explicitly cited acquired raw ID can select its exact paired saved
    summary, including typed citation fields in genuinely changed, declared
    components. The saved loader proves source, run/linked-parent ownership,
    successful execution and artifact digests. Static schema IDs, checkpoint
    strings and the current bundle alone cannot manufacture summary links.
    Explicit unavailable IDs remain present for the existing strict validator.
    """
    from app.evidence.citation_tokens import (
        component_citation_tokens,
        coverage_citation_allowlist,
    )
    from app.validation.schema_evidence import build_schema_evidence_catalog

    selected_tables = set(process_selection.selected_candidate.relevant_tables)
    # Read saved artifacts once. Their loader authenticates source/run/digests;
    # a grouped citation cannot authenticate itself or bypass paired summaries.
    saved_pairs = [
        (request, outcome)
        for request, outcome in _saved_probe_outcomes(
            run_directory,
            schema=schema,
            dataset_id=dataset_id,
            dataset_hash=dataset_hash,
            include_linked_parents=True,
        )
        if request.stage in {EvidenceStage.AGENT_1, EvidenceStage.AGENT_3}
        and set(request.tables) <= selected_tables
        and set(request.columns) <= selected_tables
        and outcome.execution.status
        in {EvidenceProbeStatus.COMPLETED, EvidenceProbeStatus.CACHE_HIT}
        and outcome.execution.evidence_id == outcome.summary.evidence_id
        and outcome.execution.summary_id == outcome.summary.summary_id
    ]
    coverage_known = coverage_citation_allowlist(
        schema, build_schema_evidence_catalog(schema),
        {identifier for _, outcome in saved_pairs for identifier in
         (outcome.summary.evidence_id, outcome.summary.summary_id)},
    )
    nested_component_ids: dict[str, list[str]] = {}
    if previous is not None:
        old_components = _component_payloads(previous.partial_blueprint_proposal)
        new_components = _component_payloads(plan.partial_blueprint_proposal)
        for key in plan.revised_component_keys:
            if (
                key not in new_components
                or old_components.get(key) == new_components[key]
            ):
                continue
            ids = list(
                dict.fromkeys(
                    identifier
                    for identifier in component_citation_tokens(
                        key,
                        _component_evidence_references(new_components[key]),
                        coverage_known,
                    )
                    if identifier.startswith("evidence-")
                )
            )
            if ids:
                nested_component_ids[key] = ids
    acquired_ids = list(
        dict.fromkeys(
            evidence_id
            for evidence_id in [
                *plan.evidence_ids,
                *(
                    identifier
                    for ids in nested_component_ids.values()
                    for identifier in ids
                ),
            ]
            if evidence_id.startswith("evidence-")
        )
    )
    selected_tables = set(process_selection.selected_candidate.relevant_tables)
    by_evidence: dict[str, list[tuple[EvidenceRequest, EvidenceProbeOutcome]]] = {}
    if acquired_ids:
        for request, outcome in saved_pairs:
            if (
                request.stage not in {EvidenceStage.AGENT_1, EvidenceStage.AGENT_3}
                or not set(request.tables) <= selected_tables
                or not set(request.columns) <= selected_tables
                or outcome.summary.evidence_id not in acquired_ids
            ):
                continue
            by_evidence.setdefault(outcome.summary.evidence_id, []).append(
                (request, outcome)
            )
    summary_ids = list(plan.summary_ids)
    evidence_ids = list(plan.evidence_ids)
    verified_outcomes: list[EvidenceProbeOutcome] = []
    completed_pairs = []
    unmatched_ids = []
    for evidence_id in acquired_ids:
        pairs = by_evidence.get(evidence_id, [])
        # Even a future loader returning conflicting pairs must not choose a
        # summary arbitrarily. The ordinary unavailable/missing-link gate stays.
        if not pairs or len({o.summary.summary_id for _, o in pairs}) != 1:
            unmatched_ids.append(evidence_id)
            continue
        request, outcome = pairs[0]
        verified_outcomes.append(outcome)
        added_raw = evidence_id not in evidence_ids
        if added_raw:
            evidence_ids.append(evidence_id)
        summary_id = outcome.summary.summary_id
        added_summary = summary_id not in summary_ids
        if not added_raw and not added_summary:
            continue
        if added_summary:
            summary_ids.append(summary_id)
        completed_pairs.append(
            {
                "evidence_id": evidence_id,
                "summary_id": summary_id,
                "source_run_id": request.run_id,
                "stage": request.stage.value,
                "request_signature": evidence_request_signature(request),
                "tables": request.tables,
                "columns": request.columns,
                "added_evidence_id": added_raw,
                "added_summary_id": added_summary,
            }
        )
    audit = {
        "method": "verified_raw_summary_pair@2",
        "status": (
            "completed"
            if completed_pairs or evidence_ids != plan.evidence_ids
            else "unchanged"
        ),
        "dataset_id": dataset_id,
        "dataset_hash": dataset_hash,
        "original_evidence_ids": list(plan.evidence_ids),
        "completed_evidence_ids": evidence_ids,
        "original_summary_ids": list(plan.summary_ids),
        "completed_summary_ids": summary_ids,
        "changed_component_citations": nested_component_ids,
        "added_pairs": completed_pairs,
        "unmatched_acquired_evidence_ids": unmatched_ids,
        "semantic_changes": False,
        "semantic_correctness": "not_established_by_provenance_completion",
    }
    completed = (
        plan.model_copy(
            update={"evidence_ids": evidence_ids, "summary_ids": summary_ids}
        )
        if completed_pairs or evidence_ids != plan.evidence_ids
        else plan
    )
    return completed, verified_outcomes, audit


def _verified_checkpoint_probe_pairs(
    checkpoint: EvidenceLoopCheckpoint,
    run_directory: Path,
    *,
    schema: SchemaContext,
    process_selection: ProcessSelection,
    dataset_id: str,
    dataset_hash: str,
) -> list[tuple[EvidenceRequest, EvidenceProbeOutcome]]:
    """Checkpoint strings are bookkeeping, not proof of prior acquisition."""
    selected_tables = set(process_selection.selected_candidate.relevant_tables)
    round_ids = [
        (set(item.evidence_ids), set(item.summary_ids)) for item in checkpoint.rounds
    ]
    return [
        (request, outcome)
        for request, outcome in _saved_probe_outcomes(
            run_directory,
            schema=schema,
            dataset_id=dataset_id,
            dataset_hash=dataset_hash,
            include_linked_parents=True,
        )
        if request.stage in {EvidenceStage.AGENT_1, EvidenceStage.AGENT_3}
        and set(request.tables) <= selected_tables
        and any(
            outcome.summary.evidence_id in raw_ids
            and outcome.summary.summary_id in summary_ids
            for raw_ids, summary_ids in round_ids
        )
    ]


def _trusted_a1_handoff(
    run_directory: Path,
    *,
    schema: SchemaContext,
    process_selection: ProcessSelection,
    dataset_id: str,
    dataset_hash: str,
) -> list[tuple[EvidenceRequest, EvidenceProbeOutcome]]:
    """Admit prior-stage citations only from proven, selected-source probes.

    Registry/checkpoint strings alone are insufficient. The saved loader checks
    source SHA-256, current/linked run ownership, request identity, successful
    execution, paired summary identity and raw-result digest before this filter.
    """
    selected_tables = set(process_selection.selected_candidate.relevant_tables)
    return [
        (request, outcome)
        for request, outcome in _saved_probe_outcomes(
            run_directory,
            schema=schema,
            dataset_id=dataset_id,
            dataset_hash=dataset_hash,
            include_linked_parents=True,
        )
        if request.stage is EvidenceStage.AGENT_1
        and set(request.tables) <= selected_tables
    ]


def _cached_decision_evidence(
    plan,
    checkpoint,
    run_directory,
    schema,
    dataset_id,
    dataset_hash,
    policy,
):
    """Reuse only provenance-checked completed probes, never model-provided rows."""
    if not any(
        need.requesting_component
        in {
            "source_coverage_decision",
            "source_payload_decision",
            "source_o2o_decision",
        }
        for need in plan.evidence_needs
    ):
        return []
    known_ids = {e for r in checkpoint.rounds for e in r.evidence_ids}
    known_summaries = {s for r in checkpoint.rounds for s in r.summary_ids}
    pairs = _saved_probe_outcomes(
        run_directory,
        schema=schema,
        dataset_id=dataset_id,
        dataset_hash=dataset_hash,
        include_linked_parents=True,
    )
    # Earlier A1 acquisition belongs to the same workflow, not to an A3 round.
    # Its verified pairs can support interpretation without repeating a query.
    # The per-need table/column and probe-kind filters below still apply.
    for request, outcome in pairs:
        if request.stage is EvidenceStage.AGENT_1:
            known_ids.add(outcome.summary.evidence_id)
            known_summaries.add(outcome.summary.summary_id)
    selected = []
    for need in plan.evidence_needs:
        candidates = []
        for request, outcome in pairs:
            if (
                outcome.summary.evidence_id not in known_ids
                or outcome.summary.summary_id not in known_summaries
            ):
                continue
            if not set(request.tables) <= set(need.tables):
                continue
            if not any(
                set(columns) & set(request.columns.get(table, []))
                for table, columns in need.columns.items()
            ):
                continue
            if (
                need.requesting_component != "source_payload_decision"
                and request.probe_type != need.question_type
            ):
                continue
            focus = (
                need.reference_focus.model_dump(mode="json")
                if need.reference_focus is not None
                else None
            )
            if request.parameters.get("reference_focus") != focus:
                continue
            if request.join_key_columns != need.join_key_columns:
                continue
            candidates.append((request, outcome))
        # Composite clocks compile into separate single-column profiles. The
        # complete column union must be available before interpreting a pair.
        if need.requesting_component != "source_payload_decision" and not all(
            set(columns)
            <= {c for request, _ in candidates for c in request.columns.get(table, [])}
            for table, columns in need.columns.items()
        ):
            continue
        additions = [
            pair
            for pair in candidates
            if not any(
                pair[1].summary.evidence_id == o.summary.evidence_id
                for _, o in selected
            )
        ]
        if len(selected) + len(additions) > policy.max_evidence_bundle_summaries:
            continue
        selected.extend(additions)
    return selected


def _saved_probe_outcomes(*args, **kwargs):
    from app.evidence.registry import completed_probe_outcomes

    return completed_probe_outcomes(*args, **kwargs)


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


def _fail_active_invocation(
    checkpoint: EvidenceLoopCheckpoint,
    exc: Exception,
) -> None:
    for invocation in reversed(checkpoint.invocations):
        if invocation.status is EvidenceInvocationStatus.IN_FLIGHT:
            invocation.error_code = _error_code(exc)
            invocation.completed_at = datetime.now(UTC)
            invocation.status = EvidenceInvocationStatus.FAILED
            return


def _finish_round(
    evidence_round: EvidenceRound,
    budget: EvidenceBudgetTracker,
    outcomes: list[EvidenceProbeOutcome],
    *,
    status: str,
    stop_reason: str | None,
    decision: EvidenceDecision | None = None,
    interpretation: EvidenceInterpretation | None = None,
) -> None:
    evidence_round.evidence_ids = [outcome.summary.evidence_id for outcome in outcomes]
    evidence_round.summary_ids = [outcome.summary.summary_id for outcome in outcomes]
    evidence_round.decision_ids = [decision.decision_id] if decision else []
    evidence_round.interpretation_ids = (
        [interpretation.interpretation_id] if interpretation is not None else []
    )
    evidence_round.budget_ledger = budget.snapshot()
    evidence_round.stop_reason = stop_reason
    evidence_round.completed_at = datetime.now(UTC)
    evidence_round.status = status


def _stop(checkpoint: EvidenceLoopCheckpoint, reason: str) -> None:
    checkpoint.status = EvidenceLoopStatus.STOPPED
    checkpoint.stop_reason = reason
    checkpoint.updated_at = datetime.now(UTC)


def _extend_unique(target: list[str], values: list[str]) -> None:
    for value in values:
        if value not in target:
            target.append(value)


def _is_finalization_pass(plan: BlueprintPlanningEnvelope) -> bool:
    # Existing bounded no-query decisions can share the completion call.
    # Ordinary SQL and genuine blocking needs are never completion feedback.
    return any(
        need.requesting_component == "blueprint_finalization"
        for need in plan.evidence_needs
    ) and all(
        not need.blocking
        and need.requesting_component
        in {
            "blueprint_finalization",
            "source_o2o_decision",
            "source_coverage_decision",
            "source_payload_decision",
        }
        for need in plan.evidence_needs
    )


def _is_payload_review_pass(plan: BlueprintPlanningEnvelope) -> bool:
    return bool(plan.evidence_needs) and all(
        need.requesting_component == "source_payload_decision"
        for need in plan.evidence_needs
    )


def _is_o2o_review_pass(plan: BlueprintPlanningEnvelope) -> bool:
    return bool(plan.evidence_needs) and all(
        need.requesting_component == "source_o2o_decision"
        for need in plan.evidence_needs
    )


def _o2o_review_needs(
    schema,
    proposal,
    selection,
    checkpoint,
    *,
    maximum_items=24,
    ready_only=False,
    exclude_item_ids=(),
):
    """One compact interpretation per item, balanced across source tables."""
    from app.agents.o2o_planning import o2o_decision_work

    work = o2o_decision_work(
        schema, proposal, selection, maximum_items=200, include_excluded=True
    )
    histories = _o2o_review_binding_history(checkpoint)
    excluded_ids = set(exclude_item_ids)
    groups = {}
    for item in work["items"]:
        if item["item_id"] in excluded_ids:
            continue
        if not _o2o_review_binding_eligible(item, histories.get(item["item_id"], [])):
            continue
        if ready_only and not _o2o_item_ready(item):
            continue
        groups.setdefault(item["source_table"], []).append(item)
    # A global batch shares the existing revision call across sources. Balance
    # it so a large first source cannot starve smaller inspected sources.
    batch = [
        items[offset]
        for offset in range(max((len(items) for items in groups.values()), default=0))
        for _, items in sorted(groups.items())
        if offset < len(items)
    ][:maximum_items]
    if not batch:
        return []
    columns = {}
    for item in batch:
        table = item["source_table"]
        columns.setdefault(table, set()).update(item.get("source_columns", []))
        target = item.get("target_table") or table
        columns.setdefault(target, set()).update(item.get("target_columns", []))
        json_column = item.get("json_column")
        if json_column:
            columns[table].add(json_column)
    return [
        EvidenceNeed(
            need_id="o2o-review-"
            + stable_signature(
                [
                    (item["item_id"], item.get("endpoint_binding_signature"))
                    for item in batch
                ]
            ).removeprefix("sha256:")[:24],
            stage=EvidenceStage.AGENT_3,
            requesting_component="source_o2o_decision",
            question_type=EvidenceQuestionType.REPRESENTATIVE_VALUES,
            tables=sorted(columns),
            columns={name: sorted(values) for name, values in columns.items()},
            decision_item_ids=[item["item_id"] for item in batch],
            expected_result_shape=EvidenceResultShape.ROWS,
            question=(
                "Review the independently observed source relations in "
                "o2o_decision_work; bind referenced endpoint identities separately "
                "from the relation row's own primary key."
            ),
            rationale=(
                "This controller review reuses supplied inspected source "
                "observations. It performs no new query and certifies neither "
                "business predicates nor full identity inclusion."
            ),
            decision_to_support=(
                "Add a checked typed O2O mapping, request the exact missing "
                "endpoint/role proof, or give each item an evidence-backed "
                "unresolved/exclusion decision. Unknown business meaning and "
                "a missing event clock alone do not reject a literal source "
                "relation. Common-event participation is not direct O2O. "
                "Never create all-pairs relations from JSON co-occurrence."
            ),
            blocking=False,
        )
    ]


def _o2o_review_binding_history(checkpoint):
    """Exact per-item reviews; old checkpoints retain their once-only behavior."""
    summary = getattr(checkpoint, "investigation_summary", {})
    batches = summary.get("o2o_review_batches", {})
    signatures = summary.get("o2o_review_binding_signatures", {})
    histories = {}
    invocations = getattr(checkpoint, "invocations", [])
    for evidence_round in checkpoint.rounds:
        # A queued batch can stop during its ordinary SQL before any provider
        # call. It must not consume an item's paid review. A provider invocation
        # is an explicit attempt boundary, including an unknown outcome that
        # cannot safely be retried. A received decision also covers mock mode.
        # Legacy summaries without status retain their original once-only rule.
        if getattr(evidence_round, "status", None) is not None and not (
            getattr(evidence_round, "decision_ids", [])
            or any(
                invocation.kind == "provider"
                and invocation.round_number == evidence_round.round_number
                for invocation in invocations
            )
        ):
            continue
        for need_id in evidence_round.need_ids:
            if not need_id.startswith("o2o-review-"):
                continue
            explicit = batches.get(need_id)
            if isinstance(explicit, list):
                items = set(explicit) & set(evidence_round.decision_item_ids)
            elif not getattr(evidence_round, "request_ids", []):
                items = set(evidence_round.decision_item_ids)
            else:
                continue
            recorded = signatures.get(need_id, {})
            for item_id in items:
                value = recorded.get(item_id) if isinstance(recorded, dict) else None
                histories.setdefault(item_id, []).append(
                    value if isinstance(value, str) else None
                )
    return histories


def _o2o_review_attempted_items(checkpoint):
    return set(_o2o_review_binding_history(checkpoint))


def _o2o_item_ready(item):
    options = item.get("neutral_json_co_reference_options") or {}
    endpoints = item.get("existing_endpoint_candidates", [])
    return bool(options.get("options")) or (
        len(endpoints) == 2 and all(side.get("objects") for side in endpoints)
    )


def _o2o_review_binding_eligible(item, history):
    """At most one revisit, only after a relevant binding changes and is ready."""
    if not history:
        if (item.get("authored_mapping_binding_review") or {}).get("requires_review"):
            return True
        decision = item.get("prior_decision") or {}
        return not (
            decision.get("disposition") == "excluded"
            and decision.get("basis")
            not in {"business_meaning_unverified", "no_event_clock"}
        )
    signature = item.get("endpoint_binding_signature")
    return (
        len(history) < 2
        and None not in history
        and isinstance(signature, str)
        and signature not in history
        and (
            _o2o_item_ready(item)
            or (item.get("authored_mapping_binding_review") or {}).get(
                "requires_review"
            )
        )
    )


def _record_o2o_review_bindings(schema, proposal, selection, checkpoint, needs):
    from app.agents.o2o_planning import o2o_decision_work

    reviews = [n for n in needs if n.requesting_component == "source_o2o_decision"]
    if not reviews:
        return
    active = {item_id for need in reviews for item_id in need.decision_item_ids}
    work = o2o_decision_work(
        schema,
        proposal,
        selection,
        active_item_ids=active,
        maximum_items=24,
        include_excluded=True,
    )
    signatures = {
        item["item_id"]: item["endpoint_binding_signature"] for item in work["items"]
    }
    audit = checkpoint.investigation_summary.setdefault(
        "o2o_review_binding_signatures", {}
    )
    for need in reviews:
        audit[need.need_id] = {
            item_id: signatures[item_id]
            for item_id in need.decision_item_ids
            if item_id in signatures
        }


def _piggyback_o2o_needs(
    needs,
    schema,
    proposal,
    selection,
    checkpoint,
    *,
    maximum_needs=3,
    automatic=False,
):
    """Share an ordinary revision; never replace explicit or blocking questions."""
    if (
        not needs
        or maximum_needs < 2
        or any(need.blocking for need in needs)
        or any(need.requesting_component == "source_o2o_decision" for need in needs)
    ):
        return needs
    ordinary = list(needs)
    if len(ordinary) >= maximum_needs:
        if not automatic or sum(need.blocking for need in ordinary) >= maximum_needs:
            return needs
        ordinary = sorted(ordinary, key=lambda need: not need.blocking)[
            : maximum_needs - 1
        ]
    ordinary = _bounded_decision_batch(ordinary)
    existing_ids = {item_id for need in ordinary for item_id in need.decision_item_ids}
    capacity = 24 - len(existing_ids)
    if capacity <= 0:
        return needs
    review = _o2o_review_needs(
        schema,
        proposal,
        selection,
        checkpoint,
        maximum_items=capacity,
        ready_only=True,
        exclude_item_ids=existing_ids,
    )
    if not review:
        return needs
    return [*ordinary, review[0]]


def _reserve_final_blueprint_finalization(plan, *, round_number, maximum_rounds):
    """Spend the last existing nonblocking round on a completion decision."""
    if (
        round_number != maximum_rounds
        or round_number <= 1
        or any(need.blocking for need in plan.evidence_needs)
        or not plan.evidence_needs
        or _is_finalization_pass(plan)
    ):
        return plan, None
    identifier = (
        "plan-completion-"
        + artifact_signature(plan.partial_blueprint_proposal).removeprefix("sha256:")[
            :24
        ]
    )
    tables = sorted(
        {
            mapping.source_table
            for mapping in [
                *plan.partial_blueprint_proposal.object_mappings,
                *plan.partial_blueprint_proposal.event_mappings,
            ]
        }
        | {table for need in plan.evidence_needs for table in need.tables}
    )
    need = EvidenceNeed(
        need_id=identifier,
        stage=EvidenceStage.AGENT_3,
        requesting_component="blueprint_finalization",
        question_type=EvidenceQuestionType.REPRESENTATIVE_VALUES,
        tables=tables,
        expected_result_shape=EvidenceResultShape.ROWS,
        question=(
            "This is the final available A3 round. Can the current supported "
            "draft be explicitly finalized while optional work stays unresolved? "
            "Otherwise name the concrete blocking evidence still missing."
        ),
        rationale=(
            "All current evidence needs are nonblocking. A bounded completion "
            "decision must not be starved by optional source investigations. "
            "Deferred needs remain recorded; no fresh source observation is supplied."
        ),
        decision_to_support=(
            "Explicitly finalize the current draft with no pending needs, retaining "
            "uncertainties and item-level omissions, or supply a concrete blocking "
            "typed need. Do not restore an older draft, guess optional mappings, "
            "invent citations or remove supported facts to obtain an export. "
            "An executable draft flag is not proof that Blueprint, SQL or "
            "full-source checks passed; all normal downstream checks remain "
            "mandatory, including complete source-reference contract metadata."
        ),
        blocking=False,
    )
    # Completion and two existing no-query interpretation batches share the
    # same provider call. Keep one O2O batch when present, then the first cached
    # source/payload batch; do not let completion starve its first interpretation.
    # The existing round-robin limiter shares 24 item IDs across both batches.
    # Every original need stays in the saved audit/full ledger, including items
    # outside the retained batch. No fresh SQL or additional round is scheduled.
    reviews = [
        n
        for n in plan.evidence_needs
        if n.requesting_component
        in {
            "source_o2o_decision",
            "source_coverage_decision",
            "source_payload_decision",
        }
    ]
    relation_review = next(
        (n for n in reviews if n.requesting_component == "source_o2o_decision"),
        None,
    )
    cached_reviews = [
        n for n in reviews if n.requesting_component != "source_o2o_decision"
    ]
    reviews = [
        *([relation_review] if relation_review is not None else []),
        *cached_reviews[: 2 - int(relation_review is not None)],
    ]
    reviews = _bounded_decision_batch(reviews, maximum_items=24)
    reviews = [n for n in reviews if n.decision_item_ids]
    relation_review = next(
        (n for n in reviews if n.requesting_component == "source_o2o_decision"),
        None,
    )
    retained = [need, *reviews]
    audit = {
        "strategy": "last_nonblocking_round_blueprint_finalization@2",
        "controller_feedback_only": True,
        "new_source_evidence": False,
        "round_number": round_number,
        "maximum_rounds": maximum_rounds,
        "deferred_core_need_ids": [n.need_id for n in plan.evidence_needs],
        "deferred_core_needs": [n.model_dump(mode="json") for n in plan.evidence_needs],
        "draft_signature": artifact_signature(plan.partial_blueprint_proposal),
        "executable_draft_present": plan.executable_blueprint is not None,
        "retained_o2o_need_ids": [relation_review.need_id]
        if relation_review is not None
        else [],
        "retained_o2o_item_ids": relation_review.decision_item_ids
        if relation_review is not None
        else [],
        "retained_source_review_need_ids": [n.need_id for n in reviews],
        "retained_review_item_ids": list(
            dict.fromkeys(item_id for n in reviews for item_id in n.decision_item_ids)
        ),
        "interpretation": (
            "Optional work stays in the full source ledger and saved scheduler. "
            "No additional round, query, permission or semantic completeness credit."
        ),
    }
    return plan.model_copy(update={"evidence_needs": retained}), audit


def _reserve_final_payload_review(
    plan, schema, selection, checkpoint, *, round_number, maximum_rounds
):
    """One final optional payload batch cannot displace a blocking investigation."""
    if (
        round_number != maximum_rounds
        or round_number <= 1
        or plan.executable_blueprint is None
        or any(need.blocking for need in plan.evidence_needs)
        or _is_payload_review_pass(plan)
        or _is_o2o_review_pass(plan)
        or _is_finalization_pass(plan)
    ):
        return plan, None
    from app.validation.semantic_coverage import source_coverage

    report = source_coverage(schema, plan.partial_blueprint_proposal, selection)
    needs = _payload_review_needs(report, plan.partial_blueprint_proposal, checkpoint)
    if not needs:
        return plan, None
    audit = {
        "strategy": "last_nonblocking_round_payload_review@1",
        "controller_feedback_only": True,
        "new_source_evidence": False,
        "round_number": round_number,
        "maximum_rounds": maximum_rounds,
        "active_payload_item_ids": needs[0].decision_item_ids,
        "deferred_core_need_ids": [need.need_id for need in plan.evidence_needs],
        "deferred_core_needs": [
            need.model_dump(mode="json") for need in plan.evidence_needs
        ],
        "accounting_status": report["accounting_status"],
        "interpretation": (
            "Core omissions stay in the full source ledger. No additional round, "
            "query or semantic completeness credit is granted by this scheduling."
        ),
    }
    return plan.model_copy(update={"evidence_needs": needs[:1]}), audit


def _payload_review_needs(report, proposal, checkpoint):
    """Review each mapped-source payload item once, after core coverage checks."""
    from app.validation.semantic_coverage import event_payload_items

    attempted = {
        item_id
        for evidence_round in checkpoint.rounds
        if not evidence_round.request_ids
        for item_id in evidence_round.decision_item_ids
    }
    groups = {}
    for item in event_payload_items(report, proposal):
        if item["item_id"] not in attempted:
            table, _, column = item["source"].partition(".")
            groups.setdefault(table, []).append((item["item_id"], column))
    return [
        EvidenceNeed(
            need_id="payload-review-"
            + stable_signature((table, entries)).removeprefix("sha256:")[:24],
            stage=EvidenceStage.AGENT_3,
            requesting_component="source_payload_decision",
            question_type=EvidenceQuestionType.REPRESENTATIVE_VALUES,
            tables=[table],
            columns={table: [column for _, column in entries[:24]]},
            decision_item_ids=[item_id for item_id, _ in entries[:24]],
            expected_result_shape=EvidenceResultShape.ROWS,
            question=(
                "Review these already inspected source columns as event payload. "
                "A composite occurrence key or source_pk string does not export "
                "its components as typed OCEL attributes."
            ),
            rationale="One bounded review of undecided mapped-event payload.",
            decision_to_support=(
                "Use inspected column/type evidence to add justified typed "
                "attributes, or record an exact item-level identity-only, "
                "outside-scope or unresolved decision with available evidence. "
                "Do not invent meaning, attribute history or new database facts."
            ),
            blocking=False,
        )
        for table, entries in groups.items()
    ]


def _result(
    current: BlueprintPlanningEnvelope,
    checkpoint: EvidenceLoopCheckpoint,
    traces: list[AgentStepTrace],
) -> Agent3EvidenceLoopResult:
    return Agent3EvidenceLoopResult(
        planning_envelope=current,
        executable_blueprint=current.executable_blueprint,
        checkpoint=checkpoint,
        traces=traces,
    )


def _write_artifact(path: Path, artifact) -> None:
    atomic_write_text(path, artifact.to_json() + "\n")


def _write_final_artifacts(
    evidence_directory: Path,
    current: BlueprintPlanningEnvelope,
    checkpoint: EvidenceLoopCheckpoint,
) -> None:
    _write_artifact(evidence_directory / "final_plan.json", current)
    if current.executable_blueprint is not None:
        _write_artifact(
            evidence_directory / "final_executable_blueprint.json",
            current.executable_blueprint,
        )
    if checkpoint.blueprint_evidence_manifest is not None:
        _write_artifact(
            evidence_directory / "evidence_manifest.json",
            checkpoint.blueprint_evidence_manifest,
        )
