import json
import math
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Lock, RLock
from uuid import uuid4

import yaml

from app.agents import (
    AgentExecutionError,
    BlueprintAgent,
    CandidateProcessAgent,
    CandidateRepairAgent,
    ProcessSelectionAgent,
    PromptLoader,
    SQLGenerationAgent,
    ValidationRepairAgent,
)
from app.config import (
    DEFAULT_CONFIG_PATH,
    AgentConfig,
    AgentsConfig,
    AppConfig,
    LLMConfig,
    load_config,
)
from app.costs import summarize_trace_costs
from app.datasets.manager import REPO_ROOT, DatasetManager
from app.domain.models import (
    AgentStepTrace,
    ExtractionBlueprint,
    ProcessCandidate,
    ProcessCandidateList,
    ProcessSelection,
    RepairAttempt,
    RepairHistory,
    RepairPolicy,
    RepairStrategy,
    SchemaContext,
    SQLExecutionResult,
    SQLGenerationResult,
    TerminationReason,
    ValidationIssue,
    ValidationReport,
    WorkflowRunMetadata,
    WorkflowRunState,
)
from app.evidence.models import EvidenceLoopCheckpoint, EvidencePolicy
from app.llm.factory import create_llm_provider
from app.llm.providers import MockProvider
from app.llm.types import LLMProvider, LLMProviderError
from app.ocel import (
    OCEL2ExportError,
    OCELBuilder,
    OCELConstructionError,
    OCELExporter,
    OCELExportIOError,
    OCELLog,
    OCELQualityReporter,
    intermediate_tables_from_sql_execution_results,
)
from app.reproducibility import get_git_commit_hash
from app.validation import (
    BlueprintLifecycleCoverageValidator,
    CandidateCoverageValidator,
    EvidenceResolutionReport,
    EvidenceResolutionRouter,
    MaterializedDataValidator,
    RepairCoordinator,
    RepairProductionError,
    RepairProposal,
    SQLExecutionTool,
    SQLPreviewExecutor,
    SQLPreviewReport,
    ValidationPipeline,
    apply_blueprint_repair_plan,
    apply_candidate_repair_plan,
    blueprint_repair_decision,
    build_schema_evidence_catalog,
    execution_guided_blueprint_repair_plan,
    stable_artifact_signature,
    stable_issue_signature,
    stable_operation_signature,
    validate_and_apply_hybrid_blueprint_plan,
)
from app.validation.repair_coordinator import compatible_targeted_issue_batch
from app.validation.repair_dispatch import (
    focused_repair_issue,
    semantic_repair_dispatch,
)
from app.workflow.evidence_observability import (
    evidence_overview,
    evidence_round_detail,
)
from app.workflow.execution import isolated_execution
from app.workflow.progress import (
    activate_stage,
    cancel_workflow,
    complete_workflow,
    create_workflow_progress,
    fail_active_stage,
    restore_legacy_progress,
    skip_stage,
    update_stage_attempt,
)
from app.workflow.repair_pair_context import persist_repair_pair_context
from app.workflow.schemas import (
    EvidenceOverviewResponse,
    EvidenceRoundDetailResponse,
    WorkflowRunPage,
    WorkflowRunRequest,
    WorkflowRunStatus,
    WorkflowRunSummary,
)
from app.workflow.storage import (
    MATERIALIZED_ROWS_FILENAME,
    atomic_write_text,
    compact_sql_execution_results,
    load_sql_execution_results,
    write_sql_execution_artifacts,
)

DEFAULT_RUNS_ROOT = REPO_ROOT / "outputs" / "runs"
AUTOMATIC_SELECTION_REVIEW_CODES = {
    "candidate_relevant_tables_disconnected",
    "candidate_scope_dominated_by_empty_tables",
    "candidate_without_populated_relevant_tables",
    "candidate_unknown_table_reference",
}


class WorkflowRunNotFoundError(Exception):
    pass


class WorkflowConfigurationError(Exception):
    pass


class WorkflowSelectionConflictError(Exception):
    pass


class WorkflowCancellationConflictError(Exception):
    pass


class WorkflowRunCancelledError(Exception):
    """Internal cooperative-stop signal raised at persisted checkpoints."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        super().__init__(f"Workflow run cancelled: {run_id}")


@dataclass(frozen=True)
class BlueprintRepairLoopResult:
    """Tuple-compatible result with explicit repair termination diagnostics."""

    blueprint: ExtractionBlueprint
    history: RepairHistory
    validation_issues: list[ValidationIssue]
    termination_reason: TerminationReason
    error_message: str | None = None

    def __iter__(self):
        yield self.blueprint
        yield self.history
        yield self.validation_issues


class WorkflowRunner:
    """Coordinates one reproducible workflow run and its persisted artifacts."""

    def __init__(
        self,
        dataset_manager: DatasetManager | None = None,
        output_root: Path | str = DEFAULT_RUNS_ROOT,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
        llm_provider: LLMProvider | None = None,
        prompt_root: Path | str | None = None,
    ) -> None:
        self.dataset_manager = dataset_manager or DatasetManager()
        self.output_root = Path(output_root)
        self.config_path = Path(config_path)
        self._injected_llm_provider = llm_provider
        self.llm_provider = llm_provider or MockProvider()
        self.sql_execution_tool = SQLExecutionTool(self.dataset_manager)
        self.validation_pipeline = ValidationPipeline()
        self.candidate_coverage_validator = CandidateCoverageValidator()
        self.blueprint_lifecycle_coverage_validator = (
            BlueprintLifecycleCoverageValidator()
        )
        self.repair_coordinator = RepairCoordinator[ExtractionBlueprint]()
        self.candidate_repair_coordinator = RepairCoordinator[ProcessCandidate]()
        self.ocel_builder = OCELBuilder()
        self.ocel_exporter = OCELExporter()
        self._llm_max_retries = 1
        self._llm_request_timeout_seconds = 60
        self._llm_options = None
        self._selection_locks: dict[str, Lock] = {}
        self._selection_locks_guard = Lock()
        self._state_locks: dict[str, RLock] = {}
        self._state_locks_guard = Lock()
        self._cancellation_events: dict[str, Event] = {}
        self._cancellation_events_guard = Lock()

        self.prompt_loader = (
            PromptLoader(prompt_root) if prompt_root is not None else None
        )
        self.candidate_process_agent = CandidateProcessAgent(
            self.llm_provider,
            prompt_loader=self.prompt_loader,
        )
        self.candidate_repair_agent = CandidateRepairAgent(
            self.llm_provider,
            prompt_loader=self.prompt_loader,
        )
        self.process_selection_agent = ProcessSelectionAgent(
            self.llm_provider,
            prompt_loader=self.prompt_loader,
        )
        self.blueprint_agent = BlueprintAgent(
            self.llm_provider,
            prompt_loader=self.prompt_loader,
        )
        self.sql_generation_agent = SQLGenerationAgent()
        self.validation_repair_agent = ValidationRepairAgent(
            self.llm_provider,
            prompt_loader=self.prompt_loader,
        )

    @isolated_execution
    def create_run(self, request: WorkflowRunRequest) -> WorkflowRunState:
        """Start a workflow run, optionally pausing after Agent 1 for selection."""
        app_config = load_config(self.config_path)
        self._llm_options = app_config.llm
        self._llm_max_retries = app_config.llm.max_retries
        self._llm_request_timeout_seconds = app_config.llm.request_timeout_seconds
        manual_process_selection = _manual_process_selection_enabled(
            request,
            app_config,
        )
        if request.selected_process_name or request.selected_candidate_id:
            raise WorkflowConfigurationError(
                "A selected candidate cannot be provided when creating a workflow "
                "run. Start the run first, then use "
                "POST /workflow/runs/{run_id}/select-process after Agent 1 has "
                "produced candidates."
            )

        now = datetime.now(UTC)
        dataset_provenance = self.dataset_manager.source_provenance(
            request.dataset_id,
            captured_at=now,
        )
        effective_agents = _effective_agent_configs(request, app_config)
        evidence_policy = _effective_evidence_policy(request, app_config.evidence)
        enable_agent_1_evidence = evidence_policy.enabled and (
            evidence_policy.enhanced_profiling_enabled
            or evidence_policy.adaptive_evidence_enabled
        )
        enable_agent_3_evidence = (
            evidence_policy.enabled and evidence_policy.adaptive_evidence_enabled
        )
        enable_repair = (
            request.enable_repair
            if request.enable_repair is not None
            else app_config.workflow.enable_repair
        )
        max_repair_attempts = (
            request.max_repair_attempts
            if request.max_repair_attempts is not None
            else app_config.workflow.max_repair_attempts
        )
        enable_candidate_repair = (
            request.enable_candidate_repair
            if request.enable_candidate_repair is not None
            else app_config.workflow.enable_candidate_repair
        )
        max_candidate_repair_attempts = (
            request.max_candidate_repair_attempts
            if request.max_candidate_repair_attempts is not None
            else app_config.workflow.max_candidate_repair_attempts
        )
        candidate_repair_strategy = (
            request.candidate_repair_strategy
            or app_config.workflow.candidate_repair_strategy
        )
        blueprint_repair_strategy = (
            request.blueprint_repair_strategy
            or app_config.workflow.blueprint_repair_strategy
        )
        local_clock_policy = (
            request.local_clock_policy or app_config.workflow.local_clock_policy
        )
        enable_post_sql_repair = (
            request.enable_post_sql_repair
            if request.enable_post_sql_repair is not None
            else app_config.workflow.enable_post_sql_repair
        )
        max_post_sql_repair_attempts = (
            request.max_post_sql_repair_attempts
            if request.max_post_sql_repair_attempts is not None
            else app_config.workflow.max_post_sql_repair_attempts
        )
        self._configure_candidate_process_agent(effective_agents.agent_1)
        if enable_candidate_repair and max_candidate_repair_attempts > 0:
            self._configure_candidate_repair_agent(
                effective_agents.agent_1,
                candidate_repair_strategy,
            )
        if (
            enable_repair
            and max_repair_attempts > 0
            and blueprint_repair_strategy == "hybrid"
        ):
            self._configure_hybrid_blueprint_repair_agent(effective_agents.agent_3)

        run_id = request.run_id or f"run-{uuid4().hex}"
        self._register_run_cancellation(run_id)
        run_dir = self._run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=False)

        config_payload = {
            "local_clock_policy": local_clock_policy,
            "enable_review_pause": request.enable_review_pause,
            "llm_reasoning_effort": app_config.llm.reasoning_effort,
            "llm_native_structured_output": app_config.llm.native_structured_output,
            "run_id": run_id,
            "dataset_id": request.dataset_id,
            "dataset_source": dataset_provenance.model_dump(mode="json"),
            "human_in_the_loop": manual_process_selection,
            "manual_process_selection": manual_process_selection,
            "selected_process_name": None,
            "selected_candidate_id": None,
            "enable_repair": enable_repair,
            "max_repair_attempts": max_repair_attempts,
            "enable_candidate_repair": enable_candidate_repair,
            "max_candidate_repair_attempts": max_candidate_repair_attempts,
            "candidate_repair_strategy": candidate_repair_strategy,
            "blueprint_repair_strategy": blueprint_repair_strategy,
            "enable_post_sql_repair": enable_post_sql_repair,
            "max_post_sql_repair_attempts": max_post_sql_repair_attempts,
            "materialized_fanout_ratio_threshold": (
                app_config.workflow.materialized_fanout_ratio_threshold
            ),
            "sample_limit": request.sample_limit,
            "llm_max_retries": app_config.llm.max_retries,
            "llm_request_timeout_seconds": (app_config.llm.request_timeout_seconds),
            "max_repair_iterations": max_post_sql_repair_attempts,
            "evidence": evidence_policy.model_dump(mode="json"),
            "agent_1": asdict(effective_agents.agent_1),
            "agent_3": asdict(effective_agents.agent_3),
            "agent_1_model_override": (
                request.agent_1_model
                if (
                    effective_agents.agent_1.mode == "llm"
                    or (enable_candidate_repair and max_candidate_repair_attempts > 0)
                )
                else None
            ),
            "agent_1_provider_override": (
                request.agent_1_provider
                if (
                    effective_agents.agent_1.mode == "llm"
                    or (enable_candidate_repair and max_candidate_repair_attempts > 0)
                )
                else None
            ),
            "agent_3_model_override": (
                request.agent_3_model
                if (
                    effective_agents.agent_3.mode == "llm"
                    or (
                        enable_repair
                        and max_repair_attempts > 0
                        and blueprint_repair_strategy == "hybrid"
                    )
                )
                else None
            ),
            "agent_3_provider_override": (
                request.agent_3_provider
                if (
                    effective_agents.agent_3.mode == "llm"
                    or (
                        enable_repair
                        and max_repair_attempts > 0
                        and blueprint_repair_strategy == "hybrid"
                    )
                )
                else None
            ),
        }
        config_snapshot = self._config_snapshot(
            app_config,
            effective_agents,
            config_payload,
        )
        git_commit_hash = get_git_commit_hash()
        agent_traces: list[AgentStepTrace] = []
        schema_context = None
        state = WorkflowRunState(
            local_clock_policy=local_clock_policy,
            run_id=run_id,
            dataset_id=request.dataset_id,
            dataset_provenance=dataset_provenance,
            git_commit_hash=git_commit_hash,
            config=config_payload,
            config_snapshot=config_snapshot,
            workflow_variant=_workflow_variant(effective_agents),
            human_in_the_loop=manual_process_selection,
            manual_process_selection=manual_process_selection,
            enable_repair=enable_repair,
            max_repair_attempts=max_repair_attempts,
            enable_candidate_repair=enable_candidate_repair,
            max_candidate_repair_attempts=max_candidate_repair_attempts,
            candidate_repair_strategy=candidate_repair_strategy,
            blueprint_repair_strategy=blueprint_repair_strategy,
            enable_post_sql_repair=enable_post_sql_repair,
            max_post_sql_repair_attempts=max_post_sql_repair_attempts,
            materialized_fanout_ratio_threshold=(
                app_config.workflow.materialized_fanout_ratio_threshold
            ),
            max_repair_iterations=max_post_sql_repair_attempts,
            current_step="schema_context_preparation",
            status="running",
            progress=create_workflow_progress(
                manual_process_selection=manual_process_selection,
                enable_candidate_repair=enable_candidate_repair,
                max_candidate_repair_attempts=max_candidate_repair_attempts,
                enable_blueprint_repair=enable_repair,
                max_blueprint_repair_attempts=max_repair_attempts,
                enable_post_sql_repair=enable_post_sql_repair,
                max_post_sql_repair_attempts=max_post_sql_repair_attempts,
                enable_agent_1_evidence=enable_agent_1_evidence,
                max_agent_1_evidence_rounds=min(
                    2,
                    evidence_policy.max_rounds_per_stage,
                ),
                enable_agent_3_evidence=enable_agent_3_evidence,
                max_agent_3_evidence_rounds=evidence_policy.max_rounds_per_stage,
                enable_sql_preview=evidence_policy.sql_preview_enabled,
                now=now,
            ),
            candidate_repair_history=RepairHistory(),
            repair_history=RepairHistory(),
            agent_traces=agent_traces,
            output_paths={},
            created_at=now,
            updated_at=now,
        )
        self._finalize_and_write_state(run_dir, config_payload, state)

        try:
            schema_context = (
                self.dataset_manager.inspect_schema_discovery(
                    request.dataset_id, sample_limit=request.sample_limit
                )
                if enable_agent_1_evidence
                else self.dataset_manager.inspect_schema(
                    request.dataset_id,
                    sample_limit=request.sample_limit,
                )
            )
            from app.evidence.registry import bind_probe_source

            bind_probe_source(
                schema_context, request.dataset_id, dataset_provenance.sha256
            )
            from app.validation.local_clocks import policy_context

            schema_context.metadata["local_clock_policy"] = policy_context(
                local_clock_policy
            )
            if request.extraction_input_context is not None:
                schema_context.metadata["extraction_input_context"] = (
                    request.extraction_input_context.model_dump(mode="json")
                )
            schema_evidence_catalog = build_schema_evidence_catalog(schema_context)
            state.schema_context = schema_context
            state.schema_evidence_catalog = schema_evidence_catalog
            activate_stage(state, "agent_1_candidate_processes")
            self._finalize_and_write_state(run_dir, config_payload, state)
            process_candidates = self.candidate_process_agent.run(schema_context)
            self._append_latest_trace(agent_traces, self.candidate_process_agent)
            state.process_candidates = process_candidates
            state.agent_traces = agent_traces
            if enable_agent_1_evidence:
                from app.evidence.agent1_loop import Agent1EvidenceCoordinator
                from app.evidence.profiling import EvidenceProfiler
                from app.evidence.service import EvidenceProbeService
                from app.evidence.sql_sandbox import EvidenceSQLSandbox
                from app.evidence.store import EvidenceStore

                activate_stage(state, "agent_1_evidence")
                self._finalize_and_write_state(run_dir, config_payload, state)
                source = self.dataset_manager.resolve_source_path(
                    self.dataset_manager.load_metadata(request.dataset_id)
                )
                coordinator = Agent1EvidenceCoordinator(
                    profiler=EvidenceProfiler(),
                    probe_service=EvidenceProbeService(
                        datasets=self.dataset_manager,
                        sandbox=EvidenceSQLSandbox([source.parent]),
                        store=EvidenceStore(self.output_root / ".evidence-cache"),
                    ),
                )

                def persist_agent_1_checkpoint(
                    checkpoint: EvidenceLoopCheckpoint,
                ) -> None:
                    self._append_latest_trace(
                        agent_traces,
                        self.candidate_process_agent,
                    )
                    state.agent_1_evidence_checkpoint = checkpoint.model_dump(
                        mode="json"
                    )
                    state.agent_traces = agent_traces
                    self._finalize_and_write_state(run_dir, config_payload, state)

                evidence_result = coordinator.run(
                    schema=schema_context,
                    catalog=schema_evidence_catalog,
                    initial_candidates=process_candidates,
                    agent=self.candidate_process_agent,
                    policy=evidence_policy,
                    run_id=run_id,
                    dataset_id=request.dataset_id,
                    dataset_hash=dataset_provenance.sha256,
                    run_directory=run_dir,
                    on_checkpoint=persist_agent_1_checkpoint,
                    total_run_actual_usd=state.total_cost_usd or 0.0,
                )
                process_candidates = evidence_result.candidates
                for trace in evidence_result.traces:
                    if trace not in agent_traces:
                        agent_traces.append(trace)
                state.agent_1_evidence_checkpoint = (
                    evidence_result.checkpoint.model_dump(mode="json")
                )
            candidate_coverage_report = self.candidate_coverage_validator.validate(
                schema_context,
                process_candidates,
                evidence_catalog=schema_evidence_catalog,
            )
            state.process_candidates = process_candidates
            state.candidate_coverage_report = candidate_coverage_report
            state.agent_traces = agent_traces
        except LLMProviderError as exc:
            self._append_latest_trace(agent_traces, self.candidate_process_agent)
            state.schema_context = schema_context
            state.agent_traces = agent_traces
            state.failure_reason = exc.user_message
            state.failure_details = _provider_failure_details(
                exc,
                stage=state.current_step,
            )
            fail_active_stage(state, description=exc.user_message)
            self._finalize_and_write_state(run_dir, config_payload, state)
            raise
        except AgentExecutionError as exc:
            state.failure_reason = str(exc)
            state.failure_details = _workflow_failure_details(
                exc,
                state.current_step,
            )
            fail_active_stage(state, description=str(exc))
            self._finalize_and_write_state(run_dir, config_payload, state)
            raise WorkflowConfigurationError(str(exc)) from exc
        except Exception as exc:
            state.failure_reason = _workflow_failure_reason(exc, state.current_step)
            state.failure_details = _workflow_failure_details(exc, state.current_step)
            fail_active_stage(state, description=state.failure_reason)
            self._finalize_and_write_state(run_dir, config_payload, state)
            raise

        if manual_process_selection:
            # Manual runs deliberately stop here: the candidate list belongs to this
            # run and must be chosen before downstream artifacts are created.
            activate_stage(state, "manual_process_selection", waiting=True)
            self._finalize_and_write_state(run_dir, config_payload, state)
            return state

        activate_stage(state, "process_selection")
        self._finalize_and_write_state(run_dir, config_payload, state)
        return self._continue_run_safely(
            state=state,
            run_dir=run_dir,
            selected_process_name=None,
            selection_is_manual=False,
        )

    @isolated_execution
    def select_process(
        self,
        run_id: str,
        selected_process_name: str | None = None,
        *,
        selected_candidate_id: str | None = None,
    ) -> WorkflowRunState:
        """Continue a paused manual run using one of its own Agent 1 candidates."""
        selection_lock = self._selection_lock(run_id)
        with selection_lock:
            state = self.get_run(run_id)
            self._llm_options = replace(
                load_config(self.config_path).llm,
                reasoning_effort=state.config.get("llm_reasoning_effort"),
                native_structured_output=state.config.get(
                    "llm_native_structured_output", True
                ),
            )
            self._ensure_run_cancellation(run_id)
            restore_legacy_progress(state)
            if state.manual_process_selection_consumed:
                persisted_name = (
                    state.process_selection.selected_process_name
                    if state.process_selection is not None
                    else None
                )
                persisted_id = (
                    state.process_selection.selected_candidate_id
                    if state.process_selection is not None
                    else None
                )
                same_selection = (
                    selected_candidate_id is not None
                    and persisted_id == selected_candidate_id
                ) or (
                    selected_candidate_id is None
                    and persisted_name == selected_process_name
                )
                if same_selection:
                    if state.status in {"completed", "failed", "cancelled"}:
                        return state
                    if not _is_recoverable_manual_resume(state):
                        return state
                    if state.process_selection is None:
                        raise WorkflowConfigurationError(
                            "Consumed manual process selection is missing its "
                            "persisted ProcessSelection artifact."
                        )
                    self._llm_max_retries = _llm_max_retries_from_state(state)
                    self._llm_request_timeout_seconds = (
                        _llm_request_timeout_seconds_from_state(state)
                    )
                    return self._continue_run_safely(
                        state=state,
                        run_dir=self._run_dir(run_id),
                        selected_process_name=selected_process_name,
                        selection_is_manual=True,
                        accepted_process_selection=state.process_selection,
                    )
                raise WorkflowSelectionConflictError(
                    "Manual process selection has already been consumed for this "
                    f"workflow run using '{persisted_name or 'another candidate'}'."
                )
            if state.status != "waiting_for_process_selection":
                raise WorkflowSelectionConflictError(
                    "Workflow run is not waiting for process selection. "
                    f"Current status is '{state.status}'."
                )
            if state.schema_context is None:
                raise WorkflowConfigurationError(
                    "Workflow run cannot continue because schema_context is missing."
                )
            if state.process_candidates is None:
                raise WorkflowConfigurationError(
                    "Workflow run cannot continue because process_candidates are "
                    "missing."
                )

            selected_candidate = next(
                (
                    candidate
                    for candidate in state.process_candidates.candidates
                    if (
                        selected_candidate_id is not None
                        and candidate.candidate_id == selected_candidate_id
                    )
                    or (
                        selected_candidate_id is None
                        and candidate.name == selected_process_name
                    )
                ),
                None,
            )
            if selected_candidate is None:
                available_names = [
                    candidate.name for candidate in state.process_candidates.candidates
                ]
                available_ids = [
                    candidate.candidate_id
                    for candidate in state.process_candidates.candidates
                ]
                available = ", ".join(available_names)
                raise WorkflowConfigurationError(
                    "The selected candidate must match a candidate generated by "
                    f"this workflow run. Available candidates: {available}. Available "
                    f"IDs: {', '.join(item for item in available_ids if item)}."
                )
            selected_process_name = selected_candidate.name
            selected_candidate_id = selected_candidate.candidate_id

            run_dir = self._run_dir(run_id)
            activate_stage(state, "process_selection")
            self._finalize_and_write_state(run_dir, state.config, state)
            try:
                process_selection = self.process_selection_agent.run(
                    state.process_candidates,
                    selected_process_name=selected_process_name,
                    selected_candidate_id=selected_candidate_id,
                    human_in_the_loop=True,
                )
            except AgentExecutionError as exc:
                state.failure_reason = str(exc)
                state.failure_details = _workflow_failure_details(
                    exc,
                    state.current_step,
                )
                fail_active_stage(state, description=str(exc))
                self._finalize_and_write_state(run_dir, state.config, state)
                raise WorkflowConfigurationError(str(exc)) from exc

            agent_traces = list(state.agent_traces)
            self._append_latest_trace(agent_traces, self.process_selection_agent)
            state.config["selected_process_name"] = selected_process_name
            state.config["selected_candidate_id"] = selected_candidate_id
            run_snapshot = state.config_snapshot.setdefault("run", {})
            if isinstance(run_snapshot, dict):
                run_snapshot["selected_process_name"] = selected_process_name
                run_snapshot["selected_candidate_id"] = selected_candidate_id
            state.process_selection = process_selection
            state.candidate_coverage_report = (
                self.candidate_coverage_validator.validate(
                    state.schema_context,
                    state.process_candidates,
                    selected_candidate_name=selected_process_name,
                    selected_candidate_id=selected_candidate_id,
                    evidence_catalog=state.schema_evidence_catalog,
                )
            )
            state.manual_process_selection_consumed = True
            state.selection_review_required = False
            state.agent_traces = agent_traces
            activate_stage(state, "candidate_coverage_validation")
            self._finalize_and_write_state(run_dir, state.config, state)
            self._llm_max_retries = _llm_max_retries_from_state(state)
            self._llm_request_timeout_seconds = _llm_request_timeout_seconds_from_state(
                state
            )
            return self._continue_run_safely(
                state=state,
                run_dir=run_dir,
                selected_process_name=selected_process_name,
                selection_is_manual=True,
                accepted_process_selection=process_selection,
            )

    @isolated_execution
    def recover_run(self, run_id, request):
        from app.workflow.recovery import recover

        return recover(self, run_id, request)

    @isolated_execution
    def propose_review(self, run_id, feedback):
        from app.workflow.recovery import propose_review

        return propose_review(self, run_id, feedback)

    def _continue_run_safely(
        self,
        *,
        state: WorkflowRunState,
        run_dir: Path,
        selected_process_name: str | None,
        selection_is_manual: bool,
        accepted_process_selection: ProcessSelection | None = None,
        resume_blueprint: ExtractionBlueprint | None = None,
    ) -> WorkflowRunState:
        """Continue once and turn every downstream failure into terminal state."""
        try:
            return self._continue_run_after_process_selection(
                state=state,
                run_dir=run_dir,
                selected_process_name=selected_process_name,
                selection_is_manual=selection_is_manual,
                accepted_process_selection=accepted_process_selection,
                resume_blueprint=resume_blueprint,
            )
        except Exception as exc:
            self._append_failure_trace(state)
            state.failure_reason = _workflow_failure_reason(exc, state.current_step)
            state.failure_details = _workflow_failure_details(exc, state.current_step)
            if state.progress is not None:
                fail_active_stage(state, description=state.failure_reason)
            else:
                state.status = "failed"
                state.updated_at = datetime.now(UTC)
            self._finalize_and_write_state(run_dir, state.config, state)
            return state

    def _append_failure_trace(self, state: WorkflowRunState) -> None:
        agent = None
        if state.current_step == "agent_3_blueprint":
            agent = self.blueprint_agent
        elif state.current_step == "agent_3_evidence":
            agent = self.blueprint_agent
        elif state.current_step == "agent_3_blueprint_repair":
            agent = self.validation_repair_agent
        elif state.current_step == "post_sql_repair":
            agent = self.sql_generation_agent
        elif state.current_step == "selected_candidate_repair":
            agent = self.candidate_repair_agent
        elif state.current_step == "agent_4_sql_generation":
            agent = self.sql_generation_agent
        elif state.current_step == "agent_2_process_selection":
            agent = self.process_selection_agent
        trace = getattr(agent, "last_trace", None)
        if not isinstance(trace, AgentStepTrace):
            return
        if any(
            existing.started_at == trace.started_at
            and existing.agent_name == trace.agent_name
            for existing in state.agent_traces
        ):
            return
        state.agent_traces.append(trace)

    def _continue_run_after_process_selection(
        self,
        state: WorkflowRunState,
        run_dir: Path,
        selected_process_name: str | None,
        selection_is_manual: bool,
        accepted_process_selection: ProcessSelection | None = None,
        resume_blueprint: ExtractionBlueprint | None = None,
    ) -> WorkflowRunState:
        """Run Agents 2-4, validation, repair routing, and deterministic export."""
        if state.schema_context is None or state.process_candidates is None:
            raise WorkflowConfigurationError(
                "Workflow run cannot continue before schema and candidates exist."
            )

        # Manual selection and recovery run in a fresh isolated worker. Restore
        # repair providers from this run instead of inheriting constructor mocks.
        if state.enable_candidate_repair and state.max_candidate_repair_attempts > 0:
            self._configure_candidate_repair_agent(
                _agent_config_from_run(state, "agent_1"),
                state.candidate_repair_strategy,
            )
        if (
            state.enable_repair
            and state.max_repair_attempts > 0
            and state.blueprint_repair_strategy == "hybrid"
        ):
            self._configure_hybrid_blueprint_repair_agent(
                _agent_config_from_run(state, "agent_3")
            )

        agent_traces = list(state.agent_traces)

        from app.validation.local_clocks import policy_context

        state.schema_context.metadata["local_clock_policy"] = policy_context(
            state.local_clock_policy
        )

        try:
            if state.dataset_provenance is not None:
                from app.evidence.registry import completed_probe_outcomes

                completed_probe_outcomes(
                    run_dir, schema=state.schema_context,
                    dataset_id=state.dataset_id,
                    dataset_hash=state.dataset_provenance.sha256,
                    register=True,
                    rebuild=True,
                )
            process_selection = accepted_process_selection
            if process_selection is None:
                process_selection = self.process_selection_agent.run(
                    state.process_candidates,
                    selected_process_name=selected_process_name,
                    human_in_the_loop=selection_is_manual,
                )
                self._append_latest_trace(agent_traces, self.process_selection_agent)
                state.process_selection = process_selection
                state.agent_traces = agent_traces
                activate_stage(state, "candidate_coverage_validation")
                self._finalize_and_write_state(run_dir, state.config, state)
            state.candidate_coverage_report = (
                self.candidate_coverage_validator.validate(
                    state.schema_context,
                    state.process_candidates,
                    selected_candidate_name=process_selection.selected_process_name,
                    selected_candidate_id=process_selection.selected_candidate_id,
                    evidence_catalog=state.schema_evidence_catalog,
                )
            )
            state.process_selection = process_selection
            state.agent_traces = agent_traces
            original_selected_candidate = process_selection.selected_candidate
            candidate_repair_history = RepairHistory()
            selected_issues = _selected_candidate_issues(
                state.candidate_coverage_report.issues,
                process_selection.selected_candidate,
            )
            supported_candidate_issues = [
                issue
                for issue in selected_issues
                if issue.code == "candidate_timestamp_uncovered"
            ]
            if (
                state.enable_candidate_repair
                and state.max_candidate_repair_attempts > 0
                and supported_candidate_issues
            ):
                activate_stage(
                    state,
                    "candidate_repair",
                    max_attempts=state.max_candidate_repair_attempts,
                )
                self._finalize_and_write_state(run_dir, state.config, state)
                (
                    repaired_candidate,
                    candidate_repair_history,
                    _candidate_validation_issues,
                ) = self._run_selected_candidate_repair_loop(
                    schema_context=state.schema_context,
                    selected_candidate=process_selection.selected_candidate,
                    validation_issues=selected_issues,
                    max_repair_attempts=state.max_candidate_repair_attempts,
                    agent_traces=agent_traces,
                    run_dir=run_dir,
                    on_attempt=lambda attempt: self._persist_repair_attempt_progress(
                        state,
                        run_dir,
                        "candidate_repair",
                        attempt,
                        state.max_candidate_repair_attempts,
                    ),
                )
                if repaired_candidate != process_selection.selected_candidate:
                    state.process_candidates = _replace_process_candidate(
                        state.process_candidates,
                        repaired_candidate,
                    )
                    selection_payload = process_selection.model_dump(mode="json")
                    selection_payload["selected_candidate"] = (
                        repaired_candidate.model_dump(mode="json")
                    )
                    selection_payload["selected_candidate_id"] = (
                        repaired_candidate.candidate_id
                    )
                    process_selection = ProcessSelection.model_validate(
                        selection_payload
                    )
                    _invalidate_candidate_downstream_artifacts(state)
                state.original_selected_process_candidate = original_selected_candidate
                state.repaired_selected_process_candidate = (
                    repaired_candidate
                    if repaired_candidate != original_selected_candidate
                    else None
                )
                state.final_selected_process_candidate = repaired_candidate
                state.candidate_repair_history = candidate_repair_history
                if candidate_repair_history.attempts:
                    state.output_paths["repair_agent1_candidates"] = self._display_path(
                        run_dir / "repair" / "agent1_candidates"
                    )
                state.candidate_coverage_report = (
                    self.candidate_coverage_validator.validate(
                        state.schema_context,
                        state.process_candidates,
                        selected_candidate_name=(
                            process_selection.selected_process_name
                        ),
                        selected_candidate_id=(process_selection.selected_candidate_id),
                        evidence_catalog=state.schema_evidence_catalog,
                    )
                )
            elif state.enable_candidate_repair:
                state.original_selected_process_candidate = original_selected_candidate
                state.repaired_selected_process_candidate = None
                state.final_selected_process_candidate = (
                    process_selection.selected_candidate
                )
                state.candidate_repair_history = candidate_repair_history
                skip_stage(
                    state,
                    "candidate_repair",
                    description=(
                        "Candidate repair had no available attempt or no supported "
                        "selected-candidate issue required repair."
                    ),
                )

            selected_issues = _selected_candidate_issues(
                state.candidate_coverage_report.issues,
                process_selection.selected_candidate,
            )
            selection_review_issues = [
                issue
                for issue in selected_issues
                if issue.code in AUTOMATIC_SELECTION_REVIEW_CODES
            ]
            if (
                process_selection.selection_mode == "automatic"
                and selection_review_issues
            ):
                state.selection_review_required = True
                state.selection_review_issue_ids = [
                    issue.issue_id for issue in selection_review_issues
                ]
                state.failure_reason = None
                state.failure_details = None
                state.process_selection = process_selection
                state.agent_traces = agent_traces
                activate_stage(
                    state,
                    "manual_process_selection",
                    waiting=True,
                    description=(
                        "Automatic selection abstained because the selected "
                        "candidate has insufficient data-grounded scope evidence. "
                        "Review the persisted candidate coverage report and choose "
                        "a candidate explicitly."
                    ),
                )
                self._finalize_and_write_state(run_dir, state.config, state)
                return state

            non_overridable_issues = [
                issue
                for issue in selected_issues
                if issue.code == "candidate_unknown_table_reference"
            ]
            if non_overridable_issues:
                state.selection_review_required = True
                state.selection_review_issue_ids = [
                    issue.issue_id for issue in non_overridable_issues
                ]
                state.manual_process_selection_consumed = False
                state.failure_reason = None
                state.failure_details = None
                state.process_selection = process_selection
                state.agent_traces = agent_traces
                activate_stage(
                    state,
                    "manual_process_selection",
                    waiting=True,
                    description=(
                        "The selected candidate references an unknown source table. "
                        "Choose a schema-valid candidate; Agent 3 was not invoked."
                    ),
                )
                self._finalize_and_write_state(run_dir, state.config, state)
                return state

            state.selection_review_required = False
            # Candidate repair updates the local selection. Publish it before
            # A3, enrichment and repair snapshots read the persisted run state.
            state.process_selection = process_selection

            from app.validation.o2o_inventory import build_o2o_candidate_inventory

            o2o_inventory = build_o2o_candidate_inventory(
                state.schema_context,
                scope_tables=process_selection.selected_candidate.relevant_tables,
            )
            state.schema_context.metadata["o2o_candidate_inventory"] = o2o_inventory
            atomic_write_text(
                run_dir / "o2o_candidate_inventory.json",
                json.dumps(o2o_inventory, indent=2) + "\n",
            )
            state.output_paths["o2o_candidate_inventory"] = self._display_path(
                run_dir / "o2o_candidate_inventory.json"
            )

            activate_stage(state, "agent_3_blueprint")
            self._finalize_and_write_state(run_dir, state.config, state)
            if resume_blueprint is None or state.config.get("evidence", {}).get(
                "adaptive_evidence_enabled"
            ):
                self._configure_blueprint_agent(
                    _agent_config_from_run(state, "agent_3")
                )
            evidence_policy = EvidencePolicy.model_validate(
                state.config.get("evidence", {})
            )
            enable_agent_3_evidence = (
                evidence_policy.enabled and evidence_policy.adaptive_evidence_enabled
            )
            if resume_blueprint is not None and not enable_agent_3_evidence:
                extraction_blueprint = resume_blueprint
                skip_stage(
                    state,
                    "agent_3_evidence",
                    description="Reusing the saved blueprint; no new planning call.",
                )
            elif enable_agent_3_evidence:
                from app.evidence.agent1_loop import artifact_signature
                from app.evidence.agent3_loop import Agent3EvidenceCoordinator
                from app.evidence.profiling import EvidenceProfiler
                from app.evidence.service import EvidenceProbeService
                from app.evidence.sql_sandbox import EvidenceSQLSandbox
                from app.evidence.store import EvidenceStore

                if state.schema_evidence_catalog is None:
                    raise WorkflowConfigurationError(
                        "Adaptive Agent 3 planning requires a persisted schema "
                        "evidence catalog."
                    )
                if state.dataset_provenance is None:
                    raise WorkflowConfigurationError(
                        "Adaptive Agent 3 planning requires dataset provenance."
                    )

                parent_a3_checkpoint = (
                    EvidenceLoopCheckpoint.model_validate(state.agent_3_evidence_checkpoint)
                    if (resume_blueprint is not None
                        and state.agent_3_evidence_checkpoint)
                    else None
                )
                controller_retry = False
                if resume_blueprint is not None and state.recovery_parent_run_id:
                    from app.workflow.recovery import controller_interrupted_checkpoint
                    actual_parent = self.get_run(state.recovery_parent_run_id)
                    controller_retry = (
                        controller_interrupted_checkpoint(self, actual_parent)
                        is not None
                    )
                if resume_blueprint is not None:
                    from app.evidence.recovery import saved_blueprint_plan

                    planning_envelope = saved_blueprint_plan(
                        resume_blueprint, process_selection, parent_a3_checkpoint,
                        controller_interrupted=controller_retry,
                    )
                else:
                    planning_envelope = self.blueprint_agent.plan_with_evidence(
                        state.schema_context,
                        state.schema_evidence_catalog,
                        process_selection,
                        input_artifact_signature=artifact_signature(process_selection),
                    )
                    self._append_latest_trace(agent_traces, self.blueprint_agent)
                state.agent_traces = agent_traces
                if planning_envelope.evidence_needs:
                    activate_stage(state, "agent_3_evidence")
                else:
                    skip_stage(
                        state,
                        "agent_3_evidence",
                        description=(
                            "Agent 3 produced an executable Blueprint without "
                            "requesting additional database evidence."
                        ),
                    )
                self._finalize_and_write_state(run_dir, state.config, state)
                source = self.dataset_manager.resolve_source_path(
                    self.dataset_manager.load_metadata(state.dataset_id)
                )
                coordinator = Agent3EvidenceCoordinator(
                    profiler=EvidenceProfiler(),
                    probe_service=EvidenceProbeService(
                        datasets=self.dataset_manager,
                        sandbox=EvidenceSQLSandbox([source.parent]),
                        store=EvidenceStore(self.output_root / ".evidence-cache"),
                    ),
                )
                agent_1_checkpoint = (
                    EvidenceLoopCheckpoint.model_validate(
                        state.agent_1_evidence_checkpoint
                    )
                    if state.agent_1_evidence_checkpoint is not None
                    else None
                )

                def persist_agent_3_checkpoint(
                    checkpoint: EvidenceLoopCheckpoint,
                ) -> None:
                    self._append_latest_trace(
                        agent_traces,
                        self.blueprint_agent,
                    )
                    if (checkpoint.status == "running"
                        and checkpoint.pending_evidence_needs):
                        activate_stage(
                            state, "agent_3_evidence",
                            description="Investigating remaining selected sources.",
                        )
                    state.agent_3_evidence_checkpoint = checkpoint.model_dump(
                        mode="json"
                    )
                    state.agent_traces = agent_traces
                    self._finalize_and_write_state(
                        run_dir,
                        state.config,
                        state,
                    )

                rebased_checkpoint = None
                from app.evidence.recovery import (
                    authenticated_fresh_child,
                    rebase_evidence_checkpoint,
                )
                if parent_a3_checkpoint is not None:

                    rebased_checkpoint = rebase_evidence_checkpoint(
                        parent_a3_checkpoint, planning_envelope, evidence_policy,
                        run_id=state.run_id,
                    )
                evidence_result = coordinator.run(
                    schema=state.schema_context,
                    catalog=state.schema_evidence_catalog,
                    process_selection=process_selection,
                    initial_plan=planning_envelope,
                    agent=self.blueprint_agent,
                    policy=evidence_policy,
                    run_id=state.run_id,
                    dataset_id=state.dataset_id,
                    dataset_hash=state.dataset_provenance.sha256,
                    run_directory=run_dir,
                    initial_budget_ledger=(
                        agent_1_checkpoint.budget_ledger
                        if agent_1_checkpoint is not None
                        else None
                    ),
                    prior_round_count=(
                        len(agent_1_checkpoint.rounds)
                        if agent_1_checkpoint is not None
                        else 0
                    ),
                    fresh_child_provider_retry=(
                        authenticated_fresh_child(
                            parent_a3_checkpoint,
                            parent_run_id=state.recovery_parent_run_id,
                            run_id=state.run_id,
                            controller_interrupted=controller_retry,
                        )
                    ),
                    checkpoint=rebased_checkpoint,
                    on_checkpoint=persist_agent_3_checkpoint,
                )
                for trace in evidence_result.traces:
                    if trace not in agent_traces:
                        agent_traces.append(trace)
                state.agent_3_evidence_checkpoint = (
                    evidence_result.checkpoint.model_dump(mode="json")
                )
                state.output_paths["evidence_agent3"] = self._display_path(
                    run_dir / "evidence" / "agent_3"
                )
                state.agent_traces = agent_traces
                extraction_blueprint = evidence_result.executable_blueprint
                if extraction_blueprint is None:
                    state.status = "waiting_for_review"
                    state.current_step = "agent_3_evidence"
                    state.failure_reason, stop_details = _agent3_planning_review_reason(
                        evidence_result.checkpoint,
                        evidence_result.planning_envelope.unresolved_decisions,
                        run_dir,
                    )
                    state.failure_details = {
                        "type": "planning_review_required",
                        "stage": "agent_3_evidence",
                        "category": "unresolved_planning_decision",
                        "user_message": state.failure_reason,
                        "retryable": False,
                        **stop_details,
                    }
                    state.output_paths["planning_review"] = state.output_paths[
                        "agent_3_evidence_checkpoint"
                    ]
                    if state.progress:
                        state.progress.workflow_status = "waiting_for_review"
                        state.progress.finished_at = None
                        for stage in state.progress.stages:
                            if stage.stage_id == "agent_3_evidence":
                                stage.status = "waiting"
                                stage.finished_at = None
                    self._finalize_and_write_state(run_dir, state.config, state)
                    return state
            else:
                extraction_blueprint = self.blueprint_agent.run(
                    state.schema_context,
                    process_selection,
                )
                self._append_latest_trace(agent_traces, self.blueprint_agent)
                state.agent_traces = agent_traces

            from app.validation.o2o_inventory_state import (
                current_o2o_candidate_inventory,
            )
            from app.validation.source_reference_o2o import apply_source_reference_o2o

            o2o_inventory = current_o2o_candidate_inventory(
                state.schema_context,
                scope_tables=process_selection.selected_candidate.relevant_tables,
            )
            state.schema_context.metadata["o2o_candidate_inventory"] = o2o_inventory
            atomic_write_text(
                run_dir / "o2o_candidate_inventory.json",
                json.dumps(o2o_inventory, indent=2) + "\n",
            )

            extraction_blueprint, source_reference_audit = apply_source_reference_o2o(
                state.schema_context, extraction_blueprint, process_selection,
                state.schema_evidence_catalog,
            )
            atomic_write_text(
                run_dir / "source_reference_o2o_audit.json",
                json.dumps(source_reference_audit, indent=2) + "\n",
            )
            original_extraction_blueprint = extraction_blueprint
            state.original_extraction_blueprint = original_extraction_blueprint
            from app.validation.local_clocks import apply_local_clock_policy

            extraction_blueprint, state.local_clock_policy_audit = (
                apply_local_clock_policy(
                state.schema_context, extraction_blueprint, state.local_clock_policy
                )
            )
            state.extraction_blueprint = extraction_blueprint
            activate_stage(state, "blueprint_validation")
            from app.validation.verified_associations import (
                apply_verified_occurrence_associations,
            )

            extraction_blueprint, state.occurrence_association_audit = (
                apply_verified_occurrence_associations(
                    state, extraction_blueprint, run_dir
                )
            )
            state.extraction_blueprint = extraction_blueprint
            self._finalize_and_write_state(run_dir, state.config, state)
            from app.validation.identity_evidence import verify_identity_substitutions

            verify_identity_substitutions(
                state, extraction_blueprint, self.dataset_manager, run_dir
            )
            blueprint_coverage_report = (
                self.blueprint_lifecycle_coverage_validator.validate(
                    state.schema_context,
                    extraction_blueprint,
                    process_selection,
                    evidence_catalog=state.schema_evidence_catalog,
                )
            )
            blueprint_validation_issues = [
                *_blueprint_validation_issues(
                    self.validation_pipeline,
                    state.schema_context,
                    extraction_blueprint,
                    process_selection,
                ),
                *blueprint_coverage_report.issues,
            ]
            resolution_report = None
            if enable_agent_3_evidence:
                resolution_report = EvidenceResolutionRouter().route_report(
                    blueprint_validation_issues,
                    schema_context=state.schema_context,
                    blueprint=extraction_blueprint,
                )
                state.evidence_resolution_report = resolution_report.model_dump(
                    mode="json"
                )
                self._finalize_and_write_state(run_dir, state.config, state)
            blueprint_repair_history = RepairHistory()
            supported_blueprint_issues = []
            if state.enable_repair:
                supported_blueprint_issues = [
                    issue
                    for issue in blueprint_validation_issues
                    if _agent_3_blueprint_issue_supported(
                        issue,
                        state.blueprint_repair_strategy,
                        state.schema_context,
                        extraction_blueprint,
                    )
                    and (
                        resolution_report is None
                        or issue.issue_id in resolution_report.repairable_issue_ids
                    )
                ]
                if state.max_repair_attempts > 0 and supported_blueprint_issues:
                    activate_stage(
                        state,
                        "blueprint_repair",
                        max_attempts=state.max_repair_attempts,
                    )
                    self._finalize_and_write_state(run_dir, state.config, state)
                    blueprint_repair_result = self._run_agent_3_blueprint_repair_loop(
                        schema_context=state.schema_context,
                        process_selection=process_selection,
                        extraction_blueprint=extraction_blueprint,
                        validation_issues=blueprint_validation_issues,
                        max_repair_attempts=state.max_repair_attempts,
                        blueprint_repair_strategy=(state.blueprint_repair_strategy),
                        agent_traces=agent_traces,
                        run_dir=run_dir,
                        on_attempt=lambda attempt: (
                            self._persist_repair_attempt_progress(
                                state,
                                run_dir,
                                "blueprint_repair",
                                attempt,
                                state.max_repair_attempts,
                            )
                        ),
                    )
                    (
                        extraction_blueprint,
                        blueprint_repair_history,
                        blueprint_validation_issues,
                    ) = blueprint_repair_result
                    blueprint_repair_termination = (
                        blueprint_repair_result.termination_reason
                    )
                    blueprint_repair_error = blueprint_repair_result.error_message
                    if blueprint_repair_history.attempts or (
                        run_dir / "repair" / "agent3_blueprint" / "dispatch.json"
                    ).exists():
                        state.output_paths["repair_agent3_blueprint"] = (
                            self._display_path(run_dir / "repair" / "agent3_blueprint")
                        )
                else:
                    skip_stage(
                        state,
                        "blueprint_repair",
                        description="No supported Blueprint issue required repair.",
                    )
                blueprint_coverage_report = (
                    self.blueprint_lifecycle_coverage_validator.validate(
                        state.schema_context,
                        extraction_blueprint,
                        process_selection,
                    )
                )
                blueprint_validation_issues = _merge_validation_issues(
                    blueprint_validation_issues,
                    blueprint_coverage_report.issues,
                )
                if enable_agent_3_evidence:
                    resolution_report = EvidenceResolutionRouter().route_report(
                        blueprint_validation_issues,
                        schema_context=state.schema_context,
                        blueprint=extraction_blueprint,
                    )
                    state.evidence_resolution_report = resolution_report.model_dump(
                        mode="json"
                    )

            if any(issue.blocking for issue in blueprint_validation_issues):
                state.failure_details = _blueprint_repair_failure_details(
                    termination_reason=(
                        blueprint_repair_termination
                        if state.max_repair_attempts > 0
                        and supported_blueprint_issues
                        else TerminationReason.NO_SUPPORTED_REPAIR
                    ),
                    history=blueprint_repair_history,
                    issues=blueprint_validation_issues,
                    error_message=(
                        blueprint_repair_error
                        if state.max_repair_attempts > 0
                        and supported_blueprint_issues
                        else None
                    ),
                )
                state.failure_reason = str(state.failure_details["user_message"])
                state.process_selection = process_selection
                state.blueprint_coverage_report = blueprint_coverage_report
                state.original_extraction_blueprint = original_extraction_blueprint
                state.extraction_blueprint = extraction_blueprint
                state.repaired_extraction_blueprint = (
                    extraction_blueprint
                    if extraction_blueprint != original_extraction_blueprint
                    else None
                )
                state.validation_report = ValidationReport(
                    blueprint_consistency_validation=blueprint_validation_issues
                )
                state.repair_history = blueprint_repair_history
                state.agent_traces = agent_traces
                fail_active_stage(state, description=state.failure_reason)
                self._finalize_and_write_state(run_dir, state.config, state)
                return state

            activate_stage(state, "agent_4_sql_generation")
            extraction_blueprint, state.occurrence_association_audit = (
                apply_verified_occurrence_associations(
                    state, extraction_blueprint, run_dir
                )
            )
            initial_clock_signature = state.local_clock_policy_audit[
                "blueprint_before_signature"
            ]
            extraction_blueprint, state.local_clock_policy_audit = (
                apply_local_clock_policy(
                state.schema_context, extraction_blueprint, state.local_clock_policy
                )
            )
            state.local_clock_policy_audit["initial_blueprint_signature"] = (
                initial_clock_signature
            )
            state.extraction_blueprint = extraction_blueprint
            self._finalize_and_write_state(run_dir, state.config, state)
            sql_generation_result = self.sql_generation_agent.run(
                state.schema_context,
                extraction_blueprint,
            )
            self._append_latest_trace(agent_traces, self.sql_generation_agent)
        except AgentExecutionError as exc:
            raise WorkflowConfigurationError(str(exc)) from exc

        state.sql_generation_result = sql_generation_result
        state.agent_traces = agent_traces
        if evidence_policy.sql_preview_enabled:
            activate_stage(state, "sql_preview")
            self._finalize_and_write_state(run_dir, state.config, state)
            preview_policy = evidence_policy.model_copy(
                update={
                    "max_sql_preview_recompiles": (
                        evidence_policy.max_sql_preview_recompiles
                        if state.enable_repair
                        else 0
                    )
                }
            )
            (
                extraction_blueprint,
                sql_generation_result,
                preview_report,
                preview_routes,
            ) = self._run_sql_preview_stage(
                schema_context=state.schema_context,
                process_selection=process_selection,
                extraction_blueprint=extraction_blueprint,
                sql_generation_result=sql_generation_result,
                dataset_id=state.dataset_id,
                policy=preview_policy,
                llm_repair_allowed=state.enable_repair
                and state.blueprint_repair_strategy == "hybrid"
                and len(blueprint_repair_history.attempts) < state.max_repair_attempts,
                fanout_ratio_threshold=(state.materialized_fanout_ratio_threshold),
                blueprint_repair_history=blueprint_repair_history,
                agent_traces=agent_traces,
                pair_context_state=state,
                pair_run_dir=run_dir,
            )
            state.sql_preview_report = preview_report.model_dump(mode="json")
            existing_routes = (
                EvidenceResolutionReport.model_validate(
                    state.evidence_resolution_report
                )
                if state.evidence_resolution_report is not None
                else EvidenceResolutionReport()
            )
            existing_routes.routes.extend(preview_routes.routes)
            state.evidence_resolution_report = existing_routes.model_dump(mode="json")
            state.extraction_blueprint = extraction_blueprint
            state.repaired_extraction_blueprint = (
                extraction_blueprint
                if extraction_blueprint != original_extraction_blueprint
                else None
            )
            state.sql_generation_result = sql_generation_result
            state.repair_history = blueprint_repair_history
            state.agent_traces = agent_traces
            blocking_preview_issues = [
                issue for issue in preview_report.latest_issues if issue.blocking
            ]
            if blocking_preview_issues:
                state.failure_reason = (
                    "SQL preview stopped before full materialization because "
                    "a query/diagnostic gate or unresolved structural issue "
                    "remained blocking: "
                    + ", ".join(
                        sorted({issue.code for issue in blocking_preview_issues})
                    )
                )
                fail_active_stage(state, description=state.failure_reason)
                self._finalize_and_write_state(run_dir, state.config, state)
                return state
            self._finalize_and_write_state(run_dir, state.config, state)
        activate_stage(state, "sql_execution")
        self._finalize_and_write_state(run_dir, state.config, state)
        sql_execution_results = self.sql_execution_tool.execute_generated_sql(
            state.dataset_id,
            sql_generation_result,
            preview_limit=500,
            materialization_directory=run_dir,
        )
        state.sql_execution_results = sql_execution_results
        activate_stage(state, "validation")
        self._finalize_and_write_state(run_dir, state.config, state)
        sql_execution_results = load_sql_execution_results(
            run_dir,
            run_dir / "sql_execution_results.json",
            hydrate=True,
        )
        validation_report = self.validation_pipeline.validate(
            state.schema_context,
            extraction_blueprint,
            sql_generation_result,
            sql_execution_results,
            process_selection=process_selection,
        )
        validation_report.blueprint_consistency_validation = _merge_validation_issues(
            validation_report.blueprint_consistency_validation,
            blueprint_coverage_report.issues,
        )
        materialized_validator = MaterializedDataValidator(
            state.materialized_fanout_ratio_threshold,
            enforce_semantic_expectations=state.enable_post_sql_repair,
            source_manager=self.dataset_manager,
            source_dataset_id=state.dataset_id,
            source_sha256=state.dataset_provenance.sha256
            if state.dataset_provenance
            else None,
        )
        materialized_issues = materialized_validator.validate(
            state.schema_context, extraction_blueprint, sql_generation_result,
            sql_execution_results, process_selection,
        )
        _merge_materialized_issues(validation_report, materialized_issues)
        _write_json_file(
            run_dir / "source_cohort_audit.json",
            materialized_validator.source_proof_audit,
        )

        state.failure_reason = None
        state.process_selection = process_selection
        state.blueprint_coverage_report = blueprint_coverage_report
        state.original_extraction_blueprint = original_extraction_blueprint
        state.repaired_extraction_blueprint = (
            extraction_blueprint
            if extraction_blueprint != original_extraction_blueprint
            else None
        )
        state.extraction_blueprint = extraction_blueprint
        state.sql_generation_result = sql_generation_result
        state.sql_execution_results = sql_execution_results
        state.validation_report = validation_report
        state.agent_traces = agent_traces
        state.repair_history = blueprint_repair_history

        supported_post_sql_issues = [
            issue
            for issue in validation_report.all_issues
            if _post_sql_agent3_issue_supported(issue)
        ]
        should_run_post_sql_repair = (
            validation_report.has_blocking_issues
            and state.enable_post_sql_repair
            and state.max_post_sql_repair_attempts > 0
            and bool(supported_post_sql_issues)
        )

        if should_run_post_sql_repair:
            activate_stage(
                state,
                "post_sql_repair",
                max_attempts=state.max_post_sql_repair_attempts,
            )
            self._finalize_and_write_state(run_dir, state.config, state)
            (
                repaired_blueprint,
                sql_generation_result,
                sql_execution_results,
                validation_report,
                post_sql_history,
                termination_reason,
                post_sql_error_message,
            ) = self._run_post_sql_repair_loop(
                schema_context=state.schema_context,
                process_selection=process_selection,
                extraction_blueprint=extraction_blueprint,
                validation_report=validation_report,
                dataset_id=state.dataset_id,
                source_sha256=state.dataset_provenance.sha256
                if state.dataset_provenance
                else None,
                initial_sql_generation_result=sql_generation_result,
                initial_sql_execution_results=sql_execution_results,
                max_attempts=state.max_post_sql_repair_attempts,
                fanout_ratio_threshold=(state.materialized_fanout_ratio_threshold),
                agent_traces=agent_traces,
                run_dir=run_dir,
                on_attempt=lambda attempt: self._persist_repair_attempt_progress(
                    state,
                    run_dir,
                    "post_sql_repair",
                    attempt,
                    state.max_post_sql_repair_attempts,
                ),
            )
            state.extraction_blueprint = repaired_blueprint
            state.repaired_extraction_blueprint = (
                repaired_blueprint
                if repaired_blueprint != original_extraction_blueprint
                else None
            )
            state.blueprint_coverage_report = (
                self.blueprint_lifecycle_coverage_validator.validate(
                    state.schema_context,
                    repaired_blueprint,
                    process_selection,
                    evidence_catalog=state.schema_evidence_catalog,
                )
            )
            state.sql_generation_result = sql_generation_result
            state.sql_execution_results = sql_execution_results
            state.validation_report = validation_report
            iteration_offset = max(
                (attempt.repair_iteration for attempt in state.repair_history.attempts),
                default=0,
            )
            state.repair_history.attempts.extend(
                [
                    attempt.model_copy(
                        update={
                            "repair_iteration": (
                                iteration_offset + attempt.repair_iteration
                            )
                        }
                    )
                    for attempt in post_sql_history.attempts
                ]
            )
            state.agent_traces = agent_traces
            if any(a.patch_applied and "invalid_materialized_timestamp" in a.issue_codes
                   for a in post_sql_history.attempts):
                from app.validation.local_clocks import apply_local_clock_policy

                _, state.local_clock_policy_audit = apply_local_clock_policy(
                    state.schema_context, repaired_blueprint, state.local_clock_policy
                )
            if validation_report.has_blocking_issues:
                state.failure_reason = (
                    "Post-SQL repair terminated with "
                    f"{termination_reason.value}; materialized validation still "
                    "has blocking issues."
                    + (f" {post_sql_error_message}" if post_sql_error_message else "")
                )
                fail_active_stage(state, description=state.failure_reason)
            else:
                activate_stage(state, "intermediate_table_construction")
                self._finalize_and_write_state(run_dir, state.config, state)
                self._construct_and_export_ocel(
                    state=state,
                    run_dir=run_dir,
                    sql_execution_results=sql_execution_results,
                )
        elif validation_report.has_blocking_issues:
            if state.enable_post_sql_repair:
                skip_stage(
                    state,
                    "post_sql_repair",
                    description="No supported blocking issue could be repaired.",
                )
            state.failure_reason = (
                "Post-SQL repair terminated with max_attempts_reached; "
                "materialized validation still has blocking issues."
                if state.enable_post_sql_repair
                and state.max_post_sql_repair_attempts == 0
                else "Validation produced blocking issues."
            )
            fail_active_stage(state, description=state.failure_reason)
        else:
            if state.enable_post_sql_repair:
                skip_stage(
                    state,
                    "post_sql_repair",
                    description="Validation passed; post-SQL repair was not needed.",
                )
            activate_stage(state, "intermediate_table_construction")
            self._finalize_and_write_state(run_dir, state.config, state)
            self._construct_and_export_ocel(
                state=state,
                run_dir=run_dir,
                sql_execution_results=sql_execution_results,
            )

        self._finalize_and_write_state(run_dir, state.config, state)
        return state

    def _failed_agent_1_state(
        self,
        *,
        run_id: str,
        dataset_id: str,
        git_commit_hash: str | None,
        config_payload: dict[str, object],
        config_snapshot: dict[str, object],
        workflow_variant: str,
        manual_process_selection: bool,
        enable_repair: bool,
        max_repair_attempts: int,
        enable_candidate_repair: bool,
        max_candidate_repair_attempts: int,
        candidate_repair_strategy: str,
        blueprint_repair_strategy: str,
        enable_post_sql_repair: bool,
        max_post_sql_repair_attempts: int,
        materialized_fanout_ratio_threshold: float,
        max_repair_iterations: int,
        schema_context: object | None,
        agent_traces: list[AgentStepTrace],
        failure_reason: str,
    ) -> WorkflowRunState:
        now = datetime.now(UTC)
        return WorkflowRunState(
            run_id=run_id,
            local_clock_policy=config_payload.get("local_clock_policy", "strict"),
            dataset_id=dataset_id,
            git_commit_hash=git_commit_hash,
            config=config_payload,
            config_snapshot=config_snapshot,
            workflow_variant=workflow_variant,
            human_in_the_loop=manual_process_selection,
            manual_process_selection=manual_process_selection,
            enable_repair=enable_repair,
            max_repair_attempts=max_repair_attempts,
            enable_candidate_repair=enable_candidate_repair,
            max_candidate_repair_attempts=max_candidate_repair_attempts,
            candidate_repair_strategy=candidate_repair_strategy,
            blueprint_repair_strategy=blueprint_repair_strategy,
            enable_post_sql_repair=enable_post_sql_repair,
            max_post_sql_repair_attempts=max_post_sql_repair_attempts,
            materialized_fanout_ratio_threshold=(
                materialized_fanout_ratio_threshold
            ),
            max_repair_iterations=max_repair_iterations,
            current_step="agent_1_candidate_processes",
            status="failed",
            failure_reason=failure_reason,
            schema_context=schema_context,
            repair_history=RepairHistory(),
            agent_traces=agent_traces,
            output_paths={},
            created_at=now,
            updated_at=now,
        )

    def _configure_candidate_process_agent(self, agent_config: AgentConfig) -> None:
        """Configure Agent 1 independently because it is the first real LLM step."""
        if agent_config.mode == "mock":
            provider = self.llm_provider
        else:
            provider = self._create_agent_1_llm_provider(agent_config)
        self.candidate_process_agent = CandidateProcessAgent(
            provider,
            prompt_loader=self.prompt_loader,
            execution_mode=agent_config.mode,
        )

    def _create_agent_1_llm_provider(self, agent_config: AgentConfig) -> LLMProvider:
        llm_config = LLMConfig(
            default_provider=agent_config.provider,
            default_model=agent_config.model,
            temperature=agent_config.temperature,
            max_tokens=agent_config.max_tokens,
            available_models=(agent_config.model,),
            max_retries=self._llm_max_retries,
            request_timeout_seconds=self._llm_request_timeout_seconds,
            reasoning_effort=self._llm_options.reasoning_effort
            if self._llm_options
            else None,
            native_structured_output=self._llm_options.native_structured_output
            if self._llm_options
            else True,
        )
        try:
            return create_llm_provider(llm_config, provider_name=agent_config.provider)
        except ValueError as exc:
            raise WorkflowConfigurationError(
                f"Agent 1 LLM configuration error: {exc}"
            ) from exc

    def _configure_candidate_repair_agent(
        self,
        agent_config: AgentConfig,
        strategy: str,
    ) -> None:
        if strategy != "targeted_llm":
            raise WorkflowConfigurationError(
                "candidate_repair_strategy must be 'targeted_llm'."
            )
        provider = (
            self._injected_llm_provider
            if self._injected_llm_provider is not None
            else self._create_agent_1_llm_provider(agent_config)
        )
        self.candidate_repair_agent = CandidateRepairAgent(
            provider,
            prompt_loader=self.prompt_loader,
        )

    def _configure_blueprint_agent(self, agent_config: AgentConfig) -> None:
        if agent_config.mode in {"deterministic", "mock"}:
            provider = self.llm_provider
        else:
            provider = self._create_agent_3_llm_provider(agent_config)
        self.blueprint_agent = BlueprintAgent(
            provider,
            prompt_loader=self.prompt_loader,
            execution_mode=agent_config.mode,
        )

    def _configure_hybrid_blueprint_repair_agent(
        self,
        agent_config: AgentConfig,
    ) -> None:
        provider = (
            self._injected_llm_provider
            if self._injected_llm_provider is not None
            else self._create_agent_3_llm_provider(agent_config)
        )
        self.validation_repair_agent = ValidationRepairAgent(
            provider,
            prompt_loader=self.prompt_loader,
        )

    def _create_agent_3_llm_provider(self, agent_config: AgentConfig) -> LLMProvider:
        llm_config = LLMConfig(
            default_provider=agent_config.provider,
            default_model=agent_config.model,
            temperature=agent_config.temperature,
            max_tokens=agent_config.max_tokens,
            available_models=(agent_config.model,),
            max_retries=self._llm_max_retries,
            request_timeout_seconds=self._llm_request_timeout_seconds,
            reasoning_effort=self._llm_options.reasoning_effort
            if self._llm_options
            else None,
            native_structured_output=self._llm_options.native_structured_output
            if self._llm_options
            else True,
        )
        try:
            return create_llm_provider(llm_config, provider_name=agent_config.provider)
        except ValueError as exc:
            raise WorkflowConfigurationError(
                f"Agent 3 LLM configuration error: {exc}"
            ) from exc

    def _construct_and_export_ocel(
        self,
        state: WorkflowRunState,
        run_dir: Path,
        sql_execution_results: list[SQLExecutionResult],
    ) -> None:
        """Convert validated intermediate tables into deterministic export files."""
        try:
            intermediate_tables = intermediate_tables_from_sql_execution_results(
                sql_execution_results,
                metadata={
                    "run_id": state.run_id,
                    "dataset_id": state.dataset_id,
                    "source": "standardized_intermediate_tables",
                    "local_clock_policy": state.local_clock_policy,
                    "local_clock_policy_audit": state.local_clock_policy_audit,
                    "occurrence_association_audit": state.occurrence_association_audit,
                },
            )
            from app.ocel.identity import reconcile_event_identity

            intermediate_tables = reconcile_event_identity(
                intermediate_tables,
                state.extraction_blueprint.event_identity_rules
                if state.extraction_blueprint else [],
            )
            ocel_log = self.ocel_builder.build(intermediate_tables)
            activate_stage(state, "ocel_export")
            self._finalize_and_write_state(run_dir, state.config, state)
            export_paths = self.ocel_exporter.export_all(
                ocel_log,
                run_dir / "ocel",
                intermediate_tables=intermediate_tables,
            )
            state.output_paths.update(
                {name: self._display_path(path) for name, path in export_paths.items()}
            )
            activate_stage(state, "ocel_quality_reporting")
            self._finalize_and_write_state(run_dir, state.config, state)
            if (
                state.extraction_blueprint is None
                or state.process_selection is None
            ):
                raise OCELConstructionError(
                    ["Quality reporting requires final Blueprint and selection."]
                )
            state.ocel_quality_report = OCELQualityReporter(
                fanout_warning_ratio_threshold=(
                    state.materialized_fanout_ratio_threshold
                )
            ).generate(
                ocel_log=ocel_log,
                intermediate_tables=intermediate_tables,
                blueprint=state.extraction_blueprint,
                process_selection=state.process_selection,
                candidate_coverage_report=state.candidate_coverage_report,
                blueprint_coverage_report=state.blueprint_coverage_report,
                candidate_repair_history=state.candidate_repair_history,
                blueprint_repair_history=state.repair_history,
                sqlite_path=export_paths["ocel2_sqlite"],
                schema_context=state.schema_context,
                original_blueprint=state.original_extraction_blueprint,
                validation_report=state.validation_report,
            )
            if state.agent_3_evidence_checkpoint:
                state.ocel_quality_report.semantic_coverage["a3_investigation"] = {
                    **state.agent_3_evidence_checkpoint.get(
                        "investigation_summary", {}
                    ),
                    "stop_reason": state.agent_3_evidence_checkpoint.get("stop_reason"),
                }
            complete_workflow(state)
            state.failure_reason = None
            state.failure_details = None
        except (OCELConstructionError, OCEL2ExportError) as exc:
            state.failure_details = _ocel_export_failure_details(exc)
            if state.validation_report is not None:
                state.validation_report.ocel_structural_validation.append(
                    ValidationIssue(
                        issue_id="ocel-export-construction-failed",
                        category="ocel_structural_validation",
                        severity="error",
                        stage="ocel_export",
                        code="ocel_export_construction_failed",
                        message=str(exc),
                        affected_artifact="ocel_export",
                        suggested_repair_target="ocel_export",
                        likely_root_cause="ocel_export",
                        supported_repair_strategies=["no_repair"],
                        observed={"error": str(exc)},
                        expected={"ocel_export_completed": True},
                        evidence=[
                            {
                                "evidence_type": "execution_result",
                                "source_artifact": "ocel_export",
                                "location": "ocel_export",
                                "value": {"error": str(exc)},
                            }
                        ],
                        location="ocel_export",
                        suggested_fix=(
                            "Repair the standardized intermediate tables before "
                            "running deterministic OCEL export."
                        ),
                    )
                )
            state.failure_reason = str(exc)
            fail_active_stage(state, description=state.failure_reason)

    def _persist_repair_attempt_progress(
        self,
        state: WorkflowRunState,
        run_dir: Path,
        stage_id: str,
        attempt: int,
        max_attempts: int,
    ) -> None:
        """Persist an attempt only after a structured plan exists."""
        # Capture the common context before applying the proposed patch. The
        # run-level schema can acquire more evidence later and is not a frozen
        # counterfactual input. Keep only replay inputs, never traces or references.
        repair_stage = {
            "candidate_repair": "agent1_candidates",
            "blueprint_repair": "agent3_blueprint",
            "post_sql_repair": "post_sql",
        }.get(stage_id)
        if repair_stage is not None:
            persist_repair_pair_context(
                state, run_dir / "repair" / repair_stage / f"attempt_{attempt:02d}"
            )
        update_stage_attempt(
            state,
            stage_id,
            attempt,
            max_attempts,
        )
        self._finalize_and_write_state(run_dir, state.config, state)

    def _run_selected_candidate_repair_loop(
        self,
        *,
        schema_context: SchemaContext,
        selected_candidate: ProcessCandidate,
        validation_issues: list[ValidationIssue],
        max_repair_attempts: int,
        agent_traces: list[AgentStepTrace],
        run_dir: Path,
        on_attempt: Callable[[int], None] | None = None,
    ) -> tuple[ProcessCandidate, RepairHistory, list[ValidationIssue]]:
        policy = RepairPolicy(
            stage="agent1_candidates",
            target_artifact="process_candidates",
            repair_target="agent1_candidates",
            supported_issue_codes=["candidate_timestamp_uncovered"],
            allowed_strategies=[RepairStrategy.TARGETED_LLM_PATCH],
            maximum_attempts=max_repair_attempts,
            maximum_changed_operations=20,
            blocking_behavior="stop",
            llm_use_allowed=True,
            escalation_target="human_review",
            downstream_artifacts=[
                "process_selection",
                "extraction_blueprint",
                "sql_generation_result",
                "sql_execution_results",
                "validation_report",
                "ocel_export",
            ],
        )

        def validate(candidate: ProcessCandidate) -> list[ValidationIssue]:
            report = self.candidate_coverage_validator.validate(
                schema_context,
                ProcessCandidateList(candidates=[candidate]),
                selected_candidate_name=candidate.name,
                selected_candidate_id=candidate.candidate_id,
            )
            return report.issues

        def produce_repair(
            candidate: ProcessCandidate,
            issues: list[ValidationIssue],
            attempt_number: int,
        ) -> RepairProposal[ProcessCandidate]:
            try:
                plan = self.candidate_repair_agent.run(
                    schema_context,
                    candidate,
                    issues,
                )
            finally:
                self._append_latest_trace(
                    agent_traces,
                    self.candidate_repair_agent,
                )
            if on_attempt is not None:
                on_attempt(attempt_number)
            try:
                application = apply_candidate_repair_plan(
                    schema_context,
                    candidate,
                    issues,
                    plan,
                )
            except Exception as exc:
                trace = getattr(self.candidate_repair_agent, "last_trace", None)
                raise RepairProductionError(
                    str(exc),
                    repair_plan=plan,
                    output_artifact=candidate,
                    validation_after=validate(candidate),
                    repair_strategy=RepairStrategy.TARGETED_LLM_PATCH,
                    trace=(trace if isinstance(trace, AgentStepTrace) else None),
                ) from exc
            return RepairProposal(
                repair_plan=plan,
                output_artifact=application.repaired_candidate,
                changes_made=application.changes_made,
                addressed_issue_ids=plan.triggering_issue_ids,
            )

        result = self.candidate_repair_coordinator.run(
            initial_artifact=selected_candidate,
            initial_issues=validation_issues,
            policy=policy,
            produce_repair=produce_repair,
            validate=validate,
            attempt_root=run_dir / "repair",
        )
        if result.error_message is not None:
            raise WorkflowConfigurationError(
                "Selected process candidate repair failed: " + result.error_message
            )
        return result.final_artifact, result.history, result.validation_issues

    def _run_agent_3_blueprint_repair_loop(
        self,
        *,
        schema_context: SchemaContext,
        process_selection: ProcessSelection,
        extraction_blueprint: ExtractionBlueprint,
        validation_issues: list[ValidationIssue],
        max_repair_attempts: int,
        blueprint_repair_strategy: str,
        agent_traces: list[AgentStepTrace],
        run_dir: Path,
        on_attempt: Callable[[int], None] | None = None,
    ) -> BlueprintRepairLoopResult:
        policy = RepairPolicy(
            stage="agent3_blueprint",
            target_artifact="extraction_blueprint",
            repair_target="agent3_blueprint",
            supported_issue_codes=[
                "semantic_interpretation_invalid",
                "json_o2o_neutral_contract_invalid",
                "value_expression_join_unresolved",
                "source_time_contract_conflict",
                "semantic_attribute_unaccounted",
                "semantic_relation_unaccounted",
                "semantic_event_unaccounted",
                "semantic_table_unaccounted",
                "semantic_reference_unaccounted",
                "candidate_object_missing_in_blueprint",
                "json_reference_contract_invalid",
                "activity_discriminator_unused",
                "recording_time_as_business_event",
                "duplicate_event_id_expression",
                "context_object_low_e2o",
                "candidate_event_missing_in_blueprint",
                "reachable_context_e2o_missing",
                "primary_object_reachable_e2o_missing",
                "expected_lifecycle_event_missing",
                "lifecycle_object_without_events",
                "event_source_identity_missing",
                "event_source_identity_not_separate",
                "event_source_identity_not_primary_key",
                "e2o_qualifier_legacy_untyped",
                "e2o_qualifier_namespace_invalid",
                "e2o_role_key_missing",
                "e2o_role_key_unknown",
                "e2o_role_namespace_version_invalid",
                "o2o_inverse_predicate_mismatch",
                "o2o_direction_predicate_mismatch",
                "o2o_predicate_namespace_version_invalid",
                "o2o_predicate_unknown",
                "o2o_predicate_generic",
                "o2o_source_object_id_incompatible",
                "o2o_target_object_id_incompatible",
                "relation_join_path_required",
                "relation_path_candidate_missing",
                "relation_path_candidate_unknown",
                "declared_time_contract_mismatch",
                "relation_path_candidate_endpoint_mismatch",
                "relation_path_candidate_join_mismatch",
                "ambiguous_reachable_e2o",
                "attribute_scope_suspicious",
                "attribute_scope_rationale_missing",
                "attribute_temporal_behavior_unresolved",
                "e2o_relation_potentially_overbroad",
            ],
            allowed_strategies=[
                RepairStrategy.DETERMINISTIC_PATCH,
                *(
                    [RepairStrategy.TARGETED_LLM_PATCH]
                    if blueprint_repair_strategy == "hybrid"
                    else []
                ),
            ],
            maximum_attempts=max_repair_attempts,
            maximum_changed_operations=100,
            blocking_behavior="escalate",
            llm_use_allowed=blueprint_repair_strategy == "hybrid",
            enforce_quality_gate=True,
            escalation_target="human_review",
            downstream_artifacts=[
                "sql_generation_result",
                "sql_execution_results",
                "validation_report",
                "ocel_export",
            ],
        )

        def validate(blueprint: ExtractionBlueprint) -> list[ValidationIssue]:
            return [
                *_blueprint_validation_issues(
                    self.validation_pipeline,
                    schema_context,
                    blueprint,
                    process_selection,
                ),
                *self.blueprint_lifecycle_coverage_validator.validate(
                    schema_context,
                    blueprint,
                    process_selection,
                ).issues,
            ]

        previous_patch_rejection = None

        dispatch_catalog = build_schema_evidence_catalog(schema_context)

        def dispatch(issue, blueprint):
            return semantic_repair_dispatch(
                issue, schema_context, blueprint, catalog=dispatch_catalog
            )

        dispatches = {
            issue.issue_id: dispatch(issue, extraction_blueprint)
            for issue in validation_issues
        }
        dispatch_path = run_dir / "repair" / "agent3_blueprint" / "dispatch.json"
        dispatch_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            dispatch_path,
            json.dumps(
                {
                    "policy_version": "source_actionability_v1",
                    "warnings_remain_in_validation": True,
                    "findings": [
                        dispatches[i.issue_id].audit(i) for i in validation_issues
                    ],
                },
                indent=2,
            ),
        )

        def produce_repair(
            blueprint: ExtractionBlueprint,
            issues: list[ValidationIssue],
            attempt_number: int,
        ) -> RepairProposal[ExtractionBlueprint]:
            nonlocal previous_patch_rejection
            deterministic_issues = [
                issue
                for issue in issues
                if _agent_3_deterministic_issue_supported(
                    issue,
                    schema_context,
                    blueprint,
                )
            ]
            targeted_issues = [
                focused_repair_issue(
                    issue, dispatch(issue, blueprint)
                )
                for issue in issues
                if blueprint_repair_decision(
                    issue,
                    schema_context=schema_context,
                    blueprint=blueprint,
                ).strategy
                == RepairStrategy.TARGETED_LLM_PATCH
                and dispatch(issue, blueprint).actionable
            ]
            if deterministic_issues:
                repair_result = self.validation_repair_agent.run_blueprint_repair(
                    schema_context,
                    blueprint,
                    deterministic_issues,
                    repair_iteration=attempt_number,
                    process_selection=process_selection,
                )
                if on_attempt is not None:
                    on_attempt(attempt_number)
                self._append_latest_trace(
                    agent_traces,
                    self.validation_repair_agent,
                )
                operation_names = [
                    operation.operation
                    for operation in repair_result.repair_plan.operations
                ]
                return RepairProposal(
                    repair_plan=repair_result.repair_plan,
                    output_artifact=repair_result.repaired_blueprint,
                    changes_made=[
                        "Applied deterministic Agent 3 blueprint repair.",
                        *[
                            (
                                f"{change.event_type}: "
                                f"{change.before_expression} -> "
                                f"{change.after_expression}"
                            )
                            for change in (
                                repair_result.history_entry.expression_changes
                            )
                        ],
                        *[f"operation: {name}" for name in operation_names],
                    ],
                    addressed_issue_ids=[
                        issue_id.strip()
                        for issue_id in (
                            repair_result.history_entry.issue_id.split(",")
                        )
                        if issue_id.strip()
                    ],
                    repair_strategy=RepairStrategy.DETERMINISTIC_PATCH,
                    trace=(
                        self.validation_repair_agent.last_trace
                        if isinstance(
                            self.validation_repair_agent.last_trace,
                            AgentStepTrace,
                        )
                        else None
                    ),
                )
            targeted_issues = compatible_targeted_issue_batch(targeted_issues)
            if blueprint_repair_strategy == "hybrid" and targeted_issues:
                plan = None
                try:
                    try:
                        plan = self.validation_repair_agent.run_hybrid_blueprint_repair(
                            schema_context,
                            process_selection,
                            blueprint,
                            targeted_issues,
                            **(
                                {"previous_rejection": previous_patch_rejection}
                                if previous_patch_rejection
                                else {}
                            ),
                        )
                    finally:
                        self._append_latest_trace(
                            agent_traces,
                            self.validation_repair_agent,
                        )
                except LLMProviderError:
                    raise
                except Exception as exc:
                    trace = getattr(self.validation_repair_agent, "last_trace", None)
                    raise RepairProductionError(
                        str(exc),
                        repair_strategy=RepairStrategy.TARGETED_LLM_PATCH,
                        trace=(trace if isinstance(trace, AgentStepTrace) else None),
                    ) from exc
                trace = getattr(self.validation_repair_agent, "last_trace", None)
                if on_attempt is not None:
                    on_attempt(attempt_number)
                try:
                    application = validate_and_apply_hybrid_blueprint_plan(
                        schema_context,
                        process_selection,
                        blueprint,
                        targeted_issues,
                        plan,
                    )
                except Exception as exc:
                    previous_patch_rejection = {
                        "message": str(exc),
                        "rejected_plan": plan.model_dump(mode="json"),
                    }
                    attempted_blueprint = blueprint
                    attempted_changes: list[str] = []
                    try:
                        attempted_blueprint, _ = apply_blueprint_repair_plan(
                            blueprint,
                            plan,
                        )
                        attempted_changes = [
                            f"operation: {operation.operation}"
                            for operation in plan.operations
                        ]
                    except Exception:  # noqa: BLE001 - original failure is primary
                        pass
                    raise RepairProductionError(
                        str(exc),
                        repair_plan=plan,
                        output_artifact=attempted_blueprint,
                        validation_after=validate(attempted_blueprint),
                        changes_made=attempted_changes,
                        repair_strategy=RepairStrategy.TARGETED_LLM_PATCH,
                        trace=(trace if isinstance(trace, AgentStepTrace) else None),
                        retryable=True,
                    ) from exc
                return RepairProposal(
                    repair_plan=plan,
                    output_artifact=application.repaired_blueprint,
                    changes_made=application.changes_made,
                    addressed_issue_ids=[
                        issue_id
                        for issue_id in plan.triggering_issue_ids
                        if issue_id
                        not in {
                            op.issue_id
                            for op in plan.operations
                            if op.operation == "accept_warning"
                        }
                    ],
                    repair_strategy=RepairStrategy.TARGETED_LLM_PATCH,
                    trace=(trace if isinstance(trace, AgentStepTrace) else None),
                )
            if blueprint_repair_strategy != "hybrid":
                raise AgentExecutionError(
                    "Semantic Blueprint repair requires hybrid strategy."
                )
            raise AgentExecutionError(
                "No supported targeted Blueprint repair is available."
            )

        def classify(issue, blueprint):
            return _agent_3_blueprint_issue_supported(
                issue, blueprint_repair_strategy, schema_context, blueprint
            ) and (
                _agent_3_deterministic_issue_supported(
                    issue, schema_context, blueprint
                )
                or dispatch(issue, blueprint).actionable
            )

        def remember_rejection(feedback):
            nonlocal previous_patch_rejection
            previous_patch_rejection = feedback

        result = self.repair_coordinator.run(
            initial_artifact=extraction_blueprint,
            initial_issues=validation_issues,
            policy=policy,
            produce_repair=produce_repair,
            validate=validate,
            attempt_root=run_dir / "repair",
            classify_issue_with_artifact=classify,
            on_rejected_proposal=remember_rejection,
        )
        return BlueprintRepairLoopResult(
            blueprint=result.final_artifact,
            history=result.history,
            validation_issues=result.validation_issues,
            termination_reason=result.termination_reason,
            error_message=result.error_message,
        )

    def _run_sql_preview_stage(
        self,
        *,
        schema_context: SchemaContext,
        process_selection: ProcessSelection,
        extraction_blueprint: ExtractionBlueprint,
        sql_generation_result: SQLGenerationResult,
        dataset_id: str,
        policy: EvidencePolicy,
        fanout_ratio_threshold: float,
        blueprint_repair_history: RepairHistory,
        agent_traces: list[AgentStepTrace],
        llm_repair_allowed: bool = False,
        pair_context_state: WorkflowRunState | None = None,
        pair_run_dir: Path | None = None,
    ) -> tuple[
        ExtractionBlueprint,
        SQLGenerationResult,
        SQLPreviewReport,
        EvidenceResolutionReport,
    ]:
        """Preview and permit one validated deterministic or technical LLM repair."""

        executor = SQLPreviewExecutor(self.dataset_manager)
        initial_round = executor.run(
            dataset_id,
            schema_context,
            sql_generation_result,
            policy,
            round_number=1,
            fanout_ratio_threshold=fanout_ratio_threshold,
            blueprint_signature=stable_artifact_signature(extraction_blueprint),
        )
        routes = EvidenceResolutionRouter().route_report(
            initial_round.issues,
            schema_context=schema_context,
            blueprint=extraction_blueprint,
        )
        report = SQLPreviewReport(
            rounds=[initial_round],
            maximum_recompiles=policy.max_sql_preview_recompiles,
            stop_reason="preview_completed_full_materialization_required",
        )
        repairable_ids = routes.repairable_issue_ids
        repairable = [
            issue
            for issue in initial_round.issues
            if issue.issue_id in repairable_ids
            and issue.code
            in {
                "duplicate_materialized_event_id",
                "duplicate_materialized_object_id",
                "sql_preview_compilation_error",
            }
        ]
        if policy.max_sql_preview_recompiles == 0 or not repairable:
            if repairable:
                report.stop_reason = "preview_recompile_budget_exhausted"
            return extraction_blueprint, sql_generation_result, report, routes

        plan = execution_guided_blueprint_repair_plan(
            schema_context,
            process_selection,
            extraction_blueprint,
            repairable,
        )
        repair_strategy = "deterministic_patch"
        technical_issues = [
            i for i in repairable if i.code == "sql_preview_compilation_error"
        ]
        if not plan.operations and technical_issues and llm_repair_allowed:
            repair_strategy = "targeted_llm_patch"
            try:
                plan = self.validation_repair_agent.run_hybrid_blueprint_repair(
                    schema_context,
                    process_selection,
                    extraction_blueprint,
                    technical_issues,
                    diagnostic_context={
                        "sql": sql_generation_result.model_dump(mode="json"),
                        "preview": initial_round.model_dump(mode="json"),
                    },
                )
                validate_and_apply_hybrid_blueprint_plan(
                    schema_context,
                    process_selection,
                    extraction_blueprint,
                    technical_issues,
                    plan,
                )
            except Exception as exc:
                report.stop_reason = (
                    "preview_technical_repair_rejected: " + str(exc)[:500]
                )
                blueprint_repair_history.attempts.append(
                    RepairAttempt(
                        repair_iteration=max(
                            (
                                a.repair_iteration
                                for a in blueprint_repair_history.attempts
                            ),
                            default=0,
                        )
                        + 1,
                        issue_ids=[i.issue_id for i in technical_issues],
                        issue_codes=[i.code for i in technical_issues],
                        repair_target="agent3_blueprint",
                        repair_strategy=repair_strategy,
                        input_artifact_type="extraction_blueprint",
                        output_artifact_type="extraction_blueprint",
                        operations_applied=[
                            op.model_dump(mode="json") for op in plan.operations
                        ],
                        error_message=str(exc)[:500],
                        termination_reason=TerminationReason.QUALITY_GATE_REJECTED,
                        quality_gate_passed=False,
                        changes_made=[],
                        success=False,
                        patch_applied=False,
                        trigger_issue_resolved=False,
                        stage_completed=False,
                    )
                )
                return extraction_blueprint, sql_generation_result, report, routes
            finally:
                self._append_latest_trace(agent_traces, self.validation_repair_agent)
        if not plan.operations:
            report.stop_reason = "preview_recompile_no_supported_plan"
            return extraction_blueprint, sql_generation_result, report, routes

        pair_directory = None
        if pair_context_state is not None and pair_run_dir is not None:
            pair_directory = pair_run_dir / "repair" / "sql_preview" / "attempt_01"
            persist_repair_pair_context(pair_context_state, pair_directory)
            extraction_blueprint.to_json_file(pair_directory / "input_artifact.json")
            plan.to_json_file(pair_directory / "repair_plan.json")

        candidate_blueprint, changes = apply_blueprint_repair_plan(
            extraction_blueprint,
            plan,
        )
        repair_iteration = (
            max(
                (
                    attempt.repair_iteration
                    for attempt in blueprint_repair_history.attempts
                ),
                default=0,
            )
            + 1
        )
        if candidate_blueprint == extraction_blueprint:
            report.stop_reason = "preview_recompile_no_change"
            blueprint_repair_history.attempts.append(
                RepairAttempt(
                    repair_iteration=repair_iteration,
                    issue_ids=[issue.issue_id for issue in repairable],
                    issue_codes=[issue.code for issue in repairable],
                    repair_target="agent3_blueprint",
                    repair_strategy=repair_strategy,
                    input_artifact_type="extraction_blueprint",
                    output_artifact_type="extraction_blueprint",
                    operation_signature=stable_operation_signature(plan),
                    issue_signature=stable_issue_signature(repairable),
                    input_artifact_signature=(
                        stable_artifact_signature(extraction_blueprint)
                    ),
                    output_artifact_signature=(
                        stable_artifact_signature(candidate_blueprint)
                    ),
                    operations_applied=[
                        operation.model_dump(mode="json")
                        for operation in plan.operations
                    ],
                    validation_passed_after_repair=False,
                    termination_reason=TerminationReason.NO_CHANGE,
                    no_op=True,
                    quality_gate_passed=False,
                    quality_gate_failures=[
                        "The preview repair plan did not change the Blueprint."
                    ],
                    changes_made=[],
                    success=False,
                    patch_applied=False,
                    trigger_issue_resolved=False,
                    stage_completed=False,
                )
            )
            if pair_directory is not None:
                candidate_blueprint.to_json_file(
                    pair_directory / "output_artifact.json"
                )
                blueprint_repair_history.attempts[-1].to_json_file(
                    pair_directory / "attempt_metadata.json"
                )
            return extraction_blueprint, sql_generation_result, report, routes
        candidate_sql = self.sql_generation_agent.run(
            schema_context,
            candidate_blueprint,
        )
        self._append_latest_trace(agent_traces, self.sql_generation_agent)
        revised_round = executor.run(
            dataset_id,
            schema_context,
            candidate_sql,
            policy,
            round_number=2,
            fanout_ratio_threshold=fanout_ratio_threshold,
            blueprint_signature=stable_artifact_signature(candidate_blueprint),
        )
        report.rounds.append(revised_round)
        report.recompile_count = 1
        trigger_codes = {issue.code for issue in repairable}
        trigger_resolved = not any(
            issue.code in trigger_codes for issue in revised_round.issues
        )
        blocking_after = [issue for issue in revised_round.issues if issue.blocking]
        previous_blockers = {
            _preview_blocker_signature(issue)
            for issue in initial_round.issues
            if issue.blocking
        }
        new_blockers = [
            issue
            for issue in blocking_after
            if _preview_blocker_signature(issue) not in previous_blockers
        ]
        accepted = trigger_resolved and not new_blockers
        stage_completed = accepted and not blocking_after
        report.stop_reason = (
            "preview_recompile_accepted_full_materialization_required"
            if stage_completed
            else "preview_recompile_accepted_remaining_blockers"
            if accepted
            else "preview_recompile_rejected"
        )
        blueprint_repair_history.attempts.append(
            RepairAttempt(
                repair_iteration=repair_iteration,
                issue_ids=[issue.issue_id for issue in repairable],
                issue_codes=[issue.code for issue in repairable],
                repair_target="agent3_blueprint",
                repair_strategy=repair_strategy,
                input_artifact_type="extraction_blueprint",
                output_artifact_type="extraction_blueprint",
                operation_signature=stable_operation_signature(plan),
                issue_signature=stable_issue_signature(repairable),
                input_artifact_signature=(
                    stable_artifact_signature(extraction_blueprint)
                ),
                output_artifact_signature=(
                    stable_artifact_signature(candidate_blueprint)
                ),
                operations_applied=[
                    operation.model_dump(mode="json") for operation in plan.operations
                ],
                validation_passed_after_repair=stage_completed,
                termination_reason=(
                    TerminationReason.VALIDATION_PASSED
                    if stage_completed
                    else TerminationReason.VALIDATION_FAILED
                    if accepted
                    else TerminationReason.QUALITY_GATE_REJECTED
                ),
                invalidates_downstream_artifacts=accepted,
                downstream_artifacts_invalidated=(
                    [
                        "sql_generation_result",
                        "sql_preview_report",
                        "sql_execution_results",
                        "validation_report",
                        "ocel_export",
                    ]
                    if accepted
                    else []
                ),
                no_op=candidate_blueprint == extraction_blueprint,
                quality_gate_passed=accepted,
                quality_gate_failures=(
                    []
                    if accepted
                    else [
                        "Preview-triggering issues remain or a new blocking "
                        "preview issue was introduced."
                    ]
                ),
                changes_made=(
                    [
                        "Applied one validated preview-guided Blueprint recompile.",
                        *[
                            change.model_dump_json()
                            if hasattr(change, "model_dump_json")
                            else str(change)
                            for change in changes
                        ],
                    ]
                    if accepted
                    else []
                ),
                success=stage_completed,
                patch_applied=accepted,
                trigger_issue_resolved=trigger_resolved,
                stage_completed=stage_completed,
                human_review_required=bool(blocking_after),
            )
        )
        revised_routes = EvidenceResolutionRouter().route_report(
            revised_round.issues,
            schema_context=schema_context,
            blueprint=candidate_blueprint if accepted else extraction_blueprint,
        )
        if pair_directory is not None:
            candidate_blueprint.to_json_file(pair_directory / "output_artifact.json")
            blueprint_repair_history.attempts[-1].to_json_file(
                pair_directory / "attempt_metadata.json"
            )
        routes.routes.extend(revised_routes.routes)
        if not accepted:
            return extraction_blueprint, sql_generation_result, report, routes
        return candidate_blueprint, candidate_sql, report, routes

    def _run_post_sql_repair_loop(
        self,
        *,
        schema_context: SchemaContext,
        process_selection: ProcessSelection,
        extraction_blueprint: ExtractionBlueprint,
        validation_report: ValidationReport,
        dataset_id: str,
        source_sha256: str | None = None,
        initial_sql_generation_result: SQLGenerationResult,
        initial_sql_execution_results: list[SQLExecutionResult],
        max_attempts: int,
        fanout_ratio_threshold: float,
        agent_traces: list[AgentStepTrace],
        run_dir: Path,
        on_attempt: Callable[[int], None] | None = None,
    ) -> tuple[
        ExtractionBlueprint,
        SQLGenerationResult,
        list[SQLExecutionResult],
        ValidationReport,
        RepairHistory,
        TerminationReason,
        str | None,
    ]:
        """Repair Agent-3 mappings from complete materialized execution evidence."""
        policy = RepairPolicy(
            stage="post_sql",
            target_artifact="extraction_blueprint",
            repair_target="agent3_blueprint",
            supported_issue_codes=[
                "invalid_materialized_timestamp",
                "expected_event_type_zero_rows",
                "expected_e2o_pair_zero_rows",
                "duplicate_materialized_event_id",
                "duplicate_materialized_object_id",
                "mapping_excessive_fanout",
                "dangling_materialized_e2o_object",
                "dangling_materialized_o2o_source",
                "dangling_materialized_o2o_target",
            ],
            allowed_strategies=[RepairStrategy.DETERMINISTIC_PATCH],
            maximum_attempts=max_attempts,
            maximum_changed_operations=20,
            enforce_quality_gate=True,
            blocking_behavior="stop",
            llm_use_allowed=False,
            escalation_target="human_review",
            downstream_artifacts=[
                "sql_generation_result",
                "sql_execution_results",
                "validation_report",
                "ocel_export",
            ],
        )
        bundle: dict[str, object] = {
            "blueprint": extraction_blueprint,
            "sql_generation_result": initial_sql_generation_result,
            "sql_execution_results": initial_sql_execution_results,
            "validation_report": validation_report,
        }
        execution_snapshots = {
            stable_artifact_signature(extraction_blueprint): dict(bundle)
        }
        current_attempt = {"number": 0, "issues": []}

        def persist_execution_evidence(
            attempt_number: int,
            sql_result: SQLGenerationResult,
            execution_results: list[SQLExecutionResult],
            report: ValidationReport,
            issues: list[ValidationIssue],
        ) -> None:
            attempt_dir = (
                run_dir / "repair" / "post_sql" / f"attempt_{attempt_number:02d}"
            )
            attempt_dir.mkdir(parents=True, exist_ok=True)
            sql_result.to_json_file(attempt_dir / "sql_generation_result.json")
            write_sql_execution_artifacts(
                attempt_dir,
                attempt_dir / "sql_execution_results.json",
                execution_results,
            )
            report.to_json_file(attempt_dir / "validation_report.json")
            _write_json_file(
                attempt_dir / "route_decision.json",
                {
                    "routes": [
                        {
                            "issue_id": issue.issue_id,
                            "root_cause": issue.likely_root_cause.value,
                            "repair_target": issue.suggested_repair_target.value,
                            "supported_strategies": [
                                strategy.value
                                for strategy in issue.supported_repair_strategies
                            ],
                        }
                        for issue in issues
                    ]
                },
            )
            _write_json_file(
                attempt_dir / "acceptance_result.json",
                {
                    "has_blocking_issues": report.has_blocking_issues,
                    "remaining_issue_ids": [
                        issue.issue_id for issue in report.all_issues
                    ],
                },
            )

        def produce_repair(
            blueprint: ExtractionBlueprint,
            issues: list[ValidationIssue],
            attempt_number: int,
        ) -> RepairProposal[ExtractionBlueprint]:
            # Rejected candidates must not become the next attempt's baseline.
            # Per-step preservation against the accepted input is transitive.
            baseline = execution_snapshots.get(stable_artifact_signature(blueprint))
            if baseline is None:
                raise ValueError("Complete accepted repair input is unavailable.")
            bundle.update(baseline)
            current_attempt["before_blueprint"] = blueprint
            current_attempt["before_results"] = baseline["sql_execution_results"]
            fanout_issues = [
                issue for issue in issues if issue.code == "mapping_excessive_fanout"
            ]
            if fanout_issues:
                raise ValueError(
                    "Excessive fan-out repair was rejected: the responsible "
                    "join path cannot be changed additively without invalidating "
                    "the last valid upstream Blueprint."
                )
            from app.validation.object_domain_repair import object_domain_repair_plan

            attempt_dir = (
                run_dir / "repair" / "post_sql" / f"attempt_{attempt_number:02d}"
            )
            plan, witness = object_domain_repair_plan(
                datasets=self.dataset_manager,
                dataset_id=dataset_id,
                schema=schema_context,
                selection=process_selection,
                blueprint=blueprint,
                execution_results=bundle["sql_execution_results"],
                issues=issues,
                witness_path=attempt_dir / "object_domain_witness.json",
            )
            current_attempt["object_domain_witness"] = witness if plan else None
            if plan is None:
                plan = execution_guided_blueprint_repair_plan(
                    schema_context,
                    process_selection,
                    blueprint,
                    issues,
                )
            if on_attempt is not None:
                on_attempt(attempt_number)
            current_attempt["number"] = attempt_number
            current_attempt["issues"] = issues
            persist_execution_evidence(
                attempt_number,
                bundle["sql_generation_result"],
                bundle["sql_execution_results"],
                bundle["validation_report"],
                issues,
            )
            try:
                repaired, _changes = apply_blueprint_repair_plan(blueprint, plan)
            except Exception as exc:
                raise RepairProductionError(
                    str(exc),
                    repair_plan=plan,
                    output_artifact=blueprint,
                    validation_after=issues,
                    repair_strategy=RepairStrategy.DETERMINISTIC_PATCH,
                ) from exc
            return RepairProposal(
                repair_plan=plan,
                output_artifact=repaired,
                changes_made=[
                    "Regenerated deterministic Agent 4 SQL after an "
                    "execution-guided Blueprint patch.",
                    *[
                        f"operation: {operation.operation}"
                        for operation in plan.operations
                    ],
                ],
                addressed_issue_ids=plan.triggering_issue_ids,
                repair_strategy=RepairStrategy.DETERMINISTIC_PATCH,
            )

        def validate(blueprint: ExtractionBlueprint) -> list[ValidationIssue]:
            if any(i.code == "invalid_materialized_timestamp"
                   for i in current_attempt["issues"]):
                from app.validation.local_clocks import apply_local_clock_policy

                # New clock markers are controller-verified again before compilation.
                # The repair plan must contain every semantic change explicitly.
                normalized, clock_audit = apply_local_clock_policy(
                    schema_context, blueprint,
                    schema_context.metadata.get("local_clock_policy", {}).get(
                        "policy", "strict"
                    ),
                )
                if normalized != blueprint:
                    raise ValueError(
                        "Repair contains an incomplete source-clock correction."
                    )
                if current_attempt["number"]:
                    _write_json_file(
                        run_dir / "repair" / "post_sql"
                        / f"attempt_{current_attempt['number']:02d}"
                        / "clock_authorization.json",
                        clock_audit,
                    )
            sql_result = self.sql_generation_agent.run(
                schema_context,
                blueprint,
            )
            self._append_latest_trace(agent_traces, self.sql_generation_agent)
            execution_results = self.sql_execution_tool.execute_generated_sql(
                dataset_id,
                sql_result,
                preview_limit=500,
            )
            from app.validation.fact_preservation import compare_repair_facts

            preservation = compare_repair_facts(
                current_attempt["before_results"],
                execution_results,
                current_attempt["before_blueprint"],
                blueprint,
                object_domain_witness=current_attempt.get("object_domain_witness"),
                source_sha256=(
                    self.dataset_manager.source_provenance(dataset_id).sha256
                    if current_attempt.get("object_domain_witness")
                    else None
                ),
            )
            report = self.validation_pipeline.validate(
                schema_context,
                blueprint,
                sql_result,
                execution_results,
                process_selection=process_selection,
            )
            if not preservation["passed"]:
                report.ocel_structural_validation.append(
                    ValidationIssue(
                        issue_id="repair-fact-regression",
                        code="repair_fact_regression",
                        category="ocel_structural_validation",
                        severity="error",
                        blocking=True,
                        message="Repair removed source events or unaffected facts.",
                        observed=preservation,
                        expected={"passed": True},
                        suggested_repair_target="human_review",
                    )
                )
            if current_attempt["number"]:
                _write_json_file(
                    run_dir
                    / "repair"
                    / "post_sql"
                    / f"attempt_{current_attempt['number']:02d}"
                    / "fact_preservation.json",
                    preservation,
                )
            lifecycle_report = self.blueprint_lifecycle_coverage_validator.validate(
                schema_context,
                blueprint,
                process_selection,
            )
            report.blueprint_consistency_validation = _merge_validation_issues(
                report.blueprint_consistency_validation,
                lifecycle_report.issues,
            )
            materialized_validator = MaterializedDataValidator(
                    fanout_ratio_threshold,
                    enforce_semantic_expectations=True,
                    source_manager=self.dataset_manager,
                    source_dataset_id=dataset_id,
                    source_sha256=source_sha256,
                )
            materialized_issues = materialized_validator.validate(
                schema_context,
                blueprint,
                sql_result,
                execution_results,
                process_selection,
            )
            _merge_materialized_issues(report, materialized_issues)
            audit_dir = (
                run_dir
                / "repair"
                / "post_sql"
                / f"attempt_{current_attempt['number']:02d}"
            )
            audit_dir.mkdir(parents=True, exist_ok=True)
            _write_json_file(
                audit_dir / "source_cohort_audit.json",
                materialized_validator.source_proof_audit,
            )
            bundle.update(
                {
                    "blueprint": blueprint,
                    "sql_generation_result": sql_result,
                    "sql_execution_results": execution_results,
                    "validation_report": report,
                }
            )
            execution_snapshots[stable_artifact_signature(blueprint)] = dict(bundle)
            attempt_number = int(current_attempt["number"])
            if attempt_number:
                persist_execution_evidence(
                    attempt_number,
                    sql_result,
                    execution_results,
                    report,
                    current_attempt["issues"],
                )
            return report.all_issues

        result = self.repair_coordinator.run(
            initial_artifact=extraction_blueprint,
            initial_issues=validation_report.all_issues,
            policy=policy,
            produce_repair=produce_repair,
            validate=validate,
            attempt_root=run_dir / "repair",
            classify_issue=_post_sql_agent3_issue_supported,
        )
        accepted = execution_snapshots.get(
            stable_artifact_signature(result.final_artifact),
            execution_snapshots[stable_artifact_signature(extraction_blueprint)],
        )
        final_report = accepted["validation_report"]
        if not isinstance(final_report, ValidationReport):
            final_report = validation_report
        final_sql = accepted["sql_generation_result"]
        final_execution = accepted["sql_execution_results"]
        if not isinstance(final_sql, SQLGenerationResult):
            final_sql = initial_sql_generation_result
        if not isinstance(final_execution, list):
            final_execution = initial_sql_execution_results
        final_blueprint = result.final_artifact
        return (
            final_blueprint,
            final_sql,
            final_execution,
            final_report,
            result.history,
            result.termination_reason,
            result.error_message,
        )

    def get_run(
        self,
        run_id: str,
        *,
        hydrate_materialized_rows: bool = False,
    ) -> WorkflowRunState:
        path = self._run_dir(run_id) / "workflow_state.json"
        if not path.exists():
            raise WorkflowRunNotFoundError(f"Workflow run not found: {run_id}")
        state = WorkflowRunState.from_json_file(path)
        # Older runs already contain this sidecar but did not advertise it.
        # Expose only the fixed, confined file, without loading rows or changing
        # the persisted state/metadata/checkpoint of an authentic attempt.
        snapshot_key = "ocel_snapshot_attributes_json"
        if snapshot_key not in state.output_paths:
            snapshot_path = path.parent / "ocel" / "snapshot_attributes.json"
            try:
                resolved_snapshot = snapshot_path.resolve()
                expected_snapshot = (
                    path.parent.resolve() / "ocel" / "snapshot_attributes.json"
                )
            except (OSError, RuntimeError):
                resolved_snapshot = None
                expected_snapshot = None
            if (
                resolved_snapshot is not None
                and resolved_snapshot == expected_snapshot
                and resolved_snapshot.is_file()
            ):
                state = state.model_copy(
                    update={
                        "output_paths": {
                            **state.output_paths,
                            snapshot_key: self._display_path(resolved_snapshot),
                        }
                    }
                )
        if hydrate_materialized_rows and state.sql_execution_results:
            descriptor_path = path.parent / "sql_execution_results.json"
            if descriptor_path.is_file():
                state.sql_execution_results = load_sql_execution_results(
                    path.parent,
                    descriptor_path,
                    hydrate=True,
                )
        return state

    def compact_run_for_api(
        self,
        state: WorkflowRunState,
        *,
        include_artifacts: bool,
    ) -> WorkflowRunState:
        run_dir = self._run_dir(state.run_id)
        updates: dict[str, object] = {
            "sql_execution_results": compact_sql_execution_results(
                run_dir,
                state.sql_execution_results,
            )
        }
        if not include_artifacts:
            waiting = state.status == "waiting_for_process_selection"
            updates.update(
                {
                    "schema_context": None,
                    "schema_evidence_catalog": None,
                    "agent_1_evidence_checkpoint": None,
                    "agent_3_evidence_checkpoint": None,
                    "evidence_resolution_report": None,
                    "sql_preview_report": None,
                    "process_candidates": state.process_candidates if waiting else None,
                    "candidate_coverage_report": (
                        state.candidate_coverage_report if waiting else None
                    ),
                    "original_selected_process_candidate": None,
                    "repaired_selected_process_candidate": None,
                    "final_selected_process_candidate": None,
                    "candidate_repair_history": RepairHistory(),
                    "blueprint_coverage_report": None,
                    "original_extraction_blueprint": None,
                    "repaired_extraction_blueprint": None,
                    "extraction_blueprint": None,
                    "sql_generation_result": None,
                    "sql_execution_results": [],
                    "validation_report": None,
                    "ocel_quality_report": None,
                    "repair_history": RepairHistory(),
                    "agent_traces": [],
                }
            )
        return state.model_copy(update=updates)

    def update_run_display_name(
        self,
        run_id: str,
        display_name: str | None,
    ) -> WorkflowRunState:
        state = self.get_run(run_id)
        normalized_name = _normalize_display_name(display_name)
        state.display_name = normalized_name
        state.updated_at = datetime.now(UTC)
        run_dir = self._run_dir(run_id)
        _write_workflow_state_atomic(state, run_dir / "workflow_state.json")
        atomic_write_text(
            run_dir / "metadata.json",
            self._metadata_from_state(state).to_json() + "\n",
        )
        return state

    def cancel_run(self, run_id: str) -> WorkflowRunState:
        """Request cooperative cancellation and persist it as a terminal state."""
        with self._state_lock(run_id):
            state = self.get_run(run_id)
            if state.status == "cancelled":
                return state
            if state.status in {"completed", "failed"}:
                raise WorkflowCancellationConflictError(
                    "Only pending, running, or waiting workflow runs can be "
                    f"cancelled. Current status is '{state.status}'."
                )

            self._ensure_run_cancellation(run_id).set()
            restore_legacy_progress(state)
            cancelled_stage = state.current_step
            cancel_workflow(state)
            state.failure_reason = None
            state.failure_details = _cancellation_details(cancelled_stage)
            self._finalize_and_write_state(
                self._run_dir(run_id),
                state.config,
                state,
            )
            return state

    def delete_run(self, run_id: str) -> None:
        run_dir = self._run_dir(run_id)
        state_path = run_dir / "workflow_state.json"
        if not state_path.exists():
            raise WorkflowRunNotFoundError(f"Workflow run not found: {run_id}")
        state = self.get_run(run_id)
        if state.status in {
            "pending",
            "running",
            "waiting_for_process_selection",
        }:
            raise WorkflowCancellationConflictError(
                "Cancel the active workflow run before deleting its artifacts."
            )
        shutil.rmtree(run_dir)

    def get_ocel(self, run_id: str) -> OCELLog:
        path = self._run_dir(run_id) / "ocel" / "ocel.json"
        if not path.exists():
            raise WorkflowRunNotFoundError(
                f"OCEL export not found for workflow run: {run_id}"
            )
        return OCELLog.from_json_file(path)

    def get_artifacts(self, run_id: str) -> dict[str, str]:
        return self.get_run(run_id).output_paths

    def get_evidence_overview(self, run_id: str) -> EvidenceOverviewResponse:
        run_dir = self._run_dir(run_id)
        if not run_dir.is_dir():
            raise WorkflowRunNotFoundError(f"Workflow run not found: {run_id}")
        return evidence_overview(run_id, run_dir)

    def get_evidence_round_detail(
        self,
        run_id: str,
        stage: str,
        round_id: str,
    ) -> EvidenceRoundDetailResponse:
        run_dir = self._run_dir(run_id)
        if not run_dir.is_dir():
            raise WorkflowRunNotFoundError(f"Workflow run not found: {run_id}")
        return evidence_round_detail(run_id, run_dir, stage, round_id)

    def read_artifact(self, run_id: str, artifact_id: str) -> tuple[str, object]:
        run_dir = self._run_dir(run_id)
        state = self.get_run(run_id)
        if artifact_id == "workflow_state":
            return (
                "application/json",
                self.compact_run_for_api(
                    state,
                    include_artifacts=False,
                ).model_dump(mode="json"),
            )
        stored_path = state.output_paths.get(artifact_id)
        if stored_path is None:
            raise WorkflowRunNotFoundError(
                f"Workflow artifact not found: {run_id}/{artifact_id}"
            )
        path = Path(stored_path)
        if not path.is_absolute():
            path = REPO_ROOT / path
        path = path.resolve()
        resolved_run_dir = run_dir.resolve()
        if path == resolved_run_dir or resolved_run_dir not in path.parents:
            raise WorkflowConfigurationError(
                "Workflow artifact path must stay inside its run directory."
            )
        if not path.is_file():
            raise WorkflowRunNotFoundError(
                f"Workflow artifact not found: {run_id}/{artifact_id}"
            )
        if path.suffix.lower() == ".json":
            return "application/json", json.loads(path.read_text(encoding="utf-8"))
        if path.suffix.lower() in {".yaml", ".yml", ".md", ".txt"}:
            return "text/plain", path.read_text(encoding="utf-8")
        return (
            "application/octet-stream",
            {
                "filename": path.name,
                "size_bytes": path.stat().st_size,
                "download_only": True,
            },
        )

    def get_run_output_directory(self, run_id: str) -> Path:
        return self._run_dir(run_id)

    def list_runs(self) -> list[WorkflowRunSummary]:
        if not self.output_root.exists():
            return []

        summaries = [
            self._summary_for_run_directory(run_dir)
            for run_dir in self.output_root.iterdir()
            if run_dir.is_dir()
            and (
                (run_dir / "metadata.json").is_file()
                or (run_dir / "workflow_state.json").is_file()
            )
        ]
        return sorted(
            summaries,
            key=lambda item: (item.created_at, item.run_id),
            reverse=True,
        )

    def list_run_page(self, page: int, page_size: int) -> WorkflowRunPage:
        summaries = self.list_runs()
        total_items = len(summaries)
        total_pages = math.ceil(total_items / page_size) if total_items else 0
        normalized_page = min(page, total_pages) if total_pages else 1
        start = (normalized_page - 1) * page_size
        return WorkflowRunPage(
            items=summaries[start : start + page_size],
            page=normalized_page,
            page_size=page_size,
            total_items=total_items,
            total_pages=total_pages,
        )

    def get_run_status(self, run_id: str) -> WorkflowRunStatus:
        metadata_path = self._run_dir(run_id) / "metadata.json"
        if not metadata_path.is_file():
            raise WorkflowRunNotFoundError(f"Workflow run metadata not found: {run_id}")
        metadata = WorkflowRunMetadata.from_json_file(metadata_path)
        return WorkflowRunStatus(
            run_id=metadata.run_id,
            status=metadata.status,
            current_step=metadata.current_step,
            progress=metadata.progress,
            failure_reason=metadata.failure_reason,
            failure_details=metadata.failure_details,
            selection_review_required=metadata.selection_review_required,
            selection_review_issue_ids=metadata.selection_review_issue_ids,
            updated_at=metadata.updated_at,
        )

    def get_run_display_name(self, run_id: str) -> str:
        metadata_path = self._run_dir(run_id) / "metadata.json"
        if metadata_path.is_file():
            metadata = WorkflowRunMetadata.from_json_file(metadata_path)
            return metadata.display_name or metadata.run_id
        return run_id

    def _summary_for_run_directory(self, run_dir: Path) -> WorkflowRunSummary:
        metadata_path = run_dir / "metadata.json"
        try:
            metadata = WorkflowRunMetadata.from_json_file(metadata_path)
        except (OSError, ValueError) as exc:
            fallback_path = metadata_path
            if not fallback_path.exists():
                fallback_path = run_dir / "workflow_state.json"
            timestamp = datetime.fromtimestamp(fallback_path.stat().st_mtime, tz=UTC)
            return WorkflowRunSummary(
                run_id=run_dir.name,
                dataset_id="unknown",
                current_step="metadata_unavailable",
                status="failed",
                created_at=timestamp,
                updated_at=timestamp,
                metadata_error=(
                    "metadata.json could not be loaded: "
                    f"{type(exc).__name__}"
                ),
            )
        return WorkflowRunSummary(
            run_id=metadata.run_id,
            dataset_id=metadata.dataset_id,
            current_step=metadata.current_step,
            status=metadata.status,
            created_at=metadata.created_at,
            updated_at=metadata.updated_at,
            display_name=metadata.display_name,
            selected_process_name=metadata.selected_process_name,
            agent_1_mode=metadata.agent_1_mode,
            agent_3_mode=metadata.agent_3_mode,
            manual_process_selection=metadata.manual_process_selection,
            enable_repair=metadata.enable_repair,
            max_repair_attempts=metadata.max_repair_attempts,
            enable_candidate_repair=metadata.enable_candidate_repair,
            max_candidate_repair_attempts=metadata.max_candidate_repair_attempts,
            candidate_repair_strategy=metadata.candidate_repair_strategy,
            blueprint_repair_strategy=metadata.blueprint_repair_strategy,
            enable_post_sql_repair=metadata.enable_post_sql_repair,
            max_post_sql_repair_attempts=metadata.max_post_sql_repair_attempts,
            sample_limit=metadata.sample_limit,
        )

    def _run_dir(self, run_id: str) -> Path:
        """Resolve a run directory while preventing path traversal deletes/reads."""
        output_root = self.output_root.resolve()
        run_dir = (self.output_root / run_id).resolve()
        if run_dir == output_root or output_root not in run_dir.parents:
            raise WorkflowConfigurationError(
                "Workflow run path must stay inside the configured runs directory."
            )
        return run_dir

    def _selection_lock(self, run_id: str) -> Lock:
        """Serialize selection acceptance for one run within this API process."""
        with self._selection_locks_guard:
            return self._selection_locks.setdefault(run_id, Lock())

    def _state_lock(self, run_id: str) -> RLock:
        """Serialize state publication and cancellation for one run."""
        with self._state_locks_guard:
            return self._state_locks.setdefault(run_id, RLock())

    def _register_run_cancellation(self, run_id: str) -> Event:
        with self._cancellation_events_guard:
            event = Event()
            self._cancellation_events[run_id] = event
            return event

    def _ensure_run_cancellation(self, run_id: str) -> Event:
        with self._cancellation_events_guard:
            return self._cancellation_events.setdefault(run_id, Event())

    def _display_path(self, path: Path) -> str:
        try:
            return path.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return path.as_posix()

    def _finalize_and_write_state(
        self,
        run_dir: Path,
        config_payload: dict[str, object],
        state: WorkflowRunState,
    ) -> None:
        """Refresh derived metadata before writing all artifacts for a run."""
        cancellation_event = self._ensure_run_cancellation(state.run_id)
        cancelled_at_checkpoint = False
        with self._state_lock(state.run_id):
            if (
                state.status == "failed"
                and state.config.get("enable_review_pause")
                and state.extraction_blueprint is not None
                and state.validation_report
                and state.validation_report.has_blocking_issues
            ):
                state.status = "waiting_for_review"
                if state.progress:
                    for stage in state.progress.stages:
                        if stage.stage_id == state.progress.current_stage_id:
                            stage.status = "waiting"
                            stage.finished_at = None
                    state.progress.finished_at = None
                    state.progress.workflow_status = "waiting_for_review"
            if cancellation_event.is_set() and state.status != "cancelled":
                persisted_cancelled = self._persisted_cancelled_state(state.run_id)
                cancelled_stage = state.current_step
                if persisted_cancelled is not None:
                    state.current_step = persisted_cancelled.current_step
                    state.progress = persisted_cancelled.progress
                    cancelled_stage = persisted_cancelled.current_step
                else:
                    if state.progress is None:
                        restore_legacy_progress(state)
                    cancel_workflow(state)
                state.status = "cancelled"
                state.failure_reason = None
                state.failure_details = _cancellation_details(cancelled_stage)
                cancelled_at_checkpoint = True

            state.agent_traces = list(state.agent_traces)
            self._apply_cost_summary(state)
            state.updated_at = datetime.now(UTC)
            output_paths = dict(state.output_paths)
            output_paths.update(
                {
                    name: self._display_path(path)
                    for name, path in self._artifact_paths_for_state(
                        run_dir,
                        state,
                    ).items()
                }
            )
            state.output_paths = output_paths
            self._write_artifacts(run_dir, config_payload, state)

        if cancelled_at_checkpoint:
            raise WorkflowRunCancelledError(state.run_id)

    def _persisted_cancelled_state(
        self,
        run_id: str,
    ) -> WorkflowRunState | None:
        try:
            persisted = self.get_run(run_id)
        except WorkflowRunNotFoundError:
            return None
        return persisted if persisted.status == "cancelled" else None

    def _artifact_paths(self, run_dir: Path) -> dict[str, Path]:
        return {
            "config": run_dir / "config.yaml",
            "metadata": run_dir / "metadata.json",
            "schema_context": run_dir / "schema_context.json",
            "schema_evidence_catalog": run_dir / "schema_evidence_catalog.json",
            "agent_1_evidence_checkpoint": (
                run_dir / "evidence" / "agent_1" / "checkpoint.json"
            ),
            "agent_3_evidence_checkpoint": (
                run_dir / "evidence" / "agent_3" / "checkpoint.json"
            ),
            "evidence_resolution_report": (
                run_dir / "evidence_resolution_report.json"
            ),
            "sql_preview_report": run_dir / "sql_preview_report.json",
            "process_candidates": run_dir / "process_candidates.json",
            "candidate_coverage_report": (run_dir / "candidate_coverage_report.json"),
            "blueprint_coverage_report": (run_dir / "blueprint_coverage_report.json"),
            "process_selection": run_dir / "process_selection.json",
            "original_selected_process_candidate": (
                run_dir / "original_selected_process_candidate.json"
            ),
            "repaired_selected_process_candidate": (
                run_dir / "repaired_selected_process_candidate.json"
            ),
            "final_selected_process_candidate": (
                run_dir / "final_selected_process_candidate.json"
            ),
            "candidate_repair_history": run_dir / "candidate_repair_history.json",
            "original_extraction_blueprint": (
                run_dir / "original_extraction_blueprint.json"
            ),
            "repaired_extraction_blueprint": (
                run_dir / "repaired_extraction_blueprint.json"
            ),
            "final_extraction_blueprint": run_dir / "final_extraction_blueprint.json",
            "extraction_blueprint": run_dir / "extraction_blueprint.json",
            "sql_generation_result": run_dir / "sql_generation_result.json",
            "sql_execution_results": run_dir / "sql_execution_results.json",
            "materialized_rows": run_dir / MATERIALIZED_ROWS_FILENAME,
            "validation_report": run_dir / "validation_report.json",
            "ocel_quality_report": run_dir / "ocel_quality_report.json",
            "semantic_uncertainties": run_dir / "semantic_uncertainties.json",
            "semantic_uncertainties_text": run_dir / "semantic_uncertainties.txt",
            "repair_history": run_dir / "repair_history.json",
            "workflow_state": run_dir / "workflow_state.json",
        }

    def _artifact_paths_for_state(
        self,
        run_dir: Path,
        state: WorkflowRunState,
    ) -> dict[str, Path]:
        all_paths = self._artifact_paths(run_dir)
        # Paused manual runs should expose only artifacts that actually exist so the
        # dashboard does not imply downstream agents have already executed.
        paths = {
            "config": all_paths["config"],
            "metadata": all_paths["metadata"],
        }
        if state.schema_context is not None:
            paths["schema_context"] = all_paths["schema_context"]
            paths["semantic_uncertainties"] = all_paths["semantic_uncertainties"]
            paths["semantic_uncertainties_text"] = all_paths[
                "semantic_uncertainties_text"
            ]
        if state.schema_evidence_catalog is not None:
            paths["schema_evidence_catalog"] = all_paths[
                "schema_evidence_catalog"
            ]
        if state.agent_1_evidence_checkpoint is not None:
            paths["agent_1_evidence_checkpoint"] = all_paths[
                "agent_1_evidence_checkpoint"
            ]
        if state.agent_3_evidence_checkpoint is not None:
            paths["agent_3_evidence_checkpoint"] = all_paths[
                "agent_3_evidence_checkpoint"
            ]
        if state.evidence_resolution_report is not None:
            paths["evidence_resolution_report"] = all_paths[
                "evidence_resolution_report"
            ]
        if state.sql_preview_report is not None:
            paths["sql_preview_report"] = all_paths["sql_preview_report"]
        if state.process_candidates is not None:
            paths["process_candidates"] = all_paths["process_candidates"]
        if state.candidate_coverage_report is not None:
            paths["candidate_coverage_report"] = all_paths["candidate_coverage_report"]
        if state.process_selection is not None:
            paths["process_selection"] = all_paths["process_selection"]
        if state.original_selected_process_candidate is not None:
            paths["original_selected_process_candidate"] = all_paths[
                "original_selected_process_candidate"
            ]
        if state.repaired_selected_process_candidate is not None:
            paths["repaired_selected_process_candidate"] = all_paths[
                "repaired_selected_process_candidate"
            ]
        if state.final_selected_process_candidate is not None:
            paths["final_selected_process_candidate"] = all_paths[
                "final_selected_process_candidate"
            ]
        if state.original_selected_process_candidate is not None:
            paths["candidate_repair_history"] = all_paths["candidate_repair_history"]
        if state.blueprint_coverage_report is not None:
            paths["blueprint_coverage_report"] = all_paths["blueprint_coverage_report"]
        if state.enable_repair and state.original_extraction_blueprint is not None:
            paths["original_extraction_blueprint"] = all_paths[
                "original_extraction_blueprint"
            ]
        if state.repaired_extraction_blueprint is not None:
            paths["repaired_extraction_blueprint"] = all_paths[
                "repaired_extraction_blueprint"
            ]
        if state.extraction_blueprint is not None:
            paths["extraction_blueprint"] = all_paths["extraction_blueprint"]
            if state.enable_repair:
                paths["final_extraction_blueprint"] = all_paths[
                    "final_extraction_blueprint"
                ]
        if state.sql_generation_result is not None:
            paths["sql_generation_result"] = all_paths["sql_generation_result"]
        if state.sql_execution_results:
            paths["sql_execution_results"] = all_paths["sql_execution_results"]
            paths["materialized_rows"] = all_paths["materialized_rows"]
        if state.validation_report is not None:
            paths["validation_report"] = all_paths["validation_report"]
        if state.ocel_quality_report is not None:
            paths["ocel_quality_report"] = all_paths["ocel_quality_report"]
        should_write_repair_history = (
            state.status != "waiting_for_process_selection"
            or bool(state.repair_history.attempts)
        )
        if should_write_repair_history:
            paths["repair_history"] = all_paths["repair_history"]
        paths["workflow_state"] = all_paths["workflow_state"]
        paths.update(self._trace_paths(run_dir, state.agent_traces))
        paths.update(self._prompt_snapshot_paths(run_dir, state.agent_traces))
        return paths

    def _write_artifacts(
        self,
        run_dir: Path,
        config_payload: dict[str, object],
        state: WorkflowRunState,
    ) -> None:
        paths = self._artifact_paths_for_state(run_dir, state)
        paths["config"].write_text(
            yaml.safe_dump(config_payload, sort_keys=False),
            encoding="utf-8",
        )
        if state.schema_context is not None:
            state.schema_context.to_json_file(paths["schema_context"])
            from app.ocel.uncertainties import uncertainty_report, uncertainty_text

            report = uncertainty_report(state)
            atomic_write_text(
                paths["semantic_uncertainties"],
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            )
            atomic_write_text(
                paths["semantic_uncertainties_text"], uncertainty_text(report)
            )
        if state.schema_evidence_catalog is not None:
            state.schema_evidence_catalog.to_json_file(
                paths["schema_evidence_catalog"]
            )
        if state.agent_1_evidence_checkpoint is not None:
            atomic_write_text(
                paths["agent_1_evidence_checkpoint"],
                json.dumps(
                    state.agent_1_evidence_checkpoint,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )
        if state.agent_3_evidence_checkpoint is not None:
            atomic_write_text(
                paths["agent_3_evidence_checkpoint"],
                json.dumps(
                    state.agent_3_evidence_checkpoint,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )
        if state.evidence_resolution_report is not None:
            atomic_write_text(
                paths["evidence_resolution_report"],
                json.dumps(
                    state.evidence_resolution_report,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )
        if state.sql_preview_report is not None:
            atomic_write_text(
                paths["sql_preview_report"],
                json.dumps(
                    state.sql_preview_report,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )
        if state.process_candidates is not None:
            state.process_candidates.to_json_file(paths["process_candidates"])
        if state.candidate_coverage_report is not None:
            state.candidate_coverage_report.to_json_file(
                paths["candidate_coverage_report"]
            )
        if state.process_selection is not None:
            state.process_selection.to_json_file(paths["process_selection"])
        if state.original_selected_process_candidate is not None:
            state.original_selected_process_candidate.to_json_file(
                paths["original_selected_process_candidate"]
            )
        if state.repaired_selected_process_candidate is not None:
            state.repaired_selected_process_candidate.to_json_file(
                paths["repaired_selected_process_candidate"]
            )
        if state.final_selected_process_candidate is not None:
            state.final_selected_process_candidate.to_json_file(
                paths["final_selected_process_candidate"]
            )
        if "candidate_repair_history" in paths:
            state.candidate_repair_history.to_json_file(
                paths["candidate_repair_history"]
            )
        if state.blueprint_coverage_report is not None:
            state.blueprint_coverage_report.to_json_file(
                paths["blueprint_coverage_report"]
            )
        if (
            state.original_extraction_blueprint is not None
            and "original_extraction_blueprint" in paths
        ):
            state.original_extraction_blueprint.to_json_file(
                paths["original_extraction_blueprint"]
            )
        if state.repaired_extraction_blueprint is not None:
            state.repaired_extraction_blueprint.to_json_file(
                paths["repaired_extraction_blueprint"]
            )
        if state.extraction_blueprint is not None:
            state.extraction_blueprint.to_json_file(paths["extraction_blueprint"])
            if "final_extraction_blueprint" in paths:
                state.extraction_blueprint.to_json_file(
                    paths["final_extraction_blueprint"]
                )
        if state.sql_generation_result is not None:
            state.sql_generation_result.to_json_file(paths["sql_generation_result"])
        if state.sql_execution_results:
            write_sql_execution_artifacts(
                run_dir,
                paths["sql_execution_results"],
                state.sql_execution_results,
            )
        if state.validation_report is not None:
            state.validation_report.to_json_file(paths["validation_report"])
        if state.ocel_quality_report is not None:
            state.ocel_quality_report.to_json_file(paths["ocel_quality_report"])
        if "repair_history" in paths:
            state.repair_history.to_json_file(paths["repair_history"])
        self._write_trace_artifacts(run_dir, state.agent_traces)
        _write_workflow_state_atomic(state, paths["workflow_state"])
        # The lightweight metadata document is the polling authority. Publish it
        # only after the corresponding artifacts/state are durable so a terminal
        # status cannot race ahead of a large materialization write.
        atomic_write_text(
            paths["metadata"],
            self._metadata_from_state(state).to_json() + "\n",
        )

    def _trace_paths(
        self,
        run_dir: Path,
        traces: list[AgentStepTrace],
    ) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        for filename in _trace_filenames(traces):
            paths[f"trace_{filename}"] = run_dir / "traces" / f"{filename}.json"
        return paths

    def _prompt_snapshot_paths(
        self,
        run_dir: Path,
        traces: list[AgentStepTrace],
    ) -> dict[str, Path]:
        paths: dict[str, Path] = {}
        for trace, filename in zip(
            traces,
            _trace_filenames(traces),
            strict=False,
        ):
            if Path(trace.prompt_template_path).suffix.lower() != ".md":
                continue
            paths[f"prompt_{filename}"] = run_dir / "prompts" / f"{filename}.md"
        return paths

    def _write_trace_artifacts(
        self,
        run_dir: Path,
        traces: list[AgentStepTrace],
    ) -> None:
        """Persist trace JSON and prompt snapshots for reproducibility."""
        trace_paths = self._trace_paths(run_dir, traces)
        prompt_paths = self._prompt_snapshot_paths(run_dir, traces)
        for trace, trace_path in zip(traces, trace_paths.values(), strict=False):
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace.to_json_file(trace_path)
        for trace, filename in zip(
            traces,
            _trace_filenames(traces),
            strict=False,
        ):
            prompt_path = prompt_paths.get(f"prompt_{filename}")
            if prompt_path is None:
                continue
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(trace.rendered_prompt + "\n", encoding="utf-8")

    def _metadata_from_state(self, state: WorkflowRunState) -> WorkflowRunMetadata:
        agent_1_config = state.config.get("agent_1", {})
        agent_3_config = state.config.get("agent_3", {})
        return WorkflowRunMetadata(
            local_clock_policy=state.local_clock_policy,
            run_id=state.run_id,
            display_name=state.display_name,
            dataset_id=state.dataset_id,
            dataset_provenance=state.dataset_provenance,
            git_commit_hash=state.git_commit_hash,
            created_at=state.created_at,
            updated_at=state.updated_at,
            config_snapshot=state.config_snapshot,
            workflow_variant=state.workflow_variant,
            human_in_the_loop=state.human_in_the_loop,
            manual_process_selection=state.manual_process_selection,
            manual_process_selection_consumed=(
                state.manual_process_selection_consumed
            ),
            selection_review_required=state.selection_review_required,
            selection_review_issue_ids=state.selection_review_issue_ids,
            enable_repair=state.enable_repair,
            max_repair_attempts=state.max_repair_attempts,
            enable_candidate_repair=state.enable_candidate_repair,
            max_candidate_repair_attempts=(state.max_candidate_repair_attempts),
            candidate_repair_strategy=state.candidate_repair_strategy,
            blueprint_repair_strategy=state.blueprint_repair_strategy,
            enable_post_sql_repair=state.enable_post_sql_repair,
            max_post_sql_repair_attempts=state.max_post_sql_repair_attempts,
            materialized_fanout_ratio_threshold=(
                state.materialized_fanout_ratio_threshold
            ),
            max_repair_iterations=state.max_repair_iterations,
            current_step=state.current_step,
            progress=(
                state.progress.model_dump(mode="json")
                if state.progress is not None
                else None
            ),
            selected_process_name=(
                state.process_selection.selected_process_name
                if state.process_selection is not None
                else None
            ),
            agent_1_mode=(
                str(agent_1_config.get("mode"))
                if isinstance(agent_1_config, dict)
                and agent_1_config.get("mode") is not None
                else None
            ),
            agent_3_mode=(
                str(agent_3_config.get("mode"))
                if isinstance(agent_3_config, dict)
                and agent_3_config.get("mode") is not None
                else None
            ),
            sample_limit=(
                int(state.config["sample_limit"])
                if isinstance(state.config.get("sample_limit"), int)
                else None
            ),
            status=state.status,
            failure_reason=state.failure_reason,
            failure_details=state.failure_details,
            total_estimated_cost_usd=state.total_estimated_cost_usd,
            total_cost_usd=state.total_cost_usd,
            total_actual_cost_usd=state.total_actual_cost_usd,
            total_prompt_tokens=state.total_prompt_tokens,
            total_completion_tokens=state.total_completion_tokens,
            total_reasoning_tokens=state.total_reasoning_tokens,
            total_cached_tokens=state.total_cached_tokens,
            total_cache_write_tokens=state.total_cache_write_tokens,
            total_tokens=state.total_tokens,
        )

    def _apply_cost_summary(self, state: WorkflowRunState) -> None:
        summary = summarize_trace_costs(state.agent_traces)
        state.total_estimated_cost_usd = summary.total_estimated_cost_usd
        state.total_cost_usd = summary.total_cost_usd
        state.total_actual_cost_usd = summary.total_actual_cost_usd
        state.total_prompt_tokens = summary.total_prompt_tokens
        state.total_completion_tokens = summary.total_completion_tokens
        state.total_reasoning_tokens = summary.total_reasoning_tokens
        state.total_cached_tokens = summary.total_cached_tokens
        state.total_cache_write_tokens = summary.total_cache_write_tokens
        state.total_tokens = summary.total_tokens

    def _config_snapshot(
        self,
        app_config: AppConfig,
        effective_agents: AgentsConfig,
        config_payload: dict[str, object],
    ) -> dict[str, object]:
        llm_snapshot = asdict(app_config.llm)
        llm_snapshot["available_models"] = list(app_config.llm.available_models)
        return {
            "llm": llm_snapshot,
            "agents": asdict(effective_agents),
            "configured_agents": asdict(app_config.agents),
            "workflow": asdict(app_config.workflow),
            "evidence": config_payload["evidence"],
            "run": config_payload,
        }

    def _append_latest_trace(
        self,
        traces: list[AgentStepTrace],
        agent: object,
    ) -> None:
        trace = getattr(agent, "last_trace", None)
        if isinstance(trace, AgentStepTrace) and not any(
            existing.started_at == trace.started_at
            and existing.agent_name == trace.agent_name
            for existing in traces
        ):
            traces.append(trace)


def _manual_process_selection_enabled(
    request: WorkflowRunRequest,
    app_config: AppConfig,
) -> bool:
    """Resolve the newer manual-selection name while keeping old clients working."""
    if request.manual_process_selection is not None:
        return request.manual_process_selection
    if request.human_in_the_loop is not None:
        return request.human_in_the_loop
    return app_config.workflow.human_in_the_loop


def _effective_evidence_policy(
    request: WorkflowRunRequest,
    configured: EvidencePolicy,
) -> EvidencePolicy:
    if request.enable_evidence is False:
        return configured.model_copy(
            update={
                "enabled": False,
                "enhanced_profiling_enabled": False,
                "adaptive_evidence_enabled": False,
                "sql_preview_enabled": False,
            }
        )
    enhanced = (
        request.enable_enhanced_profiling
        if request.enable_enhanced_profiling is not None
        else configured.enhanced_profiling_enabled
    )
    adaptive = (
        request.enable_adaptive_evidence
        if request.enable_adaptive_evidence is not None
        else configured.adaptive_evidence_enabled
    )
    sql_preview = (
        request.enable_sql_preview
        if request.enable_sql_preview is not None
        else configured.sql_preview_enabled
    )
    enabled = (
        request.enable_evidence
        if request.enable_evidence is not None
        else configured.enabled
    )
    if adaptive:
        enhanced = True
    if enhanced or adaptive or sql_preview:
        enabled = True
    return configured.model_copy(
        update={
            "enabled": enabled,
            "enhanced_profiling_enabled": enhanced,
            "adaptive_evidence_enabled": adaptive,
            "sql_preview_enabled": sql_preview,
        }
    )


def _effective_agent_configs(
    request: WorkflowRunRequest,
    app_config: AppConfig,
) -> AgentsConfig:
    agent_1 = replace(
        app_config.agents.agent_1,
        mode=request.agent_1_mode or app_config.agents.agent_1.mode,
        provider=request.agent_1_provider or app_config.agents.agent_1.provider,
    )
    agent_3 = replace(
        app_config.agents.agent_3,
        mode=request.agent_3_mode or app_config.agents.agent_3.mode,
        provider=request.agent_3_provider or app_config.agents.agent_3.provider,
    )
    candidate_repair_enabled = (
        request.enable_candidate_repair
        if request.enable_candidate_repair is not None
        else app_config.workflow.enable_candidate_repair
    )
    candidate_repair_attempts = (
        request.max_candidate_repair_attempts
        if request.max_candidate_repair_attempts is not None
        else app_config.workflow.max_candidate_repair_attempts
    )
    blueprint_repair_enabled = (
        request.enable_repair
        if request.enable_repair is not None
        else app_config.workflow.enable_repair
    )
    blueprint_repair_attempts = (
        request.max_repair_attempts
        if request.max_repair_attempts is not None
        else app_config.workflow.max_repair_attempts
    )
    blueprint_repair_strategy = (
        request.blueprint_repair_strategy
        or app_config.workflow.blueprint_repair_strategy
    )
    agent_1_model_needed = agent_1.mode == "llm" or (
        candidate_repair_enabled and candidate_repair_attempts > 0
    )
    agent_3_model_needed = agent_3.mode == "llm" or (
        blueprint_repair_enabled
        and blueprint_repair_attempts > 0
        and blueprint_repair_strategy == "hybrid"
    )
    _validate_provider(agent_1.provider, "agent_1_provider")
    _validate_provider(agent_3.provider, "agent_3_provider")
    if (
        agent_1_model_needed
        and agent_1.provider == "openrouter"
        and request.agent_1_model is None
    ):
        raise WorkflowConfigurationError(
            "agent_1_model is required when agent_1_provider is openrouter."
        )
    if (
        agent_3_model_needed
        and agent_3.provider == "openrouter"
        and request.agent_3_model is None
    ):
        raise WorkflowConfigurationError(
            "agent_3_model is required when agent_3_provider is openrouter."
        )
    if request.agent_1_model is not None and agent_1_model_needed:
        _validate_model_override(
            request.agent_1_model,
            "agent_1_model",
            app_config.llm.available_models,
            agent_1.provider,
        )
        agent_1 = replace(agent_1, model=request.agent_1_model)
    if request.agent_3_model is not None and agent_3_model_needed:
        _validate_model_override(
            request.agent_3_model,
            "agent_3_model",
            app_config.llm.available_models,
            agent_3.provider,
        )
        agent_3 = replace(agent_3, model=request.agent_3_model)
    return AgentsConfig(
        agent_1=agent_1,
        agent_3=agent_3,
    )


def _validate_model_override(
    model: str,
    field_name: str,
    available_models: tuple[str, ...],
    provider: str,
) -> None:
    if provider == "openrouter":
        return
    if model not in available_models:
        available = ", ".join(available_models)
        raise WorkflowConfigurationError(
            f"{field_name} must be one of the configured available models: {available}."
        )


def _validate_provider(provider: str, field_name: str) -> None:
    if provider not in {"mock", "xai", "openrouter"}:
        raise WorkflowConfigurationError(
            f"{field_name} must be one of: mock, xai, openrouter."
        )


def _agent_config_from_run(
    state: WorkflowRunState,
    agent_name: str,
) -> AgentConfig:
    raw_config = state.config.get(agent_name)
    if not isinstance(raw_config, dict):
        raise WorkflowConfigurationError(
            f"Persisted workflow run is missing {agent_name} configuration."
        )
    try:
        return AgentConfig(
            mode=str(raw_config["mode"]),
            provider=str(raw_config["provider"]),
            model=str(raw_config["model"]),
            temperature=float(raw_config["temperature"]),
            max_tokens=int(raw_config["max_tokens"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowConfigurationError(
            f"Persisted workflow run has invalid {agent_name} configuration."
        ) from exc


def _is_recoverable_manual_resume(state: WorkflowRunState) -> bool:
    """Recognize the legacy orphan checkpoint without replaying Agent 3 output."""
    return (
        state.manual_process_selection
        and state.manual_process_selection_consumed
        and state.status == "running"
        and state.current_step == "candidate_coverage_validation"
        and state.process_selection is not None
        and state.extraction_blueprint is None
        and not any(
            trace.step_name == "agent_3_blueprint" for trace in state.agent_traces
        )
    )


def _llm_max_retries_from_state(state: WorkflowRunState) -> int:
    raw_value = state.config.get("llm_max_retries", 1)
    if isinstance(raw_value, bool):
        return 1
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return 1
    return value if 0 <= value <= 3 else 1


def _llm_request_timeout_seconds_from_state(state: WorkflowRunState) -> int:
    raw_value = state.config.get("llm_request_timeout_seconds", 60)
    if isinstance(raw_value, bool):
        return 60
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        return 60
    return value if 30 <= value <= 3600 else 60


def _workflow_failure_reason(exc: Exception, stage: str) -> str:
    if isinstance(exc, LLMProviderError):
        return exc.user_message
    if _is_evidence_loop_error(exc):
        return str(exc)
    if isinstance(exc, (AgentExecutionError, WorkflowConfigurationError)):
        return str(exc)
    return f"Workflow execution failed during {stage}: {type(exc).__name__}."


def _cancellation_details(stage: str) -> dict[str, object]:
    return {
        "type": "workflow_cancelled",
        "stage": stage,
        "category": "user_cancelled",
        "user_message": "Workflow run cancelled by user.",
        "retryable": False,
    }


def _provider_failure_details(
    exc: LLMProviderError,
    *,
    stage: str,
) -> dict[str, object]:
    return {**exc.to_dict(), "stage": stage}


def _workflow_failure_details(
    exc: Exception,
    stage: str,
) -> dict[str, object]:
    if isinstance(exc, LLMProviderError):
        return _provider_failure_details(exc, stage=stage)
    if _is_evidence_loop_error(exc):
        return {
            "type": getattr(exc, "code", "evidence_loop_error"),
            "stage": stage,
            "category": "evidence_contract_error",
            "user_message": str(exc),
            "retryable": False,
            "attempt_count": 1,
        }
    return {
        "type": "workflow_execution_error",
        "stage": stage,
        "category": (
            "agent_execution_error"
            if isinstance(exc, AgentExecutionError)
            else "workflow_configuration_error"
            if isinstance(exc, WorkflowConfigurationError)
            else "unexpected_workflow_error"
        ),
        "user_message": _workflow_failure_reason(exc, stage),
        "retryable": False,
        "attempt_count": 1,
    }


def _is_evidence_loop_error(exc: Exception) -> bool:
    # Local imports keep the workflow module independent from coordinator startup
    # while preserving safe, actionable diagnostics for typed evidence failures.
    from app.evidence.agent1_loop import Agent1EvidenceLoopError
    from app.evidence.agent3_loop import Agent3EvidenceLoopError
    from app.evidence.probes import EvidenceProbeCompilerError

    return isinstance(
        exc,
        (Agent1EvidenceLoopError, Agent3EvidenceLoopError, EvidenceProbeCompilerError),
    )


def _blueprint_repair_failure_details(
    *,
    termination_reason: TerminationReason,
    history: RepairHistory,
    issues: list[ValidationIssue],
    error_message: str | None,
) -> dict[str, object]:
    last_attempt = history.attempts[-1] if history.attempts else None
    has_received_plan = bool(
        last_attempt is not None and last_attempt.operations_applied
    )
    if termination_reason == TerminationReason.MAX_ATTEMPTS_REACHED:
        category = "repair_attempts_exhausted"
        message = (
            "Agent 3 Blueprint repair exhausted its bounded attempts while "
            "blocking validation issues remained."
        )
    elif termination_reason == TerminationReason.QUALITY_GATE_REJECTED or (
        termination_reason == TerminationReason.OPERATION_FAILED
        and has_received_plan
    ):
        category = "repair_patch_rejected"
        message = (
            "The Agent 3 Blueprint repair patch was rejected by deterministic "
            "validation or its quality gate."
        )
    elif termination_reason == TerminationReason.OPERATION_FAILED:
        category = "repair_orchestration_error"
        message = "Agent 3 Blueprint repair could not produce or apply a safe patch."
    else:
        category = "blueprint_not_repairable"
        message = (
            "The Agent 3 Blueprint still contains blocking issues that the "
            "configured bounded repair policy could not safely resolve."
        )
    blocking = [issue for issue in issues if issue.blocking]
    root_cause = error_message or (
        blocking[-1].message if blocking else message
    )
    return {
        "type": "repair_failure",
        "stage": "agent_3_blueprint_repair",
        "category": category,
        "user_message": message,
        "root_cause": root_cause,
        "retryable": False,
        "attempt_count": len(history.attempts),
        "termination_reason": termination_reason.value,
        "last_validation_issues": [
            {
                "issue_id": issue.issue_id,
                "code": issue.code,
                "message": issue.message,
                "affected_mapping_ids": list(issue.affected_mapping_ids),
            }
            for issue in blocking
        ],
    }


def _ocel_export_failure_details(
    exc: OCELConstructionError | OCEL2ExportError,
) -> dict[str, object]:
    details: dict[str, object] = {
        "type": "ocel_export_error",
        "stage": "ocel_export",
        "category": "ocel_export_io" if isinstance(exc, OCELExportIOError) else (
            "ocel_construction_or_contract"
        ),
        "user_message": str(exc),
        "retryable": isinstance(exc, OCELExportIOError),
        "attempt_count": 1,
    }
    if isinstance(exc, OCELExportIOError):
        details.update(
            {
                "operation": exc.operation,
                "path": str(exc.path),
                "error_type": exc.error_type,
                "errno": exc.errno,
                "winerror": exc.winerror,
            }
        )
    return details


def _blueprint_validation_issues(
    validation_pipeline: ValidationPipeline,
    schema_context: object,
    extraction_blueprint: ExtractionBlueprint,
    process_selection: object,
) -> list[ValidationIssue]:
    issues = validation_pipeline.blueprint_consistency_validator.validate(
        schema_context,
        extraction_blueprint,
        process_selection,
    )
    issues.extend(
        validation_pipeline.information_loss_validator.validate(
            process_selection,
            extraction_blueprint,
        )
    )
    return issues


def _merge_validation_issues(
    existing: list[ValidationIssue],
    additional: list[ValidationIssue],
) -> list[ValidationIssue]:
    return list({issue.issue_id: issue for issue in [*existing, *additional]}.values())


def _merge_materialized_issues(
    report: ValidationReport,
    issues: list[ValidationIssue],
) -> None:
    by_category = {
        "sql_validation": report.sql_validation,
        "ocel_structural_validation": report.ocel_structural_validation,
        "semantic_process_validation": report.semantic_process_validation,
        "blueprint_consistency_validation": (
            report.blueprint_consistency_validation
        ),
    }
    for issue in issues:
        category_issues = by_category[issue.category]
        if all(existing.issue_id != issue.issue_id for existing in category_issues):
            category_issues.append(issue)


def _post_sql_agent3_issue_supported(issue: ValidationIssue) -> bool:
    return (
        issue.blocking
        and issue.likely_root_cause.value == "agent3_mapping"
        and issue.code
        in {
            "invalid_materialized_timestamp",
            "expected_event_type_zero_rows",
            "expected_e2o_pair_zero_rows",
            "duplicate_materialized_event_id",
            "duplicate_materialized_object_id",
            "mapping_excessive_fanout",
            "dangling_materialized_e2o_object",
            "dangling_materialized_o2o_source",
            "dangling_materialized_o2o_target",
        }
    )


def _write_model_list(path: Path, models: list[object]) -> None:
    path.write_text(
        json.dumps(
            [
                model.model_dump(mode="json")
                for model in models
                if hasattr(model, "model_dump")
            ],
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_json_file(path: Path, payload: dict[str, object]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _write_workflow_state_atomic(state: WorkflowRunState, path: Path) -> None:
    """Publish a complete JSON snapshot so polling never observes a partial write."""
    compact_state = state.model_copy(
        update={
            "sql_execution_results": compact_sql_execution_results(
                path.parent,
                state.sql_execution_results,
            )
        }
    )
    atomic_write_text(path, compact_state.to_json() + "\n")


def _selected_candidate_issues(
    issues: list[ValidationIssue],
    candidate: ProcessCandidate,
) -> list[ValidationIssue]:
    mapping_ids = {
        f"candidate:{candidate.name}",
        candidate.candidate_id,
    }
    return [
        issue
        for issue in issues
        if any(
            mapping_id is not None and mapping_id in issue.affected_mapping_ids
            for mapping_id in mapping_ids
        )
    ]


def _replace_process_candidate(
    candidates: ProcessCandidateList,
    repaired_candidate: ProcessCandidate,
) -> ProcessCandidateList:
    matching = [
        candidate
        for candidate in candidates.candidates
        if candidate.name == repaired_candidate.name
    ]
    if len(matching) != 1:
        raise WorkflowConfigurationError(
            "Selected process candidate must match exactly one candidate-list "
            "entry before repair."
        )
    return ProcessCandidateList(
        candidates=[
            repaired_candidate
            if candidate.name == repaired_candidate.name
            else candidate
            for candidate in candidates.candidates
        ]
    )


def _invalidate_candidate_downstream_artifacts(state: WorkflowRunState) -> None:
    state.process_selection = None
    state.agent_3_evidence_checkpoint = None
    state.evidence_resolution_report = None
    state.sql_preview_report = None
    state.blueprint_coverage_report = None
    state.original_extraction_blueprint = None
    state.repaired_extraction_blueprint = None
    state.extraction_blueprint = None
    state.sql_generation_result = None
    state.sql_execution_results = []
    state.validation_report = None


def _agent_3_deterministic_issue_supported(
    issue: ValidationIssue,
    schema_context: SchemaContext | None = None,
    blueprint: ExtractionBlueprint | None = None,
) -> bool:
    decision = blueprint_repair_decision(
        issue,
        schema_context=schema_context,
        blueprint=blueprint,
    )
    return (
        decision.automatic and decision.strategy == RepairStrategy.DETERMINISTIC_PATCH
    )


def _agent_3_blueprint_issue_supported(
    issue: ValidationIssue,
    strategy: str,
    schema_context: SchemaContext | None = None,
    blueprint: ExtractionBlueprint | None = None,
) -> bool:
    decision = blueprint_repair_decision(
        issue,
        schema_context=schema_context,
        blueprint=blueprint,
    )
    if decision.automatic and decision.strategy == RepairStrategy.DETERMINISTIC_PATCH:
        return True
    return (
        strategy == "hybrid"
        and decision.automatic
        and decision.strategy == RepairStrategy.TARGETED_LLM_PATCH
    )


def _preview_blocker_signature(issue: ValidationIssue) -> str:
    """Identify the same blocking condition without volatile measured counts.

    A different gate reason, statement/scope, severity or expected condition is
    a new blocker. Remaining old blockers still veto full materialization, but
    do not roll back a separately verified ID repair.
    """
    observed = issue.observed if isinstance(issue.observed, dict) else {}
    return stable_issue_signature(
        [
            issue.model_copy(
                update={
                    "observed": {
                        "reason": observed.get("reason"),
                        "location": issue.location,
                        "affected_mapping_ids": sorted(issue.affected_mapping_ids),
                        "affected_object_types": sorted(issue.affected_object_types),
                    }
                }
            )
        ]
    )


def _agent3_planning_review_reason(
    checkpoint: EvidenceLoopCheckpoint,
    unresolved_decisions: list[str],
    run_directory: Path,
) -> tuple[str, dict]:
    """Prefer the actual last stop over questions in the last accepted plan."""
    detail = None
    diagnostics = {"stop_reason": checkpoint.stop_reason}
    if checkpoint.stop_reason == "invalid_blueprint_revision" and checkpoint.rounds:
        from app.evidence.agent1_loop import _round_directory_name

        round_number = checkpoint.rounds[-1].round_number
        evidence_directory = (run_directory / "evidence" / "agent_3").resolve()
        round_directory = evidence_directory / _round_directory_name(
            checkpoint, round_number
        )
        path = round_directory / "revision_validation.json"
        try:
            if (
                round_directory.resolve().parent == evidence_directory
                and path.resolve().parent == round_directory.resolve()
                and path.stat().st_size <= 65_536
            ):
                rejection = json.loads(path.read_text(encoding="utf-8"))
                if (
                    isinstance(rejection, dict)
                    and rejection.get("accepted") is False
                    and isinstance(rejection.get("code"), str)
                    and isinstance(rejection.get("message"), str)
                ):
                    code = rejection["code"][:512]
                    message = rejection["message"][:8192]
                    detail = f"{code}: {message}"
                    diagnostics.update(rejection_code=code, rejection_message=message)
        except (OSError, ValueError):
            # Missing/invalid diagnostic files must not hide the saved stop.
            pass
    if detail is None:
        detail = (
            f"Stopped: {checkpoint.stop_reason}."
            if checkpoint.stop_reason
            else "; ".join(unresolved_decisions) or "Incomplete mapping plan."
        )
    return "Planning paused before SQL execution. " + detail, diagnostics


def _workflow_variant(agents_config: AgentsConfig) -> str:
    llm_agents = [
        agent_name
        for agent_name, agent_config in (
            ("agent_1", agents_config.agent_1),
            ("agent_3", agents_config.agent_3),
        )
        if agent_config.mode == "llm"
    ]
    if not llm_agents:
        return "mock_agent_workflow"
    return f"{'_'.join(llm_agents)}_llm_mock_workflow"


def _normalize_display_name(display_name: str | None) -> str | None:
    if display_name is None:
        return None
    normalized = display_name.strip()
    return normalized or None


def _trace_filenames(traces: list[AgentStepTrace]) -> list[str]:
    counts: dict[str, int] = {}
    filenames: list[str] = []
    for trace in traces:
        counts[trace.agent_name] = counts.get(trace.agent_name, 0) + 1
        if counts[trace.agent_name] == 1:
            filenames.append(trace.agent_name)
        else:
            filenames.append(f"{trace.agent_name}_{counts[trace.agent_name]}")
    return filenames
