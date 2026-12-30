from datetime import UTC, datetime

from app.domain.models import (
    WorkflowProgress,
    WorkflowRunState,
    WorkflowStageProgress,
)

_LEGACY_STEP_IDS = {
    "schema_context": "schema_context_preparation",
    "manual_process_selection": "waiting_for_process_selection",
    "process_selection": "agent_2_process_selection",
    "candidate_repair": "selected_candidate_repair",
    "blueprint_repair": "agent_3_blueprint_repair",
}
_PROGRESS_STAGE_IDS = {
    "schema_context_preparation": "schema_context",
    "agent_1_candidate_processes": "agent_1_candidate_processes",
    "agent_1_evidence": "agent_1_evidence",
    "waiting_for_process_selection": "manual_process_selection",
    "agent_2_process_selection": "process_selection",
    "candidate_coverage_validation": "candidate_coverage_validation",
    "selected_candidate_repair": "candidate_repair",
    "agent_3_blueprint_configuration": "agent_3_blueprint",
    "agent_3_blueprint": "agent_3_blueprint",
    "agent_3_evidence": "agent_3_evidence",
    "agent_3_blueprint_repair": "blueprint_repair",
    "agent_4_sql_generation": "agent_4_sql_generation",
    "sql_preview": "sql_preview",
    "validation": "validation",
    "repair": "post_sql_repair",
    "post_sql_repair": "post_sql_repair",
    "ocel_export": "ocel_export",
}


def create_workflow_progress(
    *,
    manual_process_selection: bool,
    enable_candidate_repair: bool,
    max_candidate_repair_attempts: int,
    enable_blueprint_repair: bool,
    max_blueprint_repair_attempts: int,
    enable_post_sql_repair: bool,
    max_post_sql_repair_attempts: int,
    enable_agent_1_evidence: bool = False,
    max_agent_1_evidence_rounds: int = 2,
    enable_agent_3_evidence: bool = False,
    max_agent_3_evidence_rounds: int = 2,
    enable_sql_preview: bool = False,
    now: datetime | None = None,
) -> WorkflowProgress:
    timestamp = now or datetime.now(UTC)
    stages = [
        _stage(
            "schema_context",
            "Schema Context Preparation",
            "Inspecting persisted tables, columns, foreign keys and sample rows.",
            status="running",
            started_at=timestamp,
        ),
        _stage(
            "agent_1_candidate_processes",
            "Agent 1 Candidate Process Identification",
            "Identifying process candidates from the inspected schema.",
        ),
        _stage(
            "agent_1_evidence",
            "Agent 1 Bounded Evidence Exploration",
            "Acquiring deterministic candidate-relevant evidence and applying "
            "targeted candidate patches.",
            status="pending" if enable_agent_1_evidence else "skipped",
            max_attempts=(
                max_agent_1_evidence_rounds if enable_agent_1_evidence else None
            ),
        ),
        _stage(
            "manual_process_selection",
            "Waiting for Manual Process Selection",
            "Waiting for the user to choose one persisted Agent 1 candidate.",
            status="pending" if manual_process_selection else "skipped",
        ),
        _stage(
            "process_selection",
            "Process Selection",
            "Selecting or recording the target process for extraction.",
        ),
        _stage(
            "candidate_coverage_validation",
            "Selected Candidate Coverage Validation",
            "Comparing the selected candidate with schema-grounded timestamp evidence.",
        ),
        _stage(
            "candidate_repair",
            "Candidate Repair",
            "Applying a bounded evidence-guided patch when a supported issue exists.",
            status=(
                "pending"
                if enable_candidate_repair and max_candidate_repair_attempts > 0
                else "skipped"
            ),
            max_attempts=(
                max_candidate_repair_attempts
                if enable_candidate_repair and max_candidate_repair_attempts > 0
                else None
            ),
        ),
        _stage(
            "agent_3_blueprint",
            "Agent 3 Blueprint Planning",
            "Planning typed object, event, relation and attribute mappings.",
        ),
        _stage(
            "agent_3_evidence",
            "Agent 3 Bounded Evidence Exploration",
            "Acquiring deterministic mapping evidence and finalizing only "
            "affected Blueprint components.",
            status="pending" if enable_agent_3_evidence else "skipped",
            max_attempts=(
                max_agent_3_evidence_rounds if enable_agent_3_evidence else None
            ),
        ),
        _stage(
            "blueprint_validation",
            "Blueprint Validation",
            "Validating Blueprint consistency and lifecycle coverage before SQL "
            "compilation.",
        ),
        _stage(
            "blueprint_repair",
            "Blueprint Repair",
            "Applying bounded deterministic or hybrid Blueprint patches when "
            "supported.",
            status=(
                "pending"
                if enable_blueprint_repair and max_blueprint_repair_attempts > 0
                else "skipped"
            ),
            max_attempts=(
                max_blueprint_repair_attempts
                if enable_blueprint_repair and max_blueprint_repair_attempts > 0
                else None
            ),
        ),
        _stage(
            "agent_4_sql_generation",
            "Agent 4 Deterministic SQL Compilation",
            "Compiling the final Blueprint into deterministic intermediate-table SQL.",
        ),
        _stage(
            "sql_preview",
            "Bounded SQL Preview and Diagnostics",
            "Running query-plan-gated row previews and aggregate diagnostics.",
            status="pending" if enable_sql_preview else "skipped",
            max_attempts=(2 if enable_sql_preview else None),
        ),
        _stage(
            "sql_execution",
            "SQL Execution",
            "Executing the generated SQL against the selected dataset.",
        ),
        _stage(
            "validation",
            "Materialized Result Validation",
            "Checking SQL results, structural constraints and semantic coverage.",
        ),
        _stage(
            "post_sql_repair",
            "Post-SQL Repair",
            "Applying execution-guided repair when supported blocking issues remain.",
            status=(
                "pending"
                if enable_post_sql_repair and max_post_sql_repair_attempts > 0
                else "skipped"
            ),
            max_attempts=(
                max_post_sql_repair_attempts
                if enable_post_sql_repair and max_post_sql_repair_attempts > 0
                else None
            ),
        ),
        _stage(
            "intermediate_table_construction",
            "Intermediate Table Construction",
            "Constructing standardized OCEL intermediate tables from validated "
            "SQL results.",
        ),
        _stage(
            "ocel_export",
            "OCEL Export",
            "Building and exporting the OCEL JSON, CSV and SQLite representations.",
        ),
        _stage(
            "ocel_quality_reporting",
            "OCEL Quality Reporting",
            "Computing persisted structural, coverage and repair-effect evidence.",
        ),
    ]
    return WorkflowProgress(
        revision=1,
        current_stage_id="schema_context",
        workflow_status="running",
        started_at=timestamp,
        updated_at=timestamp,
        stages=stages,
    )


def restore_legacy_progress(state: WorkflowRunState) -> None:
    """Create a resumable progress snapshot using only persisted legacy status."""
    if state.progress is not None:
        return
    progress = create_workflow_progress(
        manual_process_selection=state.manual_process_selection,
        enable_candidate_repair=state.enable_candidate_repair,
        max_candidate_repair_attempts=state.max_candidate_repair_attempts,
        enable_blueprint_repair=state.enable_repair,
        max_blueprint_repair_attempts=state.max_repair_attempts,
        enable_post_sql_repair=state.enable_post_sql_repair,
        max_post_sql_repair_attempts=state.max_post_sql_repair_attempts,
        enable_agent_1_evidence=(state.agent_1_evidence_checkpoint is not None),
        enable_agent_3_evidence=(state.agent_3_evidence_checkpoint is not None),
        enable_sql_preview=state.sql_preview_report is not None,
        now=state.created_at,
    )
    current_id = _PROGRESS_STAGE_IDS.get(state.current_step)
    if state.status == "completed" or state.current_step == "completed":
        for stage in progress.stages:
            if stage.status != "skipped":
                stage.status = "completed"
                stage.started_at = stage.started_at or state.created_at
                stage.finished_at = state.updated_at
        progress.current_stage_id = None
        progress.workflow_status = "completed"
        progress.finished_at = state.updated_at
    elif current_id is not None:
        current_index = next(
            index
            for index, stage in enumerate(progress.stages)
            if stage.stage_id == current_id
        )
        for index, stage in enumerate(progress.stages):
            if stage.status == "skipped":
                continue
            if index < current_index:
                stage.status = "completed"
                stage.started_at = stage.started_at or state.created_at
                stage.finished_at = state.updated_at
            elif index == current_index:
                stage.status = (
                    "failed"
                    if state.status == "failed"
                    else "cancelled"
                    if state.status == "cancelled"
                    else "waiting"
                    if state.status == "waiting_for_process_selection"
                    else "running"
                )
                stage.started_at = stage.started_at or state.updated_at
                stage.finished_at = (
                    state.updated_at
                    if state.status in {"failed", "cancelled"}
                    else None
                )
        progress.current_stage_id = (
            None if state.status == "cancelled" else current_id
        )
        progress.workflow_status = state.status
        progress.finished_at = (
            state.updated_at
            if state.status in {"failed", "cancelled"}
            else None
        )
    progress.revision = 1
    progress.updated_at = state.updated_at
    state.progress = progress


def activate_stage(
    state: WorkflowRunState,
    stage_id: str,
    *,
    waiting: bool = False,
    description: str | None = None,
    attempt: int | None = None,
    max_attempts: int | None = None,
    now: datetime | None = None,
) -> None:
    progress = _required_progress(state)
    timestamp = now or datetime.now(UTC)
    _find_stage(progress, stage_id)  # Reject unknown stages before any mutation.
    stages = []
    for stage in progress.stages:
        updated = stage.model_dump(mode="python")
        if stage.stage_id == stage_id:
            # A recovered/re-entered stage starts a new local attempt sequence.
            # Its inherited counter can exceed the remaining lineage budget.
            if stage.status not in {"running", "waiting"}:
                updated["attempt"] = None
            updated.update(
                finished_at=None,
                status="waiting" if waiting else "running",
                started_at=stage.started_at or timestamp,
            )
            if description is not None:
                updated["description"] = description
            if attempt is not None:
                updated["attempt"] = attempt
            if max_attempts is not None:
                updated["max_attempts"] = max_attempts
        elif stage.stage_id == progress.current_stage_id:
            updated.update(status="completed", finished_at=timestamp)
        stages.append(updated)

    workflow_status = "waiting_for_process_selection" if waiting else "running"
    snapshot = progress.model_dump(mode="python")
    snapshot.update(
        stages=stages,
        current_stage_id=stage_id,
        workflow_status=workflow_status,
        finished_at=None,
    )
    # Validate the entire transition before publishing it. Failed validation must
    # not leave two active stages or hide the original error in failure handling.
    state.progress = WorkflowProgress.model_validate(snapshot)
    _touch(state, timestamp)
    state.current_step = _legacy_step_id(stage_id)
    state.status = workflow_status


def skip_stage(
    state: WorkflowRunState,
    stage_id: str,
    *,
    description: str | None = None,
    now: datetime | None = None,
) -> None:
    progress = _required_progress(state)
    timestamp = now or datetime.now(UTC)
    stage = _find_stage(progress, stage_id)
    if stage.status in {"running", "waiting"}:
        raise ValueError(f"Cannot skip active workflow stage: {stage_id}")
    stage.status = "skipped"
    stage.finished_at = timestamp
    if description is not None:
        stage.description = description
    _touch(state, timestamp)


def update_stage_attempt(
    state: WorkflowRunState,
    stage_id: str,
    attempt: int,
    max_attempts: int,
    *,
    now: datetime | None = None,
) -> None:
    progress = _required_progress(state)
    stage = _find_stage(progress, stage_id)
    if stage.status != "running":
        raise ValueError(f"Cannot update attempt for inactive stage: {stage_id}")
    stage.attempt = attempt
    stage.max_attempts = max_attempts
    _touch(state, now or datetime.now(UTC))


def fail_active_stage(
    state: WorkflowRunState,
    *,
    description: str | None = None,
    now: datetime | None = None,
) -> None:
    progress = _required_progress(state)
    timestamp = now or datetime.now(UTC)
    stage = _current_stage(progress)
    if stage is not None:
        stage.status = "failed"
        stage.finished_at = timestamp
        if description is not None:
            stage.description = description
        state.current_step = _legacy_step_id(stage.stage_id)
    progress.workflow_status = "failed"
    progress.finished_at = timestamp
    _touch(state, timestamp)
    state.status = "failed"


def cancel_workflow(
    state: WorkflowRunState,
    *,
    description: str = "Workflow run cancelled by user.",
    now: datetime | None = None,
) -> None:
    """Persist a terminal cancellation without presenting it as a failure."""
    progress = _required_progress(state)
    timestamp = now or datetime.now(UTC)
    stage = _current_stage(progress)
    if stage is not None:
        stage.status = "cancelled"
        stage.finished_at = timestamp
        stage.description = description
        state.current_step = _legacy_step_id(stage.stage_id)
    progress.current_stage_id = None
    progress.workflow_status = "cancelled"
    progress.finished_at = timestamp
    _touch(state, timestamp)
    state.status = "cancelled"


def complete_workflow(
    state: WorkflowRunState,
    *,
    now: datetime | None = None,
) -> None:
    progress = _required_progress(state)
    timestamp = now or datetime.now(UTC)
    stage = _current_stage(progress)
    if stage is not None:
        stage.status = "completed"
        stage.finished_at = timestamp
    progress.current_stage_id = None
    progress.workflow_status = "completed"
    progress.finished_at = timestamp
    _touch(state, timestamp)
    state.current_step = "completed"
    state.status = "completed"


def _stage(
    stage_id: str,
    title: str,
    description: str,
    *,
    status: str = "pending",
    started_at: datetime | None = None,
    max_attempts: int | None = None,
) -> WorkflowStageProgress:
    return WorkflowStageProgress(
        stage_id=stage_id,
        title=title,
        description=description,
        status=status,
        started_at=started_at,
        max_attempts=max_attempts,
    )


def _required_progress(state: WorkflowRunState) -> WorkflowProgress:
    if state.progress is None:
        raise ValueError("Workflow progress has not been initialized")
    return state.progress


def _find_stage(progress: WorkflowProgress, stage_id: str) -> WorkflowStageProgress:
    for stage in progress.stages:
        if stage.stage_id == stage_id:
            return stage
    raise ValueError(f"Unknown workflow progress stage: {stage_id}")


def _current_stage(progress: WorkflowProgress) -> WorkflowStageProgress | None:
    if progress.current_stage_id is None:
        return None
    return _find_stage(progress, progress.current_stage_id)


def _touch(state: WorkflowRunState, timestamp: datetime) -> None:
    progress = _required_progress(state)
    progress.revision += 1
    progress.updated_at = timestamp
    state.updated_at = timestamp


def _legacy_step_id(stage_id: str) -> str:
    return _LEGACY_STEP_IDS.get(stage_id, stage_id)
