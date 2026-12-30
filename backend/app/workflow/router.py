import re
import tempfile
import zipfile
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from app.config import DEFAULT_CONFIG_PATH, load_config
from app.datasets.manager import DatasetError, DatasetNotFoundError
from app.domain.models import WorkflowRunState
from app.llm.types import LLMProviderError
from app.ocel import OCELLog
from app.workflow.evidence_observability import EvidenceObservabilityError
from app.workflow.runner import (
    WorkflowCancellationConflictError,
    WorkflowConfigurationError,
    WorkflowRunCancelledError,
    WorkflowRunner,
    WorkflowRunNotFoundError,
    WorkflowSelectionConflictError,
)
from app.workflow.schemas import (
    DEFAULT_DATASET_ID,
    DEFAULT_SAMPLE_LIMIT,
    MAX_REPAIR_ATTEMPTS_MAX,
    MAX_REPAIR_ATTEMPTS_MIN,
    SAMPLE_LIMIT_MAX,
    SAMPLE_LIMIT_MIN,
    Agent1WorkflowDefaults,
    Agent3WorkflowDefaults,
    EvidenceOverviewResponse,
    EvidenceRoundDetailResponse,
    RecoveryRequest,
    ReviewProposalRequest,
    WorkflowArtifactContent,
    WorkflowDefaultsResponse,
    WorkflowProcessSelectionRequest,
    WorkflowRunDeleteResponse,
    WorkflowRunPage,
    WorkflowRunRequest,
    WorkflowRunStatus,
    WorkflowRunSummary,
    WorkflowRunUpdateRequest,
)

router = APIRouter(prefix="/workflow", tags=["workflow"])
runner = WorkflowRunner()


@router.post("/jobs", status_code=202)
def submit_workflow_job(request: WorkflowRunRequest):
    from app.workflow.jobs import jobs

    request = request.model_copy(
        update={"run_id": request.run_id or f"run-{uuid4().hex}"}
    )
    try:
        if runner._run_dir(request.run_id).exists():
            raise ValueError(
                "Run ID already exists; inspect it instead of submitting again."
            )
        return jobs.submit(
            runner.output_root,
            request.run_id,
            "create",
            request.model_dump(),
            lambda: runner.create_run(request),
        )
    except (ValueError, WorkflowConfigurationError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/jobs/{job_id}")
def get_workflow_job(job_id: str):
    from app.workflow.jobs import jobs

    try:
        return jobs.get(runner.output_root, job_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/runs/{run_id}/recover", status_code=202)
def recover_workflow_run(run_id: str, request: RecoveryRequest):
    from app.workflow.jobs import jobs
    from app.workflow.recovery import (
        controller_interrupted_checkpoint,
        validate_planning_recovery,
    )

    try:
        parent = runner.get_run(run_id)
        if parent.recovery_depth >= 2:
            raise WorkflowConfigurationError(
                "The limit of two explicit recovery attempts was reached."
            )
        interrupted = parent.status == "running" and jobs.is_interrupted(
            runner.output_root, run_id
        )
        validate_planning_recovery(
            parent, request, interrupted=interrupted,
            controller_interrupted=(
                controller_interrupted_checkpoint(runner, parent) is not None
            ),
        )
        request = request.model_copy(
            update={"run_id": request.run_id or f"recovery-{uuid4().hex}"}
        )
        runner._run_dir(request.run_id)
        if not request.acknowledge_new_attempt:
            raise ValueError("Acknowledge the new attempt and possible provider cost.")
        return jobs.submit(
            runner.output_root,
            request.run_id,
            "recover",
            request.model_dump(),
            lambda: runner.recover_run(run_id, request),
        )
    except (ValueError, WorkflowConfigurationError, WorkflowRunNotFoundError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/runs/{run_id}/recovery-status")
def workflow_recovery_status(run_id: str):
    from app.workflow.jobs import jobs

    try:
        state = runner.get_run(run_id)
        interrupted = jobs.is_interrupted(runner.output_root, run_id)
        return {
            "available": bool(state.process_selection)
            and state.recovery_depth < 2
            and (
                interrupted
                or state.status in {"failed", "waiting_for_review", "cancelled"}
            ),
            "interrupted": interrupted,
        }
    except (WorkflowConfigurationError, WorkflowRunNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/runs/{run_id}/review-proposal")
def propose_workflow_review(run_id: str, request: ReviewProposalRequest):
    try:
        return runner.propose_review(run_id, request.feedback)
    except (ValueError, WorkflowConfigurationError, WorkflowRunNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMProviderError as exc:
        raise _llm_provider_http_exception(exc) from exc


@router.get("/defaults", response_model=WorkflowDefaultsResponse)
def get_workflow_defaults() -> WorkflowDefaultsResponse:
    """Return sanitized workflow defaults and request limits for the frontend."""
    config = load_config(DEFAULT_CONFIG_PATH)
    return WorkflowDefaultsResponse(
        local_clock_policy=config.workflow.local_clock_policy,
        dataset_id=DEFAULT_DATASET_ID,
        manual_process_selection=config.workflow.human_in_the_loop,
        agent_1=Agent1WorkflowDefaults(**asdict(config.agents.agent_1)),
        agent_3=Agent3WorkflowDefaults(**asdict(config.agents.agent_3)),
        enable_evidence=config.evidence.enabled,
        enable_enhanced_profiling=config.evidence.enhanced_profiling_enabled,
        enable_adaptive_evidence=config.evidence.adaptive_evidence_enabled,
        enable_sql_preview=config.evidence.sql_preview_enabled,
        enable_repair=config.workflow.enable_repair,
        max_repair_attempts=config.workflow.max_repair_attempts,
        enable_candidate_repair=config.workflow.enable_candidate_repair,
        max_candidate_repair_attempts=(config.workflow.max_candidate_repair_attempts),
        candidate_repair_strategy=config.workflow.candidate_repair_strategy,
        blueprint_repair_strategy=config.workflow.blueprint_repair_strategy,
        enable_post_sql_repair=config.workflow.enable_post_sql_repair,
        max_post_sql_repair_attempts=(
            config.workflow.max_post_sql_repair_attempts
        ),
        materialized_fanout_ratio_threshold=(
            config.workflow.materialized_fanout_ratio_threshold
        ),
        max_repair_attempts_min=MAX_REPAIR_ATTEMPTS_MIN,
        max_repair_attempts_max=MAX_REPAIR_ATTEMPTS_MAX,
        sample_limit=DEFAULT_SAMPLE_LIMIT,
        sample_limit_min=SAMPLE_LIMIT_MIN,
        sample_limit_max=SAMPLE_LIMIT_MAX,
        max_repair_iterations=config.workflow.max_repair_iterations,
    )


@router.post("/runs", response_model=WorkflowRunState)
def create_workflow_run(
    request: WorkflowRunRequest,
    include_artifacts: bool = True,
) -> WorkflowRunState:
    """Create a workflow run and map domain/provider failures to API errors."""
    try:
        return runner.compact_run_for_api(
            runner.create_run(request),
            include_artifacts=include_artifacts,
        )
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (DatasetError, WorkflowConfigurationError, FileExistsError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMProviderError as exc:
        raise _llm_provider_http_exception(exc) from exc
    except WorkflowRunCancelledError as exc:
        return runner.compact_run_for_api(
            runner.get_run(exc.run_id),
            include_artifacts=include_artifacts,
        )


@router.get("/runs", response_model=list[WorkflowRunSummary])
def list_workflow_runs() -> list[WorkflowRunSummary]:
    return runner.list_runs()


@router.get("/runs/page", response_model=WorkflowRunPage)
def list_workflow_run_page(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=5, ge=1, le=100),
) -> WorkflowRunPage:
    return runner.list_run_page(page, page_size)


@router.post("/runs/{run_id}/select-process", response_model=WorkflowRunState)
def select_workflow_process(
    run_id: str,
    request: WorkflowProcessSelectionRequest,
    include_artifacts: bool = True,
) -> WorkflowRunState:
    """Resume a run that paused after Agent 1 for manual process selection."""
    try:
        return runner.compact_run_for_api(
            runner.select_process(
                run_id,
                request.selected_process_name,
                selected_candidate_id=request.selected_candidate_id,
            ),
            include_artifacts=include_artifacts,
        )
    except WorkflowSelectionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except WorkflowConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except WorkflowRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WorkflowRunCancelledError as exc:
        return runner.compact_run_for_api(
            runner.get_run(exc.run_id),
            include_artifacts=include_artifacts,
        )


@router.get("/runs/{run_id}", response_model=WorkflowRunState)
def get_workflow_run(
    run_id: str,
    include_artifacts: bool = True,
) -> WorkflowRunState:
    try:
        return runner.compact_run_for_api(
            runner.get_run(run_id),
            include_artifacts=include_artifacts,
        )
    except WorkflowConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except WorkflowRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/runs/{run_id}/status", response_model=WorkflowRunStatus)
def get_workflow_run_status(run_id: str) -> WorkflowRunStatus:
    try:
        return runner.get_run_status(run_id)
    except WorkflowConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except WorkflowRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/runs/{run_id}", response_model=WorkflowRunState)
def update_workflow_run(
    run_id: str,
    request: WorkflowRunUpdateRequest,
    include_artifacts: bool = True,
) -> WorkflowRunState:
    display_name = request.display_name
    if display_name is None:
        display_name = request.title
    if display_name is None:
        raise HTTPException(
            status_code=400,
            detail="PATCH requires display_name or title.",
        )
    try:
        return runner.compact_run_for_api(
            runner.update_run_display_name(run_id, display_name),
            include_artifacts=include_artifacts,
        )
    except WorkflowConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except WorkflowRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/runs/{run_id}", response_model=WorkflowRunDeleteResponse)
def delete_workflow_run(run_id: str) -> WorkflowRunDeleteResponse:
    try:
        runner.delete_run(run_id)
    except WorkflowConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except WorkflowRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WorkflowCancellationConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return WorkflowRunDeleteResponse(
        run_id=run_id,
        deleted=True,
        message=f"Workflow run deleted: {run_id}",
    )


@router.post("/runs/{run_id}/cancel", response_model=WorkflowRunState)
def cancel_workflow_run(
    run_id: str,
    include_artifacts: bool = False,
) -> WorkflowRunState:
    """Request a cooperative stop and return the persisted terminal state."""
    try:
        return runner.compact_run_for_api(
            runner.cancel_run(run_id),
            include_artifacts=include_artifacts,
        )
    except WorkflowCancellationConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except WorkflowConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except WorkflowRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/runs/{run_id}/ocel", response_model=OCELLog)
def get_workflow_run_ocel(run_id: str) -> OCELLog:
    try:
        return runner.get_ocel(run_id)
    except WorkflowConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except WorkflowRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/runs/{run_id}/artifacts", response_model=dict[str, str])
def get_workflow_run_artifacts(run_id: str) -> dict[str, str]:
    try:
        return runner.get_artifacts(run_id)
    except WorkflowConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except WorkflowRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/runs/{run_id}/evidence",
    response_model=EvidenceOverviewResponse,
)
def get_workflow_run_evidence(run_id: str) -> EvidenceOverviewResponse:
    try:
        return runner.get_evidence_overview(run_id)
    except WorkflowConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except WorkflowRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/runs/{run_id}/evidence/{stage}/{round_id}",
    response_model=EvidenceRoundDetailResponse,
)
def get_workflow_run_evidence_round(
    run_id: str,
    stage: str,
    round_id: str,
) -> EvidenceRoundDetailResponse:
    try:
        return runner.get_evidence_round_detail(run_id, stage, round_id)
    except EvidenceObservabilityError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except WorkflowConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except WorkflowRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get(
    "/runs/{run_id}/artifacts/{artifact_id}",
    response_model=WorkflowArtifactContent,
)
def get_workflow_run_artifact(
    run_id: str,
    artifact_id: str,
) -> WorkflowArtifactContent:
    try:
        media_type, value = runner.read_artifact(run_id, artifact_id)
        return WorkflowArtifactContent(
            artifact_id=artifact_id,
            media_type=media_type,
            value=value,
        )
    except WorkflowConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except WorkflowRunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/runs/{run_id}/download")
def download_workflow_run(run_id: str) -> FileResponse:
    try:
        run_dir = runner.get_run_output_directory(run_id)
    except WorkflowConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not run_dir.is_dir():
        raise HTTPException(
            status_code=404,
            detail=f"Workflow run output folder not found: {run_id}",
        )

    archive = _zip_run_directory(run_dir)
    filename = _safe_zip_filename(_run_download_name(run_id))
    return FileResponse(
        archive,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
        background=BackgroundTask(archive.unlink, missing_ok=True),
    )


def _llm_provider_http_exception(exc: LLMProviderError) -> HTTPException:
    """Expose upstream LLM failures without leaking credentials or stack traces."""
    return HTTPException(
        status_code=_provider_error_status_code(exc),
        detail=exc.to_dict(),
    )


def _provider_error_status_code(exc: LLMProviderError) -> int:
    match exc.category:
        case "missing_api_key":
            return 400
        case "authentication_failed":
            return exc.status_code if exc.status_code in {401, 403} else 401
        case "insufficient_credits":
            return 402
        case "model_unavailable_or_no_access":
            if exc.provider == "openrouter":
                return exc.status_code if exc.status_code in {403, 404} else 403
            return 502
        case "rate_limited":
            return 429
        case "timeout":
            return 504
        case _:
            return 502


def _zip_run_directory(run_dir: Path) -> Path:
    with tempfile.NamedTemporaryFile(
        prefix=f".{run_dir.name}-",
        suffix=".zip",
        dir=run_dir.parent,
        delete=False,
    ) as temporary_archive:
        archive = Path(temporary_archive.name)
    resolved_run_dir = run_dir.resolve()
    try:
        with zipfile.ZipFile(
            archive,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
        ) as zf:
            for path in sorted(run_dir.rglob("*")):
                if not path.is_file():
                    continue
                resolved_path = path.resolve()
                if not _is_relative_to(resolved_path, resolved_run_dir):
                    continue
                zf.write(path, arcname=path.relative_to(run_dir).as_posix())
    except Exception:
        archive.unlink(missing_ok=True)
        raise
    return archive


def _run_download_name(run_id: str) -> str:
    try:
        return runner.get_run_display_name(run_id)
    except (WorkflowConfigurationError, WorkflowRunNotFoundError):
        return run_id


def _safe_zip_filename(name: str) -> str:
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" ._")
    if not stem:
        stem = "workflow-run"
    return f"{stem[:120]}.zip"


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True
