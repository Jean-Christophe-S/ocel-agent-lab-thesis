"""Re-entered repair stages must tolerate a smaller remaining lineage budget."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from app.domain.models import WorkflowProgress, WorkflowStageProgress
from app.workflow.progress import activate_stage, fail_active_stage


def _state():
    now = datetime.now(UTC)
    return SimpleNamespace(
        current_step="blueprint_validation",
        status="running",
        updated_at=now,
        progress=WorkflowProgress(
            workflow_status="running",
            current_stage_id="blueprint_validation",
            started_at=now - timedelta(seconds=10),
            updated_at=now,
            stages=[
                WorkflowStageProgress(
                    stage_id="blueprint_validation",
                    title="Blueprint validation",
                    status="running",
                    started_at=now - timedelta(seconds=5),
                ),
                WorkflowStageProgress(
                    stage_id="blueprint_repair",
                    title="Blueprint repair",
                    status="completed",
                    attempt=2,
                    max_attempts=3,
                    started_at=now - timedelta(seconds=9),
                    finished_at=now - timedelta(seconds=8),
                ),
            ],
        ),
    )


def test_reentered_repair_restarts_local_counter_with_remaining_lineage_budget():
    state = _state()
    previous = state.progress
    activate_stage(state, "blueprint_repair", max_attempts=1)
    stages = {stage.stage_id: stage for stage in state.progress.stages}
    assert state.progress.current_stage_id == "blueprint_repair"
    assert stages["blueprint_validation"].status == "completed"
    assert stages["blueprint_repair"].status == "running"
    assert stages["blueprint_repair"].attempt is None
    assert stages["blueprint_repair"].max_attempts == 1
    assert previous.stages[1].attempt == 2
    fail_active_stage(state, description="Preserve any later original failure")
    assert state.status == "failed"
    assert state.progress.current_stage_id == "blueprint_repair"


def test_invalid_transition_does_not_poison_current_progress_or_failure_handling():
    state = _state()
    previous = state.progress.model_dump(mode="json")
    with pytest.raises(ValueError, match="attempt must not exceed max_attempts"):
        activate_stage(state, "blueprint_repair", attempt=2, max_attempts=1)
    assert state.progress.model_dump(mode="json") == previous
    assert state.status == "running"
    assert state.current_step == "blueprint_validation"
    fail_active_stage(state, description="Original validation failure")
    assert state.status == "failed"
    assert state.progress.current_stage_id == "blueprint_validation"


def test_active_repair_keeps_its_current_local_attempt_counter():
    state = _state()
    activate_stage(state, "blueprint_repair", attempt=1, max_attempts=2)
    activate_stage(state, "blueprint_repair", max_attempts=2)
    assert state.progress.stages[1].attempt == 1


def test_counter_and_ceiling_are_validated_together_when_reentering():
    state = _state()
    activate_stage(state, "blueprint_repair", attempt=4, max_attempts=4)
    assert state.progress.stages[1].attempt == 4
    assert state.progress.stages[1].max_attempts == 4
