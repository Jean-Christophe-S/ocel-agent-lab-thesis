"""Linked recovery retains separate stage budgets without resetting the lineage."""

from types import SimpleNamespace

import pytest
from test_recovery_jobs import stopped_run

from app.domain.models import RepairAttempt, RepairHistory
from app.workflow.recovery import _remaining_repair_budgets
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import RecoveryRequest


def _attempt(iteration, stage=None, *, windows_path=False):
    paths = {}
    if stage:
        path = f"repair/{stage}/attempt_{iteration:02d}/input_artifact.json"
        paths["input_artifact"] = path.replace("/", "\\") if windows_path else path
    return RepairAttempt(
        repair_iteration=iteration,
        issue_ids=[f"issue-{iteration}"],
        repair_target="agent3_blueprint",
        changes_made=[],
        success=False,
        attempt_artifact_paths=paths,
    )


@pytest.mark.parametrize(
    ("stages", "expected"),
    [
        (["agent3_blueprint"] * 3, (0, 3)),
        (["post_sql"] * 3, (3, 0)),
        (["agent3_blueprint", "sql_preview", "post_sql"], (1, 2)),
        (["agent3_blueprint", None, "post_sql"], (1, 1)),
        ([None] * 4, (0, 0)),
        (["agent3_blueprint_extra", "post_sql_extra"], (1, 1)),
    ],
)
def test_recovery_charges_only_proven_stage_and_bounds_unknown_legacy(stages, expected):
    parent = SimpleNamespace(
        max_repair_attempts=3,
        max_post_sql_repair_attempts=3,
        repair_history=RepairHistory(
            attempts=[_attempt(i, stage) for i, stage in enumerate(stages, start=1)]
        ),
    )
    assert _remaining_repair_budgets(parent) == expected


def test_windows_stage_paths_are_recognized():
    parent = SimpleNamespace(
        max_repair_attempts=2,
        max_post_sql_repair_attempts=2,
        repair_history=RepairHistory(
            attempts=[_attempt(1, "post_sql", windows_path=True)]
        ),
    )
    assert _remaining_repair_budgets(parent) == (2, 1)


def test_linked_recoveries_preserve_stage_budgets_across_two_generations(
    tmp_path, monkeypatch
):
    runner, parent = stopped_run(tmp_path)
    parent.max_repair_attempts = parent.max_post_sql_repair_attempts = 3
    parent.repair_history = RepairHistory(
        attempts=[_attempt(i, "agent3_blueprint") for i in range(1, 4)]
    )
    parent_path = tmp_path / "runs/parent/workflow_state.json"
    parent.to_json_file(parent_path)
    parent_bytes = parent_path.read_bytes()
    monkeypatch.setattr(
        WorkflowRunner, "_continue_run_safely", lambda self, **kwargs: kwargs["state"]
    )
    child = runner.recover_run("parent", RecoveryRequest(acknowledge_new_attempt=True))
    assert (child.max_repair_attempts, child.max_post_sql_repair_attempts) == (0, 3)
    assert child.repair_history.attempts == []
    assert parent_path.read_bytes() == parent_bytes

    child.status = "failed"
    child.repair_history = RepairHistory(attempts=[_attempt(1, "post_sql")])
    child_path = runner._run_dir(child.run_id) / "workflow_state.json"
    child.to_json_file(child_path)
    child_bytes = child_path.read_bytes()
    grandchild = runner.recover_run(
        child.run_id, RecoveryRequest(acknowledge_new_attempt=True)
    )
    assert grandchild.recovery_depth == 2
    assert (
        grandchild.max_repair_attempts,
        grandchild.max_post_sql_repair_attempts,
    ) == (0, 2)
    assert grandchild.repair_history.attempts == []
    assert child_path.read_bytes() == child_bytes
