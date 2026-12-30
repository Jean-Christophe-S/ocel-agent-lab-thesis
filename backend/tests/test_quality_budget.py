import json

import pytest
from experiments.evaluation.run_budget import RunBudget


def test_budget_retains_every_failed_and_interrupted_attempt(tmp_path):
    path = tmp_path / "ledger.json"
    ledger = RunBudget(path, limit=2)
    assert ledger.reserve({"run_id": "one"}) == 1
    ledger.finish("one", {"status": "failed"})
    assert ledger.reserve({"run_id": "two"}) == 2
    with pytest.raises(RuntimeError, match="Hard run limit"):
        RunBudget(path).reserve({"run_id": "three"})
    attempts = json.loads(path.read_text())["attempts"]
    assert [row["status"] for row in attempts] == ["failed", "started"]


def test_budget_rejects_concurrent_writer_and_cannot_exceed_thirty(tmp_path):
    ledger = RunBudget(tmp_path / "ledger.json")
    with ledger._locked():
        with pytest.raises(RuntimeError, match="locked"):
            ledger.reserve({"run_id": "blocked"})
    assert not ledger.path.exists()
    with pytest.raises(ValueError, match="hard E2E"):
        RunBudget(ledger.path, 31)


def test_valid_export_and_lossless_import_are_reported_separately(tmp_path):
    from experiments.evaluation.quality_metrics import inspect_state

    from app.workflow.runner import WorkflowRunner
    from app.workflow.schemas import WorkflowRunRequest

    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(WorkflowRunRequest(manual_process_selection=False))
    result = inspect_state(state, tmp_path / "runs" / state.run_id)
    assert result["automatic_valid"]
    assert result["export"]["stored_valid"]
    assert result["export"]["constraints_satisfied"] == 24
    assert "lossless_import" in result["export"]
