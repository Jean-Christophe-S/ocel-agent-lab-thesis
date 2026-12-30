import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.llm.providers import MockProvider
from app.main import app
from app.workflow.evidence_observability import EvidenceObservabilityError
from app.workflow.runner import WorkflowRunner
from app.workflow.schemas import WorkflowRunRequest


def test_evidence_overview_is_compact_and_round_details_are_separate(
    tmp_path: Path,
) -> None:
    provider = MockProvider()
    runner = WorkflowRunner(output_root=tmp_path / "runs", llm_provider=provider)
    state = runner.create_run(
        WorkflowRunRequest(
            run_id="evidence-observability",
            manual_process_selection=True,
            enable_evidence=True,
            enable_enhanced_profiling=True,
            enable_adaptive_evidence=True,
        )
    )

    overview = runner.get_evidence_overview(state.run_id)

    assert len(overview.stages) == 1
    stage = overview.stages[0]
    assert stage.stage == "agent_1"
    assert stage.rounds
    assert "statistical_summaries" not in overview.model_dump_json()

    detail = runner.get_evidence_round_detail(
        state.run_id,
        stage.stage,
        stage.rounds[0].round_id,
    )

    assert detail.questions
    assert detail.probes
    assert detail.statistical_summaries
    assert detail.assessments == []
    assert detail.interpretations == []
    assert detail.decisions
    assert detail.provider["calls"] == 0
    assert len(provider.requests) == 0
    serialized = detail.model_dump_json()
    assert "bounded_samples" not in serialized
    assert "raw_probe_results" not in serialized
    assert (detail.resource_usage["queries"] or 0) > 0


def test_evidence_need_snapshot_is_run_owned(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            run_id="evidence-need-snapshot",
            manual_process_selection=True,
            enable_evidence=True,
            enable_enhanced_profiling=True,
        )
    )
    snapshot = (
        tmp_path
        / "runs"
        / state.run_id
        / "evidence"
        / "agent_1"
        / "round_01"
        / "evidence_needs.json"
    )

    assert snapshot.is_file()
    assert json.loads(snapshot.read_text(encoding="utf-8")) == {"needs": []}


def test_legacy_run_has_empty_evidence_overview(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            run_id="legacy-observability",
            manual_process_selection=True,
            enable_evidence=False,
        )
    )

    assert runner.get_evidence_overview(state.run_id).stages == []


def test_unknown_evidence_round_is_rejected(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            run_id="unknown-evidence-round",
            manual_process_selection=True,
            enable_evidence=True,
            enable_enhanced_profiling=True,
        )
    )

    with pytest.raises(EvidenceObservabilityError, match="not available"):
        runner.get_evidence_round_detail(
            state.run_id,
            "agent_1",
            "invented-round-id",
        )


def test_evidence_endpoints_return_overview_then_lazy_detail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            run_id="evidence-api",
            manual_process_selection=True,
            enable_evidence=True,
            enable_enhanced_profiling=True,
        )
    )
    monkeypatch.setattr("app.workflow.router.runner", runner)
    client = TestClient(app)

    overview = client.get(f"/workflow/runs/{state.run_id}/evidence")
    assert overview.status_code == 200
    round_summary = overview.json()["stages"][0]["rounds"][0]

    detail = client.get(
        f"/workflow/runs/{state.run_id}/evidence/agent_1/"
        f"{round_summary['round_id']}"
    )
    assert detail.status_code == 200
    assert detail.json()["statistical_summaries"]
