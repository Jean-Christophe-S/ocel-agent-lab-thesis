"""Apply with the pending runtime patch; no provider calls are made."""

from pathlib import Path

from test_candidate_repair import (
    _timestamp_issue,
    _transport_scheduled_plan,
    _venue_runner_with_omitted_event,
    _weak_venue_candidate,
)

from app.domain.models import SchemaContext, SchemaEvidenceCatalog, WorkflowRunState
from app.llm.providers import MockProvider
from app.workflow.repair_pair_context import persist_repair_pair_context
from app.workflow.schemas import WorkflowRunRequest


def test_boundary_catalog_roundtrips_without_rebuilding_or_overwriting(tmp_path):
    catalog = SchemaEvidenceCatalog(max_candidates_per_table_pair=1)
    state = WorkflowRunState(
        run_id="boundary-catalog",
        dataset_id="mock_order_to_cash",
        config={},
        current_step="blueprint_repair",
        status="running",
        schema_context=SchemaContext(tables=[]),
        schema_evidence_catalog=catalog,
    )
    path = persist_repair_pair_context(state, tmp_path / "attempt_01")
    snapshot = WorkflowRunState.from_json_file(path)
    assert snapshot.schema_evidence_catalog == catalog
    assert snapshot.schema_evidence_catalog.max_candidates_per_table_pair == 1
    original = path.read_bytes()
    state.schema_evidence_catalog = SchemaEvidenceCatalog(
        max_candidates_per_table_pair=3
    )
    persist_repair_pair_context(state, tmp_path / "attempt_01")
    assert path.read_bytes() == original


def test_candidate_repair_syncs_actual_scope_before_a3_and_boundary_capture(
    tmp_path: Path, monkeypatch
):
    original = _weak_venue_candidate()
    plan = _transport_scheduled_plan(original, _timestamp_issue(original))
    provider = MockProvider(response=plan.to_json(), model="mock-paired-context")
    runner, capture = _venue_runner_with_omitted_event(tmp_path, provider)
    observed = {}
    original_continue = runner._continue_run_after_process_selection
    original_a3 = capture.run

    def continue_run(state, *args, **kwargs):
        observed["state"] = state
        return original_continue(state, *args, **kwargs)

    def run_a3(schema_context, process_selection):
        # A3 receives a repaired local variable. The persisted state and every
        # subsequent context snapshot must already refer to that same scope.
        state = observed["state"]
        assert (
            "Transport Scheduled"
            in process_selection.selected_candidate.possible_event_types
        )
        assert state.process_selection == process_selection
        path = persist_repair_pair_context(state, tmp_path / "a3_boundary")
        saved = WorkflowRunState.from_json_file(path)
        assert saved.process_selection == process_selection
        assert saved.schema_evidence_catalog == state.schema_evidence_catalog
        return original_a3(schema_context, process_selection)

    monkeypatch.setattr(runner, "_continue_run_after_process_selection", continue_run)
    monkeypatch.setattr(capture, "run", run_a3)
    state = runner.create_run(
        WorkflowRunRequest(
            dataset_id="venue_operations_relational",
            human_in_the_loop=False,
            enable_candidate_repair=True,
            max_candidate_repair_attempts=1,
            run_id="paired-repaired-selection",
        )
    )
    assert state.status == "completed", state.failure_reason
    assert len(provider.requests) == 1  # MockProvider only, no API call.
    assert (tmp_path / "a3_boundary" / "context_state.json").is_file()
