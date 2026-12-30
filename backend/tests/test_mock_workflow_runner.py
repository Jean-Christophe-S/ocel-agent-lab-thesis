import json
import zipfile
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.domain.models import WorkflowRunState
from app.main import app
from app.workflow import router as workflow_router
from app.workflow.runner import (
    WorkflowConfigurationError,
    WorkflowRunner,
    WorkflowRunNotFoundError,
    WorkflowSelectionConflictError,
)
from app.workflow.schemas import WorkflowRunRequest

EXPECTED_ARTIFACTS = {
    "config.yaml",
    "metadata.json",
    "schema_context.json",
    "schema_evidence_catalog.json",
    "source_reference_o2o_audit.json",
    "source_cohort_audit.json",
    "o2o_candidate_inventory.json",
    "process_candidates.json",
    "candidate_coverage_report.json",
    "blueprint_coverage_report.json",
    "process_selection.json",
    "original_extraction_blueprint.json",
    "repaired_extraction_blueprint.json",
    "final_extraction_blueprint.json",
    "extraction_blueprint.json",
    "sql_generation_result.json",
    "sql_execution_results.json",
    "materialized_rows.sqlite",
    "validation_report.json",
    "ocel_quality_report.json",
    "semantic_uncertainties.json",
    "semantic_uncertainties.txt",
    "repair_history.json",
    "workflow_state.json",
    "traces",
    "prompts",
    "repair",
    "ocel",
}


def test_create_workflow_run(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            run_id="create-run",
        )
    )

    assert state.run_id == "create-run"
    assert state.dataset_id == "mock_order_to_cash"
    assert state.status == "completed"
    assert state.schema_context is not None
    assert state.process_candidates is not None
    assert state.extraction_blueprint is not None
    assert state.sql_generation_result is not None
    assert state.validation_report is not None
    assert state.sql_execution_results


def test_automatic_process_selection_uses_highest_confidence_candidate(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            run_id="automatic-run",
        )
    )

    assert state.process_selection is not None
    assert state.process_selection.selection_mode == "automatic"
    assert state.process_selection.selected_process_name == "Order-to-Cash"
    assert state.manual_process_selection_consumed is False


def test_manual_process_selection_run_pauses_after_agent_1(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            manual_process_selection=True,
            run_id="manual-run",
        )
    )

    assert state.status == "waiting_for_process_selection"
    assert state.current_step == "waiting_for_process_selection"
    assert state.manual_process_selection is True
    assert state.manual_process_selection_consumed is False
    assert state.process_candidates is not None
    assert state.process_selection is None
    assert state.extraction_blueprint is None
    assert state.sql_generation_result is None
    assert state.validation_report is None
    assert [trace.agent_name for trace in state.agent_traces] == [
        "agent_1_candidate_processes"
    ]


def test_select_process_continues_paused_run(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    paused = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=True,
            run_id="human-run",
        )
    )

    state = runner.select_process(paused.run_id, "Payment Collection")

    assert state.status == "completed"
    assert state.process_selection is not None
    assert state.process_selection.selection_mode == "human"
    assert state.process_selection.selected_process_name == "Payment Collection"
    assert state.manual_process_selection_consumed is True
    assert state.extraction_blueprint is not None
    assert state.extraction_blueprint.target_process == "Payment Collection"
    assert state.sql_generation_result is not None
    assert state.sql_generation_result.mode == "deterministic"
    assert state.ocel_quality_report is not None

    run_dir = tmp_path / "runs" / paused.run_id
    assert (run_dir / "process_selection.json").exists()
    assert (run_dir / "ocel" / "ocel.json").exists()
    assert (run_dir / "ocel" / "ocel2.sqlite").exists()
    assert (run_dir / "ocel_quality_report.json").exists()

    reloaded = runner.get_run(paused.run_id)
    assert reloaded.status == "completed"
    assert reloaded.current_step == "completed"
    assert reloaded.process_selection == state.process_selection
    assert reloaded.manual_process_selection_consumed is True


def test_manual_selection_is_persisted_before_downstream_resume(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    paused = runner.create_run(
        WorkflowRunRequest(human_in_the_loop=True, run_id="selection-checkpoint")
    )
    original_continue = runner._continue_run_after_process_selection

    def assert_checkpoint_then_continue(*args, **kwargs):
        checkpoint = runner.get_run(paused.run_id)
        assert checkpoint.status == "running"
        assert checkpoint.current_step == "candidate_coverage_validation"
        assert checkpoint.manual_process_selection_consumed is True
        assert checkpoint.process_selection is not None
        assert checkpoint.process_selection.selected_process_name == "Order-to-Cash"
        assert checkpoint.extraction_blueprint is None
        assert checkpoint.sql_generation_result is None
        assert (
            tmp_path
            / "runs"
            / paused.run_id
            / "process_selection.json"
        ).exists()
        return original_continue(*args, **kwargs)

    monkeypatch.setattr(
        runner,
        "_continue_run_after_process_selection",
        assert_checkpoint_then_continue,
    )

    completed = runner.select_process(paused.run_id, "Order-to-Cash")

    assert completed.status == "completed"


def test_duplicate_manual_selection_is_idempotent_and_does_not_rerun_agents(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    paused = runner.create_run(
        WorkflowRunRequest(human_in_the_loop=True, run_id="duplicate-selection")
    )

    completed = runner.select_process(paused.run_id, "Order-to-Cash")
    duplicate = runner.select_process(paused.run_id, "Order-to-Cash")

    assert duplicate.run_id == completed.run_id
    assert duplicate.status == completed.status
    assert duplicate.process_selection == completed.process_selection
    assert all(
        not result.materialized_rows
        for result in duplicate.sql_execution_results
    )
    trace_names = [trace.agent_name for trace in duplicate.agent_traces]
    assert trace_names.count("agent_2_process_selection") == 1
    assert trace_names.count("agent_3_blueprint") == 1
    assert trace_names.count("agent_4_sql_generation") == 1

    with pytest.raises(
        WorkflowSelectionConflictError,
        match="already been consumed",
    ):
        runner.select_process(paused.run_id, "Shipment Handling")


def test_create_run_rejects_preselected_process_name(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    with pytest.raises(WorkflowConfigurationError, match="cannot be provided"):
        runner.create_run(
            WorkflowRunRequest(
                human_in_the_loop=True,
                selected_process_name="Payment Collection",
                run_id="preselected-run",
            )
        )


def test_select_process_rejects_invalid_candidate_from_same_run(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(human_in_the_loop=True, run_id="invalid-selection-run")
    )

    with pytest.raises(WorkflowConfigurationError, match="Available candidates"):
        runner.select_process(state.run_id, "Not A Candidate")


def test_select_process_rejects_non_waiting_run(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(human_in_the_loop=False, run_id="automatic-done-run")
    )

    with pytest.raises(WorkflowSelectionConflictError, match="not waiting"):
        runner.select_process(state.run_id, "Order-to-Cash")


def test_select_process_rejects_unknown_run_id(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    with pytest.raises(WorkflowRunNotFoundError, match="Workflow run not found"):
        runner.select_process("missing-run", "Order-to-Cash")


def test_paused_run_artifacts_do_not_include_downstream_outputs(
    tmp_path: Path,
) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    runner.create_run(
        WorkflowRunRequest(human_in_the_loop=True, run_id="paused-artifacts-run")
    )

    run_dir = tmp_path / "runs" / "paused-artifacts-run"

    assert (run_dir / "schema_context.json").exists()
    assert (run_dir / "process_candidates.json").exists()
    assert (run_dir / "candidate_coverage_report.json").exists()
    assert (run_dir / "workflow_state.json").exists()
    assert (run_dir / "traces" / "agent_1_candidate_processes.json").exists()
    assert not (run_dir / "process_selection.json").exists()
    assert not (run_dir / "extraction_blueprint.json").exists()
    assert not (run_dir / "sql_generation_result.json").exists()
    assert not (run_dir / "validation_report.json").exists()


def test_saved_artifacts_exist(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            run_id="artifact-run",
        )
    )

    run_dir = tmp_path / "runs" / "artifact-run"
    assert {path.name for path in run_dir.iterdir()} == EXPECTED_ARTIFACTS


def test_workflow_state_serialization(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            run_id="serialization-run",
        )
    )

    loaded = WorkflowRunState.from_json_file(
        tmp_path / "runs" / "serialization-run" / "workflow_state.json"
    )

    assert loaded == runner.get_run("serialization-run")
    assert all(not result.materialized_rows for result in loaded.sql_execution_results)
    assert all(
        result.materialized_rows_reference is not None
        for result in loaded.sql_execution_results
    )
    hydrated = runner.get_run(
        "serialization-run",
        hydrate_materialized_rows=True,
    )
    assert [result.materialized_rows for result in hydrated.sql_execution_results] == [
        result.materialized_rows for result in state.sql_execution_results
    ]


def test_mock_validation_has_expected_intermediate_tables(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")

    state = runner.create_run(
        WorkflowRunRequest(
            human_in_the_loop=False,
            run_id="validation-run",
        )
    )

    assert state.sql_generation_result is not None
    assert {
        table.name for table in state.sql_generation_result.intermediate_tables
    } == {
        "events",
        "objects",
        "event_object_relations",
        "object_object_relations",
        "event_attributes",
        "object_attributes",
    }
    events = next(
        table
        for table in state.sql_generation_result.intermediate_tables
        if table.name == "events"
    )
    objects = next(
        table
        for table in state.sql_generation_result.intermediate_tables
        if table.name == "objects"
    )
    assert {"activity", "timestamp"}.issubset(events.columns)
    assert {"object_id", "object_type"}.issubset(objects.columns)
    assert state.validation_report is not None
    assert state.sql_execution_results
    assert state.validation_report.has_blocking_issues is False


def test_workflow_api_create_get_and_list_runs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    test_runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    create_response = client.post(
        "/workflow/runs",
        json={
            "agent_1_mode": "mock",
            "agent_3_mode": "mock",
            "human_in_the_loop": False,
            "run_id": "api-run",
        },
    )
    assert create_response.status_code == 200
    assert create_response.json()["process_selection"]["selection_mode"] == "automatic"
    assert create_response.json()["config"]["agent_1"]["mode"] == "mock"
    assert create_response.json()["config"]["agent_3"]["mode"] == "mock"
    agent_3_trace = next(
        trace
        for trace in create_response.json()["agent_traces"]
        if trace["agent_name"] == "agent_3_blueprint"
    )
    assert agent_3_trace["execution_mode"] == "mock"

    get_response = client.get("/workflow/runs/api-run")
    assert get_response.status_code == 200
    assert get_response.json()["run_id"] == "api-run"

    list_response = client.get("/workflow/runs")
    assert list_response.status_code == 200
    assert list_response.json()[0]["run_id"] == "api-run"


def test_workflow_api_lists_and_loads_legacy_blueprint_runs(
    tmp_path: Path,
    monkeypatch,
) -> None:
    test_runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)
    state = WorkflowRunState(
        run_id="legacy-run",
        dataset_id="mock_order_to_cash",
        config={},
        current_step="completed",
        status="completed",
    )
    payload = json.loads(state.to_json())
    legacy_agent_4_field = "agent_4_mode"
    payload[legacy_agent_4_field] = "deterministic"
    payload["sql_generation_result"] = {
        "mode": "llm",
        "generated_sql_statements": [],
        "intermediate_tables": [],
        "assumptions": [],
        "warnings": [],
    }
    payload["extraction_blueprint"] = {
        "target_process": "Order fulfillment",
        "object_types": [
            {
                "name": "Order",
                "source_tables": ["orders"],
                "id_columns": ["orders.order_id"],
            }
        ],
        "event_types": [
            {"name": "Order Created", "source_tables": ["orders"]}
        ],
        "timestamp_mappings": [
            {
                "event_type": "Order Created",
                "source_table": "orders",
                "source_column": "created_at",
            }
        ],
        "event_to_object_relations": [
            {
                "event_type": "Order Created",
                "object_type": "Order",
                "relation_type": "creates",
                "source_columns": ["orders.order_id"],
            }
        ],
        "object_to_object_relations": [],
        "attribute_mappings": [],
        "join_paths": [],
        "assumptions": [],
        "uncertainties": [],
    }
    run_dir = tmp_path / "runs" / "legacy-run"
    run_dir.mkdir(parents=True)
    (run_dir / "workflow_state.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )

    list_response = client.get("/workflow/runs")
    get_response = client.get("/workflow/runs/legacy-run")

    assert list_response.status_code == 200
    assert list_response.json()[0]["run_id"] == "legacy-run"
    assert get_response.status_code == 200
    assert legacy_agent_4_field not in get_response.json()
    assert get_response.json()["sql_generation_result"]["mode"] == "deterministic"
    assert get_response.json()["extraction_blueprint"]["object_mappings"][0][
        "object_type"
    ] == "Order"
    persisted_payload = json.loads(
        (run_dir / "workflow_state.json").read_text(encoding="utf-8")
    )
    assert persisted_payload[legacy_agent_4_field] == "deterministic"
    assert persisted_payload["sql_generation_result"]["mode"] == "llm"


def test_workflow_api_select_process_continues_paused_run(
    tmp_path: Path,
    monkeypatch,
) -> None:
    test_runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    create_response = client.post(
        "/workflow/runs",
        json={"human_in_the_loop": True, "run_id": "api-paused-run"},
    )
    assert create_response.status_code == 200
    assert create_response.json()["status"] == "waiting_for_process_selection"

    continue_response = client.post(
        "/workflow/runs/api-paused-run/select-process",
        json={"selected_process_name": "Shipment Handling"},
    )

    assert continue_response.status_code == 200
    payload = continue_response.json()
    assert payload["status"] == "completed"
    assert payload["process_selection"]["selection_mode"] == "human"
    assert payload["process_selection"]["selected_process_name"] == "Shipment Handling"

    duplicate_response = client.post(
        "/workflow/runs/api-paused-run/select-process",
        json={"selected_process_name": "Shipment Handling"},
    )
    conflict_response = client.post(
        "/workflow/runs/api-paused-run/select-process",
        json={"selected_process_name": "Order-to-Cash"},
    )

    assert duplicate_response.status_code == 200
    assert duplicate_response.json()["status"] == "completed"
    assert conflict_response.status_code == 409
    assert "already been consumed" in conflict_response.json()["detail"]


def test_workflow_api_select_process_rejects_invalid_candidate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    test_runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    client.post(
        "/workflow/runs",
        json={"human_in_the_loop": True, "run_id": "api-invalid-run"},
    )
    response = client.post(
        "/workflow/runs/api-invalid-run/select-process",
        json={"selected_process_name": "Not A Candidate"},
    )

    assert response.status_code == 400
    assert "Available candidates" in response.json()["detail"]


def test_workflow_api_select_process_rejects_unknown_run(
    tmp_path: Path,
    monkeypatch,
) -> None:
    test_runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    response = client.post(
        "/workflow/runs/missing-run/select-process",
        json={"selected_process_name": "Order-to-Cash"},
    )

    assert response.status_code == 404
    assert "Workflow run not found" in response.json()["detail"]


def test_workflow_api_select_process_rejects_non_waiting_run(
    tmp_path: Path,
    monkeypatch,
) -> None:
    test_runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    client.post(
        "/workflow/runs",
        json={"human_in_the_loop": False, "run_id": "api-completed-run"},
    )
    response = client.post(
        "/workflow/runs/api-completed-run/select-process",
        json={"selected_process_name": "Order-to-Cash"},
    )

    assert response.status_code == 409
    assert "not waiting" in response.json()["detail"]


def test_workflow_api_renames_run(tmp_path: Path, monkeypatch) -> None:
    test_runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    client.post(
        "/workflow/runs",
        json={"human_in_the_loop": False, "run_id": "rename-run"},
    )

    response = client.patch(
        "/workflow/runs/rename-run",
        json={"display_name": "Readable thesis run"},
    )

    assert response.status_code == 200
    assert response.json()["display_name"] == "Readable thesis run"
    assert test_runner.get_run("rename-run").display_name == "Readable thesis run"
    assert test_runner.list_runs()[0].display_name == "Readable thesis run"


def test_workflow_api_deletes_run(tmp_path: Path, monkeypatch) -> None:
    test_runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    client.post(
        "/workflow/runs",
        json={"human_in_the_loop": False, "run_id": "delete-run"},
    )
    run_dir = tmp_path / "runs" / "delete-run"
    assert run_dir.exists()

    response = client.delete("/workflow/runs/delete-run")

    assert response.status_code == 200
    assert response.json() == {
        "run_id": "delete-run",
        "deleted": True,
        "message": "Workflow run deleted: delete-run",
    }
    assert not run_dir.exists()


def test_workflow_api_delete_unknown_run_returns_404(
    tmp_path: Path,
    monkeypatch,
) -> None:
    test_runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    response = client.delete("/workflow/runs/missing-run")

    assert response.status_code == 404
    assert "Workflow run not found" in response.json()["detail"]


def test_workflow_api_download_unknown_run_returns_404(
    tmp_path: Path,
    monkeypatch,
) -> None:
    test_runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    response = client.get("/workflow/runs/missing-run/download")

    assert response.status_code == 404
    assert "output folder not found" in response.json()["detail"]


def test_workflow_api_downloads_run_output_zip(
    tmp_path: Path,
    monkeypatch,
) -> None:
    test_runner = WorkflowRunner(output_root=tmp_path / "runs")
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    create_response = client.post(
        "/workflow/runs",
        json={"human_in_the_loop": False, "run_id": "download-run"},
    )
    assert create_response.status_code == 200
    rename_response = client.patch(
        "/workflow/runs/download-run",
        json={"display_name": "Readable/Run: One"},
    )
    assert rename_response.status_code == 200

    run_dir = tmp_path / "runs" / "download-run"
    nested_file = run_dir / "custom" / "nested.txt"
    nested_file.parent.mkdir()
    nested_file.write_text("nested artifact", encoding="utf-8")
    outside_file = tmp_path / "runs" / "outside.txt"
    outside_file.write_text("outside artifact", encoding="utf-8")

    response = client.get("/workflow/runs/download-run/download")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert (
        response.headers["content-disposition"]
        == 'attachment; filename="Readable_Run_ One.zip"'
    )

    with zipfile.ZipFile(BytesIO(response.content)) as zf:
        names = set(zf.namelist())
        assert "workflow_state.json" in names
        assert "metadata.json" in names
        assert "semantic_uncertainties.json" in names
        assert "semantic_uncertainties.txt" in names
        assert "custom/nested.txt" in names
        assert "outside.txt" not in names
        assert "../outside.txt" not in names
        assert zf.read("custom/nested.txt").decode("utf-8") == "nested artifact"


def test_workflow_delete_path_traversal_is_not_possible(tmp_path: Path) -> None:
    runner = WorkflowRunner(output_root=tmp_path / "runs")
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "workflow_state.json"
    outside_file.write_text("{}", encoding="utf-8")

    try:
        runner.delete_run("../outside")
    except WorkflowConfigurationError as exc:
        assert "inside the configured runs directory" in str(exc)
    else:
        raise AssertionError("Expected path traversal delete to be rejected")

    assert outside_dir.exists()
    assert outside_file.exists()


def test_workflow_api_provider_error_returns_structured_502_and_trace(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_path = _write_agent_1_llm_config(tmp_path)
    monkeypatch.setenv("XAI_API_KEY", "test-key")

    def raise_model_404(http_request: object, timeout: int) -> None:
        import json
        from io import BytesIO
        from urllib import error

        body = json.dumps(
            {
                "code": "Some requested entity was not found",
                "error": (
                    "The model grok-4.3 does not exist or your team "
                    "e5654d7c-29df-4ace-a50d-0209d3bdd6e9 does not have "
                    "access to it. Authorization Bearer xai-secret should redact."
                ),
            }
        ).encode("utf-8")
        raise error.HTTPError(
            http_request.full_url,
            404,
            "Not Found",
            hdrs=None,
            fp=BytesIO(body),
        )

    monkeypatch.setattr("app.llm.providers.request.urlopen", raise_model_404)
    test_runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    response = client.post(
        "/workflow/runs",
        json={"human_in_the_loop": False, "run_id": "api-provider-404-run"},
    )

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert detail["type"] == "llm_provider_error"
    assert detail["provider"] == "xai"
    assert detail["model"] == "grok-4.3"
    assert detail["status_code"] == 404
    assert detail["category"] == "model_unavailable_or_no_access"
    assert detail["retryable"] is False
    assert "model is unavailable" in detail["user_message"]
    assert "e5654d7c" not in str(detail)
    assert "xai-secret" not in str(detail)

    state = WorkflowRunState.from_json_file(
        tmp_path / "runs" / "api-provider-404-run" / "workflow_state.json"
    )
    assert state.status == "failed"
    assert state.failure_reason == detail["user_message"]
    assert state.schema_context is not None
    assert state.process_candidates is None
    assert state.agent_traces[0].provider_error is not None
    assert state.agent_traces[0].provider_error["category"] == (
        "model_unavailable_or_no_access"
    )
    assert "xai-secret" not in state.agent_traces[0].to_json()


def test_workflow_api_missing_xai_key_in_llm_mode_returns_clear_400(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_path = _write_agent_1_llm_config(tmp_path)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    test_runner = WorkflowRunner(
        output_root=tmp_path / "runs",
        config_path=config_path,
    )
    monkeypatch.setattr(workflow_router, "runner", test_runner)
    client = TestClient(app)

    response = client.post(
        "/workflow/runs",
        json={"human_in_the_loop": False, "run_id": "api-missing-key-run"},
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["type"] == "llm_provider_error"
    assert detail["category"] == "missing_api_key"
    assert detail["provider"] == "xai"
    assert detail["retryable"] is False
    assert "XAI_API_KEY" in detail["user_message"]


def _write_agent_1_llm_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "default.yaml"
    config_path.write_text(
        """
llm:
  default_provider: xai
  default_model: grok-4.3
  temperature: 0.0
  max_tokens: 4000
agents:
  agent_1:
    mode: llm
    provider: xai
    model: grok-4.3
    temperature: 0.0
    max_tokens: 4000
workflow:
  human_in_the_loop: false
  max_repair_iterations: 3
""".strip()
        + "\n",
        encoding="utf-8",
    )
    return config_path
