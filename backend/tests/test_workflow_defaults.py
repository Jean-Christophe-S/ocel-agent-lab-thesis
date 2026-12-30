import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import load_config
from app.domain.models import WorkflowRunMetadata, WorkflowRunState
from app.main import app
from app.workflow.schemas import WorkflowDefaultsResponse, WorkflowRunRequest


def test_workflow_defaults_endpoint_returns_sanitized_config() -> None:
    response = TestClient(app).get("/workflow/defaults")

    assert response.status_code == 200
    payload = response.json()
    config = load_config()

    assert payload["dataset_id"] == "mock_order_to_cash"
    assert payload["manual_process_selection"] is config.workflow.human_in_the_loop
    assert payload["agent_1"] == {
        "mode": config.agents.agent_1.mode,
        "provider": config.agents.agent_1.provider,
        "model": config.agents.agent_1.model,
        "temperature": config.agents.agent_1.temperature,
        "max_tokens": config.agents.agent_1.max_tokens,
    }
    assert payload["agent_3"] == {
        "mode": config.agents.agent_3.mode,
        "provider": config.agents.agent_3.provider,
        "model": config.agents.agent_3.model,
        "temperature": config.agents.agent_3.temperature,
        "max_tokens": config.agents.agent_3.max_tokens,
    }
    obsolete_agent4_option = "agent" + "_4" + "_mode"
    assert obsolete_agent4_option not in payload
    assert obsolete_agent4_option not in WorkflowRunRequest.model_fields
    assert obsolete_agent4_option not in WorkflowDefaultsResponse.model_fields
    assert obsolete_agent4_option not in WorkflowRunMetadata.model_fields
    assert obsolete_agent4_option not in WorkflowRunState.model_fields
    assert not hasattr(config.workflow, obsolete_agent4_option)
    assert payload["enable_repair"] is config.workflow.enable_repair
    assert payload["max_repair_attempts"] == config.workflow.max_repair_attempts
    assert payload["enable_candidate_repair"] is config.workflow.enable_candidate_repair
    assert payload["max_candidate_repair_attempts"] == (
        config.workflow.max_candidate_repair_attempts
    )
    assert payload["candidate_repair_strategy"] == (
        config.workflow.candidate_repair_strategy
    )
    assert payload["blueprint_repair_strategy"] == (
        config.workflow.blueprint_repair_strategy
    )
    assert (
        payload["enable_post_sql_repair"]
        is config.workflow.enable_post_sql_repair
    )
    assert payload["max_post_sql_repair_attempts"] == (
        config.workflow.max_post_sql_repair_attempts
    )
    assert payload["materialized_fanout_ratio_threshold"] == (
        config.workflow.materialized_fanout_ratio_threshold
    )
    assert payload["enable_sql_preview"] is config.evidence.sql_preview_enabled
    assert payload["max_repair_iterations"] == config.workflow.max_repair_iterations
    assert payload["sample_limit"] == 5
    assert payload["sample_limit_min"] == 0
    assert payload["sample_limit_max"] == 25
    assert payload["max_repair_attempts_min"] == 0
    assert payload["max_repair_attempts_max"] == 10

    serialized = str(payload).lower()
    assert "api_key" not in serialized
    assert "secret" not in serialized
    assert "password" not in serialized


def test_workflow_defaults_response_validates_independent_limits() -> None:
    payload = TestClient(app).get("/workflow/defaults").json()
    payload["max_repair_attempts"] = 2
    payload["max_repair_iterations"] = 9

    defaults = WorkflowDefaultsResponse.model_validate(payload)

    assert defaults.max_repair_attempts == 2
    assert defaults.max_repair_iterations == 9

    payload["max_repair_attempts"] = 11
    with pytest.raises(ValidationError):
        WorkflowDefaultsResponse.model_validate(payload)

    payload["max_repair_attempts"] = 2
    payload["sample_limit"] = 26
    with pytest.raises(ValidationError):
        WorkflowDefaultsResponse.model_validate(payload)
