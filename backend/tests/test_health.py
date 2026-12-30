from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_llm_status_endpoint_returns_sanitized_configuration(
    monkeypatch,
) -> None:
    secret = "do-not-return-this-secret"
    monkeypatch.setenv("XAI_API_KEY", secret)
    monkeypatch.setenv(
        "XAI_BASE_URL",
        "https://username:password@api.x.ai/v1/?token=also-secret#fragment",
    )
    response = client.get("/llm/status")

    assert response.status_code == 200
    payload = response.json()
    assert payload["agent_1"]["mode"] in {"mock", "llm"}
    assert payload["agent_3"]["mode"] in {"deterministic", "mock", "llm"}
    assert payload["xai_api_key_present"] is True
    assert payload["default_model"] == "grok-4.6"
    assert payload["available_models"] == ["grok-4.6", "grok-4.5", "grok-4.3"]
    assert payload["agent_1"]["model"] == "grok-4.6"
    assert payload["agent_3"]["model"] == "grok-4.6"
    assert payload["xai_base_url"] == "https://api.x.ai/v1"
    assert payload["env_file"] == ".env"
    assert payload["env_restart_required"] is True
    serialized = str(payload).lower()
    assert secret not in serialized
    assert "password" not in serialized
    assert "also-secret" not in serialized


def test_llm_status_reports_missing_key_without_failing(monkeypatch) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)

    response = client.get("/llm/status")

    assert response.status_code == 200
    assert response.json()["xai_api_key_present"] is False
