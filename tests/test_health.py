import pytest
from fastapi.testclient import TestClient

from app.config import ConfigError
from app.main import create_app
from app.settings import Settings


def test_health(settings_memory):
    app = create_app(settings_memory)
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["store"] == "memory"
    assert body["version"] == "0.1.0"
    assert body["clinic"] == "Dero Skin Clinic"


def test_health_ready_memory(settings_memory):
    app = create_app(settings_memory)
    with TestClient(app) as client:
        response = client.get("/health/ready")

    assert response.status_code == 200
    assert response.json() == {"ready": True}


def test_google_missing_creds_raises_config_error(tmp_path):
    settings = Settings(
        booking_store="google",
        google_sheet_id="",
        google_service_account_file=tmp_path / "missing_service_account.json",
        sarvam_api_key="test-sarvam-key",
        groq_api_key="test-groq-key",
    )

    with pytest.raises(ConfigError):
        create_app(settings)
