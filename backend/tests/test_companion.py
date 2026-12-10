import io
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch
import zipfile

from fastapi.testclient import TestClient

from app.main import app

COMPANION_DIR = Path(__file__).resolve().parents[2] / "companion"
if str(COMPANION_DIR) not in sys.path:
    sys.path.insert(0, str(COMPANION_DIR))

import agent as companion_agent  # noqa: E402


main_client = TestClient(app)
companion_client = TestClient(companion_agent.app)


def test_download_companion_zip():
    res = main_client.get("/api/companion/download")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/zip"

    with zipfile.ZipFile(io.BytesIO(res.content), "r") as zf:
        names = set(zf.namelist())
        assert "own-ai-companion/agent.py" in names
        assert "own-ai-companion/requirements.txt" in names
        assert "own-ai-companion/run_companion.sh" in names
        assert "own-ai-companion/run_companion.bat" in names


def test_companion_local_health():
    with patch.object(companion_agent, "get_installed_models", AsyncMock(return_value=(True, ["qwen2.5:0.5b"]))):
        res = companion_client.get("/local/health")
    assert res.status_code == 200
    data = res.json()
    assert data["ready"] is True
    assert data["ollama_connected"] is True
    assert data["active_model"] == "qwen2.5:0.5b"


def test_companion_install_deletes_previous_model(tmp_path, monkeypatch):
    monkeypatch.setattr(companion_agent, "STATE_FILE", tmp_path / "companion_state.json")
    monkeypatch.setattr(companion_agent, "MODELS_DIR", tmp_path / "models")
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    companion_agent.save_state({"active_model": "old-model:v1", "previous_model": None})

    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.text = "ok"

    mock_http = AsyncMock()
    mock_http.__aenter__.return_value = mock_http
    mock_http.post.return_value = mock_response

    with (
        patch.object(companion_agent, "get_installed_models", AsyncMock(return_value=(True, ["old-model:v1"]))),
        patch.object(companion_agent, "delete_ollama_model", AsyncMock(return_value=True)) as mock_del,
        patch("agent.httpx.AsyncClient", return_value=mock_http),
    ):
        res = companion_client.post("/local/models/install", json={"model_tag": "new-model:v2"})

    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["active_model"] == "new-model:v2"
    assert data["deleted_previous_model"] == "old-model:v1"
    mock_del.assert_awaited_once_with("old-model:v1")
