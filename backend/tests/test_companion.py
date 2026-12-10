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
    assert res.headers.get("access-control-allow-private-network") == "true"
    data = res.json()
    assert data["ready"] is True
    assert data["ollama_connected"] is True
    assert data["active_model"] == "qwen2.5:0.5b"


def test_ensure_ollama_started_skips_popen_when_already_running():
    mock_res = AsyncMock()
    mock_res.status_code = 200
    with (
        patch("agent.httpx.get", return_value=mock_res),
        patch("agent.subprocess.Popen") as mock_popen,
    ):
        assert companion_agent.ensure_ollama_started() is True
    mock_popen.assert_not_called()


def test_companion_local_chat_503_when_ollama_offline():
    with patch.object(companion_agent, "get_installed_models", AsyncMock(return_value=(False, []))):
        res = companion_client.post("/local/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert res.status_code == 503


def test_companion_local_chat_success():
    class FakeResp:
        status_code = 200
        text = "ok"

        def json(self):
            return {"model": "qwen2.5:0.5b", "message": {"content": "Hello from laptop!"}}

    mock_http = AsyncMock()
    mock_http.__aenter__.return_value = mock_http
    mock_http.post.return_value = FakeResp()

    with (
        patch.object(companion_agent, "get_installed_models", AsyncMock(return_value=(True, ["qwen2.5:0.5b"]))),
        patch("agent.httpx.AsyncClient", return_value=mock_http),
    ):
        res = companion_client.post("/local/chat", json={"model": "qwen2.5:0.5b", "messages": [{"role": "user", "content": "hi"}]})

    assert res.status_code == 200
    data = res.json()
    assert data["response"] == "Hello from laptop!"
    assert data["provider"] == "local"
    assert data["model"] == "qwen2.5:0.5b"


def test_delete_ollama_model_cleans_gguf_and_modelfile(tmp_path, monkeypatch):
    monkeypatch.setattr(companion_agent, "MODELS_DIR", tmp_path)
    safe = companion_agent._safe_tag_filename("org/custom:v1")
    gguf = tmp_path / f"{safe}.gguf"
    mf = tmp_path / f"{safe}.Modelfile"
    gguf.write_text("dummy", encoding="utf-8")
    mf.write_text("FROM dummy", encoding="utf-8")

    class FakeDelResp:
        status_code = 200

    mock_http = AsyncMock()
    mock_http.__aenter__.return_value = mock_http
    mock_http.request.return_value = FakeDelResp()

    import asyncio
    with patch("agent.httpx.AsyncClient", return_value=mock_http):
        ok = asyncio.run(companion_agent.delete_ollama_model("org/custom:v1"))

    assert ok is True
    assert not gguf.exists()
    assert not mf.exists()


def test_companion_rollback_local_installed_model_skips_pull(tmp_path, monkeypatch):
    monkeypatch.setattr(companion_agent, "STATE_FILE", tmp_path / "companion_state.json")
    monkeypatch.setattr(companion_agent, "MODELS_DIR", tmp_path / "models")
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    companion_agent.save_state({"active_model": "new-model:v2", "previous_model": "old-model:v1"})

    with (
        patch.object(companion_agent, "get_installed_models", AsyncMock(return_value=(True, ["new-model:v2", "old-model:v1"]))),
        patch.object(companion_agent, "delete_ollama_model", AsyncMock(return_value=True)) as mock_del,
    ):
        res = companion_client.post("/local/models/rollback", json={"rollback_tag": "old-model:v1"})

    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["active_model"] == "old-model:v1"
    assert data["deleted_previous_model"] == "new-model:v2"
    mock_del.assert_awaited_once_with("new-model:v2")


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
