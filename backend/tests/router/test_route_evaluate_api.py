from unittest.mock import patch
from fastapi.testclient import TestClient

from app.main import app
from app.router.router import RoutingDecision


client = TestClient(app)


def test_route_evaluate_online_mode_forces_gemini():
    res = client.post("/router/evaluate", json={
        "prompt": "Hello",
        "mode": "online",
        "local_available": True,
    })
    assert res.status_code == 200
    data = res.json()
    assert data["selected_provider"] == "gemini"
    assert "Online mode" in data["reason"]


def test_route_evaluate_offline_mode_forces_local():
    res = client.post("/router/evaluate", json={
        "prompt": "Explain quantum field theory in detail",
        "mode": "offline",
        "selected_model": "qwen2.5:0.5b",
        "local_available": True,
    })
    assert res.status_code == 200
    data = res.json()
    assert data["selected_provider"] == "local"
    assert data["selected_model"] == "qwen2.5:0.5b"


def test_route_evaluate_auto_falls_back_when_local_unavailable():
    res = client.post("/router/evaluate", json={
        "prompt": "Hi there",
        "mode": "auto",
        "local_available": False,
    })
    assert res.status_code == 200
    data = res.json()
    assert data["selected_provider"] == "gemini"
    assert "offline" in data["reason"].lower()


def test_route_evaluate_auto_uses_model_router_when_local_available():
    mock_decision = RoutingDecision.manual("local", "qwen2.5:0.5b", "Simple prompt -> local")
    with patch("app.router.router.model_router.route", return_value=mock_decision) as mock_route:
        res = client.post("/router/evaluate", json={
            "prompt": "What is Python?",
            "mode": "auto",
            "local_available": True,
        })
    assert res.status_code == 200
    data = res.json()
    assert data["selected_provider"] == "local"
    assert data["selected_model"] == "qwen2.5:0.5b"
    mock_route.assert_called_once()
