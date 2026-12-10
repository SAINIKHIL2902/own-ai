from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

from app.main import app
from app.storage.repositories import raw_repo
from app.training.gcs_artifacts import GCSArtifactManager


client = TestClient(app)


def test_artifact_manager_promote_and_rollback(tmp_path):
    mgr = GCSArtifactManager(bucket_name="", local_dir=tmp_path)

    # Initially no old_model -> rollback fails gracefully
    no_rb = mgr.rollback_to_old("test_user")
    assert no_rb["success"] is False

    # Promote first trained model -> baseline rotates to old_model
    m1 = mgr.promote_new_model("test_user", new_tag="qwen2.5:0.5b-v1", version_id="v1", skills_count=3)
    assert m1["new_model"]["model_tag"] == "qwen2.5:0.5b-v1"
    assert m1["old_model"]["version_id"] == "baseline"

    # Promote second trained model -> v1 rotates to old_model
    m2 = mgr.promote_new_model("test_user", new_tag="qwen2.5:0.5b-v2", version_id="v2", skills_count=5)
    assert m2["new_model"]["model_tag"] == "qwen2.5:0.5b-v2"
    assert m2["old_model"]["model_tag"] == "qwen2.5:0.5b-v1"

    # Rollback -> v1 becomes active again, v2 moves to old_model
    rb = mgr.rollback_to_old("test_user")
    assert rb["success"] is True
    assert rb["active_model"] == "qwen2.5:0.5b-v1"
    assert rb["previous_model"] == "qwen2.5:0.5b-v2"


def test_cloud_train_and_rollback_endpoints(tmp_path, monkeypatch):
    mgr = GCSArtifactManager(bucket_name="", local_dir=tmp_path)
    import app.training.gcs_artifacts as ga_mod
    monkeypatch.setattr(ga_mod, "gcs_artifacts", mgr)

    with (
        patch("app.training.gcs_sync.gcs_sync.upload_skills", AsyncMock(return_value=(False, "Local"))),
        patch("app.training.gcs_sync.gcs_sync.sync_15_day_batch", AsyncMock(return_value={"batch_id": "batch_v_test1", "uploaded_to_cloud": False})),
    ):
        train_res = client.post("/api/training/cloud-train", json={"user_id": "api_user", "model_tag": "own-ai:v2"})
    assert train_res.status_code == 200
    tdata = train_res.json()
    assert tdata["success"] is True
    assert tdata["active_model"] == "own-ai:v2"
    assert tdata["previous_model"] is not None

    art_res = client.get("/api/training/artifacts", params={"user_id": "api_user"})
    assert art_res.status_code == 200
    assert art_res.json()["new_model"]["model_tag"] == "own-ai:v2"

    rb_res = client.post("/api/training/cloud-rollback", json={"user_id": "api_user"})
    assert rb_res.status_code == 200
    assert rb_res.json()["success"] is True
    assert rb_res.json()["previous_model"] == "own-ai:v2"


def test_record_local_chat_turn_sanitizes_and_saves():
    conv_id = "local_conv_test_1"
    res = client.post("/chat/record-local", json={
        "conversation_id": conv_id,
        "user_message": "My key is sk-1234567890abcdef1234567890abcdef",
        "assistant_message": "Got it, stored safely.",
        "model": "qwen2.5:0.5b",
        "user_id": "local_user",
    })
    assert res.status_code == 200
    data = res.json()
    assert data["recorded"] is True
    assert len(data["message_ids"]) == 2

    msgs = raw_repo.get_messages(conv_id)
    assert len(msgs) >= 2
    assert "sk-1234567890abcdef" not in msgs[-2]["content"]
