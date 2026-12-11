from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient

from app.main import app
from app.storage.database import db_manager


client = TestClient(app)


def _cleanup_test_email(email: str):
    db_manager.init_schema()
    with db_manager.get_connection() as conn:
        conn.execute("DELETE FROM users WHERE email = ?", (email.lower(),))
        conn.commit()


def test_email_signup_login_and_me_with_gcs_sync():
    email = "auth_test_user@gmail.com"
    _cleanup_test_email(email)

    with patch("app.auth.service.auth_service.user_store.sync_user_to_gcs", return_value="gs://own-ai-data-profiles-sync/own-ai/users/usr_test.json") as mock_gcs:
        signup_res = client.post("/api/auth/signup", json={
            "email": email,
            "password": "securepassword123",
            "name": "Nikhil",
        })
    assert signup_res.status_code == 200
    sdata = signup_res.json()
    assert sdata["token"]
    assert sdata["user"]["profile_id"].startswith("usr_")
    assert sdata["user"]["subscription"]["plan"] == "free"
    assert sdata["user"]["subscription"]["status"] == "active"
    mock_gcs.assert_called_once()

    # Wrong password rejected
    bad_login = client.post("/api/auth/login", json={"email": email, "password": "wrong"})
    assert bad_login.status_code == 401

    # Correct login succeeds
    with patch("app.auth.service.auth_service.user_store.sync_user_to_gcs", return_value=None):
        good_login = client.post("/api/auth/login", json={"email": email, "password": "securepassword123"})
    assert good_login.status_code == 200
    token = good_login.json()["token"]

    # /api/auth/me returns profile_id & subscription
    me_res = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_res.status_code == 200
    assert me_res.json()["user"]["email"] == email
    assert me_res.json()["user"]["profile_id"] == sdata["user"]["profile_id"]

    _cleanup_test_email(email)


def test_google_gmail_oauth_login():
    email = "gmail_oauth_test@gmail.com"
    _cleanup_test_email(email)

    fake_tokeninfo = MagicMock()
    fake_tokeninfo.status_code = 200
    fake_tokeninfo.json.return_value = {
        "email": email,
        "email_verified": "true",
        "name": "Gmail Tester",
        "picture": "https://example.com/avatar.png",
    }

    mock_http = AsyncMock()
    mock_http.__aenter__.return_value = mock_http
    mock_http.get.return_value = fake_tokeninfo

    with (
        patch("app.auth.service.settings.GOOGLE_CLIENT_ID", None),
        patch("app.auth.service.httpx.AsyncClient", return_value=mock_http),
        patch("app.auth.service.auth_service.user_store.sync_user_to_gcs", return_value="gs://bucket/own-ai/users/usr_1.json") as mock_gcs,
    ):
        res = client.post("/api/auth/google", json={"credential": "fake-google-id-token"})

    assert res.status_code == 200
    data = res.json()
    assert data["user"]["email"] == email
    assert data["user"]["auth_provider"] == "google"
    assert data["user"]["profile_id"].startswith("usr_")
    assert data["user"]["subscription"]["plan"] == "free"
    mock_gcs.assert_called_once()

    _cleanup_test_email(email)
