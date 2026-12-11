import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import logging
import os
import secrets
from typing import Any, Dict, Optional
import uuid

import httpx

from app.config.settings import settings
from app.storage.database import db_manager

logger = logging.getLogger(__name__)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    salt_hex = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 120_000)
    return f"{salt_hex}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, expected_hex = stored_hash.split("$", 1)
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 120_000)
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


class GCSUserStore:
    """
    Stores user profiles, profile IDs, and subscription metadata in a dedicated
    Google Cloud Storage (GCS) users table (`gs://<bucket>/<prefix>/users/`),
    backed by local SQLite for fast lookups and offline compatibility.
    """

    def __init__(
        self,
        bucket_name: Optional[str] = None,
        prefix: Optional[str] = None,
        credentials_path: Optional[str] = None,
    ):
        self.bucket_name = bucket_name if bucket_name is not None else (getattr(settings, "GCS_BUCKET_NAME", None) or "")
        self.prefix = (prefix if prefix is not None else getattr(settings, "GCS_PREFIX", "own-ai")).strip("/")
        self.credentials_path = credentials_path if credentials_path is not None else getattr(settings, "GOOGLE_APPLICATION_CREDENTIALS", None)

    @property
    def is_gcs_configured(self) -> bool:
        return bool(self.bucket_name)

    def _get_gcs_client(self):
        from google.cloud import storage

        if self.credentials_path:
            return storage.Client.from_service_account_json(self.credentials_path)
        return storage.Client()

    def _users_prefix(self) -> str:
        return f"{self.prefix}/users" if self.prefix else "users"

    @staticmethod
    def _email_hash(email: str) -> str:
        return hashlib.sha256(email.strip().lower().encode("utf-8")).hexdigest()[:24]

    def sync_user_to_gcs(self, user_doc: Dict[str, Any]) -> Optional[str]:
        if not self.is_gcs_configured:
            return None
        try:
            client = self._get_gcs_client()
            bucket = client.bucket(self.bucket_name)
            base = self._users_prefix()
            profile_id = user_doc["profile_id"]
            email_key = self._email_hash(user_doc["email"])

            # Never store raw password hashes in public-facing profile doc if omitted; keep full record private in GCS
            profile_blob = bucket.blob(f"{base}/{profile_id}.json")
            profile_blob.upload_from_string(json.dumps(user_doc, indent=2), content_type="application/json")

            index_blob = bucket.blob(f"{base}/by_email/{email_key}.json")
            index_blob.upload_from_string(
                json.dumps({"profile_id": profile_id, "email": user_doc["email"]}, indent=2),
                content_type="application/json",
            )
            return f"gs://{self.bucket_name}/{base}/{profile_id}.json"
        except Exception as exc:
            logger.warning(f"Failed to sync user '{user_doc.get('profile_id')}' to GCS: {exc}")
            return None

    def fetch_user_from_gcs_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        if not self.is_gcs_configured:
            return None
        try:
            client = self._get_gcs_client()
            bucket = client.bucket(self.bucket_name)
            base = self._users_prefix()
            email_key = self._email_hash(email)
            idx_blob = bucket.blob(f"{base}/by_email/{email_key}.json")
            if not idx_blob.exists():
                return None
            idx_data = json.loads(idx_blob.download_as_text(encoding="utf-8"))
            profile_blob = bucket.blob(f"{base}/{idx_data['profile_id']}.json")
            if profile_blob.exists():
                return json.loads(profile_blob.download_as_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning(f"Failed to fetch user from GCS: {exc}")
        return None


class AuthService:
    """Handles Email/Password signup/login, Google Gmail OAuth verification, and signed session tokens."""

    def __init__(self, user_store: Optional[GCSUserStore] = None):
        self.user_store = user_store or GCSUserStore()

    @staticmethod
    def create_session_token(user_doc: Dict[str, Any], ttl_hours: int = 24 * 7) -> str:
        exp = int((datetime.now(timezone.utc) + timedelta(hours=ttl_hours)).timestamp())
        payload = {
            "profile_id": user_doc["profile_id"],
            "email": user_doc["email"],
            "exp": exp,
        }
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        sig = hmac.new(settings.AUTH_SECRET_KEY.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{b64}.{sig}"

    @staticmethod
    def verify_session_token(token: str) -> Optional[Dict[str, Any]]:
        try:
            b64, sig = token.split(".", 1)
            expected = hmac.new(settings.AUTH_SECRET_KEY.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                return None
            padded = b64 + "=" * (-len(b64) % 4)
            payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
            if int(payload.get("exp", 0)) < int(datetime.now(timezone.utc).timestamp()):
                return None
            return payload
        except Exception:
            return None

    @staticmethod
    def _row_to_public_user(row: Any) -> Dict[str, Any]:
        sub = json.loads(row["subscription_json"]) if row["subscription_json"] else {
            "plan": row["subscription_plan"],
            "status": row["subscription_status"],
            "started_at": row["created_at"],
            "expires_at": None,
        }
        return {
            "profile_id": row["profile_id"],
            "email": row["email"],
            "name": row["name"],
            "avatar_url": row["avatar_url"],
            "auth_provider": row["auth_provider"],
            "subscription": sub,
            "created_at": row["created_at"],
            "last_login_at": row["last_login_at"],
        }

    def get_user_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        clean_email = email.strip().lower()
        with db_manager.get_connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (clean_email,)).fetchone()
            if row:
                data = dict(row)
                data["subscription"] = json.loads(data["subscription_json"]) if data.get("subscription_json") else {
                    "plan": data["subscription_plan"],
                    "status": data["subscription_status"],
                    "started_at": data["created_at"],
                    "expires_at": None,
                }
                return data
        # Fallback: hydrate from GCS users table if pod restarted with fresh SQLite
        gcs_doc = self.user_store.fetch_user_from_gcs_by_email(clean_email)
        if gcs_doc:
            self._upsert_sqlite_user(gcs_doc)
            return gcs_doc
        return None

    def get_user_by_profile_id(self, profile_id: str) -> Optional[Dict[str, Any]]:
        with db_manager.get_connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE profile_id = ?", (profile_id,)).fetchone()
            if row:
                return self._row_to_public_user(row)
        return None

    def _upsert_sqlite_user(self, user_doc: Dict[str, Any]) -> None:
        sub = user_doc.get("subscription") or {
            "plan": "free",
            "status": "active",
            "started_at": user_doc["created_at"],
            "expires_at": None,
        }
        with db_manager.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO users (
                    profile_id, email, name, avatar_url, auth_provider, password_hash,
                    subscription_plan, subscription_status, subscription_json, created_at, last_login_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_id) DO UPDATE SET
                    name = excluded.name,
                    avatar_url = COALESCE(excluded.avatar_url, users.avatar_url),
                    auth_provider = excluded.auth_provider,
                    password_hash = COALESCE(excluded.password_hash, users.password_hash),
                    subscription_plan = excluded.subscription_plan,
                    subscription_status = excluded.subscription_status,
                    subscription_json = excluded.subscription_json,
                    last_login_at = excluded.last_login_at
                """,
                (
                    user_doc["profile_id"],
                    user_doc["email"].strip().lower(),
                    user_doc["name"],
                    user_doc.get("avatar_url"),
                    user_doc.get("auth_provider", "email"),
                    user_doc.get("password_hash"),
                    sub.get("plan", "free"),
                    sub.get("status", "active"),
                    json.dumps(sub),
                    user_doc["created_at"],
                    user_doc["last_login_at"],
                ),
            )
            conn.commit()

    def _sanitize_public(self, user_doc: Dict[str, Any], gcs_uri: Optional[str] = None) -> Dict[str, Any]:
        return {
            "profile_id": user_doc["profile_id"],
            "email": user_doc["email"],
            "name": user_doc["name"],
            "avatar_url": user_doc.get("avatar_url"),
            "auth_provider": user_doc.get("auth_provider", "email"),
            "subscription": user_doc.get("subscription") or {"plan": "free", "status": "active"},
            "created_at": user_doc["created_at"],
            "last_login_at": user_doc["last_login_at"],
            "gcs_uri": gcs_uri,
        }

    def signup_email(self, email: str, password: str, name: Optional[str] = None) -> Dict[str, Any]:
        clean_email = email.strip().lower()
        if "@" not in clean_email:
            raise ValueError("Please enter a valid email address.")
        if len(password) < 6:
            raise ValueError("Password must be at least 6 characters.")
        if self.get_user_by_email(clean_email):
            raise ValueError("An account with this email already exists. Please sign in.")

        now = _iso_now()
        profile_id = f"usr_{uuid.uuid4().hex[:12]}"
        display_name = (name or clean_email.split("@")[0]).strip()
        user_doc = {
            "profile_id": profile_id,
            "email": clean_email,
            "name": display_name,
            "avatar_url": None,
            "auth_provider": "email",
            "password_hash": _hash_password(password),
            "subscription": {
                "plan": "free",
                "status": "active",
                "started_at": now,
                "expires_at": None,
            },
            "created_at": now,
            "last_login_at": now,
        }
        self._upsert_sqlite_user(user_doc)
        gcs_uri = self.user_store.sync_user_to_gcs(user_doc)
        token = self.create_session_token(user_doc)
        return {"token": token, "user": self._sanitize_public(user_doc, gcs_uri)}

    def login_email(self, email: str, password: str) -> Dict[str, Any]:
        clean_email = email.strip().lower()
        user_doc = self.get_user_by_email(clean_email)
        if not user_doc:
            raise ValueError("Invalid email or password.")
        if not user_doc.get("password_hash"):
            raise ValueError("This account uses Google Sign-In. Please continue with Google.")
        if not _verify_password(password, user_doc["password_hash"]):
            raise ValueError("Invalid email or password.")

        user_doc["last_login_at"] = _iso_now()
        self._upsert_sqlite_user(user_doc)
        gcs_uri = self.user_store.sync_user_to_gcs(user_doc)
        token = self.create_session_token(user_doc)
        return {"token": token, "user": self._sanitize_public(user_doc, gcs_uri)}

    async def login_google(self, credential: str) -> Dict[str, Any]:
        """Verifies Google Identity Services ID token and upserts user in GCS + SQLite."""
        import asyncio
        from google.auth.transport import requests as google_requests
        from google.oauth2 import id_token as google_id_token

        info: Optional[Dict[str, Any]] = None
        verify_err: Optional[str] = None

        try:
            audience = settings.GOOGLE_CLIENT_ID or None
            info = await asyncio.to_thread(
                google_id_token.verify_oauth2_token,
                credential,
                google_requests.Request(),
                audience,
                clock_skew_in_seconds=60,
            )
        except Exception as exc:
            verify_err = str(exc)
            logger.warning(f"google.oauth2.id_token verification failed ({verify_err}); trying tokeninfo fallback")

        if info is None:
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    res = await client.get(
                        "https://oauth2.googleapis.com/tokeninfo",
                        params={"id_token": credential},
                    )
                    if res.status_code != 200:
                        logger.warning(f"Google tokeninfo rejected token (status={res.status_code}): {res.text[:200]}")
                        raise ValueError(f"Invalid or expired Google credential ({verify_err or res.status_code}).")
                    info = res.json()
            except ValueError:
                raise
            except Exception as exc:
                logger.warning(f"Google tokeninfo request error: {exc}")
                raise ValueError(f"Google credential verification failed: {exc}")

        if settings.GOOGLE_CLIENT_ID and info.get("aud") != settings.GOOGLE_CLIENT_ID:
            raise ValueError("Google token audience mismatch.")
        if str(info.get("email_verified", "")).lower() != "true":
            raise ValueError("Google email address is not verified.")

        clean_email = (info.get("email") or "").strip().lower()
        if not clean_email:
            raise ValueError("Google token did not include an email address.")

        now = _iso_now()
        existing = self.get_user_by_email(clean_email)
        if existing:
            existing["name"] = info.get("name") or existing["name"]
            existing["avatar_url"] = info.get("picture") or existing.get("avatar_url")
            existing["auth_provider"] = "google"
            existing["last_login_at"] = now
            user_doc = existing
        else:
            user_doc = {
                "profile_id": f"usr_{uuid.uuid4().hex[:12]}",
                "email": clean_email,
                "name": info.get("name") or clean_email.split("@")[0],
                "avatar_url": info.get("picture"),
                "auth_provider": "google",
                "password_hash": None,
                "subscription": {
                    "plan": "free",
                    "status": "active",
                    "started_at": now,
                    "expires_at": None,
                },
                "created_at": now,
                "last_login_at": now,
            }

        self._upsert_sqlite_user(user_doc)
        gcs_uri = self.user_store.sync_user_to_gcs(user_doc)
        token = self.create_session_token(user_doc)
        return {"token": token, "user": self._sanitize_public(user_doc, gcs_uri)}


auth_service = AuthService()
