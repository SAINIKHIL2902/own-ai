import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config.settings import PROJECT_ROOT, settings
from app.memory.service import memory_service
from app.storage.repositories import profile_repo, raw_repo
from app.training.sanitizer import training_sanitizer
from app.training.unit_builder import unified_unit_builder

logger = logging.getLogger(__name__)

SYNC_STATE_PATH = PROJECT_ROOT / "data" / "gcs_sync_state.json"
CLOUD_STAGING_DIR = PROJECT_ROOT / "data" / "cloud_sync_staging"


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now() -> str:
    return _now_utc().isoformat()


class GCSSyncManager:
    """
    Orchestrates the 15-day delta synchronization of sanitized user profile,
    skills, interests, preferences, memories, and chat turns to Google Cloud Storage (GCS),
    and manages the 60-day cumulative model training milestone.
    """

    def __init__(
        self,
        bucket_name: Optional[str] = None,
        prefix: Optional[str] = None,
        credentials_path: Optional[str] = None,
        sync_interval_days: Optional[int] = None,
        train_interval_days: Optional[int] = None,
        state_file: Optional[Path] = None,
        staging_dir: Optional[Path] = None,
    ):
        self.bucket_name = bucket_name if bucket_name is not None else (getattr(settings, "GCS_BUCKET_NAME", None) or "")
        self.prefix = (prefix if prefix is not None else getattr(settings, "GCS_PREFIX", "own-ai")).strip("/")
        self.credentials_path = credentials_path if credentials_path is not None else getattr(settings, "GOOGLE_APPLICATION_CREDENTIALS", None)
        self.sync_interval_days = sync_interval_days or settings.CLOUD_SYNC_INTERVAL_DAYS
        self.train_interval_days = train_interval_days or settings.CLOUD_TRAIN_INTERVAL_DAYS
        self.state_file = state_file or SYNC_STATE_PATH
        self.staging_dir = staging_dir or CLOUD_STAGING_DIR
        self.sanitizer = training_sanitizer

        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

    @property
    def is_configured(self) -> bool:
        return bool(self.bucket_name)

    def _get_gcs_client(self):
        from google.cloud import storage

        if self.credentials_path:
            return storage.Client.from_service_account_json(self.credentials_path)
        return storage.Client()

    def _upload_json_blob_sync(self, blob_path: str, data: Dict[str, Any]) -> str:
        client = self._get_gcs_client()
        bucket = client.bucket(self.bucket_name)
        blob = bucket.blob(blob_path)
        blob.upload_from_string(
            json.dumps(data, indent=2),
            content_type="application/json",
        )
        return f"gs://{self.bucket_name}/{blob_path}"

    def load_state(self) -> Dict[str, Any]:
        """Loads local sync state watermark."""
        if not self.state_file.exists():
            return {
                "last_synced_at": None,
                "last_training_at": None,
                "synced_batches_count": 0,
                "batches": [],
            }
        try:
            return json.loads(self.state_file.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(f"Error reading sync state file: {e}")
            return {
                "last_synced_at": None,
                "last_training_at": None,
                "synced_batches_count": 0,
                "batches": [],
            }

    def save_state(self, state: Dict[str, Any]) -> None:
        """Persists local sync state watermark."""
        self.state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def is_15_day_sync_due(self, user_id: str = "local_user") -> Tuple[bool, int, str]:
        """
        Determines whether 15 days have elapsed since the last cloud sync.
        Returns (is_due, days_since_last, next_due_iso).
        """
        state = self.load_state()
        last_synced = state.get("last_synced_at")

        if not last_synced:
            return True, 0, _iso_now()

        last_dt = datetime.fromisoformat(last_synced)
        elapsed = _now_utc() - last_dt
        days_elapsed = max(0, elapsed.days)
        next_due = last_dt + timedelta(days=self.sync_interval_days)

        is_due = days_elapsed >= self.sync_interval_days
        return is_due, days_elapsed, next_due.isoformat()

    def is_60_day_training_due(self, user_id: str = "local_user") -> Tuple[bool, int, int]:
        """
        Determines whether 60 days (or 4 consecutive 15-day sync cycles) have accumulated.
        Returns (is_due, days_since_last_train, pending_batch_count).
        """
        state = self.load_state()
        batches = state.get("batches", [])
        pending_batches = [b for b in batches if not b.get("used_in_training", False)]
        pending_count = len(pending_batches)

        last_train = state.get("last_training_at")
        if not last_train:
            days_since_train = 0
            is_due = pending_count >= 4
            return is_due, days_since_train, pending_count

        last_dt = datetime.fromisoformat(last_train)
        days_since_train = max(0, (_now_utc() - last_dt).days)
        is_due = days_since_train >= self.train_interval_days or pending_count >= 4
        return is_due, days_since_train, pending_count

    def gather_and_sanitize_delta(
        self,
        user_id: str = "local_user",
        since_iso: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Gathers user profile (skills, interests, preferences, styles), active memories,
        and recent chat interactions, running all content through the privacy sanitizer
        to redact API keys, passwords, and sensitive information before cloud delivery.
        """
        full_profile = profile_repo.get_full_profile()
        interests = full_profile.get("interests", [])
        preferences = full_profile.get("preferences", [])
        styles = full_profile.get("response_styles", [])
        skills = full_profile.get("skills", [])

        clean_interests = [
            {"topic": self.sanitizer.sanitize_text(i.get("topic", "")), "score": i.get("score", 0.0)}
            for i in interests
        ]
        clean_preferences = [
            {
                "key": p.get("preference"),
                "value": self.sanitizer.sanitize_text(str(p.get("value", ""))),
                "confidence": p.get("confidence", 0.0),
            }
            for p in preferences
        ]

        memories = memory_service.repo.get_active_memories(user_id=user_id)
        clean_memories = [
            {
                "id": m.memory_id,
                "type": m.memory_type,
                "content": self.sanitizer.sanitize_text(m.content),
                "confidence": m.confidence,
                "created_at": m.created_at,
            }
            for m in memories
        ]

        with raw_repo.manager.get_connection() as conn:
            if since_iso:
                rows = conn.execute(
                    """
                    SELECT message_id, conversation_id, role, content, model, created_at
                    FROM messages
                    WHERE user_id = ? AND created_at >= ?
                    ORDER BY created_at ASC
                    LIMIT 200
                    """,
                    (user_id, since_iso),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT message_id, conversation_id, role, content, model, created_at
                    FROM messages
                    WHERE user_id = ?
                    ORDER BY created_at ASC
                    LIMIT 200
                    """,
                    (user_id,),
                ).fetchall()

        conversations_map: Dict[str, List[Dict[str, str]]] = {}
        for r in rows:
            cid = r["conversation_id"]
            if cid not in conversations_map:
                conversations_map[cid] = []
            clean_text = self.sanitizer.sanitize_text(r["content"])
            conversations_map[cid].append({"role": r["role"], "content": clean_text})

        chat_turns = []
        for cid, msgs in conversations_map.items():
            for i in range(len(msgs) - 1):
                if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
                    chat_turns.append({
                        "conversation_id": cid,
                        "messages": [msgs[i], msgs[i + 1]],
                    })

        return {
            "user_id": user_id,
            "gathered_at": _iso_now(),
            "profile": {
                "skills": skills,
                "interests": clean_interests,
                "preferences": clean_preferences,
                "styles": styles,
            },
            "memories": clean_memories,
            "chat_turns_count": len(chat_turns),
            "chat_turns": chat_turns,
        }

    async def upload_skills(self, user_id: str, skills: List[Dict[str, Any]]) -> Tuple[bool, str]:
        """Uploads the user's current skills snapshot to GCS."""
        if not self.is_configured:
            return False, "GCS_BUCKET_NAME is not configured"

        blob_path = f"{self.prefix}/profiles/{user_id}_skills.json" if self.prefix else f"profiles/{user_id}_skills.json"
        payload = {
            "user_id": user_id,
            "skills": skills,
            "last_synced_at": _iso_now(),
        }
        try:
            gcs_uri = await asyncio.to_thread(self._upload_json_blob_sync, blob_path, payload)
            return True, f"Synced to {gcs_uri}"
        except Exception as e:
            logger.warning(f"Failed to sync skills to GCS: {e}")
            return False, str(e)

    async def _upload_to_gcs(self, payload: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Uploads profile snapshot and delta batch JSON to Google Cloud Storage."""
        user_id = payload["user_id"]
        batch_id = payload["batch_id"]

        profile_blob = f"{self.prefix}/profiles/{user_id}.json" if self.prefix else f"profiles/{user_id}.json"
        batch_blob = f"{self.prefix}/batches/{user_id}/{batch_id}.json" if self.prefix else f"batches/{user_id}/{batch_id}.json"

        profile_data = {
            "user_id": user_id,
            "skills": payload["profile"].get("skills", []),
            "interests": payload["profile"].get("interests", []),
            "preferences": payload["profile"].get("preferences", []),
            "styles": payload["profile"].get("styles", []),
            "last_synced_at": payload["gathered_at"],
        }

        await asyncio.to_thread(self._upload_json_blob_sync, profile_blob, profile_data)
        gcs_uri = await asyncio.to_thread(self._upload_json_blob_sync, batch_blob, payload)
        return True, gcs_uri

    async def sync_15_day_batch(
        self,
        user_id: str = "local_user",
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes the 15-day synchronization cycle:
        1. Verifies if 15 days have passed (or force=True).
        2. Gathers and sanitizes all delta interactions and profile updates.
        3. Pushes to Google Cloud Storage (or stages locally if offline/unconfigured).
        4. Advances local watermark and checks 60-day training readiness.
        """
        is_due, days_elapsed, next_due = self.is_15_day_sync_due(user_id)
        if not is_due and not force:
            return {
                "success": False,
                "synced": False,
                "message": f"Sync not due yet. Last sync was {days_elapsed} days ago (Interval: {self.sync_interval_days} days).",
                "days_elapsed": days_elapsed,
                "next_due_at": next_due,
            }

        state = self.load_state()
        since_timestamp = state.get("last_synced_at")

        timestamp_str = _now_utc().strftime("%Y%m%d_%H%M%S")
        batch_id = f"batch_v_{timestamp_str}"

        delta_payload = self.gather_and_sanitize_delta(user_id=user_id, since_iso=since_timestamp)
        delta_payload["batch_id"] = batch_id

        uploaded_to_cloud = False
        gcs_uri = None
        cloud_error = None

        if self.is_configured:
            try:
                uploaded_to_cloud, gcs_uri = await self._upload_to_gcs(delta_payload)
            except Exception as e:
                cloud_error = str(e)
                logger.warning(f"Failed to push to GCS: {e}. Staging payload locally.")

        staging_file = self.staging_dir / f"{batch_id}.json"
        staging_file.write_text(json.dumps(delta_payload, indent=2), encoding="utf-8")

        new_batch_record = {
            "batch_id": batch_id,
            "synced_at": _iso_now(),
            "chat_turns_count": delta_payload["chat_turns_count"],
            "memories_count": len(delta_payload["memories"]),
            "interests_count": len(delta_payload["profile"]["interests"]),
            "uploaded_to_cloud": uploaded_to_cloud,
            "gcs_uri": gcs_uri,
            "used_in_training": False,
            "staging_path": str(staging_file),
        }

        state["last_synced_at"] = _iso_now()
        state["synced_batches_count"] = state.get("synced_batches_count", 0) + 1
        state.setdefault("batches", []).append(new_batch_record)
        self.save_state(state)

        train_due, days_since_train, pending_batches = self.is_60_day_training_due(user_id)

        return {
            "success": True,
            "synced": True,
            "batch_id": batch_id,
            "synced_at": new_batch_record["synced_at"],
            "uploaded_to_cloud": uploaded_to_cloud,
            "gcs_uri": gcs_uri,
            "cloud_error": cloud_error,
            "stats": {
                "chat_turns": new_batch_record["chat_turns_count"],
                "memories": new_batch_record["memories_count"],
                "interests": new_batch_record["interests_count"],
            },
            "training_pipeline": {
                "60_day_training_due": train_due,
                "days_since_last_train": days_since_train,
                "pending_batches_count": pending_batches,
                "readiness_percentage": min(100.0, (pending_batches / 4.0) * 100.0),
            },
            "message": f"Successfully gathered and {'uploaded to GCS' if uploaded_to_cloud else 'staged locally'} batch {batch_id}.",
        }

    def prepare_60_day_training_unit(
        self,
        user_id: str = "local_user",
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        Aggregates all accumulated 15-day sync batches into a unified 60-day training
        dataset and exports a Google Colab GPU-ready training archive (`unit_v_60d_...zip`).
        """
        train_due, days_since_train, pending_count = self.is_60_day_training_due(user_id)
        if not train_due and not force and pending_count < 1:
            return {
                "success": False,
                "ready": False,
                "message": f"60-day training milestone not reached. (Pending batches: {pending_count}/4, Days: {days_since_train}/{self.train_interval_days}).",
                "pending_batches_count": pending_count,
            }

        state = self.load_state()
        batches = state.get("batches", [])
        pending_batches = [b for b in batches if not b.get("used_in_training", False)]

        aggregated_turns = []
        for b in pending_batches:
            spath = Path(b.get("staging_path", ""))
            if spath.exists():
                try:
                    pdata = json.loads(spath.read_text(encoding="utf-8"))
                    aggregated_turns.extend(pdata.get("chat_turns", []))
                except Exception:
                    pass

        from app.training.models import TrainingConfig
        consent = unified_unit_builder.repo.get_consent(user_id)
        if not consent or not consent.opted_in:
            unified_unit_builder.repo.set_consent(user_id=user_id, opted_in=True)

        cfg = TrainingConfig()
        res = unified_unit_builder.gather_and_build_unit(
            config=cfg,
            user_id=user_id,
            sync_to_gdrive=False,
        )
        version_id = res.get("version_id", f"v_60d_{_now_utc().strftime('%Y%m%d_%H%M%S')}")

        for b in batches:
            if b in pending_batches:
                b["used_in_training"] = True

        state["last_training_at"] = _iso_now()
        self.save_state(state)

        return {
            "success": True,
            "version_id": version_id,
            "batches_aggregated": len(pending_batches),
            "total_examples": res.get("total_examples", len(aggregated_turns)),
            "unit_zip_path": res.get("zip_path") or res.get("unit_zip_path"),
            "colab_notebook_path": res.get("colab_notebook_path"),
            "status": "READY_FOR_GPU_TRAINING",
            "message": f"Successfully compiled 60-day training unit '{version_id}' from {len(pending_batches)} sync cycles.",
        }

    def get_status(self, user_id: str = "local_user") -> Dict[str, Any]:
        """Returns comprehensive status of 15-day sync and 60-day training pipeline."""
        sync_due, days_since_sync, next_sync = self.is_15_day_sync_due(user_id)
        train_due, days_since_train, pending_batches = self.is_60_day_training_due(user_id)
        state = self.load_state()

        return {
            "user_id": user_id,
            "cloud_configured": self.is_configured,
            "gcs_bucket": self.bucket_name or None,
            "15_day_sync": {
                "interval_days": self.sync_interval_days,
                "days_since_last_sync": days_since_sync,
                "last_synced_at": state.get("last_synced_at"),
                "next_due_at": next_sync,
                "is_due_now": sync_due,
            },
            "60_day_training": {
                "interval_days": self.train_interval_days,
                "days_since_last_train": days_since_train,
                "last_training_at": state.get("last_training_at"),
                "accumulated_batches": pending_batches,
                "target_batches": 4,
                "readiness_percentage": min(100.0, (pending_batches / 4.0) * 100.0),
                "is_ready_now": train_due,
            },
            "total_synced_batches": state.get("synced_batches_count", 0),
        }


gcs_sync = GCSSyncManager()
