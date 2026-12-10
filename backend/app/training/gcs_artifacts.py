from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from app.config.settings import PROJECT_ROOT, settings

logger = logging.getLogger(__name__)

ARTIFACTS_LOCAL_DIR = PROJECT_ROOT / "data" / "training" / "artifacts"


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class GCSArtifactManager:
    """
    Manages two-slot ('new' and 'old') model artifact versioning in Google Cloud Storage (GCS)
    with a local manifest fallback when GCS_BUCKET_NAME is not configured.
    """

    def __init__(
        self,
        bucket_name: Optional[str] = None,
        prefix: Optional[str] = None,
        credentials_path: Optional[str] = None,
        local_dir: Optional[Path] = None,
    ):
        self.bucket_name = bucket_name if bucket_name is not None else (getattr(settings, "GCS_BUCKET_NAME", None) or "")
        self.prefix = (prefix if prefix is not None else getattr(settings, "GCS_PREFIX", "own-ai")).strip("/")
        self.credentials_path = credentials_path if credentials_path is not None else getattr(settings, "GOOGLE_APPLICATION_CREDENTIALS", None)
        self.local_dir = local_dir or ARTIFACTS_LOCAL_DIR

    @property
    def is_gcs_configured(self) -> bool:
        return bool(self.bucket_name)

    def _get_gcs_client(self):
        from google.cloud import storage

        if self.credentials_path:
            return storage.Client.from_service_account_json(self.credentials_path)
        return storage.Client()

    def _base_prefix(self, user_id: str) -> str:
        return f"{self.prefix}/models/{user_id}" if self.prefix else f"models/{user_id}"

    def _local_manifest_path(self, user_id: str) -> Path:
        return self.local_dir / user_id / "manifest.json"

    def _default_manifest(self, user_id: str) -> Dict[str, Any]:
        return {
            "user_id": user_id,
            "active_slot": "new",
            "new_model": {
                "version_id": "baseline",
                "model_tag": settings.OLLAMA_MODEL,
                "gguf_blob": None,
                "gcs_uri": None,
                "created_at": _iso_now(),
            },
            "old_model": None,
            "updated_at": _iso_now(),
        }

    def get_manifest(self, user_id: str = "local_user") -> Dict[str, Any]:
        if self.is_gcs_configured:
            try:
                client = self._get_gcs_client()
                bucket = client.bucket(self.bucket_name)
                blob = bucket.blob(f"{self._base_prefix(user_id)}/manifest.json")
                if blob.exists():
                    return json.loads(blob.download_as_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning(f"Failed to read GCS manifest for '{user_id}': {exc}")

        local_path = self._local_manifest_path(user_id)
        if local_path.exists():
            try:
                return json.loads(local_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return self._default_manifest(user_id)

    def save_manifest(self, user_id: str, manifest: Dict[str, Any]) -> None:
        manifest["updated_at"] = _iso_now()
        local_path = self._local_manifest_path(user_id)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if self.is_gcs_configured:
            try:
                client = self._get_gcs_client()
                bucket = client.bucket(self.bucket_name)
                blob = bucket.blob(f"{self._base_prefix(user_id)}/manifest.json")
                blob.upload_from_string(json.dumps(manifest, indent=2), content_type="application/json")
            except Exception as exc:
                logger.warning(f"Failed to write GCS manifest for '{user_id}': {exc}")

    def promote_new_model(
        self,
        user_id: str = "local_user",
        new_tag: Optional[str] = None,
        version_id: Optional[str] = None,
        gguf_path: Optional[Path] = None,
        skills_count: int = 0,
    ) -> Dict[str, Any]:
        """
        Rotates current 'new_model' -> 'old_model' for rollback, then registers the
        newly trained model into the 'new_model' slot.
        """
        manifest = self.get_manifest(user_id)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        ver = version_id or f"v_{ts}"
        tag = new_tag or f"{settings.OLLAMA_MODEL}-personal-{ver}"

        # Rotate current new -> old
        previous_new = manifest.get("new_model")
        old_blob_path = None
        old_gcs_uri = None
        new_blob_path = None
        new_gcs_uri = None

        if self.is_gcs_configured:
            try:
                client = self._get_gcs_client()
                bucket = client.bucket(self.bucket_name)
                base = self._base_prefix(user_id)

                if previous_new and previous_new.get("gguf_blob"):
                    src_blob = bucket.blob(previous_new["gguf_blob"])
                    if src_blob.exists():
                        old_blob_path = f"{base}/old/model.gguf"
                        bucket.copy_blob(src_blob, bucket, old_blob_path)
                        old_gcs_uri = f"gs://{self.bucket_name}/{old_blob_path}"

                if gguf_path and Path(gguf_path).exists():
                    new_blob_path = f"{base}/new/model.gguf"
                    dst_blob = bucket.blob(new_blob_path)
                    dst_blob.upload_from_filename(str(gguf_path))
                    new_gcs_uri = f"gs://{self.bucket_name}/{new_blob_path}"
            except Exception as exc:
                logger.warning(f"GCS artifact rotation warning: {exc}")

        if previous_new:
            manifest["old_model"] = {
                **previous_new,
                "gguf_blob": old_blob_path or previous_new.get("gguf_blob"),
                "gcs_uri": old_gcs_uri or previous_new.get("gcs_uri"),
                "rotated_at": _iso_now(),
            }

        manifest["active_slot"] = "new"
        manifest["new_model"] = {
            "version_id": ver,
            "model_tag": tag,
            "gguf_blob": new_blob_path,
            "gcs_uri": new_gcs_uri,
            "skills_count": skills_count,
            "created_at": _iso_now(),
        }
        self.save_manifest(user_id, manifest)
        return manifest

    def get_signed_download_url(self, blob_path: Optional[str]) -> Optional[str]:
        if not blob_path or not self.is_gcs_configured:
            return None
        try:
            client = self._get_gcs_client()
            bucket = client.bucket(self.bucket_name)
            blob = bucket.blob(blob_path)
            return blob.generate_signed_url(version="v4", expiration=timedelta(minutes=30), method="GET")
        except Exception as exc:
            logger.info(f"Signed URL generation unavailable (returning gs:// URI): {exc}")
            return None

    def rollback_to_old(self, user_id: str = "local_user") -> Dict[str, Any]:
        """Switches active_slot to 'old' (swapping new <-> old) for instant rollback."""
        manifest = self.get_manifest(user_id)
        old_model = manifest.get("old_model")
        current_new = manifest.get("new_model")

        if not old_model or not old_model.get("model_tag"):
            return {
                "success": False,
                "message": "No previous model version available in Cloud Artifacts for rollback.",
                "manifest": manifest,
            }

        # Swap slots so the rolled-back model becomes active and the bad one is in old_model
        manifest["new_model"] = old_model
        manifest["old_model"] = current_new
        manifest["active_slot"] = "new"
        self.save_manifest(user_id, manifest)

        active = manifest["new_model"]
        return {
            "success": True,
            "active_model": active["model_tag"],
            "version_id": active.get("version_id"),
            "previous_model": current_new.get("model_tag") if current_new else None,
            "gguf_url": self.get_signed_download_url(active.get("gguf_blob")),
            "gcs_uri": active.get("gcs_uri"),
            "message": f"Rolled back to '{active['model_tag']}' (version {active.get('version_id')}).",
            "manifest": manifest,
        }


gcs_artifacts = GCSArtifactManager()
