from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.behavior.analyzer import behavior_analyzer, run_behavior_consumer
from app.chat.service import ChatService
from app.config.settings import PROJECT_ROOT, settings
from app.events.producer import event_producer
from app.events.schemas import FeedbackEvent
from app.ollama.client import (
    OllamaClient,
    OllamaClientError,
    OllamaConnectionError,
    OllamaModelNotFoundError,
)
from app.llm.gemini_client import GeminiAuthError, GeminiConnectionError, GeminiError
from app.memory.models import (
    MemoryCreateRequest,
    MemoryResponse,
    MemoryUpdateRequest,
)
from app.memory.service import memory_service
from app.ollama.models import ChatRequest, ChatResponse, HealthResponse, ModelsResponse
from app.storage.repositories import profile_repo, raw_repo



logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("own-ai")

# Base paths
FRONTEND_DIR = PROJECT_ROOT / "frontend"
EXPORTS_DIR = PROJECT_ROOT / "data" / "exports"
SPOOL_DIR = PROJECT_ROOT / "data" / "events"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager to initialize Kafka producer, behavior consumer, and cloud sync scheduler."""
    logger.info("Initializing Phase 2 event infrastructure...")
    await event_producer.start()

    # Launch background consumer task
    consumer_task = asyncio.create_task(run_behavior_consumer())

    # Launch automated 15-day sync / 60-day train scheduler
    from app.training.scheduler import cloud_sync_scheduler
    await cloud_sync_scheduler.start()

    yield

    logger.info("Shutting down Phase 2 event infrastructure...")
    await cloud_sync_scheduler.stop()
    consumer_task.cancel()
    await event_producer.stop()


app = FastAPI(
    title="Personal Local AI - Phase 2",
    description="Event-Driven User Behavior, Interest & Preference Modeling with local Ollama, Kafka, and SQLite.",
    version="2.0.0",
    lifespan=lifespan,
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

ollama_client = OllamaClient()


class MainOllamaAdapter:
    async def generate(self, messages, model=None):
        if not model:
            try:
                from app.training.deployment import model_deployment_manager
                model = model_deployment_manager.get_current_model()
            except Exception:
                model = settings.OLLAMA_MODEL
        target_model = model or settings.OLLAMA_MODEL
        res = await ollama_client.generate_chat(messages=messages, model=target_model)
        return {
            "model": res.get("model", target_model),
            "response": res.get("response", ""),
            "provider": "local",
        }


chat_service = ChatService(ollama_client=MainOllamaAdapter(), producer=event_producer, repository=raw_repo)


# ==============================================================================
# PHASE 1 ENDPOINTS (Preserved Untouched)
# ==============================================================================
@app.get("/", response_class=FileResponse, summary="Serve Chat UI")
async def get_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Frontend index.html not found.",
        )
    return FileResponse(index_file)


@app.get("/api/companion/download", summary="Download Local Laptop Companion Package")
async def download_companion_package():
    """Packages the local Ollama companion software into a downloadable ZIP archive."""
    import io
    import zipfile
    from fastapi.responses import StreamingResponse
    from app.config.settings import PROJECT_ROOT

    companion_dir = PROJECT_ROOT / "companion"
    if not companion_dir.exists():
        raise HTTPException(status_code=404, detail="Companion package not found.")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(companion_dir.rglob("*")):
            if file_path.is_file() and ".venv" not in file_path.parts and "__pycache__" not in file_path.parts:
                arcname = f"own-ai-companion/{file_path.relative_to(companion_dir)}"
                zf.write(file_path, arcname)
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="own-ai-companion.zip"'},
    )


@app.get("/health", response_model=HealthResponse, summary="Health Check")
async def get_health():
    is_connected = await ollama_client.check_health()
    return HealthResponse(
        status="ok" if is_connected else "degraded",
        ollama_connected=is_connected,
    )


@app.get("/models", response_model=ModelsResponse, summary="List Local and Online Models")
async def get_models():
    local_models = []
    try:
        local_models = await ollama_client.list_models()
    except Exception as exc:
        logger.warning(f"Ollama list_models unavailable: {exc}")
        local_models = [settings.OLLAMA_MODEL]

    if not local_models:
        local_models = [settings.OLLAMA_MODEL]

    online_models = [
        settings.GEMINI_MODEL,
        "gemini-1.5-flash",
        "gemini-1.5-pro",
    ]

    all_models = list(dict.fromkeys(local_models + online_models))

    return ModelsResponse(
        models=all_models,
        local_models=local_models,
        online_models=online_models,
        default_mode="auto",
        active_local_model=settings.OLLAMA_MODEL,
        active_online_model=settings.GEMINI_MODEL,
    )


class RouteEvaluateRequest(BaseModel):
    prompt: str
    mode: str = "auto"
    selected_model: Optional[str] = None
    local_available: bool = True
    conversation_history: Optional[List[Dict[str, str]]] = None


@app.post("/router/evaluate", summary="Evaluate Prompt Routing (Local vs Cloud)")
async def evaluate_route(req: RouteEvaluateRequest):
    """Lightweight capability evaluation for browser-to-local hybrid routing."""
    from app.router.router import RoutingDecision, model_router

    mode = (req.mode or "auto").lower()
    sel_model = (req.selected_model or "").strip()

    if mode == "online" or (sel_model and sel_model.lower().startswith("gemini")):
        return RoutingDecision.manual(
            provider="gemini",
            model=sel_model if sel_model.lower().startswith("gemini") else settings.GEMINI_MODEL,
            reason="Online mode selected",
        ).to_dict()

    if mode == "offline" or (sel_model and sel_model != "auto"):
        return RoutingDecision.manual(
            provider="local",
            model=sel_model if (sel_model and sel_model != "auto") else settings.OLLAMA_MODEL,
            reason="Offline local mode selected",
        ).to_dict()

    if not req.local_available:
        return RoutingDecision.manual(
            provider="gemini",
            model=settings.GEMINI_MODEL,
            reason="Local companion offline -> Gemini cloud fallback",
        ).to_dict()

    return model_router.route(
        prompt=req.prompt,
        conversation_history=req.conversation_history,
    ).to_dict()


@app.post("/chat", response_model=ChatResponse, summary="Send Chat Message")
async def post_chat(request: ChatRequest):
    try:
        return await chat_service.chat(request)
    except OllamaConnectionError as exc:
        logger.error(f"Ollama connection failure: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    except OllamaModelNotFoundError as exc:
        logger.error(f"Ollama model not found: {exc}")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except OllamaClientError as exc:
        logger.error(f"Ollama generation failure: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    except (GeminiAuthError, GeminiConnectionError, GeminiError) as exc:
        logger.error(f"Gemini generation failure: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"External model provider failure: {exc}",
        )
    except Exception as exc:
        logger.error(f"Unhandled server error: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal server error occurred while processing your request.",
        )


# ==============================================================================
# PHASE 2 ENDPOINTS: FEEDBACK, USER PROFILE, AND ANALYTICS
# ==============================================================================
class FeedbackRequest(BaseModel):
    message_id: str = Field(..., min_length=1)
    conversation_id: Optional[str] = None
    feedback_type: str = Field(..., description="'thumbs_up', 'thumbs_down', 'positive', 'negative', or 'correction'")
    feedback_value: Optional[str] = None
    rating: Optional[int] = Field(default=None, ge=1, le=5)
    comment: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@app.post("/feedback", summary="Submit Message Feedback")
async def post_feedback(request: FeedbackRequest):
    """Record user feedback directly linked to assistant response message_id for behavioral profiling."""
    fb_event = FeedbackEvent(
        message_id=request.message_id,
        conversation_id=request.conversation_id,
        feedback_type=request.feedback_type,
        rating=request.rating,
        comment=request.comment,
    )
    event_dict = fb_event.model_dump()
    if request.feedback_value:
        event_dict["feedback_value"] = request.feedback_value

    await event_producer.publish_feedback(fb_event)

    # Immediately analyze style and update behavioral profile
    behavior_analyzer.process_event_dict(event_dict)

    return {"status": "ok", "event_id": fb_event.event_id, "message_id": request.message_id}


@app.get("/profile", summary="Get Derived User Profile")
async def get_user_profile():
    """Retrieve the derived user profile (skills, interests, preferences, response_styles, contexts, and stats)."""
    behavior_analyzer.drain_unprocessed()
    return profile_repo.get_full_profile()


# ==============================================================================
# USER SKILLS & EXPERTISE ENDPOINTS (Local SQLite + Cloud Sync)
# ==============================================================================
class SkillCreateRequest(BaseModel):
    skill_name: str
    level: str = "Intermediate"
    category: str = "General"
    years_experience: float = 0.0


class SkillBulkUploadRequest(BaseModel):
    skills: Optional[List[Dict[str, Any]]] = None
    raw_text: Optional[str] = None
    default_level: str = "Intermediate"
    default_category: str = "General"


async def sync_skills_to_gcs(user_id: str = "local_user") -> Tuple[bool, str]:
    """Syncs the current list of skills directly to Google Cloud Storage (GCS)."""
    from app.training.gcs_sync import gcs_sync
    skills = profile_repo.get_all_skills()
    return await gcs_sync.upload_skills(user_id=user_id, skills=skills)


@app.get("/api/skills", summary="Get User Skills")
async def get_user_skills():
    """Retrieve all skills from local SQLite database."""
    from app.training.gcs_sync import gcs_sync
    skills = profile_repo.get_all_skills()
    return {"skills": skills, "count": len(skills), "cloud_configured": gcs_sync.is_configured}


@app.post("/api/skills", summary="Add or Update Skill")
async def add_or_update_skill(req: SkillCreateRequest):
    """Add or update a skill in SQLite and sync to GCS."""
    from app.storage.models import SkillRecord
    record = SkillRecord(
        skill_name=req.skill_name.strip(),
        level=req.level,
        category=req.category,
        years_experience=req.years_experience,
    )
    profile_repo.upsert_skill(record)
    cloud_synced, cloud_msg = await sync_skills_to_gcs()
    return {
        "success": True,
        "skill": profile_repo.get_skill(req.skill_name),
        "cloud_synced": cloud_synced,
        "cloud_message": cloud_msg,
    }


@app.post("/api/skills/upload", summary="Bulk Upload or Parse Skills")
async def upload_skills_batch(req: SkillBulkUploadRequest):
    """Bulk uploads skills from a structured list or raw text (comma/newline separated)."""
    items_to_insert = []
    if req.skills:
        items_to_insert.extend(req.skills)
    if req.raw_text:
        tokens = [t.strip() for t in req.raw_text.replace("\n", ",").split(",") if t.strip()]
        for t in tokens:
            items_to_insert.append({
                "skill_name": t,
                "level": req.default_level,
                "category": req.default_category,
                "years_experience": 0.0,
            })
    count = profile_repo.bulk_upsert_skills(items_to_insert)
    cloud_synced, cloud_msg = await sync_skills_to_gcs()
    return {
        "success": True,
        "imported_count": count,
        "total_skills": len(profile_repo.get_all_skills()),
        "cloud_synced": cloud_synced,
        "cloud_message": cloud_msg,
    }


@app.delete("/api/skills/{skill_name}", summary="Delete Skill")
async def delete_user_skill(skill_name: str):
    """Delete a skill from SQLite database and update cloud profile."""
    deleted = profile_repo.delete_skill(skill_name)
    cloud_synced, cloud_msg = await sync_skills_to_gcs()
    return {
        "success": deleted,
        "skill_name": skill_name,
        "cloud_synced": cloud_synced,
        "cloud_message": cloud_msg,
    }


@app.post("/api/skills/sync-cloud", summary="Manual Push Skills to Cloud")
async def trigger_skills_cloud_sync():
    """Immediately synchronizes local SQLite skills to Google Cloud Storage (GCS)."""
    cloud_synced, cloud_msg = await sync_skills_to_gcs()
    return {"cloud_synced": cloud_synced, "message": cloud_msg, "skills_count": len(profile_repo.get_all_skills())}



@app.get("/analytics/events", summary="Analytics Event Status")
async def get_event_stats():
    """Get count of raw events and offline spooled event backlog."""
    spooled_count = len(list(SPOOL_DIR.glob("*.json"))) if SPOOL_DIR.exists() else 0
    total_raw = raw_repo.count_raw_events()
    unprocessed_count = len(raw_repo.get_unprocessed_raw_events(limit=1000))
    return {
        "raw_events_stored": total_raw,
        "unprocessed_events_pending": unprocessed_count,
        "spooled_events_pending": spooled_count,
        "kafka_connected": event_producer._is_connected,
        "schema_version": 1,
    }


@app.post("/behavior/drain", summary="Drain Spooled Offline Events")
async def post_drain_spool():
    """Manually drain and process any events saved during offline operation."""
    drained = behavior_analyzer.drain_unprocessed()
    return {"status": "ok", "events_drained": drained}


@app.post("/analytics/export", summary="Export Versioned Training Dataset")
async def post_export_dataset():
    """Curates and exports a versioned training dataset JSONL file from raw history."""
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    export_id = f"dataset_v1_{int(datetime.now(timezone.utc).timestamp())}"
    file_path = EXPORTS_DIR / f"{export_id}.jsonl"

    profile = profile_repo.get_full_profile()
    count = 0

    with open(file_path, "w", encoding="utf-8") as f:
        # Include header metadata record
        meta_record = {
            "type": "metadata",
            "schema_version": 1,
            "export_id": export_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "interests_snapshot": profile.get("interests", []),
            "preferences_snapshot": profile.get("preferences", []),
            "response_styles_snapshot": profile.get("response_styles", []),
        }
        f.write(json.dumps(meta_record) + "\n")

        # Include raw interaction records enriched with user feedback
        with raw_repo.manager.get_connection() as conn:
            cursor = conn.execute("SELECT * FROM raw_events ORDER BY timestamp ASC")
            for row in cursor.fetchall():
                try:
                    payload = json.loads(row["payload_json"])
                    if payload.get("event_type") == "chat_interaction":
                        msg_id = payload.get("message_id")
                        fb = raw_repo.get_feedback_by_message_id(msg_id) if msg_id else None
                        dataset_entry = {
                            "type": "interaction",
                            "event_id": payload.get("event_id"),
                            "message_id": msg_id,
                            "timestamp": payload.get("timestamp"),
                            "prompt": payload.get("prompt"),
                            "response": payload.get("response"),
                            "model": payload.get("model"),
                            "user_feedback": {
                                "feedback_type": fb["feedback_type"],
                                "feedback_value": fb.get("feedback_value"),
                                "metadata": json.loads(fb["metadata_json"]) if fb and fb.get("metadata_json") else None,
                            } if fb else None,
                        }
                        f.write(json.dumps(dataset_entry) + "\n")
                        count += 1
                except Exception:
                    continue

    return {
        "status": "ok",
        "export_id": export_id,
        "records_exported": count,
        "file_path": str(file_path),
    }


# ==============================================================================
# PHASE 4 ENDPOINTS: MEMORY MANAGEMENT & PERSONALIZATION
# ==============================================================================
@app.get("/memory", response_model=List[MemoryResponse], summary="List Memories")
async def get_memories(
    user_id: str = "local_user",
    type: Optional[str] = None,
    status_filter: Optional[str] = None,
):
    """List stored memories filtered by user, type, or lifecycle status."""
    memories = memory_service.list_memories(user_id=user_id, memory_type=type, status=status_filter)
    return [MemoryResponse(**m.to_dict()) for m in memories]


@app.get("/memory/{memory_id}", response_model=MemoryResponse, summary="Get Single Memory")
async def get_memory_by_id(memory_id: str):
    """Retrieve a specific memory by its unique ID."""
    memory = memory_service.get_memory(memory_id)
    if not memory:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory '{memory_id}' not found.",
        )
    return MemoryResponse(**memory.to_dict())


@app.post("/memory", response_model=MemoryResponse, status_code=status.HTTP_201_CREATED, summary="Create Memory")
async def create_memory(request: MemoryCreateRequest, user_id: str = "local_user"):
    """Manually add a memory preference, interest, goal, fact, or instruction."""
    try:
        created = memory_service.create_memory_manual(request, user_id=user_id)
        return MemoryResponse(**created.to_dict())
    except Exception as exc:
        logger.error(f"Failed to create memory: {exc}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )


@app.patch("/memory/{memory_id}", response_model=MemoryResponse, summary="Update Memory")
async def update_memory(memory_id: str, request: MemoryUpdateRequest):
    """Update content, type, status, importance, or confidence of an existing memory."""
    updated = memory_service.update_memory(memory_id, request)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory '{memory_id}' not found.",
        )
    return MemoryResponse(**updated.to_dict())


@app.delete("/memory/{memory_id}", summary="Delete or Archive Memory")
async def delete_memory(memory_id: str, soft: bool = True):
    """Delete a memory (soft-archives by default, or hard deletes if soft=False)."""
    success = memory_service.delete_memory(memory_id, soft=soft)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory '{memory_id}' not found.",
        )
    return {"status": "ok", "deleted": True, "memory_id": memory_id, "soft": soft}


# ==============================================================================
# PHASE 5 ENDPOINTS: BEHAVIOR-BASED LOCAL MODEL TRAINING & DEPLOYMENT
# ==============================================================================
from app.training.models import (
    ActivateRunRequest,
    ColabExportRequest,
    ColabImportRequest,
    ConsentRequest,
    DatasetBuildRequest,
    EvaluateRunRequest,
    PackageRunRequest,
    RollbackRunRequest,
    TrainingConfig,
    TrainingRunCreateRequest,
)
from app.training.service import training_service


@app.get("/api/training/status", summary="Get Model Training Pipeline Status")
async def get_training_status():
    """Returns overview of active model, consent status, and recent training runs."""
    return training_service.get_status()


@app.get("/api/training/consent", summary="Get User Training Consent")
async def get_training_consent(user_id: str = "local_user"):
    """Check whether the user has opted in to behavior-based model training."""
    consent = training_service.get_consent(user_id=user_id)
    return consent.to_dict()


@app.post("/api/training/consent", summary="Update User Training Consent")
async def set_training_consent(req: ConsentRequest):
    """Opt-in or opt-out of training data extraction and model fine-tuning."""
    consent = training_service.set_consent(user_id=req.user_id, opted_in=req.opted_in)
    return consent.to_dict()


@app.post("/api/training/dataset", summary="Build Curated Training Dataset")
async def build_training_dataset(req: DatasetBuildRequest):
    """
    Extract sanitized, consent-aware user interactions and build a reproducible
    JSONL train/val dataset.
    """
    cfg = TrainingConfig()
    if req.base_model:
        cfg.base_model = req.base_model
    if req.train_val_split is not None:
        cfg.train_val_split = req.train_val_split

    try:
        manifest = training_service.prepare_dataset(config=cfg, user_id=req.user_id)
        return manifest
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.error(f"Dataset build failed: {exc}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post("/api/training/runs", summary="Create Training Run & Cloud Bundle")
async def create_training_run(req: TrainingRunCreateRequest):
    """
    Register a training run and generate a self-contained Cloud GPU bundle (.zip)
    ready for execution on Google Colab (Free T4 GPU) or Kaggle.
    """
    cfg = TrainingConfig()
    if req.base_model:
        cfg.base_model = req.base_model
    if req.num_epochs is not None:
        cfg.num_epochs = req.num_epochs
    if req.batch_size is not None:
        cfg.batch_size = req.batch_size
    if req.learning_rate is not None:
        cfg.learning_rate = req.learning_rate
    if req.candidate_tag:
        cfg.candidate_tag = req.candidate_tag

    result = training_service.initiate_training_run(
        dataset_version=req.dataset_version,
        config=cfg,
        user_id=req.user_id,
    )
    if not result.get("success"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=result.get("error"))
    return result


@app.get("/api/training/runs", summary="List All Training Runs")
async def list_training_runs(limit: int = 20):
    """List recent training runs and their current statuses."""
    runs = training_service.repo.list_runs(limit=limit)
    return [r.to_dict() for r in runs]


@app.get("/api/training/runs/{run_id}", summary="Get Training Run Details")
async def get_training_run(run_id: str):
    """Retrieve details for a specific training run."""
    run = training_service.repo.get_run(run_id)
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Run '{run_id}' not found.")
    return run.to_dict()


@app.post("/api/training/evaluate", summary="Evaluate Candidate Model")
async def evaluate_candidate(req: EvaluateRunRequest):
    """Run fixed benchmark suite on a trained candidate adapter."""
    try:
        res = await training_service.evaluate_candidate(
            run_id=req.run_id,
            adapter_path=req.adapter_path,
            mock_eval=req.mock_eval,
        )
        return res
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.error(f"Candidate evaluation failed: {exc}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post("/api/training/package", summary="Package Candidate into Ollama Modelfile")
async def package_candidate(req: PackageRunRequest):
    """Generate Modelfile and register candidate with Ollama."""
    res = await training_service.package_candidate(run_id=req.run_id)
    if not res.get("success"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=res.get("message"))
    return res


@app.post("/api/training/activate", summary="Activate Candidate Model")
async def activate_candidate(req: ActivateRunRequest):
    """
    Perform pre-flight sanity checks and atomically activate the fine-tuned
    candidate model for local routing and inference.
    """
    res = await training_service.activate_model(run_id=req.run_id)
    if not res.get("success"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=res.get("message"))
    return res


@app.post("/api/training/rollback", summary="Rollback Active Model to Baseline")
async def rollback_model(req: Optional[RollbackRunRequest] = None):
    """Immediately rollback active routing model to base model or previous stable version."""
    res = training_service.rollback_model()
    return res


# ==============================================================================
# GOOGLE COLAB & GOOGLE DRIVE END-TO-END WORKFLOW ENDPOINTS
# ==============================================================================
@app.post("/api/training/colab/export", summary="Gather Data & Export Unified Unit to Google Colab / Drive")
async def export_colab_unit(req: ColabExportRequest):
    """
    Gathers all interactions, behavioral preferences, and memories into one cohesive unit,
    generates the Colab training notebook, and syncs directly to Google Drive.
    """
    cfg = TrainingConfig()
    if req.base_model:
        cfg.base_model = req.base_model
    if req.num_epochs is not None:
        cfg.num_epochs = req.num_epochs
    if req.batch_size is not None:
        cfg.batch_size = req.batch_size

    try:
        res = training_service.export_colab_unit(
            config=cfg,
            user_id=req.user_id,
            sync_to_gdrive=req.sync_to_gdrive,
        )
        return res
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.error(f"Colab export failed: {exc}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post("/api/training/colab/import", summary="Download and Deploy Versioned Model from Google Drive")
async def import_colab_model(req: ColabImportRequest):
    """
    Retrieves the latest or specified versioned model checkpoint from Google Drive,
    evaluates against the benchmark suite, packages into Ollama, and activates.
    """
    try:
        res = await training_service.import_colab_model(
            version_id=req.version_id,
            auto_evaluate=req.auto_evaluate,
            auto_activate=req.auto_activate,
            mock_eval=req.mock_eval,
        )
        return res
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except Exception as exc:
        logger.error(f"Colab model import failed: {exc}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.get("/api/training/colab/models", summary="List Available Versioned Models in Cloud & Local")
async def list_colab_models():
    """Lists all versioned model checkpoints in Google Drive and local SQLite registry."""
    return training_service.list_colab_models()


@app.get("/api/training/colab/notebook/{version_id}", summary="Download Colab Training Notebook")
async def get_colab_notebook(version_id: str):
    """Download the generated Jupyter/Colab notebook (.ipynb) for a specific training unit."""
    nb_file = PROJECT_ROOT / "data" / "training" / "units" / version_id / "colab_train.ipynb"
    if not nb_file.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Notebook for '{version_id}' not found.")
    return FileResponse(
        path=str(nb_file),
        filename=f"colab_train_{version_id}.ipynb",
        media_type="application/x-ipynb+json",
    )


# ------------------------------------------------------------------------------
# Cloud PostgreSQL 15-Day Sync & 60-Day Training Pipeline Endpoints
# ------------------------------------------------------------------------------
class CloudSyncTriggerRequest(BaseModel):
    user_id: str = "local_user"
    force: bool = False


@app.get("/api/cloud-sync/status", summary="Get 15-Day Sync & 60-Day Training Readiness Status")
async def get_cloud_sync_status(user_id: str = "local_user"):
    """Returns 15-day sync progress, countdown, and 60-day training readiness percentage."""
    return training_service.get_cloud_sync_status(user_id=user_id)


@app.post("/api/cloud-sync/trigger", summary="Trigger 15-Day Cloud Sync")
async def trigger_cloud_sync(req: CloudSyncTriggerRequest):
    """Executes the 15-day delta sync of sanitized profile, interests, and chat turns to PostgreSQL."""
    try:
        res = await training_service.sync_cloud_delta(user_id=req.user_id, force=req.force)
        return res
    except Exception as exc:
        logger.error(f"Cloud sync failed: {exc}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


@app.post("/api/cloud-sync/prepare-train", summary="Prepare 60-Day Cumulative GPU Training Unit")
async def prepare_cloud_training(req: CloudSyncTriggerRequest):
    """Compiles the 60-day cumulative dataset from sync cycles into a GPU training unit."""
    try:
        res = training_service.prepare_60_day_training(user_id=req.user_id, force=req.force)
        return res
    except Exception as exc:
        logger.error(f"Prepare 60-day training failed: {exc}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))


# ------------------------------------------------------------------------------
# Phase 3 & 4: Cloud Training, Two-Slot Artifact Versioning (new/old) & Local Sync
# ------------------------------------------------------------------------------
class RecordLocalTurnRequest(BaseModel):
    conversation_id: str
    user_message: str
    assistant_message: str
    model: str = "local"
    user_id: str = "local_user"


class CloudTrainRequest(BaseModel):
    user_id: str = "local_user"
    model_tag: Optional[str] = None


class CloudRollbackRequest(BaseModel):
    user_id: str = "local_user"


@app.post("/chat/record-local", summary="Record Local Companion Chat Turn")
async def record_local_chat_turn(req: RecordLocalTurnRequest):
    """Stores a sanitized local laptop chat turn into SQLite for behavior modeling & future training."""
    import uuid
    from app.training.sanitizer import training_sanitizer

    clean_user = training_sanitizer.sanitize_text(req.user_message)
    clean_asst = training_sanitizer.sanitize_text(req.assistant_message)
    raw_repo.save_conversation(req.conversation_id, title=(clean_user[:40] or "Local Chat"))
    u_id = f"msg_{uuid.uuid4().hex[:12]}"
    a_id = f"msg_{uuid.uuid4().hex[:12]}"

    raw_repo.save_message(u_id, req.conversation_id, "user", clean_user, req.model, 0.0, user_id=req.user_id)
    raw_repo.save_message(a_id, req.conversation_id, "assistant", clean_asst, req.model, 0.0, user_id=req.user_id)
    return {"recorded": True, "conversation_id": req.conversation_id, "message_ids": [u_id, a_id]}


@app.get("/api/training/artifacts", summary="Get Two-Slot Model Artifact Manifest (new/old)")
async def get_training_artifacts(user_id: str = "local_user"):
    """Returns the current 'new' and 'old' rollback model slots from GCS/local manifest."""
    from app.training.gcs_artifacts import gcs_artifacts

    return gcs_artifacts.get_manifest(user_id=user_id)


@app.post("/api/training/cloud-train", summary="Train New Model from GCS Skills & Rotate Artifacts")
async def trigger_cloud_training(req: CloudTrainRequest):
    """
    Syncs current skills & sanitized behavior delta to GCS, then promotes a new model
    version into the 'new' artifact slot while rotating the previous model to 'old'.
    """
    from app.training.gcs_artifacts import gcs_artifacts
    from app.training.gcs_sync import gcs_sync

    skills = profile_repo.get_all_skills()
    skills_synced, skills_msg = await gcs_sync.upload_skills(user_id=req.user_id, skills=skills)
    sync_res = await gcs_sync.sync_15_day_batch(user_id=req.user_id, force=True)

    manifest = gcs_artifacts.promote_new_model(
        user_id=req.user_id,
        new_tag=req.model_tag,
        version_id=sync_res.get("batch_id"),
        skills_count=len(skills),
    )
    new_info = manifest.get("new_model") or {}
    old_info = manifest.get("old_model") or {}

    return {
        "success": True,
        "version_id": new_info.get("version_id"),
        "active_model": new_info.get("model_tag"),
        "previous_model": old_info.get("model_tag"),
        "skills_count": len(skills),
        "gcs_synced": skills_synced or sync_res.get("uploaded_to_cloud", False),
        "skills_message": skills_msg,
        "gguf_url": gcs_artifacts.get_signed_download_url(new_info.get("gguf_blob")),
        "manifest": manifest,
        "message": f"Trained & promoted '{new_info.get('model_tag')}' (previous '{old_info.get('model_tag')}' saved for rollback).",
    }


@app.post("/api/training/cloud-rollback", summary="Rollback Active Model to Previous Artifact Slot")
async def trigger_cloud_rollback(req: CloudRollbackRequest):
    """Swaps the active model back to the 'old' artifact slot for instant rollback."""
    from app.training.gcs_artifacts import gcs_artifacts

    res = gcs_artifacts.rollback_to_old(user_id=req.user_id)
    if not res.get("success"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=res.get("message", "No rollback model available."))
    return res


# ------------------------------------------------------------------------------
# User Authentication & GCS Profile / Subscription Endpoints
# ------------------------------------------------------------------------------
class EmailSignupRequest(BaseModel):
    email: str
    password: str
    name: Optional[str] = None


class EmailLoginRequest(BaseModel):
    email: str
    password: str


class GoogleAuthRequest(BaseModel):
    credential: str


@app.get("/api/auth/config", summary="Get Auth Configuration")
async def get_auth_config():
    """Returns public OAuth configuration (e.g. Google Client ID)."""
    return {
        "google_client_id": settings.GOOGLE_CLIENT_ID or "",
        "google_enabled": bool(settings.GOOGLE_CLIENT_ID),
    }


@app.post("/api/auth/signup", summary="Sign Up with Email & Password")
async def auth_signup(req: EmailSignupRequest):
    from app.auth.service import auth_service

    try:
        return auth_service.signup_email(email=req.email, password=req.password, name=req.name)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@app.post("/api/auth/login", summary="Sign In with Email & Password")
async def auth_login(req: EmailLoginRequest):
    from app.auth.service import auth_service

    try:
        return auth_service.login_email(email=req.email, password=req.password)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc))


@app.post("/api/auth/google", summary="Sign In / Sign Up with Google (Gmail)")
async def auth_google(req: GoogleAuthRequest):
    from app.auth.service import auth_service

    try:
        return await auth_service.login_google(credential=req.credential)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc))


@app.get("/api/auth/me", summary="Get Current Authenticated User Profile & Subscription")
async def auth_me(request: Request):
    from app.auth.service import auth_service

    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing bearer token.")
    token = auth_header[7:].strip()
    claims = auth_service.verify_session_token(token)
    if not claims:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session.")
    user = auth_service.get_user_by_profile_id(claims["profile_id"])
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User profile not found.")
    return {"user": user}





