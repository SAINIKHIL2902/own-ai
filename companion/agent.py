"""
own-ai-agent: Lightweight Local Laptop Companion Daemon (Port 11435)
Manages local Ollama on 127.0.0.1:11434, proxies browser-to-local inference,
and handles model download, activation, old-model cleanup, and rollback.
"""

import asyncio
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("own-ai-companion")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
COMPANION_HOST = os.getenv("COMPANION_HOST", "127.0.0.1")
COMPANION_PORT = int(os.getenv("COMPANION_PORT", "11435"))
DEFAULT_LOCAL_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")

DATA_DIR = Path(os.getenv("OWN_AI_COMPANION_DIR", str(Path.home() / ".own-ai")))
MODELS_DIR = DATA_DIR / "models"
STATE_FILE = DATA_DIR / "companion_state.json"

app = FastAPI(title="Own-AI Local Companion", version="1.0.0")

# Allow the hosted Own-AI website (GKE / custom domain / localhost) to call 127.0.0.1:11435
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_private_network_access_header(request, call_next):
    """Required by Chrome Private Network Access when a public origin calls 127.0.0.1."""
    response = await call_next(request)
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


class LocalChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Dict[str, str]]


class ModelInstallRequest(BaseModel):
    model_tag: str
    gguf_url: Optional[str] = None
    modelfile_content: Optional[str] = None
    previous_model_tag: Optional[str] = None


class ModelRollbackRequest(BaseModel):
    rollback_tag: str
    gguf_url: Optional[str] = None
    current_tag: Optional[str] = None


def load_state() -> Dict[str, Any]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"active_model": DEFAULT_LOCAL_MODEL, "previous_model": None}


def save_state(state: Dict[str, Any]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


async def get_installed_models() -> tuple[bool, List[str]]:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            res = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            if res.status_code == 200:
                models = [m["name"] for m in res.json().get("models", []) if "name" in m]
                return True, models
    except Exception:
        pass
    return False, []


def ensure_ollama_started() -> bool:
    """Starts `ollama serve` in the background only if not already reachable."""
    try:
        res = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=1.5)
        if res.status_code == 200:
            return True
    except Exception:
        pass

    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        return False
    try:
        subprocess.Popen(
            [ollama_bin, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True
    except Exception as exc:
        logger.warning(f"Could not start ollama serve: {exc}")
        return False


def _safe_tag_filename(tag: str) -> str:
    return tag.replace(":", "_").replace("/", "_")


async def delete_ollama_model(tag: str) -> bool:
    if not tag:
        return False
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            res = await client.request("DELETE", f"{OLLAMA_BASE_URL}/api/delete", json={"name": tag})
            if res.status_code in (200, 404):
                safe_name = _safe_tag_filename(tag)
                for ext in (".gguf", ".Modelfile"):
                    old_file = MODELS_DIR / f"{safe_name}{ext}"
                    if old_file.exists():
                        old_file.unlink()
                return True
    except Exception as exc:
        logger.warning(f"Failed to delete previous model '{tag}': {exc}")
    return False


@app.get("/local/health")
async def local_health():
    connected, models = await get_installed_models()
    state = load_state()
    active = state.get("active_model")
    if active not in models and models:
        active = models[0]
    return {
        "ready": connected and len(models) > 0,
        "ollama_connected": connected,
        "active_model": active,
        "previous_model": state.get("previous_model"),
        "installed_models": models,
    }


@app.post("/local/chat")
async def local_chat(req: LocalChatRequest):
    connected, models = await get_installed_models()
    if not connected:
        raise HTTPException(status_code=503, detail="Local Ollama is not running on port 11434.")

    state = load_state()
    target_model = req.model or state.get("active_model") or (models[0] if models else DEFAULT_LOCAL_MODEL)

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            res = await client.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={"model": target_model, "messages": req.messages, "stream": False},
            )
            if res.status_code == 404:
                raise HTTPException(status_code=404, detail=f"Model '{target_model}' not found in local Ollama.")
            if res.status_code != 200:
                raise HTTPException(status_code=502, detail=f"Local Ollama error: {res.text}")
            data = res.json()
            content = data.get("message", {}).get("content", "")
            return {
                "response": content,
                "model": data.get("model", target_model),
                "provider": "local",
            }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Local chat failed: {exc}") from exc


@app.post("/local/models/install")
async def install_local_model(req: ModelInstallRequest):
    """Downloads/pulls a new model into local Ollama and deletes the previous model to save disk space."""
    connected, _ = await get_installed_models()
    if not connected:
        raise HTTPException(status_code=503, detail="Local Ollama is not running on port 11434.")

    state = load_state()
    prev_tag = req.previous_model_tag or state.get("active_model")

    if req.gguf_url:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = _safe_tag_filename(req.model_tag)
        gguf_path = MODELS_DIR / f"{safe_name}.gguf"
        modelfile_path = MODELS_DIR / f"{safe_name}.Modelfile"

        async with httpx.AsyncClient(timeout=300.0, follow_redirects=True) as client:
            async with client.stream("GET", req.gguf_url) as stream:
                if stream.status_code != 200:
                    raise HTTPException(status_code=502, detail=f"Failed to download model: HTTP {stream.status_code}")
                with gguf_path.open("wb") as f:
                    async for chunk in stream.aiter_bytes(chunk_size=1024 * 1024):
                        f.write(chunk)

        modelfile_body = req.modelfile_content or f"FROM {gguf_path}\nPARAMETER temperature 0.7\n"
        modelfile_path.write_text(modelfile_body, encoding="utf-8")

        ollama_bin = shutil.which("ollama")
        if not ollama_bin:
            raise HTTPException(status_code=500, detail="ollama CLI not found in PATH.")
        proc = await asyncio.to_thread(
            subprocess.run,
            [ollama_bin, "create", req.model_tag, "-f", str(modelfile_path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise HTTPException(status_code=500, detail=f"ollama create failed: {proc.stderr}")
    else:
        async with httpx.AsyncClient(timeout=600.0) as client:
            res = await client.post(f"{OLLAMA_BASE_URL}/api/pull", json={"name": req.model_tag, "stream": False})
            if res.status_code != 200:
                raise HTTPException(status_code=502, detail=f"Ollama pull failed: {res.text}")

    deleted_previous = False
    if prev_tag and prev_tag != req.model_tag:
        deleted_previous = await delete_ollama_model(prev_tag)

    state["previous_model"] = prev_tag if prev_tag != req.model_tag else state.get("previous_model")
    state["active_model"] = req.model_tag
    save_state(state)

    return {
        "success": True,
        "active_model": req.model_tag,
        "deleted_previous_model": prev_tag if deleted_previous else None,
    }


@app.post("/local/models/rollback")
async def rollback_local_model(req: ModelRollbackRequest):
    """Installs/activates the rollback model and removes the unwanted current model."""
    connected, installed_models = await get_installed_models()
    if not connected:
        raise HTTPException(status_code=503, detail="Local Ollama is not running on port 11434.")

    state = load_state()
    target_tag = req.rollback_tag or state.get("previous_model")
    if not target_tag:
        raise HTTPException(status_code=400, detail="No rollback model tag available.")
    current_tag = req.current_tag or state.get("active_model")

    # If rollback model is already present locally and no new GGUF URL was given, switch immediately
    if not req.gguf_url and target_tag in installed_models:
        deleted_current = False
        if current_tag and current_tag != target_tag:
            deleted_current = await delete_ollama_model(current_tag)
        state["active_model"] = target_tag
        state["previous_model"] = current_tag if current_tag != target_tag else state.get("previous_model")
        save_state(state)
        return {
            "success": True,
            "active_model": target_tag,
            "deleted_previous_model": current_tag if deleted_current else None,
        }

    install_req = ModelInstallRequest(
        model_tag=target_tag,
        gguf_url=req.gguf_url,
        previous_model_tag=current_tag,
    )
    return await install_local_model(install_req)


if __name__ == "__main__":
    import uvicorn

    ensure_ollama_started()
    logger.info(f"Starting Own-AI Local Companion on http://{COMPANION_HOST}:{COMPANION_PORT}")
    uvicorn.run(app, host=COMPANION_HOST, port=COMPANION_PORT)
