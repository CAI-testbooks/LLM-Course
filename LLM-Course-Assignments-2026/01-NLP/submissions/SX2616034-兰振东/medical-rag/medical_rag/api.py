from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import AppConfig, load_config
from .context import ContextOverflow
from .generation import BackendUnavailable
from .io import ROOT
from .pipeline import RagEngine
from .sessions import SessionStore


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    session_id: str | None = Field(default=None, max_length=64)
    background: str = Field(default="", max_length=200000)
    jurisdiction: str | None = Field(default=None, max_length=50)


def create_app(config: AppConfig | None = None, engine=None) -> FastAPI:
    config = config or load_config()
    sessions = SessionStore()

    @asynccontextmanager
    async def lifespan(app):
        if engine is not None:
            app.state.engine = engine
        else:
            app.state.engine = RagEngine(config)
        yield
        if engine is None:
            app.state.engine.close()

    app = FastAPI(title="中文医疗 RAG", version="0.1.0", lifespan=lifespan)
    app.state.sessions = sessions
    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

    @app.get("/")
    def home():
        return FileResponse(ROOT / "static/index.html")

    @app.get("/api/status")
    def status():
        current = app.state.engine
        return {
            "name": "中文医疗知识问答",
            "version": config.name,
            "backend": config.generation.backend,
            "model": config.generation.model,
            "retrieval": config.retrieval.mode,
            "max_context_tokens": config.generation.max_context_tokens,
            "context_capacity_status": "configured; see long-context verification receipt for measured support",
            "documents": current.store.metadata["document_count"],
            "chunks": current.store.metadata["chunk_count"],
            "embedding": current.store.metadata["embedding_state"]["kind"],
        }

    @app.post("/api/chat")
    def chat(request: ChatRequest):
        if not request.question.strip():
            raise HTTPException(status_code=422, detail="问题不能为空。")
        try:
            session = sessions.acquire(request.session_id)
            with session.lock:
                result = app.state.engine.ask(
                    request.question.strip(),
                    list(session.history),
                    request.background,
                    request.jurisdiction,
                )
                sessions.append(session, request.question.strip(), result["answer"])
                result["session_id"] = session.id
                # Raw output is retained only by explicit offline evaluation scripts.
                result.pop("raw_answer", None)
                result.pop("raw_llm_output", None)
                if result.get("reason") == "individual_treatment_boundary":
                    # Historical treatment text must not accompany a personal-treatment refusal.
                    result["retrieved"] = []
                return result
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        except ContextOverflow as e:
            raise HTTPException(status_code=413, detail=str(e)) from e
        except BackendUnavailable as e:
            raise HTTPException(status_code=503, detail=str(e)) from e

    @app.delete("/api/session/{session_id}")
    def clear(session_id: str):
        sessions.delete(session_id)
        return {"cleared": True}

    return app
