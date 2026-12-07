"""Course demo. Start with python -m uvicorn app:app --port 8000."""
from pathlib import Path
from urllib.error import URLError
from typing import Annotated, Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from rag import MODEL, answer

ROOT=Path(__file__).resolve().parent
app=FastAPI(title="知压 · 中文医疗 RAG")
Question=Annotated[str,Field(min_length=1,max_length=500)]


class Turn(BaseModel):
    question: Question
    history: list[Question]=Field(default_factory=list,max_length=12)
    background: str=Field(default="",max_length=150000)
    collection: Literal["guide","service"]="guide"


@app.get("/api/mode")
def mode():
    return {"model":MODEL}


@app.post("/api/ask")
def ask(turn: Turn):
    try:
        return answer(turn.question,turn.history,background=turn.background,collection=turn.collection)
    except (URLError,TimeoutError,RuntimeError,ValueError,KeyError) as exc:
        raise HTTPException(503,"推理未完成。请检查向量库、模型服务及上下文长度。") from exc


@app.get("/")
def home():
    return FileResponse(ROOT/"index.html")


@app.get("/{asset}")
def assets(asset:str):
    if asset not in {"style.css","agent.js","evidence.js","ui.js"}:
        raise HTTPException(404)
    return FileResponse(ROOT/asset)
