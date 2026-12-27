"""Course demo. Start with python -m uvicorn app:app --port 8000."""
from pathlib import Path
from urllib.error import URLError
from typing import Annotated, Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from rag import FACTS, MODEL, answer
from literature import catalog, counts
from disease import status as disease_status

ROOT=Path(__file__).resolve().parent
V5_REPORT = ROOT / "results/v5/report.html"
V6_REPORT = ROOT / "results/v6/report.html"
V4_REPORT = ROOT / "results/team-v4-report.html"
V3_REPORT = ROOT / "results/v3-report.html"
app=FastAPI(title="医疗领域 RAG 问答系统")
Question=Annotated[str,Field(min_length=1,max_length=500)]


class Turn(BaseModel):
    question: Question
    history: list[Question]=Field(default_factory=list,max_length=12)
    history_ids: list[Annotated[list[Annotated[str, Field(max_length=64)]], Field(max_length=3)]]=Field(default_factory=list,max_length=12)
    background: str=Field(default="",max_length=150000)
    collection: Literal["auto","disease","guide","service","literature"]="auto"
    strategy: Literal["baseline","hybrid"]="hybrid"


@app.get("/api/mode")
def mode():
    return {"model":MODEL, "guides":len(FACTS), "library":counts(), "disease":disease_status(),
            "report":any(path.is_file() for path in (V6_REPORT, V5_REPORT, V4_REPORT, V3_REPORT)),
            "topics":[row[0] for row in catalog().values()]}


@app.post("/api/ask")
def ask(turn: Turn):
    if not turn.question.strip():
        raise HTTPException(422, "请填写问题。")
    if turn.history_ids and len(turn.history_ids) != len(turn.history):
        raise HTTPException(422, "问题和引用历史必须逐轮对应。")
    try:
        return answer(turn.question,turn.history,background=turn.background,collection=turn.collection,
                      history_ids=turn.history_ids, strategy=turn.strategy)
    except (URLError,TimeoutError,RuntimeError,ValueError,KeyError) as exc:
        raise HTTPException(503,"推理未完成。请检查向量库、模型服务及上下文长度。") from exc


@app.get("/")
def home():
    return FileResponse(ROOT/"index.html")


@app.get("/evaluation")
def evaluation():
    if V6_REPORT.is_file():
        return FileResponse(V6_REPORT)
    return fifth_evaluation()


@app.get("/evaluation/v5")
def fifth_evaluation():
    if V5_REPORT.is_file():
        return FileResponse(V5_REPORT)
    return fourth_evaluation()


@app.get("/evaluation/v4")
def fourth_evaluation():
    report = V4_REPORT if V4_REPORT.is_file() else V3_REPORT
    if not report.is_file():
        raise HTTPException(404, "请先生成第三次迭代评测报告")
    return FileResponse(report)


@app.get("/evaluation/v3")
def old_evaluation():
    if not V3_REPORT.is_file():
        raise HTTPException(404, "请先生成第三次迭代评测报告")
    return FileResponse(V3_REPORT)


@app.get("/{asset}")
def assets(asset:str):
    if asset not in {"style.css","agent.js","evidence.js","ui.js"}:
        raise HTTPException(404)
    return FileResponse(ROOT/asset)
