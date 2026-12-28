"""交互日志与失败回流。

每次问答（问题 / 改写 / 命中片段摘要 / 答案 / 引用校验 / 支持率）都会追加到
data/logs/interactions.jsonl，界面上的 👍/👎 反馈追加到 data/logs/feedback.jsonl。

用途：
- 统计真实提问分布（哪些问题被拒答、哪些引用弱支撑、平均耗时）
- 把「用户点没帮助 / 报错 / 弱支撑 / 引用无效 / 格式缺失」的会话导出为
  评估集候选（data/logs/eval_candidates.jsonl），人工标注后并入 eval_cases.json

日志目录 data/logs/ 已被 .gitignore 忽略，不会随代码上传。
写入失败不应影响问答主流程，调用方负责 try/except。
"""

import json
import os
import uuid
from datetime import datetime

LOG_DIR = os.path.join("data", "logs")
INTERACTION_FILE = os.path.join(LOG_DIR, "interactions.jsonl")
FEEDBACK_FILE = os.path.join(LOG_DIR, "feedback.jsonl")

FORMAT_LABELS = ("结论", "机理", "影响因素", "局限")


def _now():
    return datetime.now().isoformat(timespec="seconds")


def new_id():
    return datetime.now().strftime("%Y%m%d%H%M%S") + "-" + uuid.uuid4().hex[:6]


def _append(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def log_interaction(answer, hits, meta, question, seconds=None, error=None):
    """记录一次问答，返回记录 id。

    answer 为 None / hits 为 [] 时也能记录（例如报错或被拒答）。
    """
    meta = meta or {}
    intent = meta.get("intent") or {}
    cite = meta.get("citations") or {}
    support = meta.get("citation_support") or {}
    record = {
        "type": "interaction",
        "id": new_id(),
        "ts": _now(),
        "question": question,
        "rewritten": meta.get("question"),
        "rewrite_reason": meta.get("rewrite_reason"),
        "process": meta.get("process"),
        "process_switched": bool(meta.get("process_switched")),
        "intent": intent.get("label"),
        "intent_reason": intent.get("reason"),
        "queries": meta.get("queries") or [],
        "rejected": not hits,
        "hits": [
            {
                "rank": i,
                "source": (h.get("metadata") or {}).get("source"),
                "title": (h.get("metadata") or {}).get("title"),
                "process": (h.get("metadata") or {}).get("process"),
                "distance": round(float(h.get("distance") or 0.0), 4),
                "snippet": (h.get("text") or "")[:80],
            }
            for i, h in enumerate(hits or [], 1)
        ],
        "answer": answer if isinstance(answer, str) else None,
        "cite_ok": cite.get("ok"),
        "cite_invalid": cite.get("invalid") or [],
        "support_rate": support.get("support_rate"),
        "support_total": support.get("total"),
        "support_bad": support.get("bad") or [],
        "repairs": len(meta.get("citation_repairs") or []),
        "seconds": None if seconds is None else round(float(seconds), 2),
        "error": error,
    }
    _append(INTERACTION_FILE, record)
    return record["id"]


def log_feedback(record_id, rating, comment=None):
    """记录对某次回答的反馈。rating: "up" / "down"。"""
    record = {
        "type": "feedback",
        "id": new_id(),
        "ts": _now(),
        "ref": record_id,
        "rating": rating,
    }
    if comment:
        record["comment"] = comment
    _append(FEEDBACK_FILE, record)
    return record["id"]


def _read(path):
    if not os.path.exists(path):
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def load_interactions(path=None):
    path = path or INTERACTION_FILE
    return [r for r in _read(path) if r.get("type") == "interaction"]


def load_feedback(path=None):
    path = path or FEEDBACK_FILE
    return [r for r in _read(path) if r.get("type") == "feedback"]


def failure_reasons(record, feedback_by_ref=None):
    """返回一条问答的问题标签列表；空列表表示看起来正常。"""
    reasons = []
    rating = (feedback_by_ref or {}).get(record.get("id"))
    if rating == "down":
        reasons.append("用户反馈没帮助")
    if record.get("error"):
        reasons.append("运行报错")
    if record.get("cite_ok") is False:
        reasons.append("引用无效")
    support_rate = record.get("support_rate")
    if support_rate is not None and support_rate < 1.0:
        reasons.append("存在弱支撑引用")
    answer = record.get("answer") or ""
    if answer and any(label not in answer for label in FORMAT_LABELS):
        reasons.append("四行格式缺失")
    if record.get("rejected") and not record.get("intent"):
        reasons.append("被拒答")
    return reasons
