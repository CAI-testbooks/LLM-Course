"""构造医疗 RAG 领域 LoRA/SFT 微调数据集（对应 T14）。

特点：
1. 严格防泄漏：从 kb_corpus.jsonl 采样并强制校验与 eval_in_domain.jsonl / eval_ood.jsonl 零交集。
2. 提示词与线上 RAGService 完全对齐：复用 SYSTEM_PROMPT_TEMPLATE 与 ContextBudgetManager 片段格式。
3. 样本配比均衡：
   - 约 70% 带精确 [n] 引用编号的医疗 RAG 问答（正确证据随机分布在不同序号，避免模型死记 [1]）
   - 约 20% [REFUSE] 拒答样本（含域外问题 + 医疗问题但检索证据不相关的负样本）
   - 约 10% 多轮追问样本（保持多轮指代理解能力）
4. 支持两种生成模式：
   - template（默认）：完全离线、确定性、零 API 费用，基于医生原答与自动引用校验生成；
   - distill：调用云端 DeepSeek 蒸馏回答并经 citation.py 严格过滤。

输出目录（默认 data/processed/sft/）：
- train.jsonl / valid.jsonl（mlx_lm.lora 原生 chat messages JSONL 格式）
- stats.json（数据统计与防泄漏校验记录）
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.ingestion.cmedqa import read_jsonl
from src.rag.citation import verify_and_extract_citations
from src.rag.service import SYSTEM_PROMPT_TEMPLATE
from src.retrieval.vectorstore import RetrievedChunk

DEFAULT_LOCAL_CONFIG = PROJECT_ROOT / "configs" / "config_local_qwen3.yaml"

# 独立于 eval_ood.jsonl 的训练专用域外问题种子库（构建时仍会与 eval_ood 做去重校验）
TRAIN_OOD_QUESTIONS: List[str] = [
    "Python 中列表推导式和生成器表达式的内存占用有什么区别？",
    "请帮我写一段 SQL 查询每个部门薪资最高的员工。",
    "TCP 三次握手和四次挥手分别发生在什么阶段？",
    "Docker 镜像分层缓存机制是如何加速构建的？",
    "Git 的 rebase 和 merge 在团队协作中各有什么适用场景？",
    "什么是 Transformer 中的多头自注意力机制？",
    "如何用二分查找在旋转排序数组中定位目标值？",
    "Redis 的 RDB 和 AOF 持久化策略分别有什么优缺点？",
    "请简要介绍一下明朝永乐年间的郑和下西洋。",
    "文艺复兴时期意大利佛罗伦萨的代表画家有哪些？",
    "秦始皇统一六国后推行了哪些度量衡与文字改革？",
    "请推荐三本适合零基础读者入门宏观经济学的书。",
    "股票市盈率 PE 和市净率 PB 分别衡量什么？",
    "央行降准和降息对市场流动性有什么不同影响？",
    "红烧肉怎样炒糖色才不容易发苦？",
    "家常清蒸鲈鱼一般需要蒸几分钟口感最嫩？",
    "去成都旅游三天，有哪些比较经典的行程安排？",
    "摄影中光圈、快门速度和 ISO 三者之间如何平衡曝光？",
    "羽毛球正手高远球发力不顺畅通常是什么原因？",
    "汽车轮胎胎压偏低会对油耗和行车安全产生什么影响？",
    "办理个人住房商业贷款转公积金贷款一般需要什么条件？",
    "劳动合同到期后用人单位不续签是否需要支付经济补偿？",
    "请帮我把这句话翻译成正式的商务英语邮件开头。",
    "考研政治复习一般建议从什么时候开始安排？",
    "线性代数中矩阵的特征值和特征向量有什么几何意义？",
    "地球同步轨道卫星的高度大约是多少公里？",
    "电动汽车的磷酸铁锂电池和三元锂电池有哪些主要差异？",
    "咖啡手冲时水温过高或研磨过细会导致什么风味问题？",
    "如何给家里的绿萝合理浇水和施肥避免黄叶？",
    "挑选机械键盘红轴、茶轴和青轴时应该怎么区分手感？",
]

FOLLOWUP_PROMPTS: List[str] = [
    "那在日常护理和注意事项方面，还有什么需要特别留意的？",
    "结合上面的情况，平时应该怎么配合调理或进一步处理？",
    "这种情况一般建议怎么处理会比较稳妥？",
]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；])\s*")


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").strip().lower())


def filter_leakage_free_kb(
    kb_records: Sequence[Dict[str, Any]],
    eval_in_domain: Sequence[Dict[str, Any]],
    eval_ood: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """严格剔除与评测集存在 question_id 或问题文本重叠的知识库记录。"""
    eval_qids: Set[str] = {
        str(item.get("question_id", "")).strip()
        for item in eval_in_domain
        if str(item.get("question_id", "")).strip()
    }
    eval_questions: Set[str] = {
        _norm_text(str(item.get("question", "")))
        for item in (*eval_in_domain, *eval_ood)
        if str(item.get("question", "")).strip()
    }

    safe_records: List[Dict[str, Any]] = []
    for rec in kb_records:
        qid = str(rec.get("question_id", "")).strip()
        q = str(rec.get("question", "")).strip()
        a = str(rec.get("answer", "")).strip()
        if not q or not a or len(a) < 20:
            continue
        if qid and qid in eval_qids:
            continue
        if _norm_text(q) in eval_questions:
            continue
        safe_records.append(rec)

    # 二次防泄漏断言
    safe_qids = {str(r.get("question_id", "")).strip() for r in safe_records}
    assert len(safe_qids & eval_qids) == 0, "检测到 SFT 候选语料与评测集存在 question_id 重叠！"
    return safe_records


def _record_to_chunk(rec: Dict[str, Any], score: float, max_chars: int = 420) -> RetrievedChunk:
    doc_id = str(rec.get("doc_id", "kb_unknown"))
    question = str(rec.get("question", "")).strip()
    answer = str(rec.get("answer", "")).strip()
    text = f"问题：{question}\n解答：{answer}"
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "…"
    return RetrievedChunk(
        chunk_id=f"{doc_id}_c0",
        doc_id=doc_id,
        text=text,
        score=score,
        metadata={
            "question_id": str(rec.get("question_id", "")),
            "question": question,
            "source": str(rec.get("source", "cMedQA2")),
        },
    )


def format_context_blocks(chunks: Sequence[RetrievedChunk]) -> str:
    """严格对齐 ContextBudgetManager.build 的参考资料拼接格式。"""
    blocks: List[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = f"[{idx}] (相似度: {chunk.score:.3f}, 来源: {chunk.doc_id})\n"
        blocks.append(f"{header}{chunk.text}")
    return "\n\n".join(blocks)


def _inject_citation(answer: str, cite_idx: int) -> str:
    """将医生原答整理为带规范半角引用 [n] 的回答，确保不越界、无重复标点。"""
    clean = re.sub(r"\s+", " ", answer.strip())
    if len(clean) > 360:
        clean = clean[:360].rstrip("，、； ") + "。"

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean) if s.strip()]
    if not sentences:
        return f"{clean}[{cite_idx}]"

    # 在首句和末句后紧跟 [cite_idx]（与 RAGService 规则一致）
    def _attach(sent: str) -> str:
        if sent[-1] in "。！？；":
            return f"{sent[:-1]}[{cite_idx}]{sent[-1]}"
        return f"{sent}[{cite_idx}]。"

    if len(sentences) == 1:
        return _attach(sentences[0])

    annotated: List[str] = []
    for i, sent in enumerate(sentences):
        if i == 0 or i == len(sentences) - 1:
            annotated.append(_attach(sent))
        else:
            annotated.append(sent)
    return "".join(annotated)


def build_positive_sample(
    target_rec: Dict[str, Any],
    distractor_recs: Sequence[Dict[str, Any]],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    """构造带精确 [k] 引用的正向医疗 RAG 问答样本。"""
    num_distractors = min(len(distractor_recs), rng.randint(2, 4))
    chosen_distractors = list(distractor_recs[:num_distractors])

    # 目标证据随机插入位置（不总是第 1 条，锻炼模型真正阅读编号）
    chunks: List[RetrievedChunk] = []
    target_score = round(rng.uniform(0.68, 0.94), 3)
    target_chunk = _record_to_chunk(target_rec, score=target_score)

    for d_rec in chosen_distractors:
        d_score = round(rng.uniform(0.18, 0.45), 3)
        chunks.append(_record_to_chunk(d_rec, score=d_score))

    insert_pos = rng.randint(0, len(chunks))
    chunks.insert(insert_pos, target_chunk)
    cite_idx = insert_pos + 1

    context_str = format_context_blocks(chunks)
    assistant_text = _inject_citation(str(target_rec["answer"]), cite_idx=cite_idx)

    # 通过线上同款引用校验器质检
    check = verify_and_extract_citations(assistant_text, chunks)
    if not check.citations or check.invalid_indices:
        return None

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(context=context_str)},
            {"role": "user", "content": str(target_rec["question"]).strip()},
            {"role": "assistant", "content": check.cleaned_answer},
        ],
        "meta": {"category": "in_domain_rag", "doc_id": target_rec.get("doc_id")},
    }


def build_refusal_sample(
    question: str,
    irrelevant_recs: Sequence[Dict[str, Any]],
    category: str,
    rng: random.Random,
) -> Dict[str, Any]:
    """构造 [REFUSE] 拒答样本（域外非医疗或医疗证据错配）。"""
    chunks = [
        _record_to_chunk(rec, score=round(rng.uniform(0.16, 0.32), 3))
        for rec in irrelevant_recs[: rng.randint(2, 4)]
    ]
    context_str = format_context_blocks(chunks)

    if category == "refusal_ood":
        reply = (
            "[REFUSE] 抱歉，您提出的问题不属于医疗健康领域，且当前参考医疗资料中"
            "没有相关依据，无法为您回答。"
        )
    else:
        reply = (
            "[REFUSE] 抱歉，当前检索到的参考医疗资料与您的具体问题不匹配，"
            "缺乏足够的可靠医疗依据，建议您补充症状信息或咨询正规医院专业医生。"
        )

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(context=context_str)},
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": reply},
        ],
        "meta": {"category": category},
    }


def build_multiturn_sample(
    target_rec: Dict[str, Any],
    distractor_recs: Sequence[Dict[str, Any]],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    """构造 2 轮医疗追问样本，保持多轮上下文引用一致性。"""
    answer = str(target_rec["answer"]).strip()
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer) if s.strip()]
    if len(sentences) < 2:
        return None

    chunks = [
        _record_to_chunk(rec, score=round(rng.uniform(0.18, 0.42), 3))
        for rec in distractor_recs[: rng.randint(2, 3)]
    ]
    target_chunk = _record_to_chunk(target_rec, score=round(rng.uniform(0.70, 0.93), 3))
    insert_pos = rng.randint(0, len(chunks))
    chunks.insert(insert_pos, target_chunk)
    cite_idx = insert_pos + 1

    mid = max(1, len(sentences) // 2)
    turn1_ans = _inject_citation("".join(sentences[:mid]), cite_idx=cite_idx)
    turn2_ans = _inject_citation("".join(sentences[mid:]), cite_idx=cite_idx)
    followup_q = rng.choice(FOLLOWUP_PROMPTS)

    check1 = verify_and_extract_citations(turn1_ans, chunks)
    check2 = verify_and_extract_citations(turn2_ans, chunks)
    if not check1.citations or not check2.citations or check1.invalid_indices or check2.invalid_indices:
        return None

    context_str = format_context_blocks(chunks)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(context=context_str)},
            {"role": "user", "content": str(target_rec["question"]).strip()},
            {"role": "assistant", "content": check1.cleaned_answer},
            {"role": "user", "content": followup_q},
            {"role": "assistant", "content": check2.cleaned_answer},
        ],
        "meta": {"category": "multiturn_rag", "doc_id": target_rec.get("doc_id")},
    }


def build_sft_dataset(
    kb_records: Sequence[Dict[str, Any]],
    eval_in_domain: Sequence[Dict[str, Any]],
    eval_ood: Sequence[Dict[str, Any]],
    total_samples: int = 800,
    valid_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """端到端生成防泄漏的 train / valid SFT 样本与统计报告。"""
    rng = random.Random(seed)
    safe_kb = filter_leakage_free_kb(kb_records, eval_in_domain, eval_ood)
    if len(safe_kb) < 10:
        raise ValueError(f"过滤后可用知识库样本过少（{len(safe_kb)} 条），无法构造 SFT 数据集。")

    pool = list(safe_kb)
    rng.shuffle(pool)

    n_pos = int(total_samples * 0.70)
    n_refusal = int(total_samples * 0.20)
    n_multiturn = max(0, total_samples - n_pos - n_refusal)
    n_refusal_ood = n_refusal // 2
    n_refusal_mismatch = n_refusal - n_refusal_ood

    eval_ood_norm = {_norm_text(str(x.get("question", ""))) for x in eval_ood}
    safe_ood_questions = [q for q in TRAIN_OOD_QUESTIONS if _norm_text(q) not in eval_ood_norm]

    def _sample_distractors(exclude_idx: int, k: int = 4) -> List[Dict[str, Any]]:
        picks: List[Dict[str, Any]] = []
        pool_len = len(pool)
        attempts = 0
        while len(picks) < k and attempts < k * 5:
            attempts += 1
            j = rng.randrange(pool_len)
            if j != exclude_idx:
                picks.append(pool[j])
        return picks

    all_samples: List[Dict[str, Any]] = []
    counts = {"in_domain_rag": 0, "refusal_ood": 0, "refusal_mismatch": 0, "multiturn_rag": 0}

    cursor = 0
    # 1. 正向带引用问答样本
    while counts["in_domain_rag"] < n_pos and cursor < len(pool):
        rec = pool[cursor]
        sample = build_positive_sample(rec, _sample_distractors(cursor), rng)
        cursor += 1
        if sample:
            all_samples.append(sample)
            counts["in_domain_rag"] += 1

    # 2. 域外拒答样本
    for i in range(n_refusal_ood):
        q = safe_ood_questions[i % len(safe_ood_questions)]
        if i >= len(safe_ood_questions):
            q = f"请问一下，{q}"
        distractors = _sample_distractors(-1)
        all_samples.append(build_refusal_sample(q, distractors, "refusal_ood", rng))
        counts["refusal_ood"] += 1

    # 3. 医疗问题但证据错配的拒答样本
    for _ in range(n_refusal_mismatch):
        idx = cursor % len(pool)
        rec = pool[idx]
        cursor += 1
        distractors = _sample_distractors(idx)
        all_samples.append(
            build_refusal_sample(str(rec["question"]), distractors, "refusal_mismatch", rng)
        )
        counts["refusal_mismatch"] += 1

    # 4. 多轮追问样本
    mt_attempts = 0
    while counts["multiturn_rag"] < n_multiturn and mt_attempts < len(pool):
        idx = cursor % len(pool)
        rec = pool[idx]
        cursor += 1
        mt_attempts += 1
        sample = build_multiturn_sample(rec, _sample_distractors(idx), rng)
        if sample:
            all_samples.append(sample)
            counts["multiturn_rag"] += 1

    rng.shuffle(all_samples)
    valid_size = max(1, int(len(all_samples) * valid_ratio))
    valid_samples = all_samples[:valid_size]
    train_samples = all_samples[valid_size:]

    stats = {
        "seed": seed,
        "safe_kb_pool_size": len(safe_kb),
        "total_samples": len(all_samples),
        "train_samples": len(train_samples),
        "valid_samples": len(valid_samples),
        "category_counts": counts,
        "leakage_verified": True,
    }
    return train_samples, valid_samples, stats


def _score_citation_coverage(answer: str, chunks: Sequence[RetrievedChunk]) -> float:
    """估算单条回答对高分参考资料（score>=0.45）的引用 F1，用于蒸馏样本质检。"""
    check = verify_and_extract_citations(answer, list(chunks))
    if not check.citations or check.invalid_indices:
        return 0.0
    ans_chars = set(re.sub(r"\[\d+\]|\s+", "", check.cleaned_answer))
    supported = 0
    for c in check.citations:
        chunk_chars = set(re.sub(r"\s+", "", c.text))
        if len(ans_chars & chunk_chars) >= 8:
            supported += 1
    precision = supported / len(check.citations)
    relevant = [c for c in chunks if c.score >= 0.45]
    denom = max(1, min(len(relevant), 3))
    recall = min(1.0, len(check.citations) / denom)
    return (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


def build_distilled_sft_dataset(
    kb_records: Sequence[Dict[str, Any]],
    eval_in_domain: Sequence[Dict[str, Any]],
    eval_ood: Sequence[Dict[str, Any]],
    retriever: Any,
    teacher_client: Any,
    total_samples: int = 300,
    valid_ratio: float = 0.1,
    seed: int = 42,
    min_citation_f1: float = 0.85,
    max_workers: int = 6,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """使用真实 V2 混合检索 + DeepSeek 教师蒸馏构造高质量多证据 SFT 数据集。"""
    rng = random.Random(seed)
    safe_kb = filter_leakage_free_kb(kb_records, eval_in_domain, eval_ood)
    if len(safe_kb) < 20:
        raise ValueError(f"过滤后可用知识库样本过少（{len(safe_kb)} 条）。")

    pool = list(safe_kb)
    rng.shuffle(pool)

    # 仅保留少量纯域外拒答（5%），不引入医疗证据错配拒答以免小模型学到“无原题即拒答”的捷径
    n_pos = int(total_samples * 0.85)
    n_refusal = int(total_samples * 0.05)
    n_multiturn = max(0, total_samples - n_pos - n_refusal)
    n_refusal_ood = n_refusal
    n_refusal_mismatch = 0

    # 预先用真实 V2 检索器召回候选问题对应的 Top-5 证据（检索器在主线程顺序调用更稳）
    candidate_limit = min(len(pool), int(n_pos * 1.45) + 20)
    retrieved_jobs: List[Tuple[Dict[str, Any], List[RetrievedChunk], str]] = []
    for rec in pool[:candidate_limit]:
        q = str(rec["question"]).strip()
        raw_chunks = retriever.search(q, top_k=5)
        if not raw_chunks or raw_chunks[0].score < 0.35:
            continue
        filtered = [c for c in raw_chunks if c.score >= 0.15] or [raw_chunks[0]]
        context_str = format_context_blocks(filtered)
        retrieved_jobs.append((rec, filtered, context_str))
        if len(retrieved_jobs) >= int(n_pos * 1.3):
            break

    print(f"[Distill] 已完成 {len(retrieved_jobs)} 条真实 V2 检索，开始并发调用教师模型蒸馏（目标 {n_pos} 条）...")

    def _distill_one(job: Tuple[Dict[str, Any], List[RetrievedChunk], str]) -> Optional[Dict[str, Any]]:
        rec, chunks, context_str = job
        q = str(rec["question"]).strip()
        sys_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context_str)
        # 引导教师模型综合多条高分证据且保持精炼科普风格
        teacher_messages = [
            {
                "role": "system",
                "content": sys_prompt
                + "\n5. 当有多条高相关【参考医疗资料】时，请综合提炼关键诊疗与护理要点，用精炼通顺的 100-260 字中文直接作答，避免冗长分点模板，并在对应结论后规范标注 `[1]`、`[2]` 等引用编号。",
            },
            {"role": "user", "content": q},
        ]
        try:
            resp = teacher_client.chat(teacher_messages, temperature=0.2, max_tokens=512)
        except Exception:
            return None
        ans = resp.content.strip()
        if not ans or ans.startswith("[REFUSE]"):
            return None
        if len(ans) < 30 or len(ans) > 480:
            return None
        cite_f1 = _score_citation_coverage(ans, chunks)
        if cite_f1 < min_citation_f1:
            return None
        check = verify_and_extract_citations(ans, chunks)
        if not check.citations or check.invalid_indices:
            return None
        # 训练时写入标准线上 SYSTEM_PROMPT_TEMPLATE，保证与推理完全一致
        return {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": q},
                {"role": "assistant", "content": check.cleaned_answer},
            ],
            "meta": {
                "category": "distill_in_domain_rag",
                "doc_id": rec.get("doc_id"),
                "citation_f1": round(cite_f1, 4),
                "citation_count": len(check.citations),
            },
        }

    pos_samples: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_distill_one, job) for job in retrieved_jobs]
        for fut in as_completed(futures):
            sample = fut.result()
            if sample is not None:
                pos_samples.append(sample)
                if len(pos_samples) >= n_pos:
                    break

    counts = {
        "distill_in_domain_rag": len(pos_samples),
        "refusal_ood": 0,
        "refusal_mismatch": 0,
        "multiturn_rag": 0,
    }
    all_samples: List[Dict[str, Any]] = list(pos_samples)

    def _sample_distractors(exclude_idx: int, k: int = 4) -> List[Dict[str, Any]]:
        picks: List[Dict[str, Any]] = []
        pool_len = len(pool)
        attempts = 0
        while len(picks) < k and attempts < k * 5:
            attempts += 1
            j = rng.randrange(pool_len)
            if j != exclude_idx:
                picks.append(pool[j])
        return picks

    # 拒答样本（域外 + 医疗证据错配）
    eval_ood_norm = {_norm_text(str(x.get("question", ""))) for x in eval_ood}
    safe_ood_questions = [q for q in TRAIN_OOD_QUESTIONS if _norm_text(q) not in eval_ood_norm]
    for i in range(n_refusal_ood):
        q = safe_ood_questions[i % len(safe_ood_questions)]
        if i >= len(safe_ood_questions):
            q = f"请问一下，{q}"
        all_samples.append(build_refusal_sample(q, _sample_distractors(-1), "refusal_ood", rng))
        counts["refusal_ood"] += 1

    cursor = candidate_limit % len(pool)
    for _ in range(n_refusal_mismatch):
        idx = cursor % len(pool)
        rec = pool[idx]
        cursor += 1
        all_samples.append(
            build_refusal_sample(str(rec["question"]), _sample_distractors(idx), "refusal_mismatch", rng)
        )
        counts["refusal_mismatch"] += 1

    # 多轮追问样本
    mt_attempts = 0
    while counts["multiturn_rag"] < n_multiturn and mt_attempts < len(pool):
        idx = cursor % len(pool)
        rec = pool[idx]
        cursor += 1
        mt_attempts += 1
        sample = build_multiturn_sample(rec, _sample_distractors(idx), rng)
        if sample:
            all_samples.append(sample)
            counts["multiturn_rag"] += 1

    rng.shuffle(all_samples)
    valid_size = max(1, int(len(all_samples) * valid_ratio))
    valid_samples = all_samples[:valid_size]
    train_samples = all_samples[valid_size:]

    avg_cites = (
        sum(s["meta"]["citation_count"] for s in pos_samples) / max(1, len(pos_samples))
    )
    stats = {
        "mode": "distill",
        "seed": seed,
        "safe_kb_pool_size": len(safe_kb),
        "total_samples": len(all_samples),
        "train_samples": len(train_samples),
        "valid_samples": len(valid_samples),
        "category_counts": counts,
        "avg_distill_citations": round(avg_cites, 2),
        "min_citation_f1": min_citation_f1,
        "leakage_verified": True,
    }
    return train_samples, valid_samples, stats


def write_mlx_jsonl(samples: Iterable[Dict[str, Any]], path: Path) -> None:
    """以 mlx_lm.lora 要求的 chat messages JSONL 格式落盘。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in samples:
            row = {"messages": item["messages"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="构造医疗 RAG LoRA/SFT 微调数据集（T14）")
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_LOCAL_CONFIG),
        help="配置文件路径（默认 configs/config_local_qwen3.yaml）",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("template", "distill"),
        default="template",
        help="生成模式：template（离线模板）或 distill（真实 V2 混合检索 + DeepSeek 教师蒸馏）",
    )
    parser.add_argument("--total-samples", type=int, default=800, help="生成 SFT 总样本数（默认 800）")
    parser.add_argument("--valid-ratio", type=float, default=0.1, help="验证集比例（默认 0.1）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--min-citation-f1", type=float, default=0.85, help="distill 模式下最低引用 F1 阈值")
    parser.add_argument("--workers", type=int, default=6, help="distill 模式并发请求数")
    parser.add_argument("--output-dir", type=str, default=None, help="输出目录（默认读 finetune.sft_data_dir）")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    processed_dir = PROJECT_ROOT / cfg.get("data", {}).get("processed_dir", "data/processed")
    out_dir = Path(
        args.output_dir or (PROJECT_ROOT / cfg.get("finetune", {}).get("sft_data_dir", "data/processed/sft"))
    )

    kb_path = processed_dir / "kb_corpus.jsonl"
    eval_in_path = processed_dir / "eval_in_domain.jsonl"
    eval_ood_path = processed_dir / "eval_ood.jsonl"

    if not kb_path.exists():
        raise FileNotFoundError(f"未找到知识库文件 {kb_path}，请先运行 python scripts/prepare_data.py")

    kb_records = read_jsonl(kb_path)
    eval_in = read_jsonl(eval_in_path) if eval_in_path.exists() else []
    eval_ood = read_jsonl(eval_ood_path) if eval_ood_path.exists() else []

    if args.mode == "distill":
        from src.llm.client import LLMClient
        from src.retrieval import create_retriever

        default_cfg = load_config()
        retriever = create_retriever(default_cfg)
        teacher_client = LLMClient.from_config(default_cfg)
        train_samples, valid_samples, stats = build_distilled_sft_dataset(
            kb_records=kb_records,
            eval_in_domain=eval_in,
            eval_ood=eval_ood,
            retriever=retriever,
            teacher_client=teacher_client,
            total_samples=args.total_samples,
            valid_ratio=args.valid_ratio,
            seed=args.seed,
            min_citation_f1=args.min_citation_f1,
            max_workers=args.workers,
        )
    else:
        train_samples, valid_samples, stats = build_sft_dataset(
            kb_records=kb_records,
            eval_in_domain=eval_in,
            eval_ood=eval_ood,
            total_samples=args.total_samples,
            valid_ratio=args.valid_ratio,
            seed=args.seed,
        )

    write_mlx_jsonl(train_samples, out_dir / "train.jsonl")
    write_mlx_jsonl(valid_samples, out_dir / "valid.jsonl")
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[SFT 数据构造完成] 输出目录: {out_dir}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
