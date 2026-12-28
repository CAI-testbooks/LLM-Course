# -*- coding: utf-8 -*-
"""全局配置：所有路径均基于本文件位置相对定位，不写死个人绝对路径。

项目根目录 = 本文件所在目录（即把整个作业目录放在任意位置都能直接运行）。
"""

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
CACHE_DIR = BASE_DIR / "cache"
RESULTS_DIR = BASE_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"

# 本地模型目录（默认放在项目同级 models/，避免权重进入项目目录被误提交）
MODEL_DIR = Path(os.environ.get("RAG_MODEL_DIR") or (BASE_DIR.parent / "models"))


def model_path(model_id: str) -> str:
    """优先使用本地已下载的模型目录；不存在时回退到 HuggingFace 模型 ID。"""
    local = MODEL_DIR / model_id.split("/")[-1]
    if (local / "config.json").exists():
        return str(local)
    return model_id

# ---------------------------------------------------------------- 数据文件
# 入库知识库（只允许这两份进入 Chroma）
KB_FILES = [
    "Long text diagnosis.json",
    "Cross modal diagnosis (ECG Text corresponding diagnosis).json",
]

# 评测集（严禁入库）
EVAL_FILES = {
    "cardiology": "Cardiology Knowledge (Basic Knowledge Q&A).json",
    "ecg_knowledge": "ECG Knowledge (Basic Q&A).json",
    "complex": "Complex diagnosis (analysis of difficult diseases).json",
    "medical_inquiry": "Medical inquiry, multiple rounds of dialogue between doctors and patients.json",
}

# ---------------------------------------------------------------- 分块参数
# 统一使用 bge-m3 tokenizer 计数（不用字符数冒充 token）
CHUNK_TOKENIZER = "BAAI/bge-m3"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 80
MIN_CHUNK_TOKENS = 12          # 低于该 token 数的碎片丢弃
CHUNK_VERSION = "v1"           # 分块实现版本，参与 manifest 校验

# ---------------------------------------------------------------- 检索索引
EMBED_CONFIG = {
    "main": {
        "model": "BAAI/bge-m3",
        "chroma_subdir": "ecg_bge_m3",
        "collection": "ecg_m3",
        "query_instruction": "",  # bge-m3 无需 query 前缀
    },
    "ablation": {
        "model": "BAAI/bge-small-zh-v1.5",
        "chroma_subdir": "ecg_bge_small_zh",
        "collection": "ecg_bge_small_zh",
        # bge-small-zh 官方建议中文短查询检索时使用该前缀指令
        "query_instruction": "为这个句子生成表示以用于检索相关文章：",
    },
}

DEFAULT_TOP_K = 4
# 默认检索方式：术语扩展使 BM25 能命中英文词项，默认使用 dense + BM25 的 RRF 混合检索
DEFAULT_RETRIEVAL_MODE = "hybrid"

# 中英术语扩展：把中文专科词映射为英文检索词（只作用于检索 query）。
# 可用 RAG_QUERY_EXPANSION=0 关闭，便于对照实验。
QUERY_EXPANSION = os.environ.get("RAG_QUERY_EXPANSION", "1").strip().lower() not in (
    "0", "false", "off", "no", "",
)

# 引用约束：Prompt 要求只引用回答实际使用的片段，避免把全部参考资料都列上。
STRICT_CITATIONS = os.environ.get("RAG_STRICT_CITATIONS", "1").strip().lower() not in (
    "0", "false", "off", "no", "",
)

# 多轮检索上下文：有对话历史时，把上一轮用户问题与当前问题一起送入检索。
# 单轮问题不受影响；可用 RAG_HISTORY_QUERY=0 关闭。
HISTORY_QUERY = os.environ.get("RAG_HISTORY_QUERY", "1").strip().lower() not in (
    "0", "false", "off", "no", "",
)

# ---------------------------------------------------------------- 生成模型
# 本机 2GB 显存无法加载 DeepSeek 开源权重，生成侧走 DeepSeek 官方 API。
# 支持两种协议：OpenAI 兼容（/v1）与 Anthropic 兼容（/anthropic）。
# 模型 ID 与协议均由环境变量覆盖，未设置时按可用密钥自动选择。
LLM_PROVIDER = os.environ.get("RAG_LLM_PROVIDER", "auto").strip().lower()
DEFAULT_MODEL_ID = (
    os.environ.get("DEEPSEEK_MODEL_ID")
    or os.environ.get("ANTHROPIC_MODEL")
    or "deepseek-chat"
).strip()
API_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").strip()
ANTHROPIC_BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").strip()

MAX_NEW_TOKENS = 1024
TEMPERATURE = 0.0
SEED = 20261120
# OpenAI 兼容端点下，推理型模型可设置 reasoning_effort；QA 场景取 low 控制延迟与成本。
# Anthropic 兼容端点默认关闭思维链（RAG_THINKING=disabled），不使用该参数。
REASONING_EFFORT = "low"

# Prompt 输入预算上限（模型真实上下文远大于此值，这里主动限制以控制成本；
# 真实上下文长度在运行时从 /v1/models 读取并打印）
PROMPT_TOKEN_BUDGET = 8192

# 固定拒答文本（与 Prompt 模板第 2 条一致）
REFUSAL_TEXT = "我无法回答该问题，现有资料没有相关内容"
REFUSAL_SENTENCE = "【我无法回答该问题，现有资料没有相关内容】"

DATA_5K_THRESHOLD = 5000

for d in (CHROMA_DIR, CACHE_DIR, RESULTS_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)
