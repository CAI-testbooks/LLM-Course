import json
import os

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
# 辅助模型：追问改写与检索式扩展使用。不设时与 LLM_MODEL 相同。
# 微调生成模型后如果改写/扩展质量下降，可把 AUX_MODEL 指回基座，
# 避免微调污染检索链路。
AUX_MODEL = os.getenv("AUX_MODEL", LLM_MODEL)
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")

HF_DATASET_ID = os.getenv("HF_DATASET_ID", "ppak10/Additive-Manufacturing-Benchmark")
HF_DATASET_CONFIG = os.getenv("HF_DATASET_CONFIG", "").strip()
# 默认跳过纯图像配置：它们的文本只有标签名，对问答无价值，且流式读取会传输大量图像字节。
HF_SKIP_CONFIGS = os.getenv("HF_SKIP_CONFIGS", "fdm_3d_printing_defect,machines")
OPENALEX_PER_QUERY = int(os.getenv("OPENALEX_PER_QUERY", "30"))
OPENALEX_MAILTO = os.getenv("OPENALEX_MAILTO", "").strip()

_docs_dir = os.getenv("DOCUMENTS_DIR", "documents")
DOCUMENTS_DIR = _docs_dir if os.path.isabs(_docs_dir) else os.path.join(BASE_DIR, _docs_dir)
# 切块长度：900 字符的块会混进多个论点，向量被平均掉，"为什么"类问题命中率低。
# 450 字符左右通常刚好一段一论点。
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "450"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

_chroma_path = os.getenv("CHROMA_PATH", "./chroma_db")
CHROMA_PATH = _chroma_path if os.path.isabs(_chroma_path) else os.path.join(BASE_DIR, _chroma_path)
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "am_knowledge")

# 检索距离阈值（1 - 余弦相似度）：超过该值视为证据不足，直接拒答。
# 由 eval.py 在 16 条正例 / 2 条领域外用例上标定：相关命中 0.22–0.44，
# 领域外问题 0.53–0.57，取 0.50 作分界。语料变化后应重新跑 eval 校准。
# 设为 0 或负数关闭拒答。
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.50"))

DEFAULT_PROCESS_FILE = os.path.join(BASE_DIR, "amrag", "processes.json")
PROCESS_FILE = os.getenv("PROCESS_FILE", DEFAULT_PROCESS_FILE)

# 可选：交叉编码器重排（rerank）。配置本地模型目录（绝对路径或相对项目根目录）后启用，
# 例如 RERANK_MODEL=D:/111/models/bge-reranker-base；不配置或加载失败时自动跳过。
_rerank_dir = os.getenv("RERANK_MODEL", "").strip()
if _rerank_dir and not os.path.isabs(_rerank_dir):
    _rerank_dir = os.path.join(BASE_DIR, _rerank_dir)
RERANK_MODEL = _rerank_dir
RERANK_POOL = int(os.getenv("RERANK_POOL", "16"))
# 可选：项目 venv 的 torch 是 CPU 版时，可指定一个带 CUDA 的 python 来跑 rerank 子进程
RERANK_GPU_PYTHON = os.getenv("RERANK_GPU_PYTHON", "").strip()

# 可选：LLM 自审。用 AUX_MODEL 对规则校验已通过的论断再做一次事实一致性复核，
# 不通过的论断会被自动删除。默认关闭（会多一次模型调用）。
LLM_VERIFY = os.getenv("LLM_VERIFY", "0").strip().lower() in ("1", "true", "yes", "on")

# 长上下文模式：把命中文献整篇拼入上下文直到字符预算用尽（140000 字符 ≈ 35k tokens），
# 并把 Ollama 的 num_ctx 调到 40960（覆盖 >32k 上下文）。
LONG_CONTEXT_CHARS = int(os.getenv("LONG_CONTEXT_CHARS", "140000"))
LONG_CONTEXT_NUM_CTX = int(os.getenv("LONG_CONTEXT_NUM_CTX", "40960"))


def _load_process_config(path):
    """工艺标签体系由 processes.json 驱动，改文件即可增删工艺，无需改代码。"""
    if not path or not os.path.exists(path):
        path = DEFAULT_PROCESS_FILE
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    processes = [p for p in data.get("processes", []) if p.get("key")]
    if not processes:
        raise ValueError(f"{path} 中没有任何有效的工艺定义（需包含 key 字段）。")
    return processes, data.get("general_label", "General")


PROCESSES, GENERAL_LABEL = _load_process_config(PROCESS_FILE)
PROCESS_KEYS = [p["key"] for p in PROCESSES]
PROCESS_NAMES = {p["key"]: p.get("name", p["key"]) for p in PROCESSES}
PROCESS_KEYWORDS = {p["key"]: [str(k).lower() for k in p.get("keywords", [])] for p in PROCESSES}
PROCESS_PRIORITY = {p["key"]: int(p.get("priority", 0)) for p in PROCESSES}

# 结构性工艺：成形原理互不相同，不能互相套用参数，可用来收窄检索范围、判定片段归属。
# Material / Defect / Post / Design 属于主题标签，命中的是话题而不是工艺，不参与这两件事。
STRUCTURAL_KEYS = tuple(p["key"] for p in PROCESSES if p.get("structural"))


def search_terms():
    """把所有工艺的 OpenAlex 检索式展开为 (工艺key, 检索式) 列表。"""
    terms = []
    for p in PROCESSES:
        for q in p.get("queries", []):
            q = str(q).strip()
            if q:
                terms.append((p["key"], q))
    return terms


def process_label(key):
    return PROCESS_NAMES.get(key, key)
