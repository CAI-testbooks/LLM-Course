"""意图判定：在检索前区分"增材制造问题"与"领域外问题（相邻制造工艺 / 通用任务）"。

为什么需要这一层：
- 距离阈值只能拦住"完全不相关"的问题（红烧肉、翻译这类）。语料里的综述
  常拿 CNC 铣削、注塑做对比，这些段落向量距离一样很近（0.40–0.41），
  单靠阈值会被放过去；
- 这类问题一旦送进生成，模型会拿"拿增材制造对比"的片段硬答，属于答非所问。

判定规则（纯关键词，无模型调用）：
- 出现增材制造词或结构性工艺词 → am（走正常流程）
- 出现非增材工艺词（CNC/切削、注塑、冲压、铸造、锻造、焊接、电镀…）→ adjacent
- 出现通用任务词（天气、菜谱、翻译、编程）→ off_topic
- 都没有 → unknown，交给后面的距离阈值判断

注意：焊接只在问题里没有任何增材制造词时才算相邻工艺，因为 DED/WAAM
本身就是电弧/激光焊接式的增材制造。
"""

from .config import PROCESS_KEYWORDS, STRUCTURAL_KEYS
from .keywords import match_count


def _build_am_terms():
    terms = {
        "增材", "增材制造", "3d打印", "3d 打印", "3d 打印",
        "快速成型", "快速原型", "additive manufacturing", "逐层堆积",
    }
    for key in STRUCTURAL_KEYS:
        terms.add(key.lower())
        terms.update(PROCESS_KEYWORDS.get(key, []))
    return sorted(terms)


AM_TERMS = _build_am_terms()

ADJACENT_TERMS = {
    "CNC/切削加工": [
        "cnc", "数控加工", "数控铣", "数控车", "铣削", "铣床", "车削", "车床",
        "磨削", "钻削", "钻床", "镗削", "电火花", "线切割",
    ],
    "注塑成型": ["注塑", "注射成型", "注射模", "吹塑", "模压成型"],
    "冲压/钣金": ["冲压", "钣金", "折弯", "冲裁"],
    "铸造/锻造": ["铸造", "锻造", "压铸"],
    "焊接": ["焊接", "焊缝"],
    "表面处理": ["电镀", "阳极氧化"],
}

OFF_TOPIC_TERMS = {
    "天气": ["天气", "气温", "下雨", "台风"],
    "菜谱": ["菜谱", "红烧肉", "烹饪", "做菜", "食材"],
    "翻译": ["翻译", "translate"],
    "编程": ["python", "csv", "java", "c++", "jupyter", "pandas", "写代码", "排序算法"],
}


def classify_intent(question):
    """返回 {"label": "am"|"adjacent"|"off_topic"|"unknown", "reason": str}。"""
    text = (question or "").strip()
    if not text:
        return {"label": "unknown", "reason": ""}

    if match_count(text, AM_TERMS):
        return {"label": "am", "reason": ""}

    for name, terms in ADJACENT_TERMS.items():
        if match_count(text, terms):
            return {"label": "adjacent", "reason": name}

    for name, terms in OFF_TOPIC_TERMS.items():
        if match_count(text, terms):
            return {"label": "off_topic", "reason": name}

    return {"label": "unknown", "reason": ""}
