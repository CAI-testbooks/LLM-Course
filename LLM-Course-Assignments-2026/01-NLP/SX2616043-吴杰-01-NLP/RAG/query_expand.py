# -*- coding: utf-8 -*-
"""中英心电术语扩展：把中文问题中的专科词映射为英文检索词。

知识库是英文病历，用户用中文提问。bge-m3 能在一定程度上完成跨语言对齐，
但中文口语词与英文病历用词之间仍存在词汇鸿沟（例如“心跳慢”与
“bradycardia”“slow ventricular response”）。本模块用一份人工整理的
心电/心血管术语对照表做确定性的查询扩展：

    中文问题：大量心包积液如何影响心电图？
    扩展后：  大量心包积液如何影响心电图？
              pericardial effusion ECG electrocardiogram

扩展结果同时用于稠密检索与 BM25：
  - 稠密检索：英文术语为 bge-m3 提供更明确的语义锚点；
  - 稀疏检索：英文语料的 BM25 词项只有扩展后才可能与中文 query 命中。

扩展只读取问题文本，不调用额外模型，也不改变生成 Prompt，因此不会引入
额外的 API 成本或不可复现的随机性。
"""

from __future__ import annotations

# (中文别名, 英文检索词)；同一组别名按最长匹配优先
TERM_PAIRS: list[tuple[tuple[str, ...], str]] = [
    # 基础检查与节律
    (("心电图", "ECG"), "ECG electrocardiogram"),
    (("心电监护",), "ECG monitoring"),
    (("窦性心律",), "sinus rhythm"),
    (("窦性心动过缓",), "sinus bradycardia"),
    (("窦性心动过速",), "sinus tachycardia"),
    (("心动过缓", "心跳慢", "心率慢"), "bradycardia slow heart rate slow ventricular response"),
    (("心动过速", "心跳快", "心率快"), "tachycardia fast heart rate"),
    (("心律失常", "心律不齐"), "arrhythmia irregular rhythm"),
    (("心房颤动", "房颤"), "atrial fibrillation"),
    (("心房扑动", "房扑"), "atrial flutter sawtooth"),
    (("期前收缩", "早搏"), "premature contraction"),
    (("室性早搏", "室早"), "premature ventricular contraction PVC"),
    (("房性早搏", "房早"), "premature atrial contraction PAC"),
    (("逸搏", "交界性逸搏"), "escape rhythm junctional rhythm"),
    (("扑动波", "F波"), "flutter waves F waves"),
    (("P波",), "P wave"),
    # 传导阻滞
    (("不完全性左束支传导阻滞", "不完全性左束支阻滞", "不完全左束支传导阻滞"),
     "incomplete left bundle branch block incomplete LBBB"),
    (("完全性左束支传导阻滞", "左束支传导阻滞", "左束支阻滞"),
     "left bundle branch block LBBB"),
    (("右束支传导阻滞", "右束支阻滞"), "right bundle branch block RBBB"),
    (("左前分支传导阻滞", "左前分支阻滞"), "left anterior fascicular block LAFB"),
    (("左后分支传导阻滞", "左后分支阻滞"), "left posterior fascicular block LPFB"),
    (("房室传导阻滞", "房室阻滞"), "atrioventricular block AV block"),
    (("一度房室传导阻滞", "一度房室阻滞", "一度AV阻滞"), "first degree AV block"),
    # 房室肥大与电轴
    (("左心室肥厚", "左室肥厚"), "left ventricular hypertrophy LVH"),
    (("右心室肥厚", "右室肥厚"), "right ventricular hypertrophy RVH"),
    (("左心房扩大", "左心房增大", "左房扩大", "左房增大"), "left atrial enlargement"),
    (("右心房扩大", "右心房增大", "右房扩大", "右房增大"), "right atrial enlargement"),
    (("电轴左偏", "左轴偏移", "电轴左移"), "left axis deviation LAD"),
    (("电轴右偏", "右轴偏移", "电轴右移"), "right axis deviation RAD"),
    (("电压标准", "电压判据"), "voltage criteria Sokolow-Lyon"),
    # 波形与间期
    (("ST段抬高", "ST抬高"), "ST segment elevation"),
    (("ST段压低", "ST压低"), "ST segment depression"),
    (("T波倒置",), "T wave inversion"),
    (("T波改变", "T波异常"), "T wave changes"),
    (("U波",), "U wave"),
    (("PR间期",), "PR interval"),
    (("QRS波群", "QRS波"), "QRS complex"),
    (("QRS时限", "QRS宽度", "QRS增宽"), "QRS duration wide QRS"),
    (("QT间期",), "QT interval"),
    (("R波递增不良",), "poor R wave progression"),
    (("R波递增逆转", "R波递增反向"), "reversed R wave progression"),
    (("低电压",), "low voltage QRS"),
    # 缺血、梗死与结构病变
    (("心肌缺血", "心肌供血不足"), "myocardial ischemia"),
    (("心肌梗死", "心梗"), "myocardial infarction"),
    (("后壁心肌缺血", "后壁缺血"), "posterior myocardial ischemia"),
    (("前壁心肌梗死", "前壁心梗", "前壁梗死"), "anterior myocardial infarction"),
    (("下壁心肌梗死", "下壁心梗", "下壁梗死"), "inferior myocardial infarction"),
    (("后壁心肌梗死", "后壁心梗", "后壁梗死"), "posterior myocardial infarction"),
    (("梗死",), "myocardial infarction"),
    (("室壁瘤",), "ventricular aneurysm"),
    (("心包积液",), "pericardial effusion"),
    (("心肌炎",), "myocarditis"),
    (("柯萨奇病毒", "柯萨奇"), "Coxsackie virus"),
    (("心力衰竭", "心衰"), "heart failure"),
    (("高血压",), "hypertension"),
    (("糖尿病",), "diabetes"),
    (("狼疮",), "lupus"),
    (("慢性炎症",), "chronic inflammatory"),
    # 瓣膜与冠脉
    (("主动脉瓣狭窄", "主动脉狭窄"), "aortic stenosis"),
    (("二尖瓣狭窄",), "mitral stenosis"),
    (("瓣膜置换", "瓣膜手术"), "valve replacement valve surgery"),
    (("冠状动脉疾病", "冠心病", "冠状动脉粥样硬化"), "coronary artery disease"),
    (("血脂异常", "高脂血症", "血脂"), "dyslipidemia lipid"),
    (("他汀",), "statin lipid-lowering"),
    (("心导管检查", "心导管", "导管检查"), "cardiac catheterization"),
    # 电解质与治疗
    (("高钾血症",), "hyperkalemia"),
    (("低钾血症",), "hypokalemia"),
    (("电解质紊乱", "电解质"), "electrolyte imbalance"),
    (("起搏器",), "pacemaker"),
    (("并发症",), "complications"),
    (("预后",), "prognosis"),
    (("治疗",), "treatment"),
    (("管理",), "management"),
    (("诊断",), "diagnosis"),
    (("手术",), "surgery surgical"),
]

# 一次查询最多拼接的概念数，避免英文词淹没原问题
MAX_MATCHED_TERMS = 10


def match_terms(question: str) -> list[dict]:
    """按最长匹配找出问题中出现的中文术语，返回按出现位置排序的命中列表。"""
    if not question:
        return []

    # 长术语优先，避免“左束支传导阻滞”把“不完全性左束支传导阻滞”切碎
    ordered = sorted(TERM_PAIRS, key=lambda kv: max(len(a) for a in kv[0]), reverse=True)
    spans: list[tuple[int, int]] = []
    hits: list[dict] = []

    for aliases, english in ordered:
        for alias in sorted(aliases, key=len, reverse=True):
            start = 0
            while True:
                pos = question.find(alias, start)
                if pos < 0:
                    break
                end = pos + len(alias)
                if (not any(pos < e and end > s for s, e in spans)
                        and not any(h["en"] == english for h in hits)):
                    spans.append((pos, end))
                    hits.append({"zh": alias, "en": english, "position": pos})
                start = pos + 1

    hits.sort(key=lambda h: h["position"])
    return hits[:MAX_MATCHED_TERMS]


def expand_query(question: str) -> tuple[str, list[dict]]:
    """返回（扩展后的检索 query，命中术语列表）。

    未命中任何术语时原样返回，确保中文/英文问题都不受影响。
    """
    hits = match_terms(question)
    if not hits:
        return question, []

    seen: set[str] = set()
    parts: list[str] = []
    for h in hits:
        for token in h["en"].split():
            key = token.lower()
            if key not in seen:
                seen.add(key)
                parts.append(token)

    expanded = f"{question}\n{' '.join(parts)}"
    return expanded, hits
