"""Generate a self-contained HTML comparison and a Markdown-friendly SVG from fresh runs."""
import html
import json
from pathlib import Path
from string import Template

RESULTS = Path(__file__).resolve().parent / "results"


def read(key):
    return json.loads((RESULTS / f"v3-{key}.json").read_text("utf-8"))


def figure(ranking):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 350" width="800" height="350" role="img">',
        '<title>同一百道 cMedQA2 问题的前 K 名命中率</title>',
        '<rect width="800" height="350" rx="14" fill="#f7faf7"/>',
        '<g font-family="Microsoft YaHei,Arial,sans-serif" fill="#21483d" font-size="13">',
        '<text x="26" y="34" font-size="18" font-weight="bold">正确候选进入前 K 名的比例</text>',
        '<text x="773" y="33" text-anchor="end">cMedQA2 · 100 题 · 固定候选</text>',
    ]
    for t in range(40, 101, 10):
        y = 285 - (t - 40)*3.6
        lines += [f'<path d="M65 {y}H560" stroke="#d7e3dc"/>',
                  f'<text x="53" y="{y+5}" text-anchor="end">{t}%</text>']
    for i in range(10):
        lines.append(f'<text x="{65+i*55}" y="308" text-anchor="middle">{i+1}</text>')
    lines.append('<text x="315" y="334" text-anchor="middle">候选个数 K</text>')
    for i, (k, title, color, dash) in enumerate([
            ("bge", "BGE", "#006850", ""), ("hybrid", "BGE + BM25", "#2068a3", "9 3"),
            ("bm25", "BM25", "#a4451f", "3 3"), ("tfidf", "TF-IDF", "#79678c", "12 3 3 3")]):
        rates = ranking["metrics"][k]["hit_at_k"]
        coords = [(65+x*55, 285 - (rates[str(x+1)]*100-40)*3.6) for x in range(10)]
        points = " ".join(f"{x},{y:.2f}" for x, y in coords)
        style = f'stroke="{color}" stroke-dasharray="{dash or "none"}" stroke-width="2.6" fill="none"'
        lines.append(f'<polyline points="{points}" {style}/>')
        lines.extend(f'<circle cx="{x}" cy="{y:.2f}" r="3.2" fill="{color}"/>' for x,y in coords)
        y = 111 + i*43
        lines += [f'<path d="M593 {y}h26" {style}/>', f'<text x="628" y="{y+4}">{title}</text>',
                  f'<text x="770" y="{y+4}" text-anchor="end" font-weight="bold">{rates["1"]:.0%}</text>']
    lines.append('<text x="770" y="78" text-anchor="end">首位命中</text></g></svg>')
    return "".join(lines)


def render():
    before, after = read("previous")["suites"], read("evaluation")["suites"]
    web, ranking = read("web"), read("ranking")
    chart = figure(ranking)
    (RESULTS / "v3-hit.svg").write_text(chart + "\n", encoding="utf-8")
    suites = {}
    table = []
    for label, left, right in [
        ("疾病问答", before["v2"], after["auto_hybrid"]),
        ("跨库对话", before["v3_mixed"], after["v3_mixed"]),
        ("补充追问", before["additional"], after["additional"]),
        ("指南回归", before["heldout"], after["heldout"]),
        ("模拟门诊", before["service"], after["service"]),
        ("疾病库检索对照", after["disease_baseline"], after["disease_hybrid"]),
    ]:
        a, b = left["metrics"], right["metrics"]
        assert a["n"] == b["n"]
        if label != "疾病库检索对照":
            table.append(f'<tr><td>{label}</td><td>{a["correct"]}/{a["n"]}</td>'
                         f'<td>{b["correct"]}/{b["n"]}</td><td>{b["correct"]-a["correct"]:+}</td></tr>')
        paired = []
        for x,y in zip(left["rows"], right["rows"], strict=True):
            q = x.get("prompts") or [x["question"]]
            assert q == (y.get("prompts") or [y["question"]])
            goal = y["expected"] + " " + "、".join(y.get("gold", []))
            def predicted(item):
                return [item["correct"], item["action"], "、".join(item["ids"])]
            paired.append([" → ".join(q), goal, predicted(x), predicted(y)])
        suites[label] = paired
    bm = after["disease_baseline"]["metrics"]
    hy = after["disease_hybrid"]["metrics"]
    def measures(m):
        return (f'{m["correct"]}/{m["n"]} 通过 · 引用 F1 {m["citation_f1"]:.4f}'
                f' · 引用不符 {m["mismatched"]}/{m["answered"]}')
    template = (RESULTS.parent / "disease/report.html").read_text("utf8")
    data = json.dumps(suites, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    page = Template(template).substitute(
        table="".join(table), data=data, chart=chart, baseline=measures(bm), hybrid=measures(hy),
        topics=f'{web["disease"]["topics"]:,}', tokens=f'{web["long_context"]["tokens"]:,}',
        probe=html.escape("、".join(web["long_context"]["ids"]) or "无命中"),
        who=sum(r["correct"] for r in web["literature"]), who_n=len(web["literature"]),
        hit="命中" if web["long_context"]["hit"] else "未命中",
        mixed=sum(r["correct"] for r in web["mixed"]), mixed_n=len(web["mixed"]))
    (RESULTS / "v3-report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    render()
