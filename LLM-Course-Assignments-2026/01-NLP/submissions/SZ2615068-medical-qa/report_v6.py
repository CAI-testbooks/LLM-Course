"""Recompute tables and plots from saved measurements, without rerunning inference."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/v6"


def read(key):
    return json.loads((ROOT/"results"/(key + ".json")).read_bytes())


def ranking():
    base, expanded, third, fifth = map(read, ("cmedqa","cmedqa-expanded","v3-ranking","v5/ranking"))
    ids = third["question_ids"]
    assert base["question_ids"] == expanded["question_ids"] == ids == fifth["test_question_ids"]
    assert len(set(ids)) == 100
    ranks = third["first_positive_ranks"]
    assert ranks["bge"] == fifth["ranks"]["0.0"]
    assert ranks["hybrid"] == fifth["ranks"]["0.4"]
    assert ranks["tfidf"] == expanded["first_positive_ranks"]["tfidf_1_2gram"]
    methods = {"字符词频":base["first_positive_ranks"]["char_tf"],
               "初版 TF-IDF":base["first_positive_ranks"]["tfidf_1_2gram"],
               "扩库 TF-IDF":ranks["tfidf"], "BM25":ranks["bm25"],
               "混合 0.4":ranks["hybrid"], "混合 0.1":fifth["ranks"]["0.1"], "BGE":ranks["bge"]}
    out = {}
    for key, values in methods.items():
        assert len(values) == len(ids) and min(values) >= 1
        out[key] = dict(hit=[sum(r<=k for r in values) for k in range(1,11)],
                        mrr=round(sum(1/r for r in values)/len(values),4))
    return out


def history():
    totals = {}
    for k in ("dialogues", "release-regression","fusion-guide","fusion-service","development"):
        totals[k] = read(k)["metrics"]
    for k in ("iteration-before","iteration-after","iteration-replay","iteration-final"):
        totals[k] = {name: x["metrics"] for name,x in read(k).items() if isinstance(x,dict) and "metrics" in x}
    for k in ("v3-previous","v3-evaluation"):
        totals[k] = {name:x["metrics"] for name,x in read(k)["suites"].items()}
    for version in ("v3","peer","team"):
        k = "team-v4-"+version
        totals[k] = read(k)["metrics"]
    for group in ("dev","heldout"):
        check = read("v6/v5-"+group)
        for version in ("v4","char","phonetic"):
            k = "v5/"+group+"-"+version
            arm = read(k)
            assert arm["cases_sha256"] == check["cases_sha256"]
            totals[k] = arm["metrics"]
        totals["v6/v5-"+group] = check["metrics"]
    for k in ("v6/phonetic","v6/guarded"):
        totals[k] = read(k)["metrics"]
    prefix = "v6/regression/"
    regression = {**read(prefix+"v4-regression"), **read(prefix+"dialogues"),
                  "boundaries":read(prefix+"boundaries"), "literature":read(prefix+"literature")["records"]}
    totals["v6/regression"] = {k:[sum(r["correct"] for r in rows), len(rows)] for k,rows in regression.items()}
    return totals


def plot(title, subtitle, series, xticks, ymin, ymax, step, unit):
    colors = ["#005f56","#cb5a23","#4b6cbd","#806099"]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="414" viewBox="0 0 960 414">',
             '<rect width="960" height="414" fill="#f6f9f8" rx="18"/>',
             '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#173c3a" font-size="15">',
             f'<text x="38" y="44" font-size="23" font-weight="700">{title}</text>',
             f'<text x="38" y="75" fill="#4e6865">{subtitle}</text>']
    def y(val):
        return 359-216*(val-ymin)/(ymax-ymin)
    xs = [93+i*759/(len(xticks)-1) for i in range(len(xticks))]
    for tick in range(ymin,ymax+1,step):
        h = y(tick)
        parts.append(f'<path d="M93 {h}H855" stroke="#d3e2df"/><text x="80" y="{h+5}" text-anchor="end">{tick}{unit}</text>')
    for x,tick in zip(xs,xticks):
        parts.append(f'<text x="{x}" y="390" text-anchor="middle">{tick}</text>')
    positions = {}
    floor = 141
    for label,vals in sorted(series.items(),key=lambda pair:-pair[1][-1]):
        positions[label] = max(floor,y(vals[-1]))
        floor = positions[label] + 21
    for i,(label,vals) in enumerate(series.items()):
        color = colors[i]
        x = 45+216*i
        parts.append(f'<circle cx="{x}" cy="108" r="5" fill="{color}"/><text x="{x+14}" y="114">{label}</text>')
        pts = " ".join(f"{x:.1f},{y(v):.2f}" for x,v in zip(xs,vals))
        parts.append(f'<polyline points="{pts}" stroke="{color}" stroke-width="3" fill="none"/>')
        for x,v in zip(xs,vals):
            parts.append(f'<circle cx="{x}" cy="{y(v)}" r="4" stroke="{color}" stroke-width="2.5" fill="white"/>')
        parts.append(f'<text x="867" y="{positions[label]+5}" fill="{color}" font-weight="bold">{vals[-1]}{unit}</text>')
    return "".join(parts)+"</g></svg>"


def render():
    before, after = read("v6/phonetic"),read("v6/guarded")
    for k in ("cases_sha256","index","model","corpus"):
        assert before[k] == after[k], k
    ranks = ranking()
    samples = {name:read(key)["samples"] for name,key in
               (("第四版","team-v4/v4-long"), ("第五版","v5/regression/v4-long"), ("第六版","v6/regression/v4-long"))}
    ticks = [x["tokens"] for x in samples["第六版"]]
    assert all([x["tokens"] for x in rows]==ticks for rows in samples.values())
    assert all(x["correct"] for rows in samples.values() for x in rows)
    charts = {
        "rank":plot("固定 100 题中，正确候选进入前 K 名的比例", "cMedQA2  ·  横轴为 K，纵轴为 Hit@K。各方法使用相同题号。",
                    {k:ranks[k]["hit"] for k in ("BGE","混合 0.4","扩库 TF-IDF","字符词频")},
                    range(1,11),40,100,10,"%"),
        "time":plot("长文追问的响应时间", "横轴为实测输入 tokens，纵轴为秒。每档测量一次，受缓存和设备状态影响。",
                    {k:[s["seconds"] for s in rows] for k,rows in samples.items()},ticks,0,16,4,"s")}
    for key,content in charts.items():
        (OUT/(key+".svg")).write_text(content,encoding="utf8")
    data = dict(ranking=ranks,history=history(),long_context=samples)
    (OUT/"summary.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    template = (ROOT/"eval/v6.html").read_text(encoding="utf8")
    cases = []
    for idx,(left,right) in enumerate(zip(before["rows"],after["rows"],strict=True),1):
        assert left["turns"][0]["q"] == right["turns"][0]["q"]
        cases.append(dict(id=idx,group=right["group"],baseline=left,current=right))
    payload = json.dumps(cases,ensure_ascii=False).replace("<",r"\u003c")
    more = read("v6/complex")
    template = template.replace("@COMPLEX@",json.dumps(more,ensure_ascii=False).replace("<",r"\u003c"))
    template = template.replace("@CASES@",payload).replace("@RANK@",charts["rank"]).replace("@TIME@",charts["time"])
    (OUT/"report.html").write_text(template,encoding="utf8")
    print("Verified historical question IDs, matching baselines and input lengths.", len(cases),"paired cases.")


if __name__ == "__main__":
    render()
