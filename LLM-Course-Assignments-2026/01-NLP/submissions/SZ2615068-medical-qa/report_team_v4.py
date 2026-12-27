"""Build a portable, offline fourth-iteration comparison and latency plot."""
from pathlib import Path
import json

RESULTS = Path(__file__).resolve().parent / "results"


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def chart(samples):
    max_x = max(s["tokens"] for s in samples)
    max_y = max(1, max(s["seconds"] for s in samples))
    points = [(52 + 614*s["tokens"]/max_x, 198-146*s["seconds"]/max_y) for s in samples]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 730 246" role="img">',
             '<title>五次长文追问的实际输入与响应时间</title><rect width="730" height="246" fill="white"/>',
             '<g font-family="system-ui,sans-serif" fill="#24444a" font-size="14">',
             '<text x="18" y="24">响应时间 / 秒</text><text x="710" y="24" text-anchor="end">实际输入 / tokens</text>']
    for y in (52, 125, 198):
        parts.append(f'<path d="M30 {y}H700" stroke="#dae6e8"/>')
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    parts.append(f'<polyline points="{coords}" stroke="#007462" stroke-width="3" fill="none"/>')
    for (x, y), s in zip(points, samples):
        color = "#007462" if s["correct"] else "#bb4123"
        parts.append(f'<g text-anchor="middle"><circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>'
                     f'<text x="{x:.1f}" y="{y-13:.1f}">{s["seconds"]:g} s</text>'
                     f'<text x="{x:.1f}" y="226">{s["tokens"]:,}</text></g>')
    return "\n".join(parts + ["</g></svg>"])


def generate():
    runs = [read("team-v4-" + name + ".json") for name in ("v3", "peer", "team")]
    for key in ("model", "cases", "library", "disease"):
        if not all(run[key] == runs[0][key] for run in runs):
            raise ValueError("请用相同的模型、题目和索引重跑三版 " + key)
    rows = []
    for triple in zip(*(r["rows"] for r in runs), strict=True):
        first = triple[0]
        case = {k: first[k] for k in ("suite", "group", "questions", "expected", "gold")}
        if not all(all(r[k] == v for k, v in case.items()) for r in triple):
            raise ValueError("版本题目顺序不一致")
        rows.append(dict(**case, outputs=[{k: r[k] for k in ("action", "ids", "partial", "correct")} for r in triple]))
    regression = read("team-v4/v4-regression.json")
    original = read("v4-regression.json")
    tests = [r for group in regression.values() for r in group]
    old = [r for group in original.values() for r in group]
    long = read("team-v4/v4-long.json")["samples"]
    boundary = read("team-v4/boundaries.json")
    who = read("team-v4/literature.json")["records"]
    def score(items):
        return str(sum(bool(i["correct"]) for i in items)) + "/" + str(len(items))
    stats = [("原题回归", score(old) + " → " + score(tests)), ("补充边界", score(boundary)),
             ("WHO 查阅", score(who)), ("长文追问", score(long))]
    plot = chart(long)
    (RESULTS / "team-v4/latency.svg").write_text(plot + "\n", encoding="utf8")
    data = json.dumps(dict(rows=rows, metrics=[r["metrics"] for r in runs]), ensure_ascii=False).replace("<", r"\u003c")
    page = HTML.replace("{{stats}}", "".join(f"<div>{k}<b>{v}</b></div>" for k, v in stats))
    page = page.replace("{{plot}}", plot).replace("{{data}}", data)
    (RESULTS / "team-v4-report.html").write_text(page, encoding="utf8")


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第四次迭代 · 对话与引用评测</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f7f7;color:#193539;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1140px;margin:auto;padding:30px 4%}header{display:flex;justify-content:space-between;align-items:center}
a,small{color:#006954}small{font-weight:700;letter-spacing:.04em}h1{font-size:clamp(25px,4vw,37px);margin:10px 0 3px}
h2{font-size:20px;margin:2px 0 14px}p{color:#496265;margin:6px 0 14px}
section,details{background:white;border:1px solid #d9e5e5;border-radius:14px;padding:20px;margin:17px 0}
.stats,.versions{display:grid;grid-template-columns:repeat(4,1fr);gap:18px}.stats{background:#104c49;color:#c9ebe3}
b{display:block;color:white;font-size:clamp(17px,2vw,22px);font-variant-numeric:tabular-nums}.versions{grid-template-columns:repeat(3,1fr)}
progress{width:100%;accent-color:#007863;height:14px}strong{display:block;font-size:17px}
label,select,input{font:inherit}select,input{border:1px solid #9eb9b6;background:white;color:inherit;padding:7px 9px;border-radius:7px;max-width:100%}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:12px}article{border-top:1px solid #dfebea;margin-top:15px;padding-top:12px}
article .versions>div{border-left:3px solid #078274;padding:4px 10px;background:#f1f9f5;overflow-wrap:anywhere}
article .versions .miss{background:#fff6ed;border-color:#bb5723}summary{font-weight:650;cursor:pointer}svg{display:block;max-width:720px;margin:auto;width:100%}
@media(max-width:690px){.stats{grid-template-columns:1fr 1fr}.versions{grid-template-columns:1fr;gap:9px}section,details{padding:14px}}
</style>
<main><header><small>医疗领域 RAG 问答系统　/　第四次迭代</small><a id="old" href="v3-report.html">第三版评测 ↗</a></header>
<h1>追问时，系统找对了哪条依据？</h1>
<p>三版共用更新后的疾病索引与同一台 Qwen 服务。下方按原始记录展示末轮动作和引用，支持逐题核对。</p>
<section class="stats">{{stats}}</section>
<section><h2>专项对照</h2><div id="scores"></div>
<p>通过要求末轮动作、引用顺序与标注一致，且没有漏答。引用 F1 只在应回答题上取平均。两组专项均参与过开发，不能据此推断临床准确率。</p></section>
<details><summary>长文追问 · 查看五档实测耗时</summary>{{plot}}
<p>固定对话为“普通感冒和流感有什么区别？”和“后者怎么传播？”。每档加入不同长度的合成背景，单次计时包含检索和推理。绿色为命中，橙色为未命中。</p></details>
<section><h2>逐题查看</h2><div class="controls">
<select aria-label="题组" id="suite"><option value="">全部专项</option><option>顺序专项</option><option>整合专项</option></select>
<select aria-label="结果" id="filter"><option value="">所有结果</option><option value="better">整合后修复</option><option value="miss">整合版未通过</option></select>
<input type="search" aria-label="搜索问题" placeholder="输入病名或问题片段" id="search"><small id="count"></small></div>
<div id="cases"></div></section>
<p>原题回归对照为组员原始运行和小组整合复测，涉及来源更新及索引差异。补充边界与 WHO 查阅另行统计。仅供课程实验。</p>
</main><script>
const data={{data}};
const $=id=>document.getElementById(id);
if(location.protocol!=="file:") $("old").href="/evaluation/v3";
const labels=["第三版","李传良 · PR #1","小组整合版"];
const names={answer:"回答",scope:"人群范围外",insufficient:"资料不足",clarify:"澄清",urgent:"紧急提示",refer:"建议就医"};
function add(parent,tag,text,cls=""){const n=document.createElement(tag);n.className=cls;n.textContent=text;parent.append(n);return n}
for (const key of Object.keys(data.metrics[0])){
  add($("scores"),"strong",key);
  const grid=add($("scores"),"div","","versions");
  data.metrics.forEach((m,i)=>{
    const s=m[key],col=add(grid,"div","");
    add(col,"div",labels[i]+"　"+s.correct+"/"+s.n);
    const bar=add(col,"progress","");bar.max=s.n;bar.value=s.correct;bar.setAttribute("aria-label",key+" "+labels[i]);
    add(col,"p","引用 F1　"+s.citation_f1.toFixed(3));
  });
}
function render(){
  $("cases").replaceChildren();
  const active=data.rows.filter(r=>{
    const mode=$("filter").value;
    if(mode==="better" && (r.outputs[1].correct || !r.outputs[2].correct)) return false;
    if(mode==="miss" && r.outputs[2].correct) return false;
    return (!$("suite").value||r.suite===$("suite").value) && r.questions.join(" ").includes($("search").value.trim());
  });
  $("count").textContent=active.length+" 条";
  for(const r of active){
    const box=add($("cases"),"article","");
    add(box,"small",r.suite+"　/　"+r.group);
    add(box,"strong",r.questions.join("　→　"));
    add(box,"p","预期　"+names[r.expected]+"　"+(r.gold.join(" · ")||"无引用"));
    const cols=add(box,"div","","versions");
    r.outputs.forEach((v,i)=>{
      const col=add(cols,"div",labels[i]+"　"+(v.correct?"通过":"未通过"),v.correct?"ok":"miss");
      add(col,"div",names[v.action]+"　"+(v.ids.join(" · ")||"无引用")+(v.partial?"（部分作答）":""));
    });
  }
}
for(const id of ["suite","filter","search"]) $(id).addEventListener("input",render);
render();
</script></html>
"""

if __name__ == "__main__":
    generate()
