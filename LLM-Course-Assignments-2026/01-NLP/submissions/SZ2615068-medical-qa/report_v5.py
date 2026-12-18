"""Generate the self-contained v5 review page and the two measured curves."""
import json

from evaluate_v5 import OUT, VERSIONS, metrics, suite


def read(path):
    return json.loads((OUT/path).read_text("utf8"))


def chart(filename, title, unit, values, labels, percent=False):
    low = max(0, min(values)-.04) if percent else 0
    high = max(values) + (.05 if percent else 1)
    points = [(59+i*610/(len(values)-1),195-143*(v-low)/(high-low)) for i,v in enumerate(values)]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 730 255" role="img">',
           f'<title>{title}</title><rect width="730" height="255" fill="#fff"/>',
           '<g font-family="system-ui,sans-serif" font-size="13" fill="#294944">',
           f'<text x="18" y="26" font-weight="700">{title}</text>',
           f'<text x="710" y="26" text-anchor="end">{unit}</text>']
    for y in (52,99,147,195):
        svg.append(f'<path d="M35 {y}H694" stroke="#e3ece9"/>')
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    svg.append(f'<polyline points="{coords}" fill="none" stroke="#007361" stroke-width="3"/>')
    for (x, y), val, lab in zip(points,values,labels):
        text = f"{val:.1%}" if percent else f"{val:g}s"
        svg.append(f'<g text-anchor="middle"><circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#007361"/>'
                   f'<text x="{x:.1f}" y="{y-12:.1f}">{text}</text><text x="{x:.1f}" y="222">{lab}</text></g>')
    svg.extend(["</g></svg>",""])
    body = "\n".join(svg)
    (OUT/filename).write_text(body,encoding="utf8")
    return body


def generate():
    data = {}
    for key in ("heldout","dev"):
        tests, signature = suite(key)
        runs = [read(key+"-"+v+".json") for v in VERSIONS]
        for run in runs:
            assert run["cases_sha256"] == signature and len(run["rows"]) == len(tests)
            assert all(run[k] == runs[0][k] for k in ("model","index","library"))
            summary = metrics(run["rows"])
            if run["version"]=="v4":
                summary["top3"]=None
            assert summary == run["metrics"]
        data[key] = dict(metrics=[r["metrics"] for r in runs], rows=list(zip(*(r["rows"] for r in runs),strict=True)))
    long = read("regression/v4-long.json")["samples"]
    latency = chart("latency.svg","长文追问 · 本机单次耗时","横轴为实际输入 tokens",
                    [p["seconds"] for p in long],[f'{p["tokens"]:,}' for p in long])
    ranking = read("ranking.json")
    scores = sorted((float(k),m["hit1"]) for k,m in ranking["dev_metrics"].items())
    weights = chart("weights.svg","开发集首位命中率 · 200 题","横轴为 BM25 权重",
                    [s[1] for s in scores],[f"{s[0]:.1f}" for s in scores],True)
    records = read("regression/v4-regression.json")
    total = [row for group in records.values() for row in group]
    audit = read("audit.json")
    assert audit["cases_sha256"] == suite("heldout")[1]
    stat = (f'原题回归 {sum(r["correct"] for r in total)}/{len(total)}　·　'
            f'引用与本地摘要相符 {audit["audited"]-audit["mismatch"]}/{audit["audited"]}　·　'
            f'最长输入 {max(s["tokens"] for s in long):,} tokens')
    raw = json.dumps(data, ensure_ascii=False, separators=(",",":")).replace("<", r"\u003c")
    (OUT/"report.html").write_text(HTML.replace("@@DATA@@",raw).replace("@@SUMMARY@@",stat)
        .replace("@@WEIGHTS@@",weights).replace("@@LONG@@",latency), encoding="utf8")


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>第五次迭代 · 病名确认评测</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6ef;color:#163e37;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1200px;margin:auto;padding:30px 4%}header,.toolbar,.line{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.line{justify-content:space-between}a,small{color:#006854}small{font-weight:650;letter-spacing:.04em}
h1{margin:15px 0 0;font-size:clamp(26px,3.2vw,38px)}h2,h3{font-size:19px;margin:6px 0 10px}
p{margin:5px 0 14px;color:#47625c}b{display:block;font-size:30px;font-weight:700;margin:5px 0}section,details,.metric{
background:white;border:1px solid #d7e1d6;border-radius:15px;padding:21px;margin-top:18px}
.cols{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px}.metric.active{background:#134f43;color:#fff}
.track{background:#dbe9e2;height:7px;border-radius:20px;margin:10px 0 16px;overflow:hidden}.active .track{background:#3d7569}
.track div{height:100%;background:#4a8576}.active .track div{background:#c2f4ba}
select,input{border:1px solid #b9cbc2;border-radius:8px;background:#fff;padding:8px 11px;font:inherit;color:inherit;max-width:100%}
article{padding:17px 0 3px;border-top:1px solid #e4ebe6;margin-top:14px;overflow-wrap:anywhere}
article h3{font-size:17px}.pass,.fail{border-left:3px solid #43816a;background:#f3f8f5;padding:11px;font-size:14px}
.fail{border-color:#ac5920;background:#fff6ed;color:#80451c}.step{padding-top:6px}strong{font-weight:650}
summary{cursor:pointer;font-weight:650}.plots{display:grid;gap:20px;grid-template-columns:1fr 1fr}svg{width:100%}
.note{font-size:14px;margin:11px 0 0}#metrics b{font-variant-numeric:tabular-nums}
@media(max-width:760px){main{padding:15px 4%}.cols,.plots{grid-template-columns:1fr;gap:8px}.metric,details,section{padding:15px}
.metric{margin-top:6px}.track{margin:4px 0 8px}b{font-size:22px}input{width:100%}}
</style>
<main><header><small>医疗领域 RAG 问答系统　/　第五次迭代</small><a id="old" href="../team-v4-report.html">第四版评测 ↗</a></header>
<h1>病名写错后，系统如何接着回答？</h1>
<p>同一批对话，比较原检索、字形匹配和拼音辅助。每一步都要答对动作和引用，才能通过整段对话。</p>
<div class="line"><select id="split" aria-label="用例集"><option value="heldout">内部保留集 · 60 条</option><option value="dev">开发集 · 40 条</option></select><small>@@SUMMARY@@</small></div>
<div class="cols" id="metrics"></div>
<p class="note">前三候选召回只统计病名纠错组。末轮引用 F1 只统计应答对话，找不到目标病名按 0 分计。内部样本不代表临床效果。</p>
<details><summary>其他实验　/　检索权重和长文响应时间</summary>
<div class="plots">@@WEIGHTS@@@@LONG@@</div>
<p>曲线左图使用从训练集构造的开发题，右图是同一追问的五档合成背景实测，均独立于本页的多轮对话评分。</p></details>
<section><div class="line"><h2>逐轮对照</h2><small id="count"></small></div>
<div class="toolbar"><select id="group" aria-label="问题类型"><option value="">所有题型</option><option>病名纠错</option><option>正确输入</option><option>边界</option><option>连续对话</option></select>
<select id="filter" aria-label="筛选结果"><option value="">所有结果</option><option value="improved">拼音辅助后修复</option><option value="miss">第五版未通过</option></select>
<input id="search" type="search" placeholder="搜索问题或病名" aria-label="输入关键词"></div><div id="cases"></div></section>
<p class="note">候选只帮助核对名称。用户确认后重新检索。没有给出合适选项时停止自动回放，不替系统补上病名。</p></main>
<script>
const data=@@DATA@@;
const $=id=>document.getElementById(id);
if(location.protocol!=="file:")$("old").href="/evaluation/v4";
const titles=["第四版 · 原检索","第五版 · 仅字形","第五版 · 字形与拼音"];
const action={answer:"回答",clarify:"请求澄清",insufficient:"资料不足",refer:"建议就医",scope:"人群范围外",urgent:"紧急提示"};
function add(parent,tag,txt,css=""){const n=document.createElement(tag);n.className=css;n.textContent=txt;parent.append(n);return n}
function render(){
 const d=data[$("split").value];$("cases").replaceChildren();$("metrics").replaceChildren();
 d.metrics.forEach((s,i)=>{
   const card=add($("metrics"),"div",titles[i],"metric"+(i===2?" active":""));
   add(card,"b",s.passed+" / "+s.n+"　"+(100*s.passed/s.n).toFixed(1)+"%");
   const bar=add(card,"div","","track");add(bar,"div","").style.width=(100*s.passed/s.n)+"%";
   add(card,"div","前三候选召回　"+(s.top3?s.top3.join("/"):"未提供候选"));
   add(card,"div","末轮引用 F1　"+s.citation_f1.toFixed(3));
   add(card,"div","澄清前误引　"+s.premature.join("/"));
 });
 let shown=0;
 d.rows.forEach((triple,i)=>{
   const r=triple[2],filter=$("filter").value;
   if($("group").value && $("group").value!==r.group)return;
   if(filter==="miss" && r.correct)return;
   if(filter==="improved" && (!r.correct||triple[1].correct))return;
   if(![r.target,...r.turns.map(t=>t.q)].join(" ").includes($("search").value.trim()))return;
   shown++;
   const box=add($("cases"),"article","");
   add(box,"small",String(i+1).padStart(2,"0")+"　/　"+r.group);
   add(box,"h3",r.turns[0].q);
   add(box,"p",[r.target?"待确认　"+r.target:"","首轮预期　"+action[r.turns[0].expected],r.final_gold?"末轮依据　"+r.final_gold:""].filter(Boolean).join("　·　"));
   const cols=add(box,"div","","cols");
   triple.forEach((v,k)=>{
     const col=add(cols,"div","",v.correct?"pass":"fail");
     add(col,"strong",titles[k]+"　"+(v.correct?"通过":"未通过"));
     v.turns.forEach((t,n)=>{
       if(n)add(col,"div","↳ "+t.q,"step");
       add(col,"div",action[t.action]+"　"+(t.ids.join(" · ")||"无引用"));
       if(t.options.length)add(col,"div","选项　"+t.options.join("、"));
     });
     if(!v.complete)add(col,"div","未提供目标候选，回放结束。","step");
   });
 });
 $("count").textContent=shown+" 条对话";
 if(!shown)add($("cases"),"p","当前条件下没有符合的对话。");
}
for(const id of ["split","filter","group","search"])$(id).addEventListener("input",render);
render();
</script></html>
"""


if __name__ == "__main__":
    generate()
