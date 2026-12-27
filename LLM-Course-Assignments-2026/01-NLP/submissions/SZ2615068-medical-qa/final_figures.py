"""Create the final course report figures and paired comparisons from archived results."""
from html import escape
from report_v6 import OUT, read, ranking
import json

INK, TEAL, BLUE, AMBER = "#123739", "#007669", "#245c98", "#a9521b"


def label(x, y, value, size=17, color=INK, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>')


def rect(x, y, w, h, color, radius=10):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="{radius}"/>'


def save(name, height, title, body):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="{height}" '
           f'viewBox="0 0 1080 {height}" role="img"><title>{title}</title>'
           f'<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">'
           + rect(0,0,1080,height,"#f7faf9",16)
           + label(36,46,title,25,INK,700) + "".join(body) + "</g></svg>\n")
    (OUT / (name + ".svg")).write_text(svg, encoding="utf8")


def architecture():
    content = [label(36,78,"以“换成哮喘呢？”为例，上一问已确认贫血并检索症状。",18,"#416763")]
    def arrow(x, y):
        return f'<path d="M{x} {y}h26m-8 -7l8 7 -8 7" stroke="#597b79" stroke-width="2.5" fill="none"/>'
    for i,(name,main,sub,side,info) in enumerate([
        ("01　接收问题","FastAPI · /api/ask","问题及近 12 轮引用","历史输入","病名、字段和引用编号"),
        ("02　整轮分流","先查急症与个人诉求","再核对病名与字段","需面诊或急救","停止选证，给出就医提示"),
        ("03　确定本轮对象","哮喘 × 症状","丢弃上轮贫血的依据","无法确认","追问病名或提示证据不足"),
    ]):
        x=36+i*346
        content += [rect(x,106,316,122,"#e1f2ee"),label(x+18,138,name,17,TEAL,700),
                    label(x+18,174,main,21,INK,700),label(x+18,206,sub),
                    rect(x,248,316,77,"#eaf0f5" if not i else "#fbefdf"),
                    label(x+18,277,side,17,AMBER if i else BLUE,700),label(x+18,304,info,16)]
        if i<2:
            content.append(arrow(x+318,166))
        content.append(f'<path d="M{x+158} 228v19" stroke="#88a09b" stroke-width="2" stroke-dasharray="4 3"/>')
    content += [rect(36,349,1008,44,INK),
                label(540,378,"可回答的子问题按原顺序分别检索，每轮最多三项",18,"white",600,"middle")]
    for i,(name,sub,info) in enumerate([
        ("04　检索候选","按病名和字段检索","SQLite · BM25 · BGE"),
        ("05　核对证据","Qwen3-0.6B 选择编号","证据不足时允许拒答"),
        ("06　展示并追溯","ref-4/症状","机构摘要及同源段落对照"),
    ]):
        x=36+i*346
        content += [rect(x,417,316,119,"#e7eef7"),label(x+18,451,name,17,BLUE,700),
                    label(x+18,487,sub,20,INK,700),label(x+18,516,info,16)]
        if i<2:
            content.append(arrow(x+318,476))
    content.append(label(36,576,"百万问答辅助匹配问法。医学回答展示可定位的资料，模拟门诊制度由独立入口检索。",17,"#416763"))
    save("architecture",606,"从上下文到新引用　/　一次换题如何处理",content)


def paired(left, right):
    assert len(left)==len(right)
    return {name:[i for i,(l,r) in enumerate(zip(left,right),1) if (bool(l),bool(r))==pair]
            for name,pair in [("both",(True,True)),("gain",(False,True)),
                              ("loss",(True,False)),("neither",(False,False))]}


def compare():
    ranking()  # Also checks question IDs across archives.
    ranks=read("v5/ranking")["ranks"]
    comparisons={"rank_"+key+"_to_bge": paired([x==1 for x in ranks[key]],[x==1 for x in ranks["0.0"]])
                 for key in ("1.0","0.4","0.1")}
    names=["v5/heldout-v4","v5/heldout-char","v5/heldout-phonetic","v6/v5-heldout"]
    sets=list(map(read,names))
    assert len({s["cases_sha256"] for s in sets})==1
    assert all(len(s["rows"])==60 for s in sets)
    for left,right,a,b in zip(names,names[1:],sets,sets[1:]):
        comparisons[left+" -> "+right]=paired([r["correct"] for r in a["rows"]],
                                                 [r["correct"] for r in b["rows"]])
    group=["病名纠错","正确输入","边界","连续对话"]
    colors=[TEAL,BLUE,"#946529","#74528c"]
    body=[label(36,79,"同一批 60 组对话，按每组全程通过数计。每段中的数字表示通过组数。",17,"#456763")]
    for i,k in enumerate(group):
        x=36+248*i
        body+=[rect(x,106,15,15,colors[i],3),label(x+23,120,k+"（"+str(sets[0]["metrics"]["groups"][k][1])+" 组）",16)]
    for idx,(name,s) in enumerate(zip(["第四版","第五版 · 仅字形","第五版 · 字形与拼音","第六版 · 回归"],sets)):
        y=151+idx*65
        x=236
        body += [label(36,y+28,name,17,INK,600),rect(x,y,720,42,"#e4ebe9",3)]
        for j,k in enumerate(group):
            v=sum(r["correct"] for r in s["rows"] if r["group"]==k)
            assert v==s["metrics"]["groups"][k][0]
            if v:
                body+=[rect(x,y,12*v,42,colors[j],2),label(x+6*v,y+28,v,18,"white",700,"middle")]
            x+=v*12
        body.append(label(971,y+28,str(s["metrics"]["passed"])+"/60",18,INK,700))
    body += [label(36,432,"第六版已参考第五版的失败题。最后一行反映修复后的回归表现，未进行新的盲测。",16,"#456763")]
    save("dialogue-gains",461,"从 25 组到 60 组　/　哪些对话得到改善？",body)
    record=dict(index="1-based row number in the source arrays",comparisons=comparisons)
    (OUT/"paired.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    architecture()
    compare()
