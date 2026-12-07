const byId = id => document.getElementById(id);
const labels = {answer:"有指南依据",clarify:"需要澄清",insufficient:"证据不足",scope:"超出适用范围",refer:"需个体评估",urgent:"优先联系急救",error:"模型连接失败"};
let state = {};
let generation = 0;
let busy = false;
let model = "";
let historyText = [];
const serviceQuestions = ["门诊预约可以提前几天？","取消预约需要提前多久？","就诊当天签到要带什么？","教学用的患者资料需要脱敏哪些字段？"];
const served = location.protocol === "http:" || location.protocol === "https:";
function el(tag, text, cls) {
  const item = document.createElement(tag);
  if (text) item.textContent = text;
  if (cls) item.className = cls;
  return item;
}
function showSources(ids, selected, sources=evidence) {
  const cards = byId("cards");
  cards.replaceChildren();
  if (!ids.length) {
    cards.append(el("p","回答中的编号会定位到对应的指南、章节和原文。","empty"));
    return;
  }
  ids.forEach((id, index) => {
    const fact = sources.find(row => row.id === id);
    const card = el("article", "", "card");
    card.tabIndex = -1;
    card.append(el("p", "依据 " + (index+1) + " · " + (fact.full ? "WorkBuddy 模拟制度" : "国家卫生健康委"), "locator"), el("h3", fact.document), el("p", fact.section, "meta"), el("blockquote", fact.quote));
    if (fact.full) {
      const reader = el("details");
      const chars = Array.from(fact.full);
      const excerpt = el("pre","","source-text");
      excerpt.append(chars.slice(0,fact.start).join(""),el("mark",chars.slice(fact.start,fact.end).join("")),chars.slice(fact.end).join(""));
      reader.append(el("summary","定位原文 · 第 "+fact.line+" 行"),el("small",fact.id+" · 字符区间 ["+fact.start+", "+fact.end+")"),excerpt);
      reader.ontoggle=()=>{
        if (reader.open) excerpt.scrollTop += excerpt.querySelector("mark").getBoundingClientRect().top - excerpt.getBoundingClientRect().top;
      };
      card.append(reader);
    } else {
      const link = el("a", "打开指南对应页 ↗");
      link.href = fact.url; link.target = "_blank"; link.rel = "noopener noreferrer";
      card.append(link);
    }
    cards.append(card);
    if (selected === id) card.focus();
  });
}
function suggestions(items) {
  const target = byId("suggestions");
  target.replaceChildren();
  items.forEach(text => {
    const button = el("button", text);
    button.type = "button"; button.disabled = busy;
    button.onclick = () => submitTurn(text);
    target.append(button);
  });
}
function renderTurn(turn) {
  const sources=turn.sources || evidence;
  const box = el("article","","turn");
  box.append(el("p",turn.query,"user"),el("p",labels[turn.action],"who"));
  if (turn.text) box.append(el("p",turn.text,"reply"));
  turn.ids.forEach((id, i) => {
    const fact = sources.find(row => row.id === id);
    const row = el("p",fact.answer,"reply");
    const ref = el("button","["+(i+1)+"]","cite");
    ref.setAttribute("aria-label","查看依据 "+(i+1));
    ref.onclick = () => showSources(turn.ids, id, sources);
    row.append(ref); box.append(row);
  });
  const details = el("details");
  details.append(el("summary","查看本轮处理"),el("p", "适用人群：" + turn.state.population + "　主题：" + (turn.state.topic || "未确定") + "　采用段落：" + (turn.ids.join(", ") || "无") + (turn.trace?.prompt_tokens ? "　实际输入：" + turn.trace.prompt_tokens + " tokens" : "")));
  box.append(details); byId("thread").append(box);
  showSources(turn.ids, undefined, sources);
}
async function submitTurn(text) {
  if (busy || !text.trim()) return;
  const ticket = generation;
  busy = true;
  byId("send").disabled = true;
  byId("suggestions").querySelectorAll("button").forEach(b => b.disabled=true);
  byId("question").value = "";
  let turn;
  byId("send").textContent="检索中…";
  if (served) {
    try {
      const response = await fetch("/api/ask", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({question:text, history:historyText.slice(-12), background:byId("background").value, collection:byId("collection").value}), signal:AbortSignal.timeout(600000) });
      if (!response.ok) throw new Error("model unavailable");
      turn = await response.json();
    } catch {
      turn={query:text,action:"error",ids:[],state,text:"暂时无法完成推理。请检查模型服务、向量库和补充资料长度，再重试。"};
    }
  } else turn = planTurn(text, state);
  if (ticket !== generation) return;
  busy=false; byId("send").disabled=false; byId("send").textContent="提问 ↑";
  if (turn.action !== "error") {state = turn.state; historyText.push(text);}
  renderTurn(turn);
  byId("prompt-title").textContent="继续提问";
  if (byId("collection").value==="service") suggestions(serviceQuestions);
  else suggestions(state.population !== "普通成人" ? ["回到我爸，复诊前要准备什么？"] : (followups[state.topic] || examples));
  byId("question").focus();
}
byId("ask").addEventListener("submit", e => { e.preventDefault(); submitTurn(byId("question").value); });
function reset() {
  generation++; state={population:"普通成人"}; historyText=[]; busy=false; byId("send").disabled=false;
  byId("send").textContent="提问 ↑"; byId("background").value="";
  byId("thread").replaceChildren(); byId("question").value="";
  byId("prompt-title").textContent="从一个具体问题开始";
  const simulation=byId("collection").value==="service";
  byId("topic-label").textContent=simulation?"模拟制度问答":"健康教育问答";
  byId("scope-note").textContent=simulation?"教学用虚构制度，实际办理请以医院公告为准。":"成人高血压健康教育 · 课程演示";
  byId("source-title").textContent=simulation?"制度与原文":"指南与原文";
  suggestions(simulation?serviceQuestions:examples); showSources([]);
}
byId("reset").onclick=reset;
byId("collection").onchange=reset;
reset();
if (served) {
  byId("mode").textContent="连接模型服务…";
  fetch("/api/mode").then(r=>r.ok ? r.json() : null).then(info=>{
    if (info?.model) { model=info.model; byId("mode").textContent="Qwen · 混合检索"; byId("context-panel").hidden=false; byId("collection-picker").hidden=false; }
    else byId("mode").textContent="需通过 FastAPI 启动";
  }).catch(()=>{byId("mode").textContent="模型服务未连接";});
}
