const byId = id => document.getElementById(id);
const labels = {answer:"有指南依据",clarify:"需要澄清",insufficient:"证据不足",scope:"超出适用范围",refer:"需个体评估",urgent:"优先联系急救",error:"模型连接失败"};
let state = {};
let generation = 0;
let busy = false;
let historyText = [];
let historyIds = [];
let suggested = [];
let page = 0;
let publications = [];
let libraryCounts = {};
const docExamples = ["哮喘是什么？", "骨关节炎有哪些症状？", "什么是慢阻肺？", "什么是贫血症？"];
const usingLibrary = () => byId("collection").value === "literature";
const serviceQuestions = [
  "门诊预约可以提前几天？", "取消预约需要提前多久？", "就诊当天签到要带什么？",
  "教学用的患者资料需要脱敏哪些字段？", "常规检验报告多久出具？", "复诊时携带哪些既往资料？",
  "岗位变动后多久回收查看权限？", "临床知识库多久复核一次？", "过号了怎么办？"
];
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
    cards.append(el("p","点回答中的编号，可以查看资料来源和对应章节。","empty"));
    return;
  }
  ids.forEach((id, index) => {
    const fact = sources.find(row => row.id === id);
    const card = el("article", "", "card");
    card.tabIndex = -1;
    card.append(el("p", "依据 " + (index+1) + " · " + (fact.full ? "WorkBuddy 模拟制度" : fact.publisher), "locator"), el("h3", fact.document), el("p", fact.section, "meta"));
    if (fact.quote) card.append(el("blockquote", fact.quote));
    else if (fact.excerpt) card.append(el("p", "原文段落编号 " + fact.id, "ref-link"));
    else card.append(el("p", fact.title, "source-topic"));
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
      const link = el("a", fact.url.includes("#page=") ? "打开指南对应页 ↗" : "打开来源网页 ↗");
      link.href = fact.url; link.target = "_blank"; link.rel = "noopener noreferrer";
      card.append(link);
    }
    cards.append(card);
    if (selected === id) card.focus();
  });
}
function refreshSuggestions() {
  const topic = byId("topic-filter").value;
  const service = byId("collection").value === "service";
  const all = service ? serviceQuestions : usingLibrary()
    ? (topic ? [topic, topic+"有哪些症状？", topic+"有哪些风险因素？", "如何预防"+topic+"？"] : publications)
    : evidence.filter(f => !topic || f.topic === topic).map(f => f.ask);
  const first = topic ? [] : suggested;
  const questions = [...new Set([...first, ...all])].filter(q => !historyText.includes(q));
  const perPage = historyText.length ? 3 : 4;
  if (page * perPage >= questions.length) page = 0;
  suggestions(questions.slice(page * perPage, (page + 1) * perPage));
  byId("more-examples").hidden = questions.length <= perPage;
}
function setSuggestions(items) {
  page = 0;
  suggested = items;
  byId("topic-filter").value = "";
  refreshSuggestions();
}
const topicFilter = byId("topic-filter");
function setTopics() {
  topicFilter.replaceChildren(new Option(usingLibrary() ? "选择资料标题" : "推荐问题", ""));
  for (const topic of usingLibrary() ? publications : new Set(evidence.map(f => f.topic))) {
    topicFilter.add(new Option(topic, topic));
  }
}
topicFilter.onchange = () => { page = 0; refreshSuggestions(); };
byId("more-examples").onclick = () => { page++; refreshSuggestions(); };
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
  const label = turn.sources?.[0]?.excerpt ? "世卫组织中文资料" :
    turn.action === "answer" && turn.sources?.[0]?.full ? "模拟制度依据" : labels[turn.action];
  box.append(el("p",turn.query,"user"),el("p",label,"who"));
  if (turn.text) box.append(el("p",turn.text,"reply"));
  turn.ids.forEach((id, i) => {
    const fact = sources.find(row => row.id === id);
    if (fact.title) box.append(el("h3",fact.excerpt ? fact.document+" · "+fact.title : fact.title,"answer-title"));
    const row = el("p",fact.answer,"reply");
    const ref = el("button","["+(i+1)+"]","cite");
    ref.setAttribute("aria-label","查看依据 "+(i+1));
    ref.onclick = () => showSources(turn.ids, id, sources);
    row.append(ref); box.append(row);
    if (fact.detail) box.append(el("p",fact.detail,"answer-detail"));
  });
  const details = el("details");
  details.append(el("summary","查看本轮处理"),el("p", "适用人群：" + turn.state.population + "　主题：" + (turn.state.topic || "未确定") + "　采用段落：" + (turn.ids.join(", ") || "无") + (turn.trace?.prompt_tokens ? "　实际输入：" + turn.trace.prompt_tokens + " tokens" : "")));
  box.append(details); byId("thread").append(box);
  const sourceNames = {cmedqa2:"cMedQA2", graph:"华佗知识图谱", encyclopedia:"华佗医学百科"};
  const names = Object.keys(turn.trace?.qa_sources || {}).map(k => sourceNames[k]);
  if (names.length) details.append(el("p","相似问法来自 " + names.join("、") + "，只辅助检索。"));
  byId("thread").scrollTop = box.offsetTop - byId("thread").offsetTop;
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
      const response = await fetch("/api/ask", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({question:text, history:historyText.slice(-12), history_ids:historyIds.slice(-12), background:byId("background").value, collection:byId("collection").value}), signal:AbortSignal.timeout(600000) });
      if (!response.ok) throw new Error("model unavailable");
      turn = await response.json();
    } catch {
      turn={query:text,action:"error",ids:[],state,text:"暂时无法完成推理。请检查模型服务、向量库和补充资料长度，再重试。"};
    }
  } else turn = planTurn(text, state);
  if (ticket !== generation) return;
  busy=false; byId("send").disabled=false; byId("send").textContent="提问 ↑";
  if (turn.action !== "error") {
    state = turn.state;
    historyText.push(text);
    historyIds.push(turn.ids);
  }
  renderTurn(turn);
  byId("prompt-title").textContent="继续提问";
  if (byId("collection").value === "service") setSuggestions(serviceQuestions);
  else if (usingLibrary() && !turn.sources?.[0]?.excerpt) setSuggestions(docExamples);
  else setSuggestions(turn.suggestions || relatedQuestions(turn.ids, historyIds.flat()));
  const pause = ["urgent","refer","scope"].includes(turn.action);
  byId("suggestions").hidden = pause;
  byId("more-examples").hidden ||= pause;
  byId("topic-filter").hidden = pause || byId("collection").value === "service";
  byId("prompt-title").textContent = {
    urgent:"请优先联系当地急救服务", refer:"可继续咨询一般健康知识", scope:"如需切换咨询对象，请说明具体人群"
  }[turn.action] || "继续提问";
  byId("question").focus();
}
byId("ask").addEventListener("submit", e => { e.preventDefault(); submitTurn(byId("question").value); });
function reset() {
  generation++; state={population:"普通成人"}; historyText=[]; historyIds=[]; busy=false; byId("send").disabled=false;
  byId("send").textContent="提问 ↑"; byId("background").value="";
  byId("thread").replaceChildren(); byId("question").value="";
  byId("prompt-title").textContent="从一个具体问题开始";
  const simulation=byId("collection").value==="service";
  const literature=usingLibrary();
  byId("topic-label").textContent=simulation?"模拟制度问答":literature?"中文文献查阅":"健康教育问答";
  byId("scope-note").textContent=simulation?"教学用虚构制度，实际办理请以医院公告为准。":literature?"原文摘录只供查阅，请结合发布机构的完整资料理解。":"成人慢病健康教育 · 个体诊疗请咨询医生";
  byId("source-title").textContent=simulation?"制度与原文":literature?"文献出处":"指南与原文";
  byId("library-summary").textContent=simulation?"2 份示例制度 · 11 个段落":literature?
    publications.length+" 篇实况报道 · "+libraryCounts.passages?.toLocaleString()+" 个段落":
    (libraryCounts.questions ? libraryCounts.questions.toLocaleString()+" 对问答 · " : "")+
    (libraryCounts.references ? libraryCounts.references+" 份资料 · " : "")+evidence.length+" 条精选要点";
  setTopics();
  byId("suggestions").hidden=false;
  byId("topic-filter").hidden=simulation;
  setSuggestions(simulation ? serviceQuestions : literature ? docExamples : examples);
  showSources([]);
}
byId("reset").onclick=reset;
byId("collection").onchange=reset;
reset();
if (served) {
  byId("mode").textContent="连接模型服务…";
  fetch("/api/mode").then(r=>r.ok ? r.json() : null).then(info=>{
    if (info?.model) {
      publications=info.topics || []; libraryCounts=info.library || {};
      byId("collection").querySelector('[value="literature"]').hidden=!publications.length;
      byId("mode").textContent="Qwen · 混合检索";
      byId("context-panel").hidden=false; byId("collection-picker").hidden=false;
      if (!busy && !historyText.length && !byId("question").value) reset();
    }
    else byId("mode").textContent="需通过 FastAPI 启动";
  }).catch(()=>{byId("mode").textContent="模型服务未连接";});
}
