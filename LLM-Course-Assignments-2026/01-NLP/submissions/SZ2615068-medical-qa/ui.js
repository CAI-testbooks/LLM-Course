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
let diseaseCounts = {};
const database = () => byId("collection").value;
const diseaseMode = () => ["auto","disease"].includes(database());
const clinicExamples = ["普通感冒和流感有什么区别？","慢性胃炎挂哪个科？","流感有哪些症状？","偏头痛有哪些诱因？",
  "慢阻肺需要做哪些检查？","哮喘会有什么表现？","贫血有哪些病因？","甲减应该挂什么科？"];
const combinedExamples = ["平血有什么表现？","流感的症状、哮喘的预防和贫血的病因分别是什么？","我能自行加药吗？","普通感冒和流感有什么区别？","流感有啥表现，量血压时袖带怎么绑？","高血压患者饮食上要注意什么？","流型感冒有什么表现？","慢性胃炎挂哪个科？"];
const demoTopics = ["流感", "哮喘", "胃炎", "偏头痛", "糖尿病", "慢阻肺", "高血压", "中耳炎"];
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
    cards.append(el("p","点击回答旁的编号，核对资料、章节和出处。","empty"));
    if (diseaseMode()) {
      cards.append(el("p",database()==="auto"?"试试病名纠错":"试试连续追问","tip-title"));
      const steps = database()==="auto"
        ? ["输入“平血有什么表现？”","确认“贫血”，对照摘要和世卫组织原文。","再问“换成哮喘呢？”，查看新引用。"]
        : ["什么是哮喘？","它有哪些症状？","哪些因素会诱发哮喘？"];
      const list = el("ol","","tips");
      steps.forEach(q=>list.append(el("li", q)));
      cards.append(list);
    }
    return;
  }
  ids.forEach((id, index) => {
    const fact = sources.find(row => row.id === id);
    const card = el("article", "", "card");
    card.tabIndex = -1;
    card.append(el("p", "依据 " + (index+1) + " · " + (fact.full ? "WorkBuddy 模拟制度" : fact.publisher), "locator"), el("h3", fact.document), el("p", fact.section, "meta"));
    if (fact.disease) {
      card.append(el("p",fact.id+" · 片段 "+fact.segment,"ref-link"));
      if (fact.line) card.append(el("p","百科条目未经临床审查，原始数据较大，可按行号在本地核对。","caution"));
    }
    if (fact.quote) card.append(el("blockquote", fact.quote));
    else if (fact.excerpt) card.append(el("p", "原文段落编号 " + fact.id, "ref-link"));
    else card.append(el("p", fact.title, "source-topic"));
    if (fact.original) {
      const original=fact.original;
      const panel=el("section","","original");
      panel.append(el("strong","对照原文 · "+original.title+" / "+original.section),
        el("p", original.text), el("small", original.id+" · 本地快照"));
      card.append(panel,el("p","按同一网址、章节和相同词组定位，所列段落可能只覆盖部分内容。","caution"));
    }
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
  const all = service ? serviceQuestions : diseaseMode()
    ? (topic ? ["什么是"+topic+"？",topic+"有什么症状？",topic+"有哪些病因？",topic+"挂什么科？"]
      : database()==="auto" ? [...combinedExamples,...examples,...clinicExamples] : clinicExamples)
    : usingLibrary()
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
  for (const topic of usingLibrary() ? publications : diseaseMode() ? demoTopics : new Set(evidence.map(f => f.topic))) {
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
function namePrompt(check) {
  const area=byId("suggestions");
  area.replaceChildren();
  const choose=(text, value, cls)=>{
    const button=el("button",text,cls);
    button.type="button";
    button.onclick=()=>submitTurn(value);
    area.append(button);
  };
  for(const item of check.candidates) choose(item.topic,"确认病名："+item.topic,"pick-name");
  choose("都不是","都不是","cancel-name");
}
function explainNames(check) {
  const cards=byId("cards");
  cards.replaceChildren(el("p","仅核对输入的名称，尚未引用医学资料。","empty"));
  for (const item of check.candidates) {
    const card=el("div","","name-match");
    const reason=item.literal?"原句中包含这个病名":item.near?"读音相近 · "+item.sound_pair.join(" / "):item.phonetic===1?"读音相同，写法不同":"名称相近";
    card.append(el("small",reason),el("h3",item.topic));
    if (item.matched!==item.topic) card.append(el("p","匹配词　"+item.matched,"meta"));
    cards.append(card);
  }
  cards.append(el("p","相似度只用于查找病名。若选项均不符合，请重新输入。","caution"));
}
function renderTurn(turn) {
  const sources=turn.sources || evidence;
  const box = el("article","","turn");
  const label = turn.trace?.mode === "mixed" ? "跨库回答 · 逐项核对" :
    turn.sources?.some(s=>s.disease) ? "疾病资料 · 依据摘录" : turn.sources?.[0]?.excerpt ? "世卫组织中文资料" :
    turn.action === "answer" && turn.sources?.[0]?.full ? "模拟制度依据" : labels[turn.action];
  const checked=turn.trace?.confirmed_name;
  const change=turn.trace?.switched;
  box.append(el("p",turn.query,"user"),el("p",turn.trace?.name_check?"病名待确认":label,"who"));
  if (checked) box.append(el("p","已按你的选择将“"+checked.term+"”确认为“"+checked.topic+"”，重新查找“"+checked.field+"”。","resolution"));
  if (change) box.append(el("p","从“"+change.previous+"”换到“"+change.topic+"”，重新检索“"+change.field+"”。","resolution"));
  if (turn.trace?.references?.length) {
    const links = turn.trace.references.map(r => "「" + r.phrase + "」指" + r.topic);
    const intro = turn.trace.after_clarification ? "按澄清前的对比顺序，" : "按上一轮对比顺序，";
    box.append(el("p", intro + links.join("，") + "。", "resolution"));
  }
  if (turn.trace?.resumed) {
    const intent = turn.trace.resumed;
    box.append(el("p", "已确认“" + intent.topic + "”，继续查找上一问的“" + intent.field + "”。", "resolution"));
  }
  if (turn.trace?.rephrased) box.append(el("p", "按“" + turn.trace.rephrased + "”查找资料。", "resolution"));
  if (turn.notice) {
    const alert=el("div","","care "+turn.notice.kind);
    alert.setAttribute("role",turn.action==="urgent"?"alert":"status");
    alert.append(el("strong",turn.notice.heading),el("p",turn.text,"reply"));
    box.append(alert);
  } else if (turn.text) box.append(el("p",turn.text,"reply"));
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
  if (turn.trace?.name_check) {
    for (const c of turn.trace.name_check.candidates) {
      const why=c.literal?"原句片段":c.near?"单字近音，等待确认":"字形 "+c.char.toFixed(2)+" · 读音 "+c.phonetic.toFixed(2);
      details.append(el("p",c.topic+"　"+why));
    }
  }
  if (turn.trace?.resumed) details.append(el("p","前次依据 " + turn.trace.resumed.source + " 仅用于确认病名，本轮重新检索。"));
  if (turn.trace?.strategy) details.append(el("p","疾病检索采用 "+(turn.trace.strategy==="hybrid"?"BGE + BM25 混合排序":"BM25 原问题检索")+"。引用由本轮证据编号绑定。"));
  if (turn.trace?.mode==="guide+bge") details.append(el("p","从原健康教育库检索，BGE 参与指南要点重排。"));
  const sourceNames = {cmedqa2:"cMedQA2", graph:"华佗知识图谱", encyclopedia:"华佗医学百科"};
  const names = Object.keys(turn.trace?.qa_sources || {}).map(k => sourceNames[k]);
  if (names.length) details.append(el("p","相似问法来自 " + names.join("、") + "，只辅助检索。"));
  byId("thread").scrollTop = box.offsetTop - byId("thread").offsetTop;
  if (turn.trace?.name_check) {
    explainNames(turn.trace.name_check);
  } else if (turn.trace?.choices) {
    const cards=byId("cards");
    cards.replaceChildren(el("p","请先确认要查的疾病，本轮未引用资料。","empty"));
    turn.trace.choices.forEach((name,i)=>cards.append(el("p",(i?"后者　":"前者　")+name,"resolution")));
  } else if (turn.notice) {
    const cards=byId("cards");
    cards.replaceChildren(el("p",turn.notice.heading,"tip-title"),
      el("p",turn.action==="urgent"?"请优先联系当地急救服务。":"这次问题需要当面评估，当前回答未引用通用疾病资料。","empty"));
  } else showSources(turn.ids, undefined, sources);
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
      const response = await fetch("/api/ask", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({question:text, history:historyText.slice(-12), history_ids:historyIds.slice(-12), background:byId("background").value, collection:database(), strategy:byId("strategy").value}), signal:AbortSignal.timeout(600000) });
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
  const choices = turn.trace?.choices;
  if (choices) suggestions(choices.map(name=>"我指的是"+name));
  const check=turn.trace?.name_check;
  if (check) namePrompt(check);
  const pause = !!turn.notice || ["urgent","refer","scope"].includes(turn.action);
  byId("suggestions").hidden = pause;
  byId("more-examples").hidden ||= pause || !!choices || !!check;
  byId("topic-filter").hidden = pause || !!choices || !!check || byId("collection").value === "service";
  byId("prompt-title").textContent = {
    urgent:"请优先联系当地急救服务", refer:"可继续咨询一般健康知识", scope:"如需切换咨询对象，请说明具体人群"
  }[turn.action] || (check ? "选择病名，继续查“"+check.field+"”" : choices ? "选择病名，继续查“" + turn.trace.pending_field + "”" : "继续提问");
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
  byId("strategy-picker").hidden=database()!=="disease";
  if (database()!=="disease") byId("strategy").value="hybrid";
  if (served && !byId("collection-picker").hidden) byId("mode").textContent=simulation?"Qwen · 模拟门诊":literature?"Qwen · 文献检索":
    database()==="disease" && byId("strategy").value==="baseline"?"Qwen · BM25":diseaseMode()?"Qwen · BGE + BM25":"Qwen · 混合检索";
  byId("topic-label").textContent=simulation?"模拟制度问答":literature?"中文文献查阅":"健康教育问答";
  byId("scope-note").textContent=simulation?"教学用虚构制度，实际办理请以医院公告为准。":literature?"原文摘录只供查阅，请结合发布机构的完整资料理解。":"成人慢病健康教育 · 个体诊疗请咨询医生";
  byId("source-title").textContent=simulation?"制度与原文":literature?"文献出处":"指南与原文";
  byId("library-summary").textContent=simulation?"2 份示例制度 · 11 个段落":literature?
    publications.length+" 篇实况报道 · "+libraryCounts.passages?.toLocaleString()+" 个段落":
    (libraryCounts.questions ? libraryCounts.questions.toLocaleString()+" 对问答 · " : "")+
    (libraryCounts.references ? libraryCounts.references+" 份资料 · " : "")+evidence.length+" 条精选要点";
  if (diseaseMode()) {
    const isAuto=database()==="auto";
    byId("topic-label").textContent=isAuto?"综合问答 · 疾病与健康教育":"疾病资料问答";
    byId("source-title").textContent=isAuto?"资料与出处":"疾病条目与出处";
    byId("scope-note").textContent="仅供教学与健康科普，百科条目未经临床审查。请勿输入个人身份信息。";
    byId("library-summary").textContent=isAuto
      ? [libraryCounts.questions && libraryCounts.questions.toLocaleString()+" 对问答", libraryCounts.references+" 份资料", diseaseCounts.topics.toLocaleString()+" 个疾病主题"].filter(Boolean).join(" · ")
      : diseaseCounts.documents.toLocaleString()+" 份文档 · "+diseaseCounts.chunks.toLocaleString()+" 个片段";
  }
  setTopics();
  byId("suggestions").hidden=false;
  byId("topic-filter").hidden=simulation;
  setSuggestions(simulation ? serviceQuestions : literature ? docExamples : diseaseMode() ? [] : examples);
  showSources([]);
}
byId("reset").onclick=reset;
byId("collection").onchange=reset;
byId("strategy").onchange=reset;
reset();
if (served) {
  byId("mode").textContent="连接模型服务…";
  fetch("/api/mode").then(r=>r.ok ? r.json() : null).then(info=>{
    if (info?.model) {
      publications=info.topics || []; libraryCounts=info.library || {};
      diseaseCounts=info.disease || {};
      byId("report").hidden=!info.report;
      if (diseaseCounts.topics) {
        for (const name of ["auto","disease"]) byId("collection").querySelector('[value="'+name+'"]').hidden=false;
        if (!historyText.length && !busy) byId("collection").value="auto";
      }
      byId("collection").querySelector('[value="literature"]').hidden=!publications.length;
      byId("mode").textContent="Qwen · 混合检索";
      byId("context-panel").hidden=false; byId("collection-picker").hidden=false;
      if (!busy && !historyText.length && !byId("question").value) reset();
    }
    else byId("mode").textContent="需通过 FastAPI 启动";
  }).catch(()=>{byId("mode").textContent="模型服务未连接";});
}
