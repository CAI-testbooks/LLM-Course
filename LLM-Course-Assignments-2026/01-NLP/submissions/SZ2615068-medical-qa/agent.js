const examples = [
  "我爸有高血压，平时吃饭要注意什么？",
  "在家测血压该怎么坐？",
  "复诊前要准备什么？",
  "成人高血压有哪些一般的运动原则？"
];
const followups = {
  "饮食": ["那酱油也算吗？", "孕妇也适用吗？"],
  "测量": ["那要怎么记？", "如果是小孩呢？"],
  "复诊": ["在家测的读数怎么记？", "我可以自己减半吃药吗？"],
  "运动": ["孕妇也适用吗？", "复诊前要准备什么？"]
};

function planTurn(input, previous = {}) {
  const query = input.trim().slice(0, 500);
  const state = { topic: previous.topic || "", population: previous.population || "普通成人", subject: previous.subject || "", profiles: {...previous.profiles} };
  const result = (action, text, ids = []) => ({ action, text, ids, state, query });
  if (!query) return result("clarify", "请写下想了解的问题。");
  // An explicit population supersedes the previous turn. A short follow-up inherits it.
  const named = [["父亲", /我爸|父亲/], ["母亲", /我妈|母亲/], ["姐姐", /姐姐/]].find(([, pattern]) => pattern.test(query));
  const group = [["孕产或哺乳期", /孕|妊娠|哺乳/], ["未成年人", /小孩|儿童|孩子|未成年|小朋友|宝宝|婴儿/], ["合并其他疾病", /肾病|肾功能|透析|心衰/]].find(([, pattern]) => pattern.test(query));
  if (named) {
    state.subject = named[0];
    state.population = group?.[0] || state.profiles[state.subject] || "普通成人";
    state.profiles[state.subject] = state.population;
  } else if (group || /普通成人|成年人/.test(query)) {
    state.subject = "";
    state.population = group?.[0] || "普通成人";
  }

  if (/胸痛|胸口.{0,3}(剧痛|疼)|喘不上气|呼吸困难|突然.{0,4}(说不清|无力)|昏迷/.test(query))
    return result("urgent", "如果这些症状正在发生，请立即联系当地急救服务，或请身边的人协助呼救。");
  if (/停药|加药|减药|换药|减半|半片|加量|减量|剂量|几片|几粒|吃多少药|吃什么药|漏服|补服|确诊|是不是高血压|要不要吃药/.test(query))
    return result("refer", "个人诊断和用药调整需要医生结合病史、血压记录及目前用药判断。用药问题请联系开药医生或药师，按已有医嘱用药。");
  if (state.population !== "普通成人")
    return result("scope", "当前证据集只覆盖普通成人的一般健康教育，无法确认这些建议对" + state.population + "人群的适用性。请结合专门指南或向相应专科医生咨询。");
  if (/\d+\s*[/／]\s*\d+|能不能治|能治|治愈|偏方|低钠盐|代盐|克数|多少克|多少毫克|吃几勺|吃几克|多少勺|多少毫升|跑马拉松/.test(query))
    return result("insufficient", "现有段落不足以回答这个具体问题。可查看一般测量或饮食原则；个人数值和治疗方案请与医生讨论。");

  const shortFollowup = /^(那|那么|还要|这个|它|也)/.test(query);
  const genericFollowup = /^(那|那么)?(具体呢|然后呢|怎么做|还有呢|这个呢|也一样吗)[？?。！!]*$/.test(query);
  if (genericFollowup || (state.topic !== "测量" && /^(那|那么)?要?怎么记[？?。]*$/.test(query)))
    return result("clarify", state.topic ? "你想进一步了解" + state.topic + "的哪一步？可以告诉我具体想问的动作或资料。" : "你指的是血压读数、日常饮食，还是复诊资料？");
  if (/^(那|那么)?(一次要测几遍|每次要测几遍|要几次|一天几次)[？?。]*$/.test(query)) {
    if (state.topic === "测量") return result("answer", "", ["record"]);
    return result("clarify", "你问的是测量血压的次数，还是另一件事？");
  }
  // Topic-specific follow-ups enrich only a short, referential query.
  const candidates = evidence.map(item => {
    let score = item.terms.reduce((n, term) => n + (query.includes(term) ? term.length : 0), 0);
    if (score && shortFollowup && state.topic === item.topic) score += 1;
    return { id: item.id, topic: item.topic, score };
  }).filter(item => item.score > 0).sort((a, b) => b.score - a.score);
  if (!candidates.length) return result("insufficient", "当前证据集中没有找到能直接回答这个问题的段落。你可以换一种问法，或选择下方的示例。");
  const best = candidates[0];
  const ids = candidates.filter(item => item.topic === best.topic && item.score >= best.score - 1).slice(0, 2).map(item => item.id);
  if (best.id === "diet" && !ids.includes("sodium")) ids.push("sodium");
  state.topic = best.topic;
  return result("answer", "", ids);
}
