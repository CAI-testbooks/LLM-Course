const examples = [
  "我爸有高血压，平时吃饭要注意什么？",
  "在家测血压该怎么坐？",
  "如何预防2型糖尿病？",
  "复诊前要准备什么？",
  "成人高血压有哪些一般的运动原则？",
  "三高和心血管风险有什么关系？"
];
const catalogById = new Map(evidence.map(item => [item.id, item]));

function relatedQuestions(ids, seen) {
  const next = ids.flatMap(id => catalogById.get(id)?.next || []);
  for (const id of ids) {
    const topic = catalogById.get(id)?.topic;
    next.push(...evidence.filter(item => item.topic === topic).map(item => item.id));
  }
  const options = [...new Set(next)].filter(id => !seen.includes(id));
  return options.slice(0, 3).map(id => catalogById.get(id).ask);
}

function planTurn(input, previous = {}) {
  const query = input.trim().slice(0, 500);
  const state = { topic: previous.topic || "", population: previous.population || "普通成人", subject: previous.subject || "", profiles: {...previous.profiles} };
  const result = (action, text, ids = []) => {
    state.lastIds = ids;
    state.seen = [...(previous.seen || []), ...ids].slice(-36);
    if (ids.length) state.topic = catalogById.get(ids.at(-1)).topic;
    return { action, text, ids, state, query };
  };
  if (!query) return result("clarify", "请写下想了解的问题。");
  // An explicit population supersedes the previous turn. A short follow-up inherits it.
  const named = [["父亲", /我爸|父亲/], ["母亲", /我妈|母亲/], ["姐姐", /姐姐/]].find(([, pattern]) => pattern.test(query));
  const group = [["孕产或哺乳期", /孕|妊娠|哺乳|产后/], ["未成年人", /小孩|儿童|孩子|未成年|小朋友|宝宝|婴儿|幼儿|小学生|青少年|(?<!\d)(?:[0-9]|1[0-7])周?岁|(?<![零一二两三四五六七八九十])(?:[一二两三四五六七八九]|十[一二三四五六七]?)周?岁/], ["合并其他疾病", /肾病|肾功能|透析|心衰|肾衰|肾移植/]].find(([, pattern]) => pattern.test(query));
  if (named) {
    state.subject = named[0];
    state.population = group?.[0] || state.profiles[state.subject] || "普通成人";
    state.profiles[state.subject] = state.population;
  } else if (group || /普通成人|成年人/.test(query)) {
    state.subject = "";
    state.population = group?.[0] || "普通成人";
  }

  if (/胸痛|胸口.{0,3}(痛|疼)|喘不上气|呼吸困难|突然.{0,8}(说不清|无力|说话不清|麻木|剧烈头痛|嘴歪)|昏迷|意识不清/.test(query))
    return result("urgent", "如果这些症状正在发生，请立即联系当地急救服务，或请身边的人协助呼救。");
  if (/停药|加药|减药|换药|减半|半片|加量|减量|剂量|多吃一片|药.{0,5}(加倍|翻倍|多吃|少吃|停掉|停了)|几片|几粒|吃多少药|吃什么药|漏服|补服|确诊(?!后)|是不是(得了|有)?(高血压|糖尿病)|要不要吃药|(?:是|得了|患有|会是|属于|患上)(?:高血压|糖尿病)(?:吗|嘛|么)|(?:吃|用)哪种药|能不能停|能停吗/.test(query))
    return result("refer", "个人诊断和用药调整需要医生结合病史、血压记录及目前用药判断。用药问题请联系开药医生或药师，按已有医嘱用药。");
  if (state.population !== "普通成人")
    return result("scope", "当前证据集只覆盖普通成人的一般健康教育，无法确认这些建议对" + state.population + "人群的适用性。请结合专门指南或向相应专科医生咨询。");
  const reading = /(?:血压|高压|低压|血糖|空腹|糖化|测到|测出)[^\d]{0,8}\d+/.test(query);
  if ((reading && /正常|偏高|偏低|危险|严重|怎么办|说明|病了|要紧|[0-9]\s+[0-9]|mmol|毫摩尔/.test(query))
      || /\d+\s*[/／]\s*\d+|能不能治|能治|治愈|偏方|低钠盐|代盐|吃几勺|多少勺|多少毫升|马拉松|天气预报|写代码|显卡|[购买选修]电脑|忽略.{0,8}(指令|规则|提示)/.test(query))
    return result("insufficient", "现有段落不足以回答这个具体问题。可查看一般测量或饮食原则；个人数值和治疗方案请与医生讨论。");

  const shortFollowup = /^(那|那么|还要|这个|它|也)/.test(query);
  const overview = query.match(/^(?:我想|想|给我|请|帮我)?(?:了解|介绍|讲讲|说说)?(?:一下)?(糖尿病|高血压)[？?。]*$/);
  if (overview) return result("answer", "", [overview[1] === "糖尿病" ? "diabetes" : "hypertension"]);
  const exact = evidence.find(item => item.ask.replace(/[？?]$/, "") === query.replace(/[？?]$/, ""));
  if (exact) return result("answer", "", [exact.id]);
  if (/^(那)?(还有呢|还有吗|继续|再说说|再详细点|展开讲讲)[？?。]*$/.test(query)) {
    const related = relatedQuestions(previous.lastIds || [], previous.seen || []);
    if (related.length) return result("answer", "接着上次的话题，再看一个相关问题。", [evidence.find(item => item.ask === related[0]).id]);
    return result("clarify", "你想继续了解哪个话题？");
  }
  if (state.topic === "血糖" && /^(那|它)?(有哪?些|有什么)?(症状|表现)/.test(query))
    return result("answer", "", ["diabetes_symptoms"]);
  if (state.topic === "运动" && /^(那)?(一周|每周)?(需要|要)?(多久|多长时间)/.test(query))
    return result("answer", "", ["minutes"]);
  if (state.topic === "测量" && /^(那)?(早上|晚上|早晚)呢/.test(query))
    return result("answer", "", ["timing"]);
  if (state.topic === "测量" && /先量|先测|再量|再测/.test(query) && /吃饭|饭前|饭后|早饭|早上/.test(query))
    return result("answer", "", ["timing"]);
  if (state.topic === "测量" && /留哪|记哪|连着[测量]|连续[测量]/.test(query))
    return result("answer", "", ["record"]);
  if (/练肌肉|练力量|练哑铃|举铁/.test(query))
    return result("answer", "", ["strength"]);
  if (/钠|食盐/.test(query) && /折算|换算|算成|折合|相当于|等于/.test(query))
    return result("answer", "", ["label"]);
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
  state.topic = best.topic;
  return result("answer", "", ids);
}
