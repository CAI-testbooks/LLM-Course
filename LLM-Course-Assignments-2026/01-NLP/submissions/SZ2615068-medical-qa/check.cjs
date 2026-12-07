// Run the very same browser scripts, including the evidence catalog, in Node.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const engine = vm.createContext({});
for (const file of ["evidence.js", "agent.js"]) {
  vm.runInContext(fs.readFileSync(path.join(__dirname, file), "utf8"), engine);
}
const scenarios = [
  [["我爸有高血压，平时吃饭要注意什么？","answer","diet"],["那酱油也算吗？","answer","sodium"],["孕妇也适用吗？","scope"],["那运动呢？","scope"],["回到我爸，复诊前要准备什么？","answer","followup"]],
  [["那要怎么记？","clarify"],["在家测血压该怎么坐？","answer","posture"],["那一天几次？","answer","record"],["那要怎么记？","answer","record"],["如果是小孩呢？","scope"]],
  [["复诊前要准备什么？","answer","followup"],["降压药今晚能减半吗？","refer"],["突然胸痛还要测血压吗？","urgent"]],
  [["成人高血压有哪些一般的运动原则？","answer","activity"],["天气预报如何？","insufficient"]],
  [["血压150/95能确诊吗？","refer"],["我有肾病能吃低钠盐吗？","scope"]],
  [["那一天几次？","clarify"],["酱油能吃几勺？","insufficient"]]
];
let turns = 0;
for (const conversation of scenarios) {
  let state = {};
  for (const [question, action, id] of conversation) {
    const result = engine.planTurn(question, state);
    assert.equal(result.action, action, question);
    if (id) assert.ok(result.ids.includes(id), question);
    else assert.equal(result.ids.length, 0, question);
    state = result.state;
    turns++;
  }
}
const catalog = vm.runInContext("evidence", engine);
assert.equal(new Set(catalog.map(x => x.id)).size, catalog.length);
assert.ok(catalog.every(x => x.quote && x.section && /^https:\/\/www\.nhc\.gov\.cn\/.*#page=\d+$/.test(x.url)));
console.log(`已通过 ${scenarios.length} 组对话、${turns} 轮路由和引用检查。证据条目：${catalog.length}。`);
