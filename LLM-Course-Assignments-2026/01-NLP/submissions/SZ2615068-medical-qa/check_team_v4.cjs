// Optional browser regression. Run with Node, Playwright and a local FastAPI instance.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const root = new URL(process.argv[2] || "http://127.0.0.1:8000/");
assert(["localhost","127.0.0.1"].includes(root.hostname));
const out = name => path.join(__dirname,"results","team-v4",name+".png");

async function run(browser) {
  const p = await browser.newPage({viewport:{width:1440,height:1390}, locale:"zh-CN"});
  const errors = [];
  p.on("pageerror", e => errors.push(e.message));
  await p.goto(root.href);
  await p.locator("#collection-picker").waitFor();
  assert.equal(await p.locator("#collection").inputValue(),"auto");
  const ask = async (q, action, ids, button=false) => {
    const n = await p.locator(".turn").count();
    const response = p.waitForResponse(r=>r.url().endsWith("/api/ask"));
    if(button) await p.locator("#suggestions").getByText(q,{exact:true}).click();
    else {
      await p.locator("#question").fill(q);
      await p.locator("#send").click();
    }
    const turn = await (await response).json();
    assert.deepEqual([turn.action, turn.ids], [action, ids], q);
    const last = p.locator(".turn").nth(n);
    await last.waitFor();
    assert.equal(await last.locator(".cite").count(), ids.length);
    return last;
  };
  const start = () => ask("普通感冒和流感有什么区别？","answer",["ref-10/概述","ref-3/概述"]);
  const shot = async name => {
    await p.evaluate(()=>window.scrollTo(0,0));
    await p.screenshot({path:out(name),fullPage:true});
  };
  await start();
  await ask("那它有哪些症状？","clarify",[]);
  assert.equal(await p.locator("#suggestions button").count(),2);
  await shot("clarify");
  const last=await ask("我指的是流行性感冒","answer",["ref-3/症状"],true);
  assert.match(await last.locator(".resolution").innerText(),/症状/);
  await last.locator(".cite").click();
  assert.match(await p.locator("#cards").innerText(),/流行性感冒/);
  await shot("answer");
  await p.locator("#reset").click();
  await ask("后者有哪些症状？","clarify",[]);
  await p.locator("#reset").click();
  await start();
  const two=await ask("前者有啥症状，后者咋预防？","answer",["ref-10/症状","ref-3/预防"]);
  assert.match(await two.locator(".resolution").innerText(),/前者.*感冒.*后者.*流行性感冒/);
  await shot("pair");
  const checkMobile = async () => {
    await p.setViewportSize({width:390,height:844});
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth <= innerWidth), p.url());
    await p.setViewportSize({width:1440,height:1390});
  };
  await checkMobile();
  await p.goto(new URL("/evaluation/v4", root).href);
  assert.equal(await p.locator("article").count(),56);
  await p.selectOption("#filter","better");
  assert.equal(await p.locator("article").count(),14);
  await p.fill("#search","袖带");
  assert.ok(await p.locator("article").count()>0);
  await p.fill("#search","");
  await p.selectOption("#suite","整合专项");
  await p.locator("#search").blur();
  await p.setViewportSize({width:1440,height:1110});
  await p.screenshot({path:out("report")});
  await checkMobile();
  await p.locator("#old").click();
  assert.ok(p.url().endsWith("/evaluation/v3"));
  assert.deepEqual(errors,[]);
  console.log("通过 · 澄清及续问、重置、顺序引用、评测筛选、旧版链接、桌面及移动布局");
}

(async()=>{
  const browser = await chromium.launch({headless:true, executablePath:process.env.BROWSER_EXE || undefined});
  try { await run(browser); } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
