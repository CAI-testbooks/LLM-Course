// Optional real-browser demo recording, for the local course service only.
const {chromium}=require("playwright");
const path=require("node:path");
const fs=require("node:fs/promises");
const assert=require("node:assert/strict");
const base=new URL(process.argv[2] || "http://127.0.0.1:8000/");
assert(["127.0.0.1","localhost"].includes(base.hostname));
const out=path.join(__dirname,"results","v5");
const cache=path.join(__dirname,".cache","v5","capture");
const recording=process.argv.includes("--record");
const view={width:1360,height:960};
const errors=[];
async function test(browser){
  await fs.mkdir(out,{recursive:true});
  const context=await browser.newContext({viewport:view,locale:"zh-CN",...(recording ?
    {recordVideo:{dir:cache,size:view}} : {})});
  const p=await context.newPage();
  const pause=async ms=>{if(recording)await p.waitForTimeout(ms);};
  p.on("pageerror",e=>errors.push(e.message));
  await p.goto(base.href);
  await p.locator("#collection-picker").waitFor();
  assert.equal(await p.locator("#collection").inputValue(),"auto");
  const shot=async name=>{
    await p.evaluate(()=>window.scrollTo(0,0));
    await p.screenshot({path:path.join(out,name+".png"),fullPage:true});
  };
  async function turn(text,action,ids,button=false){
    const n=await p.locator(".turn").count();
    if(!button) {
      if(recording)await p.locator("#question").pressSequentially(text,{delay:125});
      else await p.locator("#question").fill(text);
      await pause(650);
    }
    const reply=p.waitForResponse(r=>r.url().endsWith("/api/ask"));
    if(button)await p.locator("#suggestions").getByRole("button",{name:text,exact:true}).click();
    else await p.locator("#send").click();
    const r=await (await reply).json();
    assert.deepEqual([r.action,r.ids],[action,ids],text);
    const box=p.locator(".turn").nth(n);
    await box.waitFor();
    assert.equal(await box.locator(".cite").count(),ids.length);
    return box;
  }
  await pause(1700);
  await turn("流型感冒有什么表现？","clarify",[]);
  const pick=p.locator(".pick-name");
  assert.deepEqual(await pick.allTextContents(),["流行性感冒","感冒"]);
  assert.equal(await p.locator("#cards a").count(),0);
  await shot("options");
  await pause(4200);
  const answer=await turn("流行性感冒","answer",["ref-3/症状"],true);
  assert.equal(await pick.count(),0);
  await pause(2300);
  await answer.locator(".cite").click();
  assert.match(await p.locator("#cards").innerText(),/ref-3\/症状/);
  await shot("confirmed");
  await pause(3200);
  const next=await turn("那怎么预防？","answer",["ref-3/预防"]);
  await pause(2200);
  await next.locator(".cite").click();
  assert.match(await p.locator("#cards").innerText(),/ref-3\/预防/);
  await pause(4100);
  await p.locator("#reset").click();
  assert.equal(await p.locator(".turn").count(),0);
  await pause(800);
  await turn("过敏性鼻炎有什么表现？","answer",["ref-19/症状"]);
  await shot("exact");
  await pause(2700);
  await context.close();
  if(recording) {
    await p.video().saveAs(path.join(out,"demo.webm"));
    await p.video().delete();
  }

  const mobile=await browser.newPage({viewport:{width:390,height:844},locale:"zh-CN"});
  mobile.on("pageerror",e=>errors.push(e.message));
  const fits=async()=>assert.ok(await mobile.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  await mobile.goto(base.href);
  await mobile.locator("#collection-picker").waitFor();
  await mobile.locator("#question").fill("过敏性鼻焱有什么表现？");
  await mobile.locator("#send").click();
  await mobile.locator(".cancel-name").waitFor();
  await fits();
  await mobile.locator(".cancel-name").click();
  await mobile.getByText(/已取消选择/).waitFor();
  assert.equal(await mobile.locator(".pick-name").count(),0);
  await mobile.locator("#reset").click();
  await mobile.locator("#question").fill("确认病名：过敏性鼻炎");
  await mobile.locator("#send").click();
  await mobile.getByText(/本轮没有匹配/).waitFor();
  assert.equal(await mobile.locator(".cite").count(),0);
  if(!process.argv.includes("--demo-only")){
    await mobile.goto(new URL("/evaluation/v5",base).href);
    await mobile.locator("#cases article").first().waitFor();
    assert.equal(await mobile.locator("#cases article").count(),60);
    await fits();
    await mobile.selectOption("#filter","miss");
    assert.ok(await mobile.locator("#cases article").count()>0);
    await mobile.setViewportSize({width:1360,height:1120});
    await mobile.locator("#filter").blur();
    await mobile.screenshot({path:path.join(out,"report.png"),fullPage:true});
    await mobile.selectOption("#split","dev");
    await mobile.selectOption("#filter","");
    assert.equal(await mobile.locator("#cases article").count(),40);
    await mobile.fill("#search","流型感冒");
    assert.ok(await mobile.locator("#cases article").count()>0);
    await mobile.locator("#old").click();
    assert.ok(mobile.url().endsWith("/evaluation/v4"));
  }
  assert.deepEqual(errors,[]);
  console.log("Verified name selection, citation, follow-up, exact name, mobile layout, cancellation and reset.");
}
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.BROWSER_EXE || undefined,headless:true});
  try {await test(browser);} finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
