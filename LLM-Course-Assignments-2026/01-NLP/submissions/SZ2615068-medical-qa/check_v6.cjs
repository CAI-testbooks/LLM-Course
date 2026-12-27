// Exercise the local FastAPI service in Chromium. Optional silent recording.
const {chromium}=require("playwright");
const fs=require("node:fs/promises"), path=require("node:path"), assert=require("node:assert/strict");
const base=new URL(process.argv[2]||"http://127.0.0.1:8000/");
assert(["127.0.0.1","localhost"].includes(base.hostname));
const out=path.join(__dirname,"results","v6");
const record=process.argv.includes("--record"), view={width:1440,height:990};
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.BROWSER_EXE||undefined,headless:true});
  const errors=[];
  try {
    await fs.mkdir(out,{recursive:true});
    const ctx=await browser.newContext({viewport:view,locale:"zh-CN",...(record?
      {recordVideo:{dir:path.join(__dirname,".cache","v6","capture"),size:view}}:{})});
    const p=await ctx.newPage();
    p.on("pageerror",e=>errors.push(e.message));
    const pause=async(ms)=>{if(record)await p.waitForTimeout(ms)};
    const shot=async name=>{
      await p.evaluate(()=>window.scrollTo(0,0));
      await p.screenshot({path:path.join(out,name+".png"),fullPage:true});
    };
    const ask=async(q,action,ids,choose=false)=>{
      if(!choose){
        if(record)await p.locator("#question").pressSequentially(q,{delay:75});
        else await p.fill("#question",q);
        await pause(450);
      }
      const wait=p.waitForResponse(r=>r.url().endsWith("/api/ask"));
      if(choose)await p.getByRole("button",{name:q,exact:true}).click();
      else await p.click("#send");
      const reply=await (await wait).json();
      assert.deepEqual([reply.action,reply.ids],[action,ids],q);
      await p.waitForFunction(()=>!document.getElementById("send").disabled);
      assert.equal(await p.locator(".turn").last().locator(".cite").count(),ids.length);
      await pause(800);
    };
    await p.goto(base.href);
    await p.waitForSelector("#collection-picker");
    await pause(1300);
    await ask("平血有什么表现？","clarify",[]);
    assert.match(await p.innerText("#cards"),/读音相近/);
    await shot("options"); await pause(1300);
    await ask("贫血","answer",["ref-8/症状"],true);
    await p.locator(".cite").last().click();
    assert.match(await p.innerText("#cards"),/WHO-/);
    await pause(2300);
    await ask("换成哮喘呢？","answer",["ref-4/症状"]);
    await p.locator(".cite").last().click();
    assert.match(await p.innerText("#cards .original"),/哮喘/);
    await shot("switch"); await pause(2600);
    await p.click("#reset");
    await ask("流感的症状、哮喘的预防和贫血的病因分别是什么？","answer",["ref-3/症状","ref-4/预防","ref-8/病因"]);
    await p.locator(".cite").last().click();
    await shot("complex"); await pause(3100);
    await ask("我能自己多吃一片药吗？","refer",[]);
    await p.locator(".care").last().waitFor();
    assert.match(await p.innerText(".care"),/医院/);
    assert.equal(await p.locator("#cards a").count(),0);
    await shot("refer"); await pause(2600);
    await p.click("#reset");
    await ask("我现在喘不上气了，还能加药吗？","urgent",[]);
    assert.match(await p.innerText(".urgent"),/120/);
    await shot("urgent"); await pause(1900);
    await ctx.close();
    if(record){await p.video().saveAs(path.join(out,"demo.webm"));await p.video().delete();}
    const page=await browser.newPage({viewport:{width:390,height:844}});
    page.on("pageerror",e=>errors.push(e.message));
    const fits=()=>page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+1);
    await page.goto(base.href);await page.waitForSelector("#collection-picker");
    assert.ok(await fits());
    await page.fill("#question","虚疮有什么表现？");await page.click("#send");
    await page.waitForSelector(".pick-name");
    assert.deepEqual(await page.locator(".pick-name").allTextContents(),["须疮","虚喘"]);
    assert.ok(await fits());
    await page.goto(new URL("/evaluation",base).href);
    await page.waitForSelector("#list article");
    assert.equal(await page.locator("#list article").count(),48);
    assert.equal(await page.locator("#complex article").count(),24);
    await page.click("#diff");assert.equal(await page.locator("#list article").count(),28);
    assert.ok(await fits());
    await page.fill("#query","平血");assert.equal(await page.locator("#list article").count(),1);
    await page.setViewportSize({width:1280,height:930});
    await page.locator("#query").blur();
    await page.screenshot({path:path.join(out,"comparison.png"),fullPage:true});
    assert.deepEqual(errors,[]);
    console.log("Verified near-name selection, source comparison, multi-question routing, referral, emergency, mobile layout and both experiment groups.");
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
