"use strict";
const $ = (id) => document.getElementById(id);
let sessionId = null, background = "", busy = false;

function el(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}
function safeUrl(value) {
  try { const url = new URL(value); return ["http:", "https:"].includes(url.protocol) ? url.href : null; }
  catch { return null; }
}
function scrollChat() { $("chat-log").scrollTop = $("chat-log").scrollHeight; }
function showSources(result) {
  const used = result.citations || [];
  const items = used.length ? used : (result.retrieved || []).slice(0, 3).map((item, i) => ({...item, label: `R${i + 1}`}));
  $("sources").replaceChildren();
  $("source-count").textContent = String(used.length);
  $("source-intro").textContent = result.reason === "individual_treatment_boundary" ? "个人治疗问题需要医生评估，本轮不展示历史治疗建议。" : used.length ? "点击回答中的编号，可定位对应原文。" : "以下为检索到的资料；未作为确定回答的引用。";
  for (const item of items) {
    const card = el("article", "source-card"); card.id = `src-${item.label}`;
    const head = el("div", "source-card-head");
    head.append(el("span", "citation-label", item.label), el("h3", "", `${item.title} · ${item.article}`));
    const sourceType = item.source_type === "who" ? "WHO 中文事实清单" : item.source_type === "cmedqa2" ? "cMedQA2 历史社区回答" : "医疗参考资料";
    card.append(head, el("p", "source-info", `${sourceType}  /  来源日期：${item.publish_date || "来源未标注"}\n正文第 ${item.source_line_start}–${item.source_line_end} 段`), el("blockquote", "", item.text));
    const url = safeUrl(item.url);
    if (url) { const link = el("a", "", "打开来源原文 ↗"); link.href = url; link.target = "_blank"; link.rel = "noopener noreferrer"; card.append(link); }
    $("sources").append(card);
  }
  if (!items.length) $("sources").append(el("p", "source-intro", "没有找到足以支持回答的资料。"));
  $("turn-meta").hidden = false;
  const context = result.context;
  $("turn-meta").textContent = `本轮用时 ${Number(result.seconds || 0).toFixed(2)} 秒` + (context ? `\n输入上下文：${context.prompt_tokens.toLocaleString("zh-CN")} tokens${context.counter.includes("upper bound") ? "（保守估计）" : ""}\n历史移出：${context.dropped_history_messages} 条；资料移出：${context.dropped_evidence_chunks} 段` : "\n依据不足，未生成确定回答。");
}
function message(role, text, result) {
  $("welcome")?.remove();
  const wrapper = el("article", `message ${role}`);
  if (role === "assistant") {
    const head = el("div", "message-heading");
    head.append(el("span", "avatar", "医"), el("span", "author-name", "医据"), el("span", `answer-status ${result?.abstained ? "refused" : ""}`, result ? (result.abstained ? "依据不足 · 无法确定" : `${result.citations.length} 条引用`) : ""));
    wrapper.append(head);
  }
  const bubble = el("div", "bubble");
  if (result && !result.abstained) {
    const citations = new Set(result.citations.map((item) => item.label));
    for (const part of text.split(/(\[C\d+\])/g)) {
      const label = part.slice(1, -1);
      if (citations.has(label)) {
        const button = el("button", "cite-button", label);
        button.type = "button";
        button.addEventListener("click", () => { showSources(result); const source = $(`src-${label}`); source?.classList.add("highlight"); source?.scrollIntoView({behavior: "smooth", block: "nearest"}); });
        bubble.append(button);
      } else bubble.append(document.createTextNode(part));
    }
  } else bubble.textContent = text;
  wrapper.append(bubble); $("chat-log").append(wrapper); scrollChat(); return wrapper;
}
async function sendQuestion(question) {
  if (busy || !question.trim()) return;
  busy = true; $("send").disabled = true; $("new-chat").disabled = true;
  message("user", question);
  const pending = message("assistant", ""); pending.querySelector(".bubble").append(el("span", "pending-dots", "···"));
  try {
    const response = await fetch("/api/chat", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({question, session_id: sessionId, background})});
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "请求未完成，请检查问题或稍后重试。");
    sessionId = result.session_id; pending.remove(); message("assistant", result.answer, result); showSources(result);
  } catch (error) {
    const bubble = pending.querySelector(".bubble"); bubble.classList.add("error"); bubble.textContent = error.message; scrollChat();
  } finally { busy = false; $("send").disabled = false; $("new-chat").disabled = false; $("question").focus(); }
}
$("chat-form").addEventListener("submit", (event) => { event.preventDefault(); const question = $("question").value.trim(); if (!busy && question) { $("question").value = ""; sendQuestion(question); } });
$("question").addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("chat-form").requestSubmit(); } });
document.querySelectorAll("[data-question]").forEach((button) => button.addEventListener("click", () => { $("question").value = button.dataset.question; $("question").focus(); }));
$("new-chat").addEventListener("click", async () => { if (sessionId) await fetch(`/api/session/${sessionId}`, {method: "DELETE"}).catch(() => {}); location.reload(); });
$("background-file").addEventListener("change", async (event) => {
  const file = event.target.files[0]; if (!file) return;
  const text = await file.text();
  if (text.length > 200000) { message("assistant", "补充材料超过 20 万字，请拆分后再添加。"); event.target.value = ""; return; }
  background = text; $("attachment").hidden = false; $("attachment-name").textContent = `${file.name} · ${text.length.toLocaleString("zh-CN")} 字符`;
});
$("remove-attachment").addEventListener("click", () => { background = ""; $("background-file").value = ""; $("attachment").hidden = true; });
fetch("/api/status").then((response) => response.json()).then((status) => {
  $("corpus-status").textContent = `${status.documents.toLocaleString("zh-CN")} 份医疗资料 · ${status.chunks.toLocaleString("zh-CN")} 段资料`;
  $("mode").textContent = status.backend === "extractive" ? "资料摘录模式" : status.model;
  $("mode").classList.toggle("diagnostic", status.backend === "extractive");
}).catch(() => { $("corpus-status").textContent = "资料库尚未连接"; $("mode").textContent = "服务未连接"; });
