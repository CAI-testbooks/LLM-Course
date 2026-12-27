import { FilmCartridge3D } from "/static/film_cartridge_3d.js";
import { MedicalParticleField } from "/static/particle_field.js";

const bgFieldCanvas = document.getElementById("bgFieldCanvas");
const heroTitleWrap = document.getElementById("heroTitleWrap");
const composerDock = document.getElementById("composerDock");
const messagesEl = document.getElementById("messages");
const queryInput = document.getElementById("queryInput");
const sendBtn = document.getElementById("sendBtn");
const clearBtn = document.getElementById("clearBtn");

const statusDot = document.getElementById("statusDot");
const versionBadge = document.getElementById("versionBadge");
const fovText = document.getElementById("fovText");
const disclaimerBar = document.getElementById("disclaimerBar");

const cartridgeZone = document.getElementById("cartridgeZone");
const hudState = document.getElementById("hudState");
const stackToggleBtn = document.getElementById("stackToggleBtn");
const filmPlaceholder = document.getElementById("filmPlaceholder");
const filmTray = document.getElementById("filmTray");
const filmLightbox = document.getElementById("filmLightbox");
const cartridgeDock = document.getElementById("cartridgeDock");
const cartridgeLipMask = document.getElementById("cartridgeLipMask");
const linkOverlay = document.getElementById("linkOverlay");

const cartridgeCanvas = document.getElementById("cartridgeCanvas");
const particleField = new MedicalParticleField(bgFieldCanvas);
const cartridge = new FilmCartridge3D(cartridgeCanvas);

let chatHistory = [];
let maxContextTokens = 65536;
let minSimilarityScore = 0.2;
let turnCounter = 0;

/** @type {Record<string, any>} */
const turnResponses = {};
let activeTurnId = null;
let lockedAnchorEl = null;
let hoveredAnchorEl = null;
let isDeckExpanded = false;
let ejectResetTimer = null;
let linkTrackRaf = null;
let linkBoostUntil = 0;

// 复用轻量浮层节点，避免每帧重建 DOM
const linkStartNode = document.createElement("div");
linkStartNode.className = "link-node-start";
const linkEndNode = document.createElement("div");
linkEndNode.className = "link-node-end";
const linkConfPill = document.createElement("div");
linkConfPill.className = "link-conf-pill";
linkOverlay.append(linkStartNode, linkEndNode, linkConfPill);
linkOverlay.hidden = true;

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function syncCartridgeSlotGeometry() {
  if (!cartridgeZone) return;
  const metrics = cartridge.getSlotMetrics();
  const slotInset = Math.max(26, Math.min(metrics.canvasHeight - 44, metrics.slotTopPx));
  const slotLeft = Math.max(8, metrics.slotLeftPx);
  const slotWidth = Math.max(200, metrics.slotWidthPx);
  const cardWidth = Math.max(260, Math.round(slotWidth * 0.96));

  cartridgeZone.style.setProperty("--slot-inset", `${slotInset}px`);
  cartridgeZone.style.setProperty("--slot-left", `${slotLeft}px`);
  cartridgeZone.style.setProperty("--slot-width", `${slotWidth}px`);
  cartridgeZone.style.setProperty("--slot-card-width", `${cardWidth}px`);
}

function runFlipTransition(mutateDomFn) {
  const els = [heroTitleWrap, composerDock];
  const firstRects = els.map((el) => el.getBoundingClientRect());
  mutateDomFn();
  const lastRects = els.map((el) => el.getBoundingClientRect());

  els.forEach((el, idx) => {
    const f = firstRects[idx];
    const l = lastRects[idx];
    if (!f.width || !l.width) return;

    const dx = f.left - l.left;
    const dy = f.top - l.top;
    // 标题块保持等比例缩放，避免文字拉扁；输入栏保持平滑位移动效
    const scaleX = el === heroTitleWrap ? f.width / l.width : 1;
    const scaleY = el === heroTitleWrap ? f.width / l.width : 1;

    el.style.transition = "none";
    el.style.transformOrigin = "top left";
    el.style.transform = `translate3d(${dx}px, ${dy}px, 0) scale(${scaleX}, ${scaleY})`;
  });

  void document.body.offsetHeight;

  els.forEach((el) => {
    el.style.transition = "transform 680ms cubic-bezier(0.22, 1, 0.36, 1)";
    el.style.transform = "none";
  });

  setTimeout(() => {
    els.forEach((el) => {
      el.style.transition = "";
      el.style.transform = "";
      el.style.transformOrigin = "";
    });
  }, 720);
}

function transitionToActive() {
  if (!document.body.classList.contains("is-landing")) return;
  runFlipTransition(() => {
    document.body.classList.remove("is-landing");
    document.body.classList.add("is-active");
  });
  const resync = () => {
    cartridge.resizeNow();
    syncCartridgeSlotGeometry();
  };
  requestAnimationFrame(resync);
  setTimeout(resync, 220);
  setTimeout(resync, 460);
  setTimeout(resync, 720);
}

function transitionToLanding() {
  if (document.body.classList.contains("is-landing")) return;
  runFlipTransition(() => {
    document.body.classList.remove("is-active");
    document.body.classList.add("is-landing");
  });
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    maxContextTokens = Number(data.max_context_tokens) || 65536;
    minSimilarityScore = Number(data.min_similarity_score) || 0.2;
    const modeLabel = `${data.retrieval_mode || "hybrid"}${data.rerank_enabled ? "+rerank" : ""}`;
    versionBadge.textContent = modeLabel.toUpperCase();
    fovText.textContent = `FOV 0 / ${(maxContextTokens / 1000).toFixed(1)}K`;
    if (data.disclaimer) {
      disclaimerBar.textContent = data.disclaimer;
    }
  } catch (err) {
    versionBadge.textContent = "OFFLINE";
  }
}

function updateFov(resp) {
  const est = resp?.context_stats?.estimated_prompt_tokens || resp?.total_tokens || 0;
  const estStr = est >= 1000 ? `${(est / 1000).toFixed(1)}K` : String(est);
  fovText.textContent = `FOV ${estStr} / ${(maxContextTokens / 1000).toFixed(1)}K`;
}

function formatReportBody(answerText, turnId, disclaimer) {
  let mainText = String(answerText || "");
  let hasDisclaimer = false;
  if (disclaimer && mainText.includes(disclaimer)) {
    mainText = mainText.replace(disclaimer, "").trim();
    hasDisclaimer = true;
  }

  let html = escapeHtml(mainText);
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\[(\d+)\]/g, (_, num) => {
    return `<button type="button" class="cite-anchor" data-turn="${turnId}" data-cite="${num}">[⊕${num}]</button>`;
  });

  if (hasDisclaimer) {
    html += `<div class="report-disclaimer">${escapeHtml(disclaimer)}</div>`;
  }
  return html;
}

function setDeckExpanded(expanded) {
  isDeckExpanded = Boolean(expanded);
  filmTray.classList.toggle("is-expanded", isDeckExpanded);
  filmTray.classList.toggle("is-stacked", !isDeckExpanded);
  stackToggleBtn.textContent = isDeckExpanded ? "堆叠视图" : "铺开视图";
  if (lockedAnchorEl || hoveredAnchorEl) {
    linkBoostUntil = performance.now() + 420;
    startLinkTracking();
  }
}

function selectFilmCard(citeIndex) {
  const cards = Array.from(filmTray.querySelectorAll(".film-card"));
  if (!cards.length) return;
  let found = false;
  cards.forEach((card) => {
    const match = Number(card.dataset.sliceIndex) === Number(citeIndex);
    card.classList.toggle("is-active", match);
    if (match) {
      found = true;
      card.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  });
  filmTray.classList.toggle("has-active", found);
  if (found && (lockedAnchorEl || hoveredAnchorEl)) {
    linkBoostUntil = performance.now() + 420;
    startLinkTracking();
  }
}

function renderFilmTrayForTurn(turnId, targetCitationIndex = null) {
  const resp = turnResponses[turnId];
  if (!resp) return;

  if (ejectResetTimer) {
    clearTimeout(ejectResetTimer);
    ejectResetTimer = null;
  }

  activeTurnId = turnId;
  filmPlaceholder.style.display = "none";
  filmTray.innerHTML = "";
  filmTray.classList.remove("has-active");
  cartridgeLipMask.classList.remove("is-ejecting", "is-refused");
  syncCartridgeSlotGeometry();

  const lbHeight = filmLightbox.clientHeight || 360;

  if (resp.refused) {
    cartridge.setState("refused");
    cartridge.setFrameCount(0, true);
    particleField.setMode("refused");
    cartridgeLipMask.classList.add("is-refused");
    statusDot.classList.remove("is-scanning");
    statusDot.classList.add("is-refused");
    hudState.textContent = "EXPOSURE REJECTED";
    hudState.classList.add("is-refused");
    stackToggleBtn.hidden = true;

    const maxScore = Number(resp.max_score ?? 0);
    const thPct = Math.min(95, Math.max(5, Math.round(minSimilarityScore * 100)));
    const scorePct = Math.min(98, Math.max(2, Math.round(maxScore * 100)));

    const card = document.createElement("div");
    card.className = "film-card is-rejected";
    card.style.setProperty("--tilt", "-0.6deg");
    card.style.setProperty("--stack-x", "0px");
    card.style.setProperty("--eject-origin-y", "180px");
    card.innerHTML = `
      <div class="film-sprocket left"></div>
      <div class="film-sprocket right"></div>
      <div class="film-edge-top">
        <span>CMED-70MM // OVEREXPOSED</span>
        <span>EXPOSURE REJECTED</span>
      </div>
      <div class="rejected-title">无效曝光废片 · 安全护栏已阻断</div>
      <div class="rejected-reason">
        判定原因：<code>${escapeHtml(resp.refusal_reason || "low_similarity")}</code><br/>
        当前知识库信噪比不足，系统拒绝在缺乏可靠医疗依据时推测作答。
      </div>
      <div class="snr-meter">
        <div class="snr-threshold-line" style="left: ${thPct}%;" title="安全阈值 ${minSimilarityScore}"></div>
        <div class="snr-score-dot" style="left: ${scorePct}%;" title="当前峰值 ${maxScore.toFixed(4)}"></div>
      </div>
      <div class="film-edge-bottom">
        <span>PEAK ${maxScore.toFixed(4)}</span>
        <span>THRESHOLD ${minSimilarityScore.toFixed(2)}</span>
      </div>
    `;
    filmTray.appendChild(card);
    return;
  }

  const citations = resp.citations || [];
  if (citations.length === 0) {
    cartridge.setState("idle");
    cartridge.setFrameCount(0, false);
    particleField.setMode("idle");
    hudState.textContent = "0 FRAMES";
    hudState.classList.remove("is-refused");
    stackToggleBtn.hidden = true;
    filmPlaceholder.style.display = "block";
    filmPlaceholder.textContent = "本次回答未附带可显影的参考胶片。";
    return;
  }

  cartridge.setFrameCount(citations.length, false);
  cartridge.triggerEject(citations.length);
  particleField.setMode("ejecting");
  cartridgeLipMask.classList.add("is-ejecting");

  const dockRect = cartridgeDock.getBoundingClientRect();
  if (dockRect.width > 0) {
    particleField.triggerRipple(dockRect.left + dockRect.width * 0.5, dockRect.top + 48, 0.92);
  }

  statusDot.classList.remove("is-scanning", "is-refused");
  hudState.classList.remove("is-refused");
  hudState.textContent = `EJECTED · ${citations.length} FRAMES`;

  stackToggleBtn.hidden = citations.length < 2;
  setDeckExpanded(isDeckExpanded);

  const tilts = ["-1.5deg", "1.3deg", "-1.0deg", "1.6deg", "-0.8deg"];
  const stackOffsets = ["-5px", "6px", "-3px", "5px", "-4px"];
  citations.forEach((c, idx) => {
    const card = document.createElement("div");
    card.className = "film-card";
    card.dataset.sliceIndex = String(c.index);
    card.style.setProperty("--tilt", tilts[idx % tilts.length]);
    card.style.setProperty("--stack-x", stackOffsets[idx % stackOffsets.length]);
    card.style.setProperty("--eject-delay", `${idx * 155}ms`);
    const stepPerCard = isDeckExpanded ? 128 : 66;
    const originY = Math.max(96, Math.min(lbHeight - 20, (citations.length - idx) * stepPerCard + 52));
    card.style.setProperty("--eject-origin-y", `${originY}px`);
    card.innerHTML = `
      <div class="film-sprocket left"></div>
      <div class="film-sprocket right"></div>
      <div class="film-edge-top">
        <span>CMED-70MM · FRAME ${String(c.index).padStart(2, "0")}A</span>
        <span class="film-conf-badge">CONF ${Number(c.score).toFixed(4)}</span>
      </div>
      <div class="film-body">${escapeHtml(c.text)}</div>
      <div class="film-edge-bottom">
        <span>DOC // ${escapeHtml(c.doc_id)}</span>
        <span>ISO 400 · ${escapeHtml(c.source || "cMedQA2")}</span>
      </div>
    `;
    card.addEventListener("click", () => {
      const already = card.classList.contains("is-active");
      if (already) {
        card.classList.remove("is-active");
        filmTray.classList.remove("has-active");
      } else {
        selectFilmCard(c.index);
      }
      if (lockedAnchorEl || hoveredAnchorEl) {
        linkBoostUntil = performance.now() + 400;
        startLinkTracking();
      }
    });
    filmTray.appendChild(card);
  });

  ejectResetTimer = setTimeout(() => {
    cartridgeLipMask.classList.remove("is-ejecting");
    if (cartridge.state === "ejecting") {
      cartridge.setState("idle");
      particleField.setMode("idle");
    }
    ejectResetTimer = null;
  }, 950 + citations.length * 165);

  if (targetCitationIndex !== null) {
    selectFilmCard(targetCitationIndex);
  }
}

function clearLinkOverlay() {
  linkOverlay.hidden = true;
  particleField.setLinkTarget(null, null, false);
  if (linkTrackRaf !== null) {
    cancelAnimationFrame(linkTrackRaf);
    linkTrackRaf = null;
  }
}

function updateLinkOverlayAndParticles() {
  const anchor = lockedAnchorEl || hoveredAnchorEl;
  if (!anchor || !document.body.contains(anchor) || window.innerWidth < 960) {
    clearLinkOverlay();
    return false;
  }

  const citeIndex = Number(anchor.dataset.cite);
  const turnId = anchor.dataset.turn;
  if (turnId !== activeTurnId) {
    clearLinkOverlay();
    return false;
  }

  const targetCard = filmTray.querySelector(`.film-card[data-slice-index="${citeIndex}"]`);
  if (!targetCard) {
    clearLinkOverlay();
    return false;
  }

  const aRect = anchor.getBoundingClientRect();
  const mRect = messagesEl.getBoundingClientRect();
  if (aRect.bottom < mRect.top - 4 || aRect.top > mRect.bottom + 4) {
    linkOverlay.hidden = true;
    particleField.setLinkTarget(null, null, false);
    return true;
  }

  const cRect = targetCard.getBoundingClientRect();
  const lbRect = filmLightbox.getBoundingClientRect();

  const x1 = aRect.right + 4;
  const y1 = aRect.top + aRect.height * 0.5;
  const x2 = cRect.left + 2;
  const rawY2 = cRect.top + Math.min(28, cRect.height * 0.35);
  const y2 = Math.max(lbRect.top + 10, Math.min(lbRect.bottom - 14, rawY2));

  const gutterX = Math.max(x1 + 24, Math.min(x2 - 20, lbRect.left - 12));
  particleField.setLinkTarget({ x: x1, y: y1 }, { x: x2, y: y2 }, true, gutterX);

  const dx = x2 - x1;
  const span = Math.max(46, Math.abs(dx) * 0.46);
  const c1x = dx > 40 ? Math.max(x1 + 44, Math.min(gutterX + 12, x1 + span)) : x1 + span;
  const c2x = dx > 40 ? Math.min(x2 - 48, Math.max(gutterX - 12, x2 - span)) : x2 - span;
  const midX = 0.125 * x1 + 0.375 * c1x + 0.375 * c2x + 0.125 * x2;
  const midY = 0.5 * (y1 + y2);

  const resp = turnResponses[turnId];
  const citeObj = (resp?.citations || []).find((c) => c.index === citeIndex);
  const confText = citeObj ? `CONF ${Number(citeObj.score).toFixed(4)}` : `FRAME #${citeIndex}`;

  linkOverlay.hidden = false;
  linkStartNode.style.left = `${x1.toFixed(1)}px`;
  linkStartNode.style.top = `${y1.toFixed(1)}px`;
  linkEndNode.style.left = `${x2.toFixed(1)}px`;
  linkEndNode.style.top = `${y2.toFixed(1)}px`;
  linkConfPill.style.left = `${midX.toFixed(1)}px`;
  linkConfPill.style.top = `${(midY - 14).toFixed(1)}px`;
  linkConfPill.textContent = confText;
  return true;
}

function startLinkTracking() {
  if (linkTrackRaf !== null) return;
  const step = (now) => {
    const active = updateLinkOverlayAndParticles();
    if (!active) return;
    if (now < linkBoostUntil || lockedAnchorEl || hoveredAnchorEl) {
      linkTrackRaf = requestAnimationFrame(step);
    } else {
      linkTrackRaf = null;
    }
  };
  linkTrackRaf = requestAnimationFrame(step);
}

function updateAnchorActiveClasses() {
  document.querySelectorAll(".cite-anchor.is-active").forEach((el) => el.classList.remove("is-active"));
  const active = lockedAnchorEl || hoveredAnchorEl;
  if (active) active.classList.add("is-active");
}

function handleAnchorEnter(anchor) {
  hoveredAnchorEl = anchor;
  const turnId = anchor.dataset.turn;
  const citeIndex = Number(anchor.dataset.cite);
  if (turnId !== activeTurnId) {
    renderFilmTrayForTurn(turnId, citeIndex);
  } else {
    selectFilmCard(citeIndex);
  }
  updateAnchorActiveClasses();
  linkBoostUntil = performance.now() + 450;
  startLinkTracking();
}

function handleAnchorLeave() {
  hoveredAnchorEl = null;
  updateAnchorActiveClasses();
  if (lockedAnchorEl) {
    linkBoostUntil = performance.now() + 250;
    startLinkTracking();
  } else {
    clearLinkOverlay();
  }
}

function handleAnchorClick(anchor) {
  if (lockedAnchorEl === anchor) {
    lockedAnchorEl = null;
    clearLinkOverlay();
  } else {
    lockedAnchorEl = anchor;
    handleAnchorEnter(anchor);
  }
  updateAnchorActiveClasses();
}

stackToggleBtn.addEventListener("click", () => {
  setDeckExpanded(!isDeckExpanded);
});

messagesEl.addEventListener("mouseover", (e) => {
  const anchor = e.target.closest(".cite-anchor");
  if (anchor && (!e.relatedTarget || !anchor.contains(e.relatedTarget))) {
    handleAnchorEnter(anchor);
  }
});

messagesEl.addEventListener("mouseout", (e) => {
  const anchor = e.target.closest(".cite-anchor");
  if (anchor && (!e.relatedTarget || !anchor.contains(e.relatedTarget))) {
    handleAnchorLeave();
  }
});

messagesEl.addEventListener("click", (e) => {
  const anchor = e.target.closest(".cite-anchor");
  if (anchor) {
    e.stopPropagation();
    handleAnchorClick(anchor);
  } else if (lockedAnchorEl) {
    lockedAnchorEl = null;
    updateAnchorActiveClasses();
    clearLinkOverlay();
  }
});

messagesEl.addEventListener("scroll", () => {
  if (lockedAnchorEl || hoveredAnchorEl) updateLinkOverlayAndParticles();
});

filmLightbox.addEventListener("scroll", () => {
  if (lockedAnchorEl || hoveredAnchorEl) updateLinkOverlayAndParticles();
});

window.addEventListener("resize", () => {
  particleField.resizeNow();
  cartridge.resizeNow();
  syncCartridgeSlotGeometry();
  if (lockedAnchorEl || hoveredAnchorEl) updateLinkOverlayAndParticles();
});

document.querySelectorAll(".example-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    queryInput.value = btn.dataset.query || "";
    queryInput.focus();
  });
});

async function sendQuery() {
  const query = queryInput.value.trim();
  if (!query) return;

  transitionToActive();

  if (ejectResetTimer) {
    clearTimeout(ejectResetTimer);
    ejectResetTimer = null;
  }

  lockedAnchorEl = null;
  hoveredAnchorEl = null;
  clearLinkOverlay();
  cartridgeLipMask.classList.remove("is-ejecting", "is-refused");

  queryInput.value = "";
  sendBtn.disabled = true;

  turnCounter += 1;
  const turnId = `turn_${turnCounter}`;

  const userGroup = document.createElement("div");
  userGroup.className = "turn-user-group";
  const userBubble = document.createElement("div");
  userBubble.className = "msg-user";
  userBubble.textContent = query;
  userGroup.appendChild(userBubble);
  messagesEl.appendChild(userGroup);

  const reportEl = document.createElement("article");
  reportEl.className = "msg-assistant";
  reportEl.innerHTML = `
    <div class="report-label">CLINICAL REPORT // ${turnId.toUpperCase()}</div>
    <div class="report-content">正在检索医疗胶片库与精排显影...</div>
  `;
  const reportBodyEl = reportEl.querySelector(".report-content");
  messagesEl.appendChild(reportEl);
  messagesEl.scrollTop = messagesEl.scrollHeight;

  cartridge.setState("scanning");
  particleField.setMode("scanning");
  statusDot.classList.remove("is-refused");
  statusDot.classList.add("is-scanning");
  hudState.classList.remove("is-refused");
  hudState.textContent = "DEVELOPING...";

  let streamedText = "";

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, history: chatHistory }),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith("data:")) continue;
        const ev = JSON.parse(line.slice(5).trim());

        if (ev.type === "meta") {
          if (ev.rewritten_query && ev.rewritten_query !== query) {
            const rwEl = document.createElement("div");
            rwEl.className = "rewrite-hint";
            rwEl.textContent = `↳ 增强检索式 // ${ev.rewritten_query}`;
            userGroup.appendChild(rwEl);
          }
        } else if (ev.type === "delta") {
          streamedText += ev.content;
          reportBodyEl.textContent = streamedText;
          cartridge.triggerPulse();
          messagesEl.scrollTop = messagesEl.scrollHeight;
        } else if (ev.type === "done") {
          const resp = ev.response;
          turnResponses[turnId] = resp;
          if (resp.refused) {
            reportEl.classList.add("is-refused");
          }
          reportBodyEl.innerHTML = formatReportBody(resp.answer, turnId, resp.disclaimer);
          updateFov(resp);
          renderFilmTrayForTurn(turnId);
          chatHistory.push({ role: "user", content: query });
          chatHistory.push({ role: "assistant", content: resp.answer });
          messagesEl.scrollTop = messagesEl.scrollHeight;
        } else if (ev.type === "error") {
          reportBodyEl.textContent = `服务异常：${ev.message}`;
          cartridge.setState("refused");
          particleField.setMode("refused");
        }
      }
    }
  } catch (err) {
    reportBodyEl.textContent = `请求失败：${err}`;
    cartridge.setState("refused");
    particleField.setMode("refused");
    statusDot.classList.remove("is-scanning");
    statusDot.classList.add("is-refused");
  } finally {
    sendBtn.disabled = false;
    queryInput.focus();
  }
}

sendBtn.addEventListener("click", sendQuery);
queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendQuery();
  }
});

clearBtn.addEventListener("click", () => {
  if (ejectResetTimer) {
    clearTimeout(ejectResetTimer);
    ejectResetTimer = null;
  }
  chatHistory = [];
  turnCounter = 0;
  activeTurnId = null;
  lockedAnchorEl = null;
  hoveredAnchorEl = null;
  clearLinkOverlay();
  messagesEl.innerHTML = "";
  filmTray.innerHTML = "";
  filmTray.classList.remove("has-active");
  setDeckExpanded(false);
  stackToggleBtn.hidden = true;
  filmPlaceholder.style.display = "block";
  filmPlaceholder.textContent = "胶片暗盒待命中——提问后将从下方出片口吐出并显影循证胶片";
  cartridgeLipMask.classList.remove("is-ejecting", "is-refused");
  cartridge.setState("idle");
  cartridge.setFrameCount(0, false);
  particleField.setMode("idle");
  statusDot.classList.remove("is-scanning", "is-refused");
  hudState.classList.remove("is-refused");
  hudState.textContent = "STANDING BY";
  fovText.textContent = `FOV 0 / ${(maxContextTokens / 1000).toFixed(1)}K`;
  transitionToLanding();
});

loadHealth();
syncCartridgeSlotGeometry();
