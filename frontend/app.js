// State
let chats = []; // [{ id: string, title: string, messages: [{ id, role, content, feedback }] }]
let currentChatId = null;
let isGenerating = false;
let activeModel = "llama3.2:1b";
let currentMode = localStorage.getItem("own_ai_mode") || "auto"; // "auto", "offline", "online"
let selectedModelOverride = localStorage.getItem("own_ai_selected_model") || "auto";
let cachedLocalModels = ["llama3.2:1b"];
let cachedOnlineModels = ["gemini-3.5-flash-lite"];

// Phase 1 Extension: Local Laptop Companion Bridge (127.0.0.1:11435)
const LOCAL_COMPANION_URL = "http://127.0.0.1:11435";
let localCompanionConnected = false;
let localCompanionModel = null;

async function probeLocalCompanion() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 900);
  try {
    const res = await fetch(`${LOCAL_COMPANION_URL}/local/health`, {
      signal: controller.signal,
    });
    if (!res.ok) throw new Error("Companion unavailable");
    const data = await res.json();
    localCompanionConnected = Boolean(data.ollama_connected || data.ready);
    localCompanionModel = data.active_model || null;
  } catch (err) {
    localCompanionConnected = false;
    localCompanionModel = null;
  } finally {
    clearTimeout(timer);
  }
  return localCompanionConnected;
}

// DOM Elements
const sidebar = document.getElementById("sidebar");
const sidebarCloseBtn = document.getElementById("sidebar-close-btn");
const sidebarOpenBtn = document.getElementById("sidebar-open-btn");
const newChatBtn = document.getElementById("new-chat-btn");
const historyList = document.getElementById("history-list");
const clearAllBtn = document.getElementById("clear-all-btn");

const statusDot = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");
const sidebarModelBadge = document.getElementById("sidebar-model-badge");
const topModelName = document.getElementById("top-model-name");

// Mode & Model Picker Elements
const modeBtnAuto = document.getElementById("mode-btn-auto");
const modeBtnOffline = document.getElementById("mode-btn-offline");
const modeBtnOnline = document.getElementById("mode-btn-online");
const modelPickerSelect = document.getElementById("model-picker-select");
const offlinePillDot = document.getElementById("offline-pill-dot");
const offlinePillText = document.getElementById("offline-pill-text");

const messagesViewport = document.getElementById("messages-viewport");
const welcomeContainer = document.getElementById("welcome-container");
const conversationStream = document.getElementById("conversation-stream");

const chatTextarea = document.getElementById("chat-textarea");
const sendButton = document.getElementById("send-button");
const errorToast = document.getElementById("error-toast");
const toastMessage = document.getElementById("toast-message");
const toastClose = document.getElementById("toast-close");

// Profile Modal Elements
const profileModal = document.getElementById("profile-modal");
const viewProfileBtn = document.getElementById("view-profile-btn");
const topProfileBtn = document.getElementById("top-profile-btn");
const modalCloseBtn = document.getElementById("modal-close-btn");
const modalInterests = document.getElementById("modal-interests");
const modalPreferences = document.getElementById("modal-preferences");
const modalResponseStyles = document.getElementById("modal-response-styles");
const modalConfusionTriggers = document.getElementById("modal-confusion-triggers");
const modalStats = document.getElementById("modal-stats");
const exportDatasetBtn = document.getElementById("export-dataset-btn");
const exportStatus = document.getElementById("export-status");

// Initialize from LocalStorage
function initStorage() {
  try {
    const saved = localStorage.getItem("own_ai_chats");
    if (saved) {
      chats = JSON.parse(saved);
    }
  } catch (e) {
    chats = [];
  }

  if (chats.length > 0) {
    currentChatId = chats[0].id;
  } else {
    createNewChat();
  }
}

function saveStorage() {
  try {
    localStorage.setItem("own_ai_chats", JSON.stringify(chats));
  } catch (e) {}
}

function getCurrentChat() {
  return chats.find((c) => c.id === currentChatId);
}

function createNewChat() {
  const newChat = {
    id: "chat_" + Date.now(),
    title: "New chat",
    messages: [],
  };
  chats.unshift(newChat);
  currentChatId = newChat.id;
  saveStorage();
  renderHistory();
  renderCurrentChat();
  chatTextarea.focus();
}

const chatScrollPositions = {};
let isUserNearBottom = true;
let activeAbortController = null;
const stopButton = document.getElementById("stop-button");
const scrollToBottomBtn = document.getElementById("scroll-to-bottom-btn");

function setGeneratingState(generating) {
  isGenerating = generating;
  if (sendButton && stopButton) {
    sendButton.style.display = generating ? "none" : "inline-flex";
    stopButton.style.display = generating ? "inline-flex" : "none";
    sendButton.disabled = generating || chatTextarea.value.trim().length === 0;
  }
}

function renderHistory() {
  historyList.innerHTML = "";
  if (chats.length === 0 || (chats.length === 1 && chats[0].messages.length === 0)) {
    historyList.innerHTML = '<div class="history-empty">No recent conversations</div>';
    return;
  }

  chats.forEach((chat) => {
    if (chat.messages.length === 0 && chat.id !== currentChatId) return;

    const item = document.createElement("div");
    item.className = `history-item ${chat.id === currentChatId ? "active" : ""}`;
    item.textContent = chat.title || "Untitled chat";
    item.title = chat.title;
    item.addEventListener("click", () => {
      if (currentChatId !== chat.id) {
        if (currentChatId && messagesViewport) {
          chatScrollPositions[currentChatId] = messagesViewport.scrollTop;
        }
        currentChatId = chat.id;
        renderHistory();
        renderCurrentChat();
      }
    });
    historyList.appendChild(item);
  });
}

function renderCurrentChat() {
  const chat = getCurrentChat();
  conversationStream.innerHTML = "";

  if (!chat || chat.messages.length === 0) {
    document.body.classList.remove("has-active-chat");
    welcomeContainer.style.display = "flex";
    conversationStream.style.display = "none";
    if (scrollToBottomBtn) scrollToBottomBtn.style.display = "none";
  } else {
    document.body.classList.add("has-active-chat");
    welcomeContainer.style.display = "none";
    conversationStream.style.display = "flex";
    chat.messages.forEach((msg) => {
      appendMessageToDOM(msg.role, msg.content, false, msg.id, msg.feedback, msg.provider, msg.model);
    });
    if (chatScrollPositions[chat.id] !== undefined) {
      messagesViewport.scrollTop = chatScrollPositions[chat.id];
    } else {
      scrollToBottom(true);
    }
    updateScrollButtonVisibility();
  }
}

// Lucide Outline SVG Icons (16-18px, consistent stroke-width)
const LUCIDE_ICONS = {
  infinity: `<svg viewBox="0 0 120 60" width="18" height="10" fill="none" stroke="currentColor" stroke-width="10" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M34,14 C19,14 10,22 10,30 C10,38 19,46 34,46 C48,46 56,34 60,30 C64,26 72,14 86,14 C101,14 110,22 110,30 C110,38 101,46 86,46 C72,46 64,34 60,30 C56,26 48,14 34,14 Z"/></svg>`,
  copy: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg>`,
  check: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>`,
  thumbsUp: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/></svg>`,
  thumbsDown: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M17 14V2"/><path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z"/></svg>`,
  refresh: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/></svg>`,
  volume2: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>`,
  ellipsis: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/><circle cx="5" cy="12" r="1"/></svg>`,
  pencil: `<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M17 3a2.85 2.83 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/></svg>`,
};

// Advanced GFM Markdown + Highlight.js + KaTeX + DOMPurify Renderer (100% Offline)
function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function balanceIncompleteFences(text) {
  const fenceMatches = text.match(/^```/gm);
  if (fenceMatches && fenceMatches.length % 2 === 1) {
    return `${text}\n\`\`\``;
  }
  return text;
}

function renderCodeBlockHtml(code, lang) {
  const cleanLang = (lang || "").trim().toLowerCase() || "text";
  let highlighted = escapeHtml(code);
  if (window.hljs) {
    try {
      if (cleanLang !== "text" && window.hljs.getLanguage(cleanLang)) {
        highlighted = window.hljs.highlight(code, { language: cleanLang, ignoreIllegals: true }).value;
      } else if (cleanLang !== "text") {
        highlighted = window.hljs.highlightAuto(code).value;
      }
    } catch (e) {
      highlighted = escapeHtml(code);
    }
  }
  return `
    <div class="code-block-container">
      <div class="code-block-header">
        <span class="code-lang-label">${escapeHtml(cleanLang)}</span>
        <button type="button" class="copy-code-btn" aria-label="Copy code" title="Copy code">
          ${LUCIDE_ICONS.copy}
          <span>Copy code</span>
        </button>
      </div>
      <pre class="code-block-body"><code class="hljs language-${escapeHtml(cleanLang)}">${highlighted}</code></pre>
    </div>
  `;
}

let markedConfigured = false;
function ensureMarkedConfigured() {
  if (markedConfigured || !window.marked) return;
  const renderer = new window.marked.Renderer();
  renderer.code = function (codeOrToken, infostring) {
    // Support both marked v12 object token and legacy (code, lang) signature
    if (typeof codeOrToken === "object" && codeOrToken !== null) {
      return renderCodeBlockHtml(codeOrToken.text || "", codeOrToken.lang || "");
    }
    return renderCodeBlockHtml(String(codeOrToken || ""), infostring || "");
  };
  renderer.table = function (headerOrToken, body) {
    if (typeof headerOrToken === "object" && headerOrToken !== null) {
      const ths = (headerOrToken.header || [])
        .map((cell) => `<th>${window.marked.parseInline(cell.text || "")}</th>`)
        .join("");
      const trs = (headerOrToken.rows || [])
        .map((row) => `<tr>${row.map((cell) => `<td>${window.marked.parseInline(cell.text || "")}</td>`).join("")}</tr>`)
        .join("");
      return `<div class="table-scroll-wrap"><table><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`;
    }
    return `<div class="table-scroll-wrap"><table><thead>${headerOrToken}</thead><tbody>${body}</tbody></table></div>`;
  };
  renderer.link = function (hrefOrToken, title, text) {
    const href = typeof hrefOrToken === "object" ? hrefOrToken.href : hrefOrToken;
    const linkTitle = typeof hrefOrToken === "object" ? hrefOrToken.title : title;
    const linkText = typeof hrefOrToken === "object" ? (hrefOrToken.text || href) : text;
    const safeHref = escapeHtml(href || "#");
    const titleAttr = linkTitle ? ` title="${escapeHtml(linkTitle)}"` : "";
    return `<a href="${safeHref}"${titleAttr} target="_blank" rel="noopener noreferrer">${linkText}</a>`;
  };
  window.marked.setOptions({
    gfm: true,
    breaks: true,
    renderer,
  });
  markedConfigured = true;
}

function renderMathPlaceholders(rawText) {
  const mathTokens = [];
  const codePlaceholders = [];

  // 1. Temporarily shield fenced & inline code so $ inside code isn't treated as KaTeX
  let shielded = rawText.replace(/```[\s\S]*?```|`[^`\n]+`/g, (m) => {
    const idx = codePlaceholders.length;
    codePlaceholders.push(m);
    return `@@CODE_SHIELD_${idx}@@`;
  });

  // 2. Extract block math $$...$$ and \[...\]
  shielded = shielded.replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g, (_, a, b) => {
    const expr = (a || b || "").trim();
    const idx = mathTokens.length;
    let rendered = `<pre class="math-fallback">${escapeHtml(expr)}</pre>`;
    if (window.katex) {
      try {
        rendered = window.katex.renderToString(expr, { displayMode: true, throwOnError: false });
      } catch (e) {}
    }
    mathTokens.push(rendered);
    return `@@MATH_TOKEN_${idx}@@`;
  });

  // 3. Extract inline math $...$ and \(...\)
  shielded = shielded.replace(/\$([^\n$]+?)\$|\\\(([^\n]+?)\\\)/g, (full, a, b) => {
    const expr = (a || b || "").trim();
    if (!expr) return full;
    const idx = mathTokens.length;
    let rendered = escapeHtml(expr);
    if (window.katex) {
      try {
        rendered = window.katex.renderToString(expr, { displayMode: false, throwOnError: false });
      } catch (e) {}
    }
    mathTokens.push(rendered);
    return `@@MATH_TOKEN_${idx}@@`;
  });

  // 4. Restore shielded code blocks
  shielded = shielded.replace(/@@CODE_SHIELD_(\d+)@@/g, (_, idx) => codePlaceholders[Number(idx)] || "");
  return { text: shielded, mathTokens };
}

function formatMarkdown(rawText) {
  if (!rawText) return "";
  ensureMarkedConfigured();

  const balanced = balanceIncompleteFences(rawText);
  const { text, mathTokens } = renderMathPlaceholders(balanced);

  let html = "";
  if (window.marked) {
    html = window.marked.parse(text);
  } else {
    html = `<p>${escapeHtml(text).replace(/\n/g, "<br/>")}</p>`;
  }

  // Restore KaTeX HTML
  html = html.replace(/@@MATH_TOKEN_(\d+)@@/g, (_, idx) => mathTokens[Number(idx)] || "");

  // Strict XSS Sanitization via DOMPurify
  if (window.DOMPurify) {
    html = window.DOMPurify.sanitize(html, {
      ADD_TAGS: [
        "math", "semantics", "mrow", "mi", "mo", "mn", "msup", "msub", "msubsup",
        "mfrac", "msqrt", "mroot", "mtext", "mspace", "mtable", "mtr", "mtd", "annotation",
      ],
      ADD_ATTR: ["target", "rel", "aria-hidden", "encoding", "xmlns", "style", "class", "type", "checked", "disabled"],
    });
  }
  return html;
}

// Event delegation for Copy Code buttons inside rendered code blocks
if (conversationStream) {
  conversationStream.addEventListener("click", (e) => {
    const copyCodeBtn = e.target.closest(".copy-code-btn");
    if (!copyCodeBtn) return;
    const pre = copyCodeBtn.closest(".code-block-container")?.querySelector("pre code");
    if (!pre) return;
    navigator.clipboard.writeText(pre.innerText).then(() => {
      const span = copyCodeBtn.querySelector("span");
      const origHtml = copyCodeBtn.innerHTML;
      copyCodeBtn.innerHTML = `${LUCIDE_ICONS.check}<span>Copied</span>`;
      copyCodeBtn.classList.add("copied-state");
      setTimeout(() => {
        copyCodeBtn.innerHTML = origHtml;
        copyCodeBtn.classList.remove("copied-state");
      }, 1800);
    });
  });
}

// Copy Full Message Handler with Check icon + "Copied" tooltip
window.copyFullMessage = function (btn, text) {
  navigator.clipboard.writeText(text).then(() => {
    const origHtml = btn.innerHTML;
    btn.innerHTML = `${LUCIDE_ICONS.check}<span class="copy-tooltip">Copied</span>`;
    btn.classList.add("copied-state");
    setTimeout(() => {
      btn.innerHTML = origHtml;
      btn.classList.remove("copied-state");
    }, 1800);
  });
};

// Submit Feedback Handler
window.submitFeedback = async function (msgId, type, btnElement) {
  try {
    const res = await fetch("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message_id: msgId,
        conversation_id: currentChatId,
        feedback_type: type === "positive" ? "thumbs_up" : "thumbs_down",
        feedback_value: type,
        rating: type === "positive" ? 5 : 1,
      }),
    });
    if (res.ok) {
      const parent = btnElement.closest(".msg-actions");
      parent.querySelectorAll(".feedback-btn").forEach((b) => {
        b.classList.remove("active-positive", "active-negative");
      });
      btnElement.classList.add(type === "positive" ? "active-positive" : "active-negative");

      const chat = getCurrentChat();
      if (chat) {
        const msg = chat.messages.find((m) => m.id === msgId);
        if (msg) msg.feedback = type;
        saveStorage();
      }
    }
  } catch (e) {
    console.error("Feedback submit failed:", e);
  }
};

// Regenerate response from original user prompt
window.regenerateResponse = async function (assistantMsgId) {
  if (isGenerating) return;
  const chat = getCurrentChat();
  if (!chat) return;
  const idx = chat.messages.findIndex((m) => m.id === assistantMsgId);
  if (idx <= 0) return;

  let userPrompt = null;
  for (let i = idx - 1; i >= 0; i--) {
    if (chat.messages[i].role === "user") {
      userPrompt = chat.messages[i].content;
      chat.messages = chat.messages.slice(0, i);
      break;
    }
  }
  if (!userPrompt) return;
  saveStorage();
  renderCurrentChat();
  await sendMessageText(userPrompt);
};

// Append Message to DOM
function appendMessageToDOM(role, content, animate = true, msgId = null, feedback = null, provider = null, model = null) {
  document.body.classList.add("has-active-chat");
  welcomeContainer.style.display = "none";
  conversationStream.style.display = "flex";

  const row = document.createElement("div");
  row.className = `msg-row ${role}`;
  const effectiveId = msgId || "msg_" + Math.random().toString(36).substr(2, 9);
  row.dataset.messageId = effectiveId;

  if (role === "assistant") {
    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.title = "Own-AI";
    avatar.innerHTML = LUCIDE_ICONS.infinity;
    row.appendChild(avatar);
  }

  const contentWrapper = document.createElement("div");
  contentWrapper.className = "msg-content-wrapper";

  const bubble = document.createElement("div");
  bubble.className = role === "user" ? "msg-bubble" : "msg-bubble markdown-body";

  if (role === "user") {
    bubble.textContent = content;
    contentWrapper.appendChild(bubble);

    // Subtle Copy & Edit hover actions for user messages
    const userActions = document.createElement("div");
    userActions.className = "user-hover-actions";

    const uCopyBtn = document.createElement("button");
    uCopyBtn.type = "button";
    uCopyBtn.className = "action-icon-btn";
    uCopyBtn.title = "Copy message";
    uCopyBtn.setAttribute("aria-label", "Copy message");
    uCopyBtn.innerHTML = LUCIDE_ICONS.copy;
    uCopyBtn.addEventListener("click", () => window.copyFullMessage(uCopyBtn, content));
    userActions.appendChild(uCopyBtn);

    const uEditBtn = document.createElement("button");
    uEditBtn.type = "button";
    uEditBtn.className = "action-icon-btn";
    uEditBtn.title = "Edit prompt";
    uEditBtn.setAttribute("aria-label", "Edit prompt");
    uEditBtn.innerHTML = LUCIDE_ICONS.pencil;
    uEditBtn.addEventListener("click", () => {
      chatTextarea.value = content;
      chatTextarea.dispatchEvent(new Event("input"));
      chatTextarea.focus();
    });
    userActions.appendChild(uEditBtn);

    contentWrapper.appendChild(userActions);
  } else {
    bubble.innerHTML = formatMarkdown(content);
    contentWrapper.appendChild(bubble);

    // Professional Lucide Action Bar beneath completed assistant response
    const actions = document.createElement("div");
    actions.className = "msg-actions";

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "action-icon-btn";
    copyBtn.title = "Copy response";
    copyBtn.setAttribute("aria-label", "Copy response");
    copyBtn.innerHTML = LUCIDE_ICONS.copy;
    copyBtn.addEventListener("click", () => window.copyFullMessage(copyBtn, content));
    actions.appendChild(copyBtn);

    const thumbsUpBtn = document.createElement("button");
    thumbsUpBtn.type = "button";
    thumbsUpBtn.className = `action-icon-btn feedback-btn ${feedback === "positive" ? "active-positive" : ""}`;
    thumbsUpBtn.title = "Good response";
    thumbsUpBtn.setAttribute("aria-label", "Good response");
    thumbsUpBtn.innerHTML = LUCIDE_ICONS.thumbsUp;
    thumbsUpBtn.addEventListener("click", () => window.submitFeedback(effectiveId, "positive", thumbsUpBtn));
    actions.appendChild(thumbsUpBtn);

    const thumbsDownBtn = document.createElement("button");
    thumbsDownBtn.type = "button";
    thumbsDownBtn.className = `action-icon-btn feedback-btn ${feedback === "negative" ? "active-negative" : ""}`;
    thumbsDownBtn.title = "Bad response";
    thumbsDownBtn.setAttribute("aria-label", "Bad response");
    thumbsDownBtn.innerHTML = LUCIDE_ICONS.thumbsDown;
    thumbsDownBtn.addEventListener("click", () => window.submitFeedback(effectiveId, "negative", thumbsDownBtn));
    actions.appendChild(thumbsDownBtn);

    const regenBtn = document.createElement("button");
    regenBtn.type = "button";
    regenBtn.className = "action-icon-btn";
    regenBtn.title = "Regenerate response";
    regenBtn.setAttribute("aria-label", "Regenerate response");
    regenBtn.innerHTML = LUCIDE_ICONS.refresh;
    regenBtn.addEventListener("click", () => window.regenerateResponse(effectiveId));
    actions.appendChild(regenBtn);

    if ("speechSynthesis" in window) {
      const speakBtn = document.createElement("button");
      speakBtn.type = "button";
      speakBtn.className = "action-icon-btn";
      speakBtn.title = "Read aloud";
      speakBtn.setAttribute("aria-label", "Read aloud");
      speakBtn.innerHTML = LUCIDE_ICONS.volume2;
      speakBtn.addEventListener("click", () => {
        if (window.speechSynthesis.speaking) {
          window.speechSynthesis.cancel();
          return;
        }
        const utter = new SpeechSynthesisUtterance(content);
        window.speechSynthesis.speak(utter);
      });
      actions.appendChild(speakBtn);
    }

    const moreBtn = document.createElement("button");
    moreBtn.type = "button";
    moreBtn.className = "action-icon-btn";
    moreBtn.title = "More actions";
    moreBtn.setAttribute("aria-label", "More actions");
    moreBtn.innerHTML = LUCIDE_ICONS.ellipsis;
    moreBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const existing = actions.querySelector(".more-actions-menu");
      if (existing) {
        existing.remove();
        return;
      }
      const menu = document.createElement("div");
      menu.className = "more-actions-menu";
      const copyMd = document.createElement("button");
      copyMd.type = "button";
      copyMd.className = "more-menu-item";
      copyMd.textContent = "Copy as Markdown";
      copyMd.addEventListener("click", () => {
        window.copyFullMessage(copyBtn, content);
        menu.remove();
      });
      menu.appendChild(copyMd);
      actions.appendChild(menu);
      const closeMenu = () => {
        menu.remove();
        document.removeEventListener("click", closeMenu);
      };
      setTimeout(() => document.addEventListener("click", closeMenu), 0);
    });
    actions.appendChild(moreBtn);

    // Subtle secondary model source attribution (actual backend metadata)
    const effectiveProvider = provider || "local";
    const providerName = effectiveProvider === "gemini" ? "Gemini" : "Ollama";
    const modelLabel = model ? ` · ${escapeHtml(model)}` : "";
    const metaSpan = document.createElement("span");
    metaSpan.className = "model-attribution-text";
    metaSpan.innerHTML = `Answered by ${providerName}${modelLabel}`;
    actions.appendChild(metaSpan);

    contentWrapper.appendChild(actions);
  }

  row.appendChild(contentWrapper);
  conversationStream.appendChild(row);

  if (animate && isUserNearBottom) {
    scrollToBottom();
  }
  updateScrollButtonVisibility();
}

// Loading Indicator
function showThinking() {
  const row = document.createElement("div");
  row.className = "msg-row assistant";
  row.id = "thinking-indicator-row";

  const avatar = document.createElement("div");
  avatar.className = "msg-avatar";
  avatar.innerHTML = LUCIDE_ICONS.infinity;

  const contentWrapper = document.createElement("div");
  contentWrapper.className = "msg-content-wrapper";

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble thinking-indicator";
  bubble.innerHTML = '<div class="thinking-dot"></div><div class="thinking-dot"></div><div class="thinking-dot"></div>';

  contentWrapper.appendChild(bubble);
  row.appendChild(avatar);
  row.appendChild(contentWrapper);
  conversationStream.appendChild(row);

  if (isUserNearBottom) {
    scrollToBottom();
  }
}

function removeThinking() {
  const row = document.getElementById("thinking-indicator-row");
  if (row) row.remove();
}

function scrollToBottom(force = false) {
  if (!messagesViewport) return;
  if (force || isUserNearBottom) {
    messagesViewport.scrollTop = messagesViewport.scrollHeight;
  }
}

function updateScrollButtonVisibility() {
  if (!messagesViewport || !scrollToBottomBtn) return;
  const distFromBottom = messagesViewport.scrollHeight - messagesViewport.scrollTop - messagesViewport.clientHeight;
  isUserNearBottom = distFromBottom < 80;
  const hasChat = document.body.classList.contains("has-active-chat");
  scrollToBottomBtn.style.display = hasChat && !isUserNearBottom ? "flex" : "none";
}

if (messagesViewport) {
  messagesViewport.addEventListener("scroll", updateScrollButtonVisibility);
}
if (scrollToBottomBtn) {
  scrollToBottomBtn.addEventListener("click", () => {
    isUserNearBottom = true;
    scrollToBottom(true);
    updateScrollButtonVisibility();
  });
}

// Error & Info Toast Handling
let toastTimer = null;
function showErrorToast(msg) {
  const toastIcon = document.getElementById("toast-icon");
  if (toastIcon) toastIcon.textContent = "⚠️";
  errorToast.classList.remove("info-toast");
  errorToast.classList.add("warn-toast");
  toastMessage.textContent = msg;
  errorToast.style.display = "flex";
  if (toastTimer) clearTimeout(toastTimer);
}

function showInfoToast(msg, icon = "✨") {
  const toastIcon = document.getElementById("toast-icon");
  if (toastIcon) toastIcon.textContent = icon;
  errorToast.classList.remove("warn-toast");
  errorToast.classList.add("info-toast");
  toastMessage.textContent = msg;
  errorToast.style.display = "flex";
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    hideErrorToast();
  }, 4500);
}

function hideErrorToast() {
  errorToast.style.display = "none";
}

// Send Message (supports Stop Generation & Regenerate)
async function handleSendMessage() {
  const text = chatTextarea.value.trim();
  if (!text || isGenerating) return;
  chatTextarea.value = "";
  chatTextarea.style.height = "auto";
  await sendMessageText(text);
}

async function sendMessageText(text) {
  if (!text || isGenerating) return;

  hideErrorToast();
  activeAbortController = new AbortController();
  setGeneratingState(true);
  isUserNearBottom = true;

  let chat = getCurrentChat();
  if (!chat) {
    createNewChat();
    chat = getCurrentChat();
  }

  if (chat.messages.length === 0) {
    chat.title = text.slice(0, 30) + (text.length > 30 ? "..." : "");
    renderHistory();
  }

  const userMsgId = "msg_" + Math.random().toString(36).substr(2, 9);
  chat.messages.push({ id: userMsgId, role: "user", content: text });
  appendMessageToDOM("user", text, true, userMsgId);
  saveStorage();

  showThinking();

  try {
    let effectiveMode = currentMode;

    // Phase 1 Hybrid Routing: Check Laptop Companion first when Auto or Offline
    if (currentMode !== "online" && localCompanionConnected) {
      try {
        const evalRes = await fetch("/router/evaluate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: activeAbortController.signal,
          body: JSON.stringify({
            prompt: text,
            mode: currentMode,
            selected_model: selectedModelOverride !== "auto" ? selectedModelOverride : null,
            local_available: true,
            conversation_history: chat.messages.slice(-6).map((m) => ({ role: m.role, content: m.content })),
          }),
        });
        if (evalRes.ok) {
          const decision = await evalRes.json();
          if (decision.selected_provider === "local") {
            const localRes = await fetch(`${LOCAL_COMPANION_URL}/local/chat`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              signal: activeAbortController.signal,
              body: JSON.stringify({
                model: decision.selected_model || localCompanionModel,
                messages: chat.messages.map((m) => ({ role: m.role, content: m.content })),
              }),
            });
            if (localRes.ok) {
              removeThinking();
              const localData = await localRes.json();
              const asstMsgId = localData.message_id || ("msg_" + Math.random().toString(36).substr(2, 9));
              const respModel = localData.model || decision.selected_model || activeModel;
              chat.messages.push({
                id: asstMsgId,
                role: "assistant",
                content: localData.response,
                provider: "local",
                model: respModel,
              });
              appendMessageToDOM("assistant", localData.response, true, asstMsgId, null, "local", respModel);
              saveStorage();
              fetch("/chat/record-local", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  conversation_id: currentChatId,
                  user_message: text,
                  assistant_message: localData.response,
                  model: respModel,
                }),
              }).catch(() => {});
              return;
            }
          } else if (currentMode === "auto") {
            effectiveMode = "online";
          }
        }
      } catch (localErr) {
        if (localErr.name === "AbortError") throw localErr;
        if (currentMode === "auto") {
          effectiveMode = "online";
        }
      }
    }

    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: activeAbortController.signal,
      body: JSON.stringify({
        conversation_id: currentChatId,
        messages: chat.messages.map((m) => ({ role: m.role, content: m.content })),
        mode: effectiveMode,
        model: selectedModelOverride !== "auto" ? selectedModelOverride : null,
      }),
    });

    removeThinking();

    if (!response.ok) {
      let errDetail = `Server error (status ${response.status})`;
      try {
        const errJson = await response.json();
        errDetail = errJson.detail || errDetail;
      } catch (e) {}
      if (errDetail.toLowerCase().includes("ollama is not running")) {
        errDetail = "Local Ollama is not running. Start your Local Runtime or switch to Online mode.";
      }
      showErrorToast(errDetail);
      chat.messages.pop();
      saveStorage();
      return;
    }

    const data = await response.json();
    const asstMsgId = data.message_id || ("msg_" + Math.random().toString(36).substr(2, 9));
    const provider = data.provider || "local";
    const respModel = data.model || activeModel;

    chat.messages.push({
      id: asstMsgId,
      role: "assistant",
      content: data.response,
      provider: provider,
      model: respModel
    });
    appendMessageToDOM("assistant", data.response, true, asstMsgId, null, provider, respModel);
    saveStorage();

    if (data.model) {
      activeModel = data.model;
      if (topModelName) topModelName.textContent = activeModel;
      if (sidebarModelBadge) sidebarModelBadge.textContent = activeModel;
    }
  } catch (err) {
    removeThinking();
    if (err.name === "AbortError") {
      showInfoToast("Generation stopped.", "⏹️");
    } else {
      showErrorToast(`Connection failed: ${err.message}`);
      chat.messages.pop();
      saveStorage();
    }
  } finally {
    activeAbortController = null;
    setGeneratingState(false);
    chatTextarea.focus();
  }
}

if (stopButton) {
  stopButton.addEventListener("click", () => {
    if (activeAbortController) {
      activeAbortController.abort();
    }
  });
}

// System Health and Models Polling
async function pollHealth() {
  const ollamaPillDot = document.getElementById("ollama-pill-dot");
  const ollamaPillText = document.getElementById("ollama-pill-text");
  const [backendResult] = await Promise.allSettled([
    fetch("/health").then((r) => (r.ok ? r.json() : Promise.reject(new Error("Health check failed")))),
    probeLocalCompanion(),
  ]);

  if (backendResult.status === "fulfilled") {
    const data = backendResult.value;
    const isLocalReady = localCompanionConnected || data.ollama_connected;
    if (isLocalReady) {
      statusDot.className = "status-dot online";
      statusText.textContent = localCompanionConnected ? "Laptop Ollama Online" : "Ollama Online";
      if (ollamaPillDot) ollamaPillDot.className = "pill-status-dot online";
      if (ollamaPillText) {
        ollamaPillText.textContent = localCompanionConnected ? "Laptop Connected" : "Connected";
        ollamaPillText.classList.remove("offline");
      }
    } else {
      statusDot.className = "status-dot offline";
      statusText.textContent = "Ollama Offline";
      if (ollamaPillDot) ollamaPillDot.className = "pill-status-dot offline";
      if (ollamaPillText) {
        ollamaPillText.textContent = "Offline";
        ollamaPillText.classList.add("offline");
      }
    }
  } else {
    statusDot.className = "status-dot offline";
    statusText.textContent = "Backend Offline";
    if (ollamaPillDot) ollamaPillDot.className = "pill-status-dot offline";
    if (ollamaPillText) {
      ollamaPillText.textContent = "Offline";
      ollamaPillText.classList.add("offline");
    }
  }
}

function setRoutingMode(mode, triggerModelUpdate = true) {
  currentMode = mode;
  localStorage.setItem("own_ai_mode", mode);

  // Update button active state
  [modeBtnAuto, modeBtnOffline, modeBtnOnline].forEach((btn) => {
    if (!btn) return;
    if (btn.dataset.mode === mode) {
      btn.classList.add("active");
    } else {
      btn.classList.remove("active");
    }
  });

  // Update status pill & dropdown selection
  if (mode === "offline") {
    if (offlinePillDot) offlinePillDot.className = "dot-green";
    if (offlinePillText) offlinePillText.textContent = "100% Offline";
    if (triggerModelUpdate) {
      const isCurrentLocal = cachedLocalModels.includes(selectedModelOverride);
      selectedModelOverride = isCurrentLocal ? selectedModelOverride : (cachedLocalModels[0] || "llama3.2:1b");
      if (modelPickerSelect) modelPickerSelect.value = selectedModelOverride;
    }
  } else if (mode === "online") {
    if (offlinePillDot) offlinePillDot.className = "dot-blue";
    if (offlinePillText) offlinePillText.textContent = "Gemini Online";
    if (triggerModelUpdate) {
      const isCurrentOnline = cachedOnlineModels.includes(selectedModelOverride);
      selectedModelOverride = isCurrentOnline ? selectedModelOverride : (cachedOnlineModels[0] || "gemini-3.5-flash-lite");
      if (modelPickerSelect) modelPickerSelect.value = selectedModelOverride;
    }
  } else {
    // Auto mode
    if (offlinePillDot) offlinePillDot.className = "dot-purple";
    if (offlinePillText) offlinePillText.textContent = "Auto Hybrid";
    if (triggerModelUpdate) {
      selectedModelOverride = "auto";
      if (modelPickerSelect) modelPickerSelect.value = "auto";
    }
  }

  localStorage.setItem("own_ai_selected_model", selectedModelOverride);
}

function initModeSelectorListeners() {
  if (modeBtnAuto) modeBtnAuto.addEventListener("click", () => setRoutingMode("auto"));
  if (modeBtnOffline) modeBtnOffline.addEventListener("click", () => setRoutingMode("offline"));
  if (modeBtnOnline) modeBtnOnline.addEventListener("click", () => setRoutingMode("online"));

  if (modelPickerSelect) {
    modelPickerSelect.addEventListener("change", (e) => {
      const val = e.target.value;
      selectedModelOverride = val;
      localStorage.setItem("own_ai_selected_model", val);

      if (val === "auto") {
        setRoutingMode("auto", false);
      } else if (val.toLowerCase().startsWith("gemini")) {
        setRoutingMode("online", false);
      } else {
        setRoutingMode("offline", false);
      }
    });
  }
}

async function loadModels() {
  try {
    const res = await fetch("/models");
    if (!res.ok) return;
    const data = await res.json();

    if (data.local_models && data.local_models.length > 0) {
      cachedLocalModels = data.local_models;
    }
    if (data.online_models && data.online_models.length > 0) {
      cachedOnlineModels = data.online_models;
    }

    // Populate model dropdown
    if (modelPickerSelect) {
      const savedMode = localStorage.getItem("own_ai_mode") || "auto";
      const savedModel = localStorage.getItem("own_ai_selected_model") || "auto";

      let html = `<option value="auto">✨ Auto Router (Hybrid)</option>`;

      html += `<optgroup label="💻 Offline Local Models">`;
      cachedLocalModels.forEach((m) => {
        html += `<option value="${escapeHtml(m)}">${escapeHtml(m)} (Local)</option>`;
      });
      html += `</optgroup>`;

      html += `<optgroup label="☁️ Online Cloud Models">`;
      cachedOnlineModels.forEach((m) => {
        html += `<option value="${escapeHtml(m)}">${escapeHtml(m)} (Cloud)</option>`;
      });
      html += `</optgroup>`;

      modelPickerSelect.innerHTML = html;

      // Restore saved selection
      selectedModelOverride = savedModel;
      modelPickerSelect.value = savedModel;
      setRoutingMode(savedMode, false);
    }

    if (sidebarModelBadge) {
      sidebarModelBadge.textContent = cachedLocalModels[0] || "llama3.2:1b";
    }
  } catch (e) {
    console.warn("Could not load models list:", e);
  }
}

// Open & Populate Profile Modal
async function openProfileModal() {
  profileModal.style.display = "flex";
  exportStatus.textContent = "";

  const accountInfoEl = document.getElementById("modal-account-info");
  if (accountInfoEl) {
    if (currentAuthUser) {
      const sub = currentAuthUser.subscription || {};
      accountInfoEl.innerHTML = `
        <div class="pref-row"><span>Profile ID</span><strong>${escapeHtml(currentAuthUser.profile_id)}</strong></div>
        <div class="pref-row"><span>Email</span><strong>${escapeHtml(currentAuthUser.email)}</strong></div>
        <div class="pref-row"><span>Auth Provider</span><strong>${escapeHtml((currentAuthUser.auth_provider || "email").toUpperCase())}</strong></div>
        <div class="pref-row"><span>Subscription</span><strong>${escapeHtml((sub.plan || "free").toUpperCase())} (${escapeHtml(sub.status || "active")})</strong></div>
      `;
    } else {
      accountInfoEl.innerHTML = '<div style="color: var(--text-muted); font-size: 0.85rem;">Not signed in.</div>';
    }
  }

  try {
    const res = await fetch("/profile");
    if (!res.ok) throw new Error("Failed to fetch profile");
    const data = await res.json();

    // 1. Interests
    if (data.interests && data.interests.length > 0) {
      modalInterests.innerHTML = data.interests
        .map(
          (item) =>
            `<div class="interest-chip">
              <span>${escapeHtml(item.topic)}</span>
              <span class="interest-score">${Math.round(item.score * 100)}%</span>
            </div>`
        )
        .join("");
    } else {
      modalInterests.innerHTML = '<div style="color: var(--text-muted); font-size: 0.85rem;">No interests modeled yet. Start chatting to extract topics!</div>';
    }

    // 2. Preferences
    if (data.preferences && data.preferences.length > 0) {
      modalPreferences.innerHTML = data.preferences
        .map(
          (pref) =>
            `<div class="pref-row">
              <span>${escapeHtml(pref.preference.replace("prefers_", "").replace(/_/g, " "))}</span>
              <div class="pref-conf-bar">
                <div class="conf-pill">
                  <div class="conf-fill" style="width: ${Math.round(pref.confidence * 100)}%"></div>
                </div>
                <span>${Math.round(pref.confidence * 100)}% confidence</span>
              </div>
            </div>`
        )
        .join("");
    } else {
      modalPreferences.innerHTML = '<div style="color: var(--text-muted); font-size: 0.85rem;">No stylistic preferences detected yet.</div>';
    }

    // 3. Preferred Response Styles
    const styles = data.response_styles || [];
    const likedStyles = styles.filter((s) => s.liked_count > 0);
    if (likedStyles.length > 0) {
      modalResponseStyles.innerHTML = likedStyles
        .map(
          (st) =>
            `<div class="pref-row">
              <div>
                <strong>${escapeHtml(st.style_name)}</strong>
                <div style="font-size: 0.78rem; color: var(--text-muted);">${escapeHtml(st.description)}</div>
              </div>
              <div class="pref-conf-bar">
                <div class="conf-pill">
                  <div class="conf-fill" style="width: ${Math.round(st.affinity_score * 100)}%"></div>
                </div>
                <span style="color: var(--accent-green); font-size: 0.78rem;">${st.liked_count} 👍 (${Math.round(st.affinity_score * 100)}% affinity)</span>
              </div>
            </div>`
        )
        .join("");
    } else {
      modalResponseStyles.innerHTML = '<div style="color: var(--text-muted); font-size: 0.85rem;">No response styles rated yet. Upvote 👍 responses you like to build your style profile!</div>';
    }

    // 4. Disliked Styles & Confusion Triggers
    const dislikedStyles = styles.filter((s) => s.disliked_count > 0);
    const confusionTriggers = [];
    if (dislikedStyles.length > 0) {
      dislikedStyles.forEach((ds) => {
        confusionTriggers.push(`${ds.style_name} (${ds.disliked_count} 👎)`);
      });
    }
    const stats = data.behavior_stats || {};
    if (stats.top_confusion_trigger) {
      confusionTriggers.push(stats.top_confusion_trigger);
    }

    if (confusionTriggers.length > 0) {
      modalConfusionTriggers.innerHTML = confusionTriggers
        .map(
          (trig) =>
            `<div class="interest-chip" style="border-color: rgba(239, 68, 68, 0.4); background: rgba(239, 68, 68, 0.1);">
              <span>⚠️ ${escapeHtml(trig)}</span>
            </div>`
        )
        .join("");
    } else {
      modalConfusionTriggers.innerHTML = '<div style="color: var(--text-muted); font-size: 0.85rem;">No confusion triggers or ambiguity flagged yet. Downvote 👎 confusing responses to record what to avoid.</div>';
    }

    // 5. Statistics
    modalStats.innerHTML = `
      <div class="stat-card">
        <div class="stat-label">Total Messages</div>
        <div class="stat-val">${stats.total_interactions || 0}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Avg Prompt Length</div>
        <div class="stat-val">${stats.avg_prompt_length || 0} chars</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Positive Feedback</div>
        <div class="stat-val">${stats.feedback_positive_count || 0}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Negative Feedback</div>
        <div class="stat-val">${stats.feedback_negative_count || 0}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Top Liked Style</div>
        <div class="stat-val" style="font-size: 0.85rem;">${stats.top_liked_style || "None yet"}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">Last Model Used</div>
        <div class="stat-val" style="font-size: 0.95rem;">${stats.last_model_used || "N/A"}</div>
      </div>
    `;
  } catch (err) {
    modalInterests.innerHTML = '<div style="color: var(--accent-red);">Error loading user profile.</div>';
  }
}

// Export Dataset
exportDatasetBtn.addEventListener("click", async () => {
  exportStatus.textContent = "Exporting dataset...";
  try {
    const res = await fetch("/analytics/export", { method: "POST" });
    const data = await res.json();
    if (res.ok) {
      exportStatus.textContent = `✓ Exported ${data.records_exported} records to ${data.file_path.split("/").pop()}`;
    } else {
      exportStatus.textContent = "Export failed.";
    }
  } catch (e) {
    exportStatus.textContent = "Export failed: " + e.message;
  }
});

// Event Listeners
chatTextarea.addEventListener("input", () => {
  chatTextarea.style.height = "auto";
  chatTextarea.style.height = Math.min(chatTextarea.scrollHeight, 200) + "px";
  sendButton.disabled = chatTextarea.value.trim().length === 0 || isGenerating;
});

chatTextarea.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!sendButton.disabled) {
      handleSendMessage();
    }
  }
});

sendButton.addEventListener("click", handleSendMessage);
newChatBtn.addEventListener("click", createNewChat);

clearAllBtn.addEventListener("click", () => {
  if (confirm("Are you sure you want to clear all conversation history?")) {
    chats = [];
    localStorage.removeItem("own_ai_chats");
    createNewChat();
  }
});

sidebarCloseBtn.addEventListener("click", () => sidebar.classList.add("collapsed"));
sidebarOpenBtn.addEventListener("click", () => sidebar.classList.remove("collapsed"));

viewProfileBtn.addEventListener("click", openProfileModal);
topProfileBtn.addEventListener("click", openProfileModal);
modalCloseBtn.addEventListener("click", () => (profileModal.style.display = "none"));

window.addEventListener("click", (e) => {
  if (e.target === profileModal) {
    profileModal.style.display = "none";
  }
});

toastClose.addEventListener("click", hideErrorToast);

// Suggestion cards
document.addEventListener("click", (e) => {
  const card = e.target.closest(".suggestion-card");
  if (card) {
    const prompt = card.getAttribute("data-prompt");
    if (prompt) {
      chatTextarea.value = prompt;
      chatTextarea.dispatchEvent(new Event("input"));
      handleSendMessage();
    }
  }
});

// ==============================================================================
// PHASE 4: MEMORY MANAGEMENT UI LOGIC
// ==============================================================================
const memoryModal = document.getElementById("memory-modal");
const topMemoryBtn = document.getElementById("top-memory-btn");
const viewMemoryBtn = document.getElementById("view-memory-btn");
const memoryModalCloseBtn = document.getElementById("memory-modal-close-btn");
const memoryCountBadge = document.getElementById("memory-count-badge");
const newMemoryContent = document.getElementById("new-memory-content");
const newMemoryType = document.getElementById("new-memory-type");
const addMemoryBtn = document.getElementById("add-memory-btn");
const memoryAddMsg = document.getElementById("memory-add-msg");
const memoryListContainer = document.getElementById("memory-list-container");

let currentMemoryFilter = "all";
let cachedMemories = [];

async function openMemoryModal() {
  memoryModal.style.display = "flex";
  await loadMemories();
}

function closeMemoryModal() {
  memoryModal.style.display = "none";
}

async function loadMemories() {
  memoryListContainer.innerHTML = '<div class="memory-loading">Loading memories...</div>';
  try {
    const res = await fetch("/memory");
    if (!res.ok) throw new Error("Failed to load memories");
    cachedMemories = await res.json();
    renderMemoryList();
  } catch (err) {
    memoryListContainer.innerHTML = `<div class="memory-empty">Error loading memories: ${err.message}</div>`;
  }
}

function renderMemoryList() {
  let filtered = cachedMemories;
  if (currentMemoryFilter !== "all") {
    filtered = cachedMemories.filter(m => m.memory_type.toLowerCase() === currentMemoryFilter.toLowerCase());
  }

  memoryCountBadge.textContent = `${cachedMemories.length} ${cachedMemories.length === 1 ? "memory" : "memories"}`;

  if (filtered.length === 0) {
    memoryListContainer.innerHTML = '<div class="memory-empty">No memories found for this filter.</div>';
    return;
  }

  memoryListContainer.innerHTML = filtered.map(m => {
    const confPercent = Math.round((m.confidence || 0.95) * 100);
    const impPercent = Math.round((m.importance || 0.8) * 100);
    const typeClass = `type-${m.memory_type.toLowerCase()}`;
    const statusClass = `status-${(m.status || "active").toLowerCase()}`;

    return `
      <div class="memory-item-card" id="mem-card-${m.memory_id}">
        <div class="memory-item-header">
          <div class="memory-tags">
            <span class="mem-type-badge ${typeClass}">${m.memory_type}</span>
            <span class="mem-meta-pill" title="Confidence">🎯 ${confPercent}%</span>
            <span class="mem-meta-pill" title="Importance">⚡ ${impPercent}%</span>
            <span class="mem-meta-pill" title="Source">${m.source_type}</span>
            <span class="mem-status-pill ${statusClass}">${m.status}</span>
          </div>
          <div class="memory-item-actions">
            <button class="mem-action-btn edit-mem-btn" data-id="${m.memory_id}" title="Edit Memory">✏️ Edit</button>
            <button class="mem-action-btn delete delete-mem-btn" data-id="${m.memory_id}" title="Archive Memory">🗑️ Archive</button>
          </div>
        </div>
        <div class="memory-content-display" id="mem-content-${m.memory_id}">${escapeHtml(m.content)}</div>
      </div>
    `;
  }).join("");

  // Attach card event listeners
  memoryListContainer.querySelectorAll(".delete-mem-btn").forEach(btn => {
    btn.addEventListener("click", () => handleDeleteMemory(btn.dataset.id));
  });

  memoryListContainer.querySelectorAll(".edit-mem-btn").forEach(btn => {
    btn.addEventListener("click", () => handleStartEditMemory(btn.dataset.id));
  });
}

async function handleAddMemory() {
  const content = newMemoryContent.value.trim();
  const type = newMemoryType.value;
  if (!content) {
    memoryAddMsg.textContent = "Please enter memory content.";
    memoryAddMsg.style.color = "#f87171";
    return;
  }

  addMemoryBtn.disabled = true;
  memoryAddMsg.textContent = "Saving memory...";
  memoryAddMsg.style.color = "var(--text-secondary)";

  try {
    const res = await fetch("/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        content: content,
        memory_type: type,
        confidence: 0.95,
        importance: 0.85,
      }),
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Failed to create memory");
    }

    newMemoryContent.value = "";
    memoryAddMsg.textContent = "✓ Memory added successfully!";
    memoryAddMsg.style.color = "#34d399";
    setTimeout(() => { memoryAddMsg.textContent = ""; }, 3000);
    await loadMemories();
  } catch (err) {
    memoryAddMsg.textContent = `Error: ${err.message}`;
    memoryAddMsg.style.color = "#f87171";
  } finally {
    addMemoryBtn.disabled = false;
  }
}

function handleStartEditMemory(id) {
  const mem = cachedMemories.find(m => m.memory_id === id);
  if (!mem) return;

  const contentEl = document.getElementById(`mem-content-${id}`);
  if (!contentEl) return;

  contentEl.innerHTML = `
    <div class="memory-edit-area">
      <input type="text" class="memory-edit-input" id="edit-input-${id}" value="${escapeHtml(mem.content)}" />
      <button class="mem-action-btn" id="save-edit-${id}" style="background:var(--accent-green);color:#fff;">Save</button>
      <button class="mem-action-btn" id="cancel-edit-${id}">Cancel</button>
    </div>
  `;

  document.getElementById(`save-edit-${id}`).addEventListener("click", async () => {
    const newText = document.getElementById(`edit-input-${id}`).value.trim();
    if (!newText) return;
    try {
      const res = await fetch(`/memory/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: newText }),
      });
      if (res.ok) {
        await loadMemories();
      }
    } catch (e) {
      alert("Failed to update memory: " + e.message);
    }
  });

  document.getElementById(`cancel-edit-${id}`).addEventListener("click", () => {
    renderMemoryList();
  });
}

async function handleDeleteMemory(id) {
  if (!confirm("Are you sure you want to archive/delete this memory?")) return;
  try {
    const res = await fetch(`/memory/${id}?soft=true`, { method: "DELETE" });
    if (res.ok) {
      await loadMemories();
    }
  } catch (e) {
    alert("Failed to delete memory: " + e.message);
  }
}

// Memory Modal Listeners
if (topMemoryBtn) topMemoryBtn.addEventListener("click", openMemoryModal);
if (viewMemoryBtn) viewMemoryBtn.addEventListener("click", openMemoryModal);
if (memoryModalCloseBtn) memoryModalCloseBtn.addEventListener("click", closeMemoryModal);

if (addMemoryBtn) addMemoryBtn.addEventListener("click", handleAddMemory);
if (newMemoryContent) {
  newMemoryContent.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      handleAddMemory();
    }
  });
}

// Memory Filter Tab Listeners
document.querySelectorAll(".memory-tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".memory-tab").forEach(t => t.classList.remove("active"));
    tab.classList.add("active");
    currentMemoryFilter = tab.dataset.type;
    renderMemoryList();
  });
});

window.addEventListener("click", (e) => {
  if (e.target === memoryModal) {
    closeMemoryModal();
  }
  if (e.target === skillsModal) {
    closeSkillsModal();
  }
});

// ==============================================================================
// USER SKILLS & EXPERTISE UI LOGIC (Local SQLite + Cloud Database Sync)
// ==============================================================================
const skillsModal = document.getElementById("skills-modal");
const topSkillsBtn = document.getElementById("top-skills-btn");
const viewSkillsBtn = document.getElementById("view-skills-btn");
const composerSkillsBtn = document.getElementById("composer-skills-btn");
const skillsModalCloseBtn = document.getElementById("skills-modal-close-btn");

const skillCountBadge = document.getElementById("skill-count-badge");
const skillCloudStatus = document.getElementById("skill-cloud-status");
const tabAddSingle = document.getElementById("tab-add-single");
const tabBulkUpload = document.getElementById("tab-bulk-upload");
const skillsSingleView = document.getElementById("skills-single-view");
const skillsBulkView = document.getElementById("skills-bulk-view");

const newSkillName = document.getElementById("new-skill-name");
const newSkillLevel = document.getElementById("new-skill-level");
const newSkillCategory = document.getElementById("new-skill-category");
const newSkillYears = document.getElementById("new-skill-years");
const addSkillBtn = document.getElementById("add-skill-btn");

const skillsDropzone = document.getElementById("skills-dropzone");
const skillsFileInput = document.getElementById("skills-file-input");
const bulkSkillsText = document.getElementById("bulk-skills-text");
const bulkDefaultCategory = document.getElementById("bulk-default-category");
const bulkDefaultLevel = document.getElementById("bulk-default-level");
const bulkUploadBtn = document.getElementById("bulk-upload-btn");

const skillsFeedbackMsg = document.getElementById("skills-feedback-msg");
const skillsGridContainer = document.getElementById("skills-grid-container");
const syncSkillsCloudBtn = document.getElementById("sync-skills-cloud-btn");
const skillFooterStatus = document.getElementById("skill-footer-status");

let cachedSkills = [];
let currentSkillCategoryFilter = "all";

async function openSkillsModal() {
  if (skillsModal) {
    skillsModal.style.display = "flex";
    await loadSkills();
  }
}

function closeSkillsModal() {
  if (skillsModal) {
    skillsModal.style.display = "none";
  }
}

async function loadSkills() {
  if (!skillsGridContainer) return;
  skillsGridContainer.innerHTML = '<div class="skills-loading">Loading skills from database...</div>';
  try {
    const res = await fetch("/api/skills");
    if (!res.ok) throw new Error("Failed to load skills");
    const data = await res.json();
    cachedSkills = data.skills || [];

    if (skillCloudStatus) {
      if (data.cloud_configured) {
        skillCloudStatus.innerHTML = "☁️ GCS Connected";
        skillCloudStatus.style.display = "inline-flex";
      } else {
        skillCloudStatus.innerHTML = "💾 Local SQLite";
        skillCloudStatus.style.display = "inline-flex";
      }
    }

    renderSkillsList();
    renderSidebarSkills(cachedSkills);
  } catch (err) {
    skillsGridContainer.innerHTML = `<div class="skills-empty">Error loading skills: ${err.message}</div>`;
  }
}

function renderSidebarSkills(skills) {
  const titleEl = document.getElementById("sidebar-skills-title");
  const listEl = document.getElementById("sidebar-skills-list");
  if (titleEl) {
    titleEl.textContent = `MY SKILLS (${skills.length})`;
  }
  if (!listEl) return;
  if (!skills.length) {
    listEl.innerHTML = '<div class="sidebar-skills-empty">No skills yet. Click + Add</div>';
    return;
  }
  listEl.innerHTML = skills
    .map(
      (s) => `
      <div class="sidebar-skill-pill" title="${escapeHtml(s.skill_name)} (${escapeHtml(s.level || "Intermediate")})">
        <div class="sidebar-skill-left">
          <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8">
            <path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"></path>
            <polyline points="3.27 6.96 12 12.01 20.73 6.96"></polyline>
            <line x1="12" y1="22.08" x2="12" y2="12"></line>
          </svg>
          <span class="sidebar-skill-name">${escapeHtml(s.skill_name)}</span>
        </div>
        <span class="sidebar-skill-dot"></span>
      </div>`
    )
    .join("");
  listEl.querySelectorAll(".sidebar-skill-pill").forEach((el) => {
    el.addEventListener("click", openSkillsModal);
  });
}

function renderSkillsList() {
  if (!skillsGridContainer) return;

  let filtered = cachedSkills;
  if (currentSkillCategoryFilter !== "all") {
    filtered = cachedSkills.filter(
      (s) => (s.category || "").toLowerCase() === currentSkillCategoryFilter.toLowerCase()
    );
  }

  if (skillCountBadge) {
    skillCountBadge.textContent = `${cachedSkills.length} ${cachedSkills.length === 1 ? "skill" : "skills"}`;
  }

  if (filtered.length === 0) {
    skillsGridContainer.innerHTML =
      '<div class="skills-empty">No skills found in this category. Add or upload some above!</div>';
    return;
  }

  skillsGridContainer.innerHTML = filtered
    .map((s) => {
      const level = s.level || "Intermediate";
      const levelClass = `level-${level.toLowerCase()}`;
      const yearsText = s.years_experience && s.years_experience > 0 ? ` &bull; ${s.years_experience} yrs` : "";

      return `
      <div class="skill-card" id="skill-card-${encodeURIComponent(s.skill_name)}">
        <div class="skill-card-main">
          <div class="skill-card-title" title="${escapeHtml(s.skill_name)}">${escapeHtml(s.skill_name)}</div>
          <div class="skill-card-badges">
            <span class="skill-level-badge ${levelClass}">${level}</span>
            <span class="skill-category-tag">${escapeHtml(s.category || "General")}${yearsText}</span>
          </div>
        </div>
        <button class="skill-delete-btn" data-skill="${escapeHtml(s.skill_name)}" title="Remove skill from database">
          🗑️
        </button>
      </div>
    `;
    })
    .join("");

  // Attach delete listeners
  skillsGridContainer.querySelectorAll(".skill-delete-btn").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      const skillName = btn.dataset.skill;
      if (!confirm(`Remove "${skillName}" from your skills database?`)) return;
      try {
        btn.disabled = true;
        btn.textContent = "⏳";
        const res = await fetch(`/api/skills/${encodeURIComponent(skillName)}`, { method: "DELETE" });
        if (!res.ok) throw new Error("Failed to delete skill");
        const data = await res.json();
        showSkillFeedback(`Skill "${skillName}" removed from database.`, "success");
        await loadSkills();
      } catch (err) {
        showSkillFeedback(err.message, "error");
        btn.disabled = false;
        btn.textContent = "🗑️";
      }
    });
  });
}

function showSkillFeedback(msg, type = "success") {
  if (!skillsFeedbackMsg) return;
  skillsFeedbackMsg.textContent = msg;
  skillsFeedbackMsg.className = `skill-feedback-msg ${type}`;
  setTimeout(() => {
    if (skillsFeedbackMsg.textContent === msg) {
      skillsFeedbackMsg.textContent = "";
      skillsFeedbackMsg.className = "skill-feedback-msg";
    }
  }, 4500);
}

// Subtab toggling
if (tabAddSingle && tabBulkUpload) {
  tabAddSingle.addEventListener("click", () => {
    tabAddSingle.classList.add("active");
    tabBulkUpload.classList.remove("active");
    skillsSingleView.style.display = "block";
    skillsBulkView.style.display = "none";
  });

  tabBulkUpload.addEventListener("click", () => {
    tabBulkUpload.classList.add("active");
    tabAddSingle.classList.remove("active");
    skillsSingleView.style.display = "none";
    skillsBulkView.style.display = "block";
  });
}

// Single skill addition
if (addSkillBtn) {
  addSkillBtn.addEventListener("click", async () => {
    const name = newSkillName.value.trim();
    if (!name) {
      showSkillFeedback("Please enter a skill name.", "error");
      newSkillName.focus();
      return;
    }

    addSkillBtn.disabled = true;
    addSkillBtn.textContent = "Saving to Database...";

    try {
      const res = await fetch("/api/skills", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          skill_name: name,
          level: newSkillLevel.value,
          category: newSkillCategory.value,
          years_experience: parseFloat(newSkillYears.value || 0),
        }),
      });

      if (!res.ok) throw new Error("Failed to save skill");
      const data = await res.json();

      newSkillName.value = "";
      newSkillYears.value = "";

      const cloudStatusText = data.cloud_synced ? " & Synced to Supabase Cloud" : "";
      showSkillFeedback(`✅ Saved "${name}" to database${cloudStatusText}!`, "success");
      await loadSkills();
    } catch (err) {
      showSkillFeedback(err.message, "error");
    } finally {
      addSkillBtn.disabled = false;
      addSkillBtn.textContent = "+ Save Skill to Database";
    }
  });
}

// Dropzone & File Upload
if (skillsDropzone && skillsFileInput) {
  skillsDropzone.addEventListener("click", () => skillsFileInput.click());

  skillsDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    skillsDropzone.classList.add("dragover");
  });

  skillsDropzone.addEventListener("dragleave", () => {
    skillsDropzone.classList.remove("dragover");
  });

  skillsDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    skillsDropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleSkillsFile(e.dataTransfer.files[0]);
    }
  });

  skillsFileInput.addEventListener("change", () => {
    if (skillsFileInput.files && skillsFileInput.files.length > 0) {
      handleSkillsFile(skillsFileInput.files[0]);
    }
  });
}

function handleSkillsFile(file) {
  const reader = new FileReader();
  reader.onload = (e) => {
    const text = e.target.result;
    try {
      // Try JSON first
      const parsed = JSON.parse(text);
      if (Array.isArray(parsed)) {
        bulkUploadSkillsArray(parsed);
        return;
      }
    } catch (err) {
      // Not JSON, populate textarea
    }
    bulkSkillsText.value = text;
    showSkillFeedback(`Loaded file "${file.name}". Click "Upload & Update Database" to save.`, "success");
  };
  reader.readAsText(file);
}

async function bulkUploadSkillsArray(skillsArray) {
  if (bulkUploadBtn) {
    bulkUploadBtn.disabled = true;
    bulkUploadBtn.textContent = "Uploading to Database...";
  }
  try {
    const res = await fetch("/api/skills/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ skills: skillsArray }),
    });
    if (!res.ok) throw new Error("Bulk upload failed");
    const data = await res.json();
    showSkillFeedback(`✅ Imported ${data.imported_count} skills to database!`, "success");
    await loadSkills();
  } catch (err) {
    showSkillFeedback(err.message, "error");
  } finally {
    if (bulkUploadBtn) {
      bulkUploadBtn.disabled = false;
      bulkUploadBtn.textContent = "⚡ Upload & Update Database";
    }
  }
}

// Bulk text upload
if (bulkUploadBtn) {
  bulkUploadBtn.addEventListener("click", async () => {
    const text = bulkSkillsText.value.trim();
    if (!text) {
      showSkillFeedback("Please paste or upload skills first.", "error");
      bulkSkillsText.focus();
      return;
    }

    bulkUploadBtn.disabled = true;
    bulkUploadBtn.textContent = "Uploading to Database...";

    try {
      const res = await fetch("/api/skills/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          raw_text: text,
          default_category: bulkDefaultCategory.value,
          default_level: bulkDefaultLevel.value,
        }),
      });

      if (!res.ok) throw new Error("Bulk upload failed");
      const data = await res.json();

      bulkSkillsText.value = "";
      const cloudStatusText = data.cloud_synced ? " & Synced to GCS" : "";
      showSkillFeedback(`✅ Successfully imported ${data.imported_count} skills to database${cloudStatusText}!`, "success");
      await loadSkills();
    } catch (err) {
      showSkillFeedback(err.message, "error");
    } finally {
      bulkUploadBtn.disabled = false;
      bulkUploadBtn.textContent = "⚡ Upload & Update Database";
    }
  });
}

// Category filter tabs
document.querySelectorAll(".skill-filter-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".skill-filter-tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    currentSkillCategoryFilter = tab.dataset.category;
    renderSkillsList();
  });
});

// Manual GCS cloud sync button
if (syncSkillsCloudBtn) {
  syncSkillsCloudBtn.addEventListener("click", async () => {
    syncSkillsCloudBtn.disabled = true;
    syncSkillsCloudBtn.textContent = "⏳ Syncing to GCS...";
    skillFooterStatus.textContent = "";

    try {
      const res = await fetch("/api/skills/sync-cloud", { method: "POST" });
      const data = await res.json();
      if (data.cloud_synced) {
        skillFooterStatus.textContent = `✅ Successfully synced ${data.skills_count} skills to GCS!`;
        skillFooterStatus.style.color = "#34d399";
      } else {
        skillFooterStatus.textContent = `⚠️ Cloud sync: ${data.message}`;
        skillFooterStatus.style.color = "#fbbf24";
      }
    } catch (err) {
      skillFooterStatus.textContent = `Error: ${err.message}`;
      skillFooterStatus.style.color = "#f87171";
    } finally {
      syncSkillsCloudBtn.disabled = false;
      syncSkillsCloudBtn.textContent = "Sync All Skills to GCS";
    }
  });
}

// Modal open triggers
if (topSkillsBtn) topSkillsBtn.addEventListener("click", openSkillsModal);
if (viewSkillsBtn) viewSkillsBtn.addEventListener("click", openSkillsModal);
if (composerSkillsBtn) composerSkillsBtn.addEventListener("click", openSkillsModal);
if (skillsModalCloseBtn) skillsModalCloseBtn.addEventListener("click", closeSkillsModal);

const sidebarAddSkillBtn = document.getElementById("sidebar-add-skill-btn");
if (sidebarAddSkillBtn) sidebarAddSkillBtn.addEventListener("click", openSkillsModal);

// Sidebar Collapsible Sections
const conversationsToggleBtn = document.getElementById("conversations-toggle-btn");
const historySection = document.getElementById("history-section");
const conversationsChevron = document.getElementById("conversations-chevron");
if (conversationsToggleBtn && historySection) {
  conversationsToggleBtn.addEventListener("click", () => {
    historySection.classList.toggle("open");
    if (conversationsChevron) conversationsChevron.classList.toggle("open");
  });
}

const settingsToggleBtn = document.getElementById("settings-toggle-btn");
const settingsSubmenu = document.getElementById("settings-submenu");
const settingsChevron = document.getElementById("settings-chevron");
if (settingsToggleBtn && settingsSubmenu) {
  settingsToggleBtn.addEventListener("click", () => {
    settingsSubmenu.classList.toggle("collapsed");
    if (settingsChevron) settingsChevron.classList.toggle("open");
  });
}

// Phase 3 & 4: Cloud Training & Two-Slot Model Rollback
const trainNewModelBtn = document.getElementById("train-new-model-btn");
if (trainNewModelBtn) {
  trainNewModelBtn.addEventListener("click", async () => {
    trainNewModelBtn.disabled = true;
    showInfoToast("Syncing skills to GCS and training new model...", "🚀");
    try {
      const res = await fetch("/api/training/cloud-train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: "local_user" }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Cloud training failed");

      if (localCompanionConnected && data.gguf_url && data.active_model) {
        await fetch(`${LOCAL_COMPANION_URL}/local/models/install`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            model_tag: data.active_model,
            gguf_url: data.gguf_url,
            previous_model_tag: data.previous_model,
          }),
        }).catch(() => {});
      }

      showInfoToast(data.message || `New model '${data.active_model}' ready!`, "✅");
    } catch (err) {
      showErrorToast(`Training failed: ${err.message}`);
    } finally {
      trainNewModelBtn.disabled = false;
    }
  });
}

const rollbackModelBtn = document.getElementById("rollback-model-btn");
if (rollbackModelBtn) {
  rollbackModelBtn.addEventListener("click", async () => {
    rollbackModelBtn.disabled = true;
    showInfoToast("Rolling back to previous model artifact...", "🕒");
    try {
      const res = await fetch("/api/training/cloud-rollback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ user_id: "local_user" }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "No previous model available for rollback");

      if (localCompanionConnected && data.active_model) {
        await fetch(`${LOCAL_COMPANION_URL}/local/models/rollback`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            rollback_tag: data.active_model,
            gguf_url: data.gguf_url || null,
            current_tag: data.previous_model,
          }),
        }).catch(() => {});
      }

      showInfoToast(data.message || `Rolled back to '${data.active_model}'`, "✅");
    } catch (err) {
      showErrorToast(err.message);
    } finally {
      rollbackModelBtn.disabled = false;
    }
  });
}

const notificationsBtn = document.getElementById("notifications-btn");
if (notificationsBtn) {
  notificationsBtn.addEventListener("click", () => {
    showInfoToast("Notifications coming soon — Local & GCS workspace services are active.", "🔔");
  });
}

const aboutBtn = document.getElementById("about-btn");
if (aboutBtn) {
  aboutBtn.addEventListener("click", () => {
    showInfoToast("Own-AI • Personal Hybrid AI Workspace (Local Ollama + Gemini Cloud + GCS Sync)", "ℹ️");
  });
}

const downloadCompanionBtn = document.getElementById("download-companion-btn");
if (downloadCompanionBtn) {
  downloadCompanionBtn.addEventListener("click", () => {
    showInfoToast("Downloading own-ai-companion.zip — unzip and run ./run_companion.sh (or run_companion.bat) to connect local Ollama!", "⬇️");
    window.location.href = "/api/companion/download";
  });
}

// 4K High-DPI 3D Mobius Chrome Infinity Renderer
function initHeroInfinityCanvas() {
  const canvas = document.getElementById("hero-infinity-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const cssW = 280;
  const cssH = 145;
  const dpr = Math.min(Math.max(window.devicePixelRatio || 2, 3), 4);
  canvas.width = cssW * dpr;
  canvas.height = cssH * dpr;

  const SEGMENTS = 320;
  const cx = cssW / 2;
  const cy = cssH / 2 + 2;
  const scaleX = 96;
  const scaleY = 66;
  const depthZ = 22;

  function curvePoint(t) {
    const s = Math.sin(t);
    const c = Math.cos(t);
    const denom = 1 + s * s;
    const x = (scaleX * c) / denom;
    const y = (scaleY * s * c) / denom;
    const z = depthZ * s;
    return { x, y, z };
  }

  function drawStarGlint(x, y, radius, alpha) {
    if (alpha <= 0.02) return;
    ctx.save();
    ctx.translate(x, y);
    ctx.globalAlpha = alpha;

    const glow = ctx.createRadialGradient(0, 0, 0, 0, 0, radius * 1.4);
    glow.addColorStop(0, "rgba(255,255,255,0.95)");
    glow.addColorStop(0.35, "rgba(220,235,255,0.45)");
    glow.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(0, 0, radius * 1.4, 0, Math.PI * 2);
    ctx.fill();

    // 4-point crisp star flare
    ctx.fillStyle = "rgba(255,255,255,0.95)";
    for (let rot = 0; rot < 2; rot++) {
      ctx.save();
      ctx.rotate((rot * Math.PI) / 2);
      ctx.beginPath();
      ctx.moveTo(0, -radius);
      ctx.quadraticCurveTo(1.2, -1.2, radius * 0.22, 0);
      ctx.quadraticCurveTo(1.2, 1.2, 0, radius);
      ctx.quadraticCurveTo(-1.2, 1.2, -radius * 0.22, 0);
      ctx.quadraticCurveTo(-1.2, -1.2, 0, -radius);
      ctx.fill();
      ctx.restore();
    }
    ctx.restore();
  }

  let startTime = performance.now();

  function render(now) {
    const elapsed = (now - startTime) * 0.001;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const TWO_PI = Math.PI * 2;
    const CYCLE = 8.0; // seconds: grow skills -> full loop trained -> reset for new model
    const phase = (elapsed % CYCLE) / CYCLE;
    const minLen = 0.45; // initial spark length

    let snakeLen = minLen;
    let surgePulse = 0;
    if (phase < 0.72) {
      // Smooth growth as skills fill the loop
      const p = phase / 0.72;
      const eased = 0.5 - 0.5 * Math.cos(Math.PI * p);
      snakeLen = minLen + (TWO_PI - minLen) * eased;
    } else if (phase < 0.84) {
      // Full loop reached: training surge peak
      snakeLen = TWO_PI;
      surgePulse = Math.sin(((phase - 0.72) / 0.12) * Math.PI);
    } else {
      // Smoothly reset back to initial length for the new model
      const p = (phase - 0.84) / 0.16;
      const eased = 0.5 - 0.5 * Math.cos(Math.PI * p);
      snakeLen = TWO_PI - (TWO_PI - minLen) * eased;
    }

    const headAngle = (elapsed * 2.1) % TWO_PI;

    const quads = [];
    for (let i = 0; i < SEGMENTS; i++) {
      const t0 = (i / SEGMENTS) * TWO_PI;
      const t1 = ((i + 1.15) / SEGMENTS) * TWO_PI; // slight overlap avoids hairline seams

      const p0 = curvePoint(t0);
      const p1 = curvePoint(t1);

      // Tangent vector
      const tx = p1.x - p0.x;
      const ty = p1.y - p0.y;
      const tLen = Math.hypot(tx, ty) || 1;
      const nx = -ty / tLen;
      const ny = tx / tLen;

      // Variable ribbon width & Mobius twist
      const twist0 = Math.cos(t0 * 0.5 + 0.4);
      const w0 = 11.5 + 4.5 * Math.abs(Math.cos(t0));
      const w1 = 11.5 + 4.5 * Math.abs(Math.cos(t1));

      // Snake coverage & glowing head along the loop
      const behind = (((headAngle - t0) % TWO_PI) + TWO_PI) % TWO_PI;
      let snakeIntensity = 0;
      let isHead = false;
      if (behind <= snakeLen) {
        const pos = 1 - behind / snakeLen; // 1.0 at head -> 0.0 at tail
        snakeIntensity = 0.28 + 0.72 * Math.pow(pos, 0.55);
        if (behind < 0.14 && snakeLen < TWO_PI * 0.96) isHead = true;
      }

      // 3D normal approximation for metallic chrome shading
      const zNorm = Math.sin(t0) * 0.65 + twist0 * 0.35;
      const keyLight = Math.max(0, Math.cos(t0 * 2 - 0.6) * 0.5 + 0.45);
      const activeGlow = snakeIntensity * (0.85 + 0.4 * surgePulse);

      // Brushed metallic silver luminance (adapts cleanly to Dark Obsidian vs Light Frost mode)
      const isLight = document.body.classList.contains("theme-light");
      let lum, b, edgeColor, midHighlight;
      if (isLight) {
        const baseLum = 78 + 90 * keyLight + 32 * zNorm + 85 * activeGlow + (isHead ? 30 : 0);
        lum = Math.max(55, Math.min(252, Math.round(baseLum)));
        b = Math.min(255, lum + 12);
        edgeColor = "rgba(51, 65, 85, 0.96)";
        midHighlight = activeGlow > 0.28 ? "#ffffff" : `rgb(${lum}, ${lum + 3}, ${b})`;
      } else {
        const baseLum = 28 + 95 * keyLight + 25 * zNorm + 135 * activeGlow + (isHead ? 45 : 0);
        lum = Math.max(20, Math.min(255, Math.round(baseLum)));
        b = Math.min(255, lum + (activeGlow > 0.3 ? 10 : 2));
        edgeColor = "rgba(28, 31, 37, 0.98)";
        midHighlight = activeGlow > 0.15 ? "#ffffff" : `rgb(${lum}, ${lum}, ${b})`;
      }

      const x0a = cx + p0.x + nx * w0;
      const y0a = cy + p0.y + ny * w0;
      const x0b = cx + p0.x - nx * w0;
      const y0b = cy + p0.y - ny * w0;

      const x1a = cx + p1.x + nx * w1;
      const y1a = cy + p1.y + ny * w1;
      const x1b = cx + p1.x - nx * w1;
      const y1b = cy + p1.y - ny * w1;

      quads.push({
        z: (p0.z + p1.z) * 0.5,
        pts: [
          [x0a, y0a],
          [x1a, y1a],
          [x1b, y1b],
          [x0b, y0b],
        ],
        fill: `rgb(${lum}, ${lum}, ${b})`,
        edgeColor,
        midHighlight,
        highlight: activeGlow,
        nx,
        ny,
        mx: cx + (p0.x + p1.x) * 0.5,
        my: cy + (p0.y + p1.y) * 0.5,
        w: (w0 + w1) * 0.5,
      });
    }

    // Painter's algorithm depth sort (back-to-front for true 3D crossing)
    quads.sort((a, b) => a.z - b.z);

    for (const q of quads) {
      const grad = ctx.createLinearGradient(
        q.mx - q.nx * q.w,
        q.my - q.ny * q.w,
        q.mx + q.nx * q.w,
        q.my + q.ny * q.w
      );
      grad.addColorStop(0, q.edgeColor);
      grad.addColorStop(0.28, q.fill);
      grad.addColorStop(0.52, q.midHighlight);
      grad.addColorStop(0.82, q.fill);
      grad.addColorStop(1, q.edgeColor);

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(q.pts[0][0], q.pts[0][1]);
      ctx.lineTo(q.pts[1][0], q.pts[1][1]);
      ctx.lineTo(q.pts[2][0], q.pts[2][1]);
      ctx.lineTo(q.pts[3][0], q.pts[3][1]);
      ctx.closePath();
      ctx.fill();
    }

    // Top-left & top-right chrome star glints pulsing with the snake & training surge
    const glint1 = Math.min(1, 0.35 + 0.45 * Math.pow(Math.max(0, Math.cos(headAngle - 2.35)), 4) + 0.45 * surgePulse);
    const glint2 = Math.min(1, 0.35 + 0.45 * Math.pow(Math.max(0, Math.cos(headAngle - 0.78)), 4) + 0.45 * surgePulse);
    drawStarGlint(cx - 56, cy - 28, 12 + 3 * surgePulse, glint1);
    drawStarGlint(cx + 56, cy - 28, 13 + 3 * surgePulse, glint2);

    requestAnimationFrame(render);
  }

  requestAnimationFrame(render);
}

// Theme Mode (Dark Obsidian vs Day Frost)
function applyTheme(theme) {
  const isLight = theme === "light";
  document.body.classList.toggle("theme-light", isLight);
  localStorage.setItem("own_ai_theme", isLight ? "light" : "dark");

  const sunIcon = document.querySelector(".theme-icon-sun");
  const moonIcon = document.querySelector(".theme-icon-moon");
  const label = document.getElementById("theme-toggle-label");
  if (sunIcon) sunIcon.style.display = isLight ? "none" : "inline";
  if (moonIcon) moonIcon.style.display = isLight ? "inline" : "none";
  if (label) label.textContent = isLight ? "Night" : "Day";
}

function initThemeToggle() {
  const savedTheme = localStorage.getItem("own_ai_theme") || "dark";
  applyTheme(savedTheme);
  const toggleBtn = document.getElementById("theme-toggle-btn");
  if (toggleBtn) {
    toggleBtn.addEventListener("click", () => {
      const next = document.body.classList.contains("theme-light") ? "dark" : "light";
      applyTheme(next);
    });
  }
}

// 4K High-DPI "Building Your Own System & Surroundings" Animated Background Canvas
let authCanvasAnimId = null;
function initAuthSystemCanvas() {
  const canvas = document.getElementById("auth-system-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  let w = window.innerWidth;
  let h = window.innerHeight;
  let dpr = Math.min(Math.max(window.devicePixelRatio || 2, 3), 4);

  function resize() {
    w = window.innerWidth;
    h = window.innerHeight;
    dpr = Math.min(Math.max(window.devicePixelRatio || 2, 3), 4);
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  resize();
  window.addEventListener("resize", resize);

  const rings = [
    { rx: 165, ry: 68, tilt: -0.22, speed: 0.28, nodes: 3 },
    { rx: 265, ry: 112, tilt: 0.18, speed: -0.19, nodes: 4 },
    { rx: 375, ry: 162, tilt: -0.1, speed: 0.13, nodes: 5 },
  ];

  // Ambient surrounding constellation nodes
  const ambientNodes = Array.from({ length: 28 }, (_, i) => ({
    angle: (i / 28) * Math.PI * 2,
    dist: 0.28 + ((i * 37) % 100) / 145,
    speed: 0.03 + ((i % 5) * 0.008),
    r: 1.6 + (i % 3) * 0.9,
  }));

  function render(now) {
    const authScreen = document.getElementById("auth-home-screen");
    if (!authScreen || authScreen.style.display === "none") {
      authCanvasAnimId = null;
      return;
    }

    const t = now * 0.001;
    const isLight = document.body.classList.contains("theme-light");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const cx = w * 0.34;
    const cy = h * 0.5;
    const strokeRGB = isLight ? "71, 85, 105" : "212, 218, 228";
    const glowRGB = isLight ? "30, 41, 59" : "255, 255, 255";

    // Subtle radial system aura
    const bgGlow = ctx.createRadialGradient(cx, cy, 10, cx, cy, Math.max(w, h) * 0.52);
    bgGlow.addColorStop(0, `rgba(${glowRGB}, ${isLight ? 0.08 : 0.1})`);
    bgGlow.addColorStop(1, `rgba(${glowRGB}, 0)`);
    ctx.fillStyle = bgGlow;
    ctx.fillRect(0, 0, w, h);

    const activePoints = [];

    // Orbiting system rings & nodes
    rings.forEach((ring, rIdx) => {
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(ring.tilt);
      ctx.strokeStyle = `rgba(${strokeRGB}, ${isLight ? 0.16 : 0.14})`;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.ellipse(0, 0, ring.rx, ring.ry, 0, 0, Math.PI * 2);
      ctx.stroke();

      for (let n = 0; n < ring.nodes; n++) {
        const a = t * ring.speed + (n * Math.PI * 2) / ring.nodes;
        const lx = Math.cos(a) * ring.rx;
        const ly = Math.sin(a) * ring.ry;
        const cosT = Math.cos(ring.tilt);
        const sinT = Math.sin(ring.tilt);
        const gx = cx + lx * cosT - ly * sinT;
        const gy = cy + lx * sinT + ly * cosT;
        activePoints.push({ x: gx, y: gy, depth: Math.sin(a) });
      }
      ctx.restore();
    });

    // Surrounding network nodes
    ambientNodes.forEach((node) => {
      const a = node.angle + t * node.speed;
      const gx = cx + Math.cos(a) * w * node.dist * 0.65;
      const gy = cy + Math.sin(a) * h * node.dist * 0.62;
      ctx.fillStyle = `rgba(${strokeRGB}, ${isLight ? 0.25 : 0.28})`;
      ctx.beginPath();
      ctx.arc(gx, gy, node.r, 0, Math.PI * 2);
      ctx.fill();
    });

    // Data links radiating from central core to orbiting system nodes
    activePoints.forEach((pt, idx) => {
      const pulse = 0.25 + 0.35 * Math.sin(t * 2.2 + idx);
      ctx.strokeStyle = `rgba(${glowRGB}, ${pulse * (isLight ? 0.45 : 0.55)})`;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(pt.x, pt.y);
      ctx.stroke();

      const radius = 3.8 + pt.depth * 1.4;
      ctx.fillStyle = `rgba(${glowRGB}, ${0.75 + pt.depth * 0.2})`;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, Math.max(2.2, radius), 0, Math.PI * 2);
      ctx.fill();
    });

    // Central core nexus glow
    const coreGrad = ctx.createRadialGradient(cx, cy, 0, cx, cy, 48);
    coreGrad.addColorStop(0, `rgba(${glowRGB}, ${isLight ? 0.45 : 0.65})`);
    coreGrad.addColorStop(1, `rgba(${glowRGB}, 0)`);
    ctx.fillStyle = coreGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, 48, 0, Math.PI * 2);
    ctx.fill();

    authCanvasAnimId = requestAnimationFrame(render);
  }

  if (!authCanvasAnimId) {
    authCanvasAnimId = requestAnimationFrame(render);
  }
}

// Authentication & GCS Profile State
let currentAuthUser = null;
let authMode = "login"; // "login" | "signup"

function updateAuthenticatedUI(user) {
  currentAuthUser = user;
  const authScreen = document.getElementById("auth-home-screen");
  if (user) {
    if (authScreen) authScreen.style.display = "none";
    if (topProfileBtn) {
      const initial = (user.name || user.email || "U").trim().charAt(0).toUpperCase();
      topProfileBtn.textContent = initial;
      topProfileBtn.title = `${user.name} (${user.profile_id}) · ${(user.subscription?.plan || "free").toUpperCase()}`;
    }
  } else {
    if (authScreen) {
      authScreen.style.display = "flex";
      initAuthSystemCanvas();
    }
  }
}

async function handleGoogleCredentialResponse(response) {
  const errEl = document.getElementById("auth-error-msg");
  try {
    const res = await fetch("/api/auth/google", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ credential: response.credential }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Google sign-in failed");
    localStorage.setItem("own_ai_auth_token", data.token);
    updateAuthenticatedUI(data.user);
    showInfoToast(`Signed in as ${data.user.email} (${data.user.profile_id})`, "✅");
  } catch (err) {
    if (errEl) {
      errEl.textContent = err.message;
      errEl.style.display = "block";
    }
  }
}

async function initAuthFlow() {
  const tabLogin = document.getElementById("auth-tab-login");
  const tabSignup = document.getElementById("auth-tab-signup");
  const nameField = document.getElementById("auth-name-field");
  const cardTitle = document.getElementById("auth-card-title");
  const cardDesc = document.getElementById("auth-card-desc");
  const submitBtn = document.getElementById("auth-submit-btn");
  const authForm = document.getElementById("auth-form");
  const errEl = document.getElementById("auth-error-msg");
  const googleFallbackBtn = document.getElementById("google-fallback-btn");
  const signOutBtn = document.getElementById("sign-out-btn");

  function setAuthTab(mode) {
    authMode = mode;
    if (tabLogin) tabLogin.classList.toggle("active", mode === "login");
    if (tabSignup) tabSignup.classList.toggle("active", mode === "signup");
    if (nameField) nameField.style.display = mode === "signup" ? "flex" : "none";
    if (cardTitle) cardTitle.textContent = mode === "signup" ? "Create your account" : "Welcome back";
    if (cardDesc) cardDesc.textContent = mode === "signup"
      ? "Create your personal profile ID and GCS workspace."
      : "Sign in with Google or your email to access your workspace.";
    if (submitBtn) submitBtn.textContent = mode === "signup" ? "Create Account" : "Sign In";
    if (errEl) errEl.style.display = "none";
  }

  if (tabLogin) tabLogin.addEventListener("click", () => setAuthTab("login"));
  if (tabSignup) tabSignup.addEventListener("click", () => setAuthTab("signup"));

  if (authForm) {
    authForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      if (errEl) errEl.style.display = "none";
      const email = document.getElementById("auth-email-input").value.trim();
      const password = document.getElementById("auth-password-input").value;
      const name = document.getElementById("auth-name-input").value.trim();

      try {
        const endpoint = authMode === "signup" ? "/api/auth/signup" : "/api/auth/login";
        const res = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(authMode === "signup" ? { email, password, name } : { email, password }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Authentication failed");
        localStorage.setItem("own_ai_auth_token", data.token);
        updateAuthenticatedUI(data.user);
        showInfoToast(`Welcome ${data.user.name}! Profile: ${data.user.profile_id}`, "✅");
      } catch (err) {
        if (errEl) {
          errEl.textContent = err.message;
          errEl.style.display = "block";
        }
      }
    });
  }

  if (signOutBtn) {
    signOutBtn.addEventListener("click", () => {
      localStorage.removeItem("own_ai_auth_token");
      if (profileModal) profileModal.style.display = "none";
      updateAuthenticatedUI(null);
    });
  }

  // Check existing session token
  const token = localStorage.getItem("own_ai_auth_token");
  if (token) {
    try {
      const meRes = await fetch("/api/auth/me", { headers: { Authorization: `Bearer ${token}` } });
      if (meRes.ok) {
        const meData = await meRes.json();
        updateAuthenticatedUI(meData.user);
      } else {
        localStorage.removeItem("own_ai_auth_token");
        updateAuthenticatedUI(null);
      }
    } catch (e) {
      updateAuthenticatedUI(null);
    }
  } else {
    updateAuthenticatedUI(null);
  }

  // Initialize Google Identity Services if GOOGLE_CLIENT_ID is configured
  try {
    const cfgRes = await fetch("/api/auth/config");
    if (cfgRes.ok) {
      const cfg = await cfgRes.json();
      if (cfg.google_enabled && cfg.google_client_id) {
        const initGsi = () => {
          if (!window.google?.accounts?.id) return false;
          window.google.accounts.id.initialize({
            client_id: cfg.google_client_id,
            callback: handleGoogleCredentialResponse,
          });
          const wrap = document.getElementById("google-gsi-btn-wrap");
          if (wrap) {
            wrap.innerHTML = "";
            window.google.accounts.id.renderButton(wrap, { theme: "outline", size: "large", width: 320 });
            if (googleFallbackBtn) googleFallbackBtn.style.display = "none";
          }
          return true;
        };

        if (!initGsi()) {
          if (googleFallbackBtn) {
            googleFallbackBtn.addEventListener("click", () => {
              if (!initGsi() && errEl) {
                errEl.textContent = "Google Sign-In is still loading or blocked by browser/network. Please refresh or sign in with email below.";
                errEl.style.display = "block";
              }
            });
          }
          let attempts = 0;
          const gsiTimer = setInterval(() => {
            attempts += 1;
            if (initGsi() || attempts >= 100) {
              clearInterval(gsiTimer);
            }
          }, 100);
        }
      } else if (googleFallbackBtn) {
        googleFallbackBtn.addEventListener("click", () => {
          if (errEl) {
            errEl.textContent = "Google OAuth Client ID is not configured yet (set GOOGLE_CLIENT_ID in .env / ConfigMap), or sign in with email below.";
            errEl.style.display = "block";
          }
        });
      }
    }
  } catch (e) {}
}

function initLandingScrollAnimations() {
  const scrollContainer = document.getElementById("auth-home-screen");
  const exploreCue = document.getElementById("scroll-explore-cue");
  const backTopBtn = document.getElementById("landing-back-top-btn");

  if (exploreCue && scrollContainer) {
    exploreCue.addEventListener("click", (e) => {
      e.preventDefault();
      const target = document.getElementById("how-it-works");
      if (target) target.scrollIntoView({ behavior: "smooth" });
    });
  }

  if (backTopBtn && scrollContainer) {
    backTopBtn.addEventListener("click", () => {
      scrollContainer.scrollTo({ top: 0, behavior: "smooth" });
      const emailInput = document.getElementById("auth-email-input");
      if (emailInput) emailInput.focus({ preventScroll: true });
    });
  }

  const items = document.querySelectorAll(".reveal-item");
  if (!items.length) return;

  if (!("IntersectionObserver" in window)) {
    items.forEach((el) => el.classList.add("is-visible"));
    return;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
        }
      });
    },
    { root: scrollContainer, threshold: 0.14 }
  );

  items.forEach((el) => observer.observe(el));
}

// Init
initThemeToggle();
initLandingScrollAnimations();
initAuthFlow();
initStorage();
initModeSelectorListeners();
initHeroInfinityCanvas();
pollHealth();
loadModels();
loadSkills();
setInterval(pollHealth, 10000);


