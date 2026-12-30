const $ = (id) => document.getElementById(id);
let conversationId = null;
let controller = null;
let readOnly = false;
const excluded = new Set(); // documents left out of answers
let documentNames = [];

/** Create an element. Text is always set as text, never parsed as HTML. */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

async function api(path, options) {
  const response = await fetch(path, options);
  const body = response.status === 204 ? null : await response.json().catch(() => null);
  if (!response.ok) {
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status})`);
  }
  return body;
}

// ---------- rendering ----------

/** Small Markdown subset built from DOM nodes, so model output can't inject HTML. */
function renderMarkdown(text, openSource, sourceCount) {
  const root = el("div", { className: "body" });
  text.split(/(```[\s\S]*?(?:```|$))/).forEach((part) => {
    if (part.startsWith("```")) {
      const code = part.replace(/^```[^\n]*\n?/, "").replace(/```$/, "");
      root.append(el("pre", {}, el("code", { textContent: code })));
      return;
    }
    let list = null;
    for (const block of part.split(/\n+/)) {
      if (!block.trim()) continue;
      const item = block.match(/^\s*([-*•]|\d+[.)])\s+(.*)/);
      if (item) {
        const tag = /\d/.test(item[1]) ? "ol" : "ul";
        if (list?.localName !== tag) root.append((list = el(tag)));
        list.append(el("li", {}, ...inline(item[2], openSource, sourceCount)));
      } else {
        list = null;
        const heading = block.match(/^#{1,6}\s+(.*)/);
        const nodes = inline(heading ? heading[1] : block, openSource, sourceCount);
        root.append(el("p", {}, ...(heading ? [el("strong", {}, ...nodes)] : nodes)));
      }
    }
  });
  return root;
}

function inline(text, openSource, sourceCount) {
  return text.split(/(`[^`]+`|\*\*[^*]+\*\*|\[\d+\])/).filter(Boolean).map((token) => {
    if (/^`.+`$/.test(token)) return el("code", { textContent: token.slice(1, -1) });
    if (/^\*\*.+\*\*$/.test(token)) return el("strong", { textContent: token.slice(2, -2) });
    const cite = token.match(/^\[(\d+)\]$/);
    if (cite && cite[1] >= 1 && cite[1] <= sourceCount) {
      return el("button", {
        className: "cite", type: "button", textContent: token,
        title: `Show source ${cite[1]}`, onclick: () => openSource(cite[1] - 1),
      });
    }
    return token;
  });
}

function addTurn(question) {
  document.querySelector(".welcome")?.remove();
  const body = el("div", { className: "body", textContent: "Searching…" });
  const sourceList = el("div", { className: "sources", hidden: true });
  const meta = el("div", { className: "meta" });
  const turn = el("article", {}, el("div", { className: "question", textContent: question }),
    body, sourceList, meta);
  $("messages").append(turn);
  turn.scrollIntoView({ block: "end" });

  let current = body;
  let sources = [];
  const swap = (node) => { current.replaceWith(node); current = node; };
  const openSource = (i) => {
    const details = sourceList.children[i];
    details.open = true;
    details.scrollIntoView({ block: "center", behavior: "smooth" });
  };
  return {
    setSources(found) {
      sources = found;
      sourceList.hidden = !found.length;
      sourceList.replaceChildren(...found.map((s, i) => {
        const where = [s.source, s.page && `page ${s.page}`, s.heading].filter(Boolean).join(", ");
        const label = `[${i + 1}] ${where}${s.ocr ? " (read with OCR)" : ""}`;
        const details = el("details", {}, el("summary", { textContent: label }),
          el("blockquote", { textContent: s.text }));
        if (s.page && !s.source.toLowerCase().endsWith(".pptx")) details.append(previewButton(s));
        return details;
      }));
    },
    status(text) { swap(el("div", { className: "body", textContent: text })); },
    setText(text) { swap(renderMarkdown(text, openSource, sources.length)); },
    fail(message) {
      meta.replaceChildren(el("span", { className: "error", textContent: message }));
      if (/^(Searching|Reading)…$/.test(current.textContent)) current.textContent = "";
    },
    finish({ turnId, totalMs, retrievalMs, feedback = 0 }) {
      const timing = `${(totalMs / 1000).toFixed(1)} s, search ${Math.round(retrievalMs)} ms`;
      const buttons = [["Helpful", 1], ["Not helpful", -1]].map(([label, value]) => {
        const button = el("button", { type: "button", textContent: label });
        button.ariaPressed = String(feedback === value);
        button.onclick = async () => {
          const next = button.ariaPressed === "true" ? 0 : value;
          try {
            await api(`/api/turns/${turnId}/feedback`, {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ value: next }),
            });
          } catch (error) { return alert(error.message); }
          buttons.forEach((b) => { b.ariaPressed = String(b === button && next !== 0); });
          loadStats();
        };
        return button;
      });
      meta.replaceChildren(timing, ...buttons);
    },
  };
}

function previewButton(source) {
  const button = el("button", { type: "button", textContent: "Show original page" });
  button.onclick = () => {
    const query = new URLSearchParams({ document: source.source, page: source.page });
    const image = el("img", { src: `/api/page?${query}`, alt: `${source.source}, page ${source.page}` });
    image.onerror = () => image.replaceWith(el("p", { className: "error", textContent: "The original is no longer available." }));
    button.replaceWith(image);
  };
  return button;
}

function showWelcome() {
  $("messages").replaceChildren(el("div", { className: "welcome" },
    el("h2", { textContent: "Ask your documentation" }),
    el("p", { textContent: "Answers come only from the files on the left, with the exact page or section cited." })));
}

// ---------- chat ----------

async function ask(question) {
  const documents = excluded.size ? documentNames.filter((name) => !excluded.has(name)) : null;
  const turn = addTurn(question);
  controller = new AbortController();
  const { signal } = controller;
  $("send").textContent = "Stop";
  let answer = "";
  let finished = false;
  try {
    const response = await fetch("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal,
      body: JSON.stringify({ question, conversation_id: conversationId, documents }),
    });
    if (!response.ok) throw new Error(`Request failed (${response.status})`);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += value;
      const events = buffer.split("\n\n");
      buffer = events.pop();
      for (const raw of events) {
        const event = JSON.parse(raw.slice(6));
        if (event.type === "sources") { turn.setSources(event.sources); turn.status("Reading…"); }
        if (event.type === "token") { answer += event.text; turn.setText(answer); }
        if (event.type === "error") throw new Error(event.message);
        if (event.type === "done") {
          finished = true;
          conversationId = event.conversation_id;
          updateExport();
          turn.finish({ turnId: event.turn_id, totalMs: event.total_ms, retrievalMs: event.retrieval_ms });
        }
      }
    }
    if (!finished) throw new Error("The connection closed before the answer finished.");
  } catch (error) {
    if (signal.reason !== "switched") {
      turn.fail(signal.aborted ? "Stopped. This answer was not saved." : error.message);
    }
  } finally {
    if (controller?.signal === signal) { controller = null; $("send").textContent = "Ask"; }
    loadConversations();
    loadStats();
  }
}

function updateExport() {
  $("export").hidden = !conversationId;
  $("export").href = `/api/conversations/${conversationId}/export`;
}

function switchTo(id) {
  controller?.abort("switched");
  controller = null;
  $("send").textContent = "Ask";
  conversationId = id;
  updateExport();
  document.body.classList.remove("show-menu");
}

async function openConversation(id) {
  switchTo(id);
  const turns = await api(`/api/conversations/${id}`);
  if (conversationId !== id) return;
  $("messages").replaceChildren();
  for (const t of turns) {
    const turn = addTurn(t.question);
    turn.setSources(t.sources);
    turn.setText(t.answer);
    turn.finish({ turnId: t.id, totalMs: t.total_ms, retrievalMs: t.retrieval_ms, feedback: t.feedback });
  }
  loadConversations();
}

// ---------- sidebar ----------

const removeButton = (name, onclick) =>
  el("button", { className: "remove", textContent: "×", title: `Remove ${name}`, ariaLabel: `Remove ${name}`, onclick });

async function loadDocuments() {
  const documents = await api("/api/documents");
  documentNames = documents.map((d) => d.name);
  for (const name of excluded) if (!documentNames.includes(name)) excluded.delete(name);
  $("documents").replaceChildren(...documents.map((d) => {
    const box = el("input", { type: "checkbox", checked: !excluded.has(d.name) });
    box.onchange = () => (box.checked ? excluded.delete(d.name) : excluded.add(d.name));
    const title = `${d.name} (${d.chunks} chunks${d.ocr ? ", partly read with OCR" : ""})`;
    const row = el("li", {}, el("label", { title }, box, d.name));
    if (!readOnly) row.append(removeButton(d.name, async () => {
      if (!confirm(`Remove ${d.name} from the index?`)) return;
      await api(`/api/documents/${encodeURIComponent(d.name)}`, { method: "DELETE" });
      loadDocuments();
      loadStats();
    }));
    return row;
  }));
}

async function loadConversations() {
  const conversations = await api("/api/conversations");
  $("conversations").replaceChildren(...conversations.map((c) => {
    const row = el("li", {}, el("button", {
      textContent: c.title, title: c.title, className: c.id === conversationId ? "current" : "",
      onclick: () => openConversation(c.id),
    }));
    if (!readOnly) row.append(removeButton(c.title, async () => {
      if (!confirm(`Delete "${c.title}"?`)) return;
      await api(`/api/conversations/${c.id}`, { method: "DELETE" });
      if (c.id === conversationId) { switchTo(null); showWelcome(); }
      loadConversations();
      loadStats();
    }));
    return row;
  }));
}

async function loadStats() {
  const s = await api("/api/stats");
  $("stats").textContent = `${s.documents} documents, ${s.chunks} chunks. ${s.answered} of ${s.questions} questions answered.`;
}

let wasIndexing = false;
let uploading = false;

async function loadHealth() {
  const health = await api("/health");
  readOnly = health.read_only;
  $("upload").hidden = readOnly;
  $("health").textContent = health.llm_error ?? `Running locally on ${health.llm_model}`;
  $("health").className = health.llm_error ? "error" : "";
  if (health.indexing) {
    const { name, done, total } = health.indexing;
    const pages = total ? `, reading page images ${done} of ${total}` : "";
    $("upload-status").textContent = `Indexing ${name}${pages}…`;
    wasIndexing = true;
    setTimeout(loadHealth, 1500);
  } else if (wasIndexing) {
    wasIndexing = false;
    if (!uploading) $("upload-status").textContent = "Indexing finished";
    // The next file may start a moment later.
    if (!uploading) setTimeout(loadHealth, 1500);
    loadDocuments();
    loadStats();
  }
}

async function uploadFiles(files) {
  const messages = [];
  uploading = true;
  for (const file of files) {
    $("upload-status").textContent = `Indexing ${file.name}…`;
    const body = new FormData();
    body.append("file", file);
    setTimeout(() => { if (uploading && !wasIndexing) loadHealth(); }, 1000);
    try {
      const result = await api("/api/documents", { method: "POST", body });
      messages.push(`${result.name}: ${result.status}`);
    } catch (error) { messages.push(`${file.name}: ${error.message}`); }
  }
  uploading = false;
  wasIndexing = false;
  $("upload-status").textContent = messages.join(". ");
  loadDocuments();
  loadStats();
}

// ---------- events ----------

$("ask").onsubmit = (event) => {
  event.preventDefault();
  if (controller) return controller.abort("stopped");
  const question = $("question").value.trim();
  if (!question) return;
  $("question").value = "";
  $("question").style.height = "";
  ask(question);
};
$("question").onkeydown = (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!controller) $("ask").requestSubmit();
  }
};
$("question").oninput = ({ target }) => {
  target.style.height = "";
  target.style.height = `${target.scrollHeight + 2}px`;
};
$("new-chat").onclick = () => { switchTo(null); showWelcome(); loadConversations(); $("question").focus(); };
$("menu").onclick = () => document.body.classList.toggle("show-menu");
$("files").onchange = async ({ target }) => { await uploadFiles([...target.files]); target.value = ""; };
$("upload").onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("files").click(); } };
$("upload").ondragover = (e) => { e.preventDefault(); $("upload").classList.add("over"); };
$("upload").ondragleave = () => $("upload").classList.remove("over");
$("upload").ondrop = (e) => {
  e.preventDefault();
  $("upload").classList.remove("over");
  uploadFiles([...e.dataTransfer.files]);
};

showWelcome();
await loadHealth();
await Promise.all([loadDocuments(), loadConversations(), loadStats()]);
