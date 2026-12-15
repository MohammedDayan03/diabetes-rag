/* ============================================================
   CareQuery front-end
   ------------------------------------------------------------
   API_ENDPOINT = "/api/ask"  -> talk to server.py (streaming)
   API_ENDPOINT = null        -> built-in mock, no backend
   ============================================================ */

const API_ENDPOINT = "/api/ask";
const STREAM_ENDPOINT = API_ENDPOINT ? `${API_ENDPOINT}/stream` : null;
const HEALTH_ENDPOINT = API_ENDPOINT ? "/api/health" : null;
const MAX_CHARS = 600;
const STORE_KEY = "carequery.conversation";
const HISTORY_TURNS = 6;          // previous messages sent with each question

const SEND_ICON = `<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
  <path d="M4 12h14M13 6l6 6-6 6" fill="none" stroke="currentColor"
        stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const STOP_ICON = `<svg viewBox="0 0 24 24" width="13" height="13" aria-hidden="true">
  <rect x="5" y="5" width="14" height="14" rx="2.5" fill="currentColor"/></svg>`;

/* ── elements ─────────────────────────────────────────────── */

const chat        = document.getElementById("chat");
const messages    = document.getElementById("messages");
const welcome     = document.getElementById("welcome");
const composer    = document.getElementById("composer");
const input       = document.getElementById("input");
const sendBtn     = document.getElementById("send");
const counter     = document.getElementById("counter");
const newChat     = document.getElementById("newChat");
const sidebar     = document.getElementById("sidebar");
const scrim       = document.getElementById("scrim");
const modelSelect = document.getElementById("modelSelect");
const modelHint   = document.getElementById("modelHint");
const modelPicker = document.getElementById("modelPicker");
const patientSelect = document.getElementById("patientSelect");
const patientHint   = document.getElementById("patientHint");
const patientCard   = document.getElementById("patientCard");
const patientId     = document.getElementById("patientId");
const patientSub    = document.getElementById("patientSub");
const patientGroups = document.getElementById("patientGroups");
const patientClear  = document.getElementById("patientClear");
const patientPill   = document.getElementById("patientPill");

/* ── state ────────────────────────────────────────────────── */

let conversation = loadConversation();   // [{id, role, ...}]
let busy = false;
let controller = null;                   // AbortController for the live stream
let following = true;                    // auto-scroll stickiness
let selectedModel = "";                  // "" = backend default
let selectedPatient = "";                // "" = no patient context
let lastQuestion = "";

const FIELD_LABELS = {
  age: "Age group", gender: "Gender", race: "Race", weight: "Weight",
  diag_1: "Primary diagnosis", diag_2: "Secondary diagnosis",
  diag_3: "Tertiary diagnosis", number_diagnoses: "Diagnosis count",
  A1Cresult: "A1C result", max_glu_serum: "Max glucose",
  time_in_hospital: "Days in hospital", num_lab_procedures: "Lab procedures",
  num_procedures: "Procedures", number_outpatient: "Outpatient visits",
  number_emergency: "Emergency visits", number_inpatient: "Inpatient visits",
  num_medications: "Medication count", change: "Medication change",
  diabetesMed: "Diabetes medication",
};
const FIELD_GROUPS_LABELS = {
  demographics: "Demographics",
  diagnoses: "Diagnoses",
  medications: "Medications",
  lab_result_categories: "Lab categories",
  utilization: "Utilization",
};
const STATUS_LABELS = {
  recorded: "", explicit_negative: "no", unknown: "?",
  missing: "not recorded",
};

const uid = () => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

function loadConversation() {
  try {
    const raw = JSON.parse(localStorage.getItem(STORE_KEY) || "[]");
    return Array.isArray(raw) ? raw.filter((e) => e && e.role) : [];
  } catch {
    return [];
  }
}

function saveConversation() {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(conversation.slice(-40)));
  } catch { /* storage full — not fatal */ }
}

/* ── mock knowledge base (demo mode) ──────────────────────── */

const MOCK = [
  {
    match: /first[- ]line|metformin|initial treatment|start treatment/i,
    answer:
      "**Metformin is the usual first-line pharmacotherapy** for type 2 diabetes, " +
      "started alongside lifestyle modification at the time of diagnosis.\n\n" +
      "- It lowers HbA1c reliably, does not cause hypoglycaemia when used on its own, " +
      "is inexpensive, and has long-term safety data.\n" +
      "- If metformin is contraindicated (for example impaired renal function) or not " +
      "tolerated, the guidelines allow choosing an alternative agent according to the " +
      "patient's comorbidities.\n" +
      "- Metformin is then continued, or escalated to combination therapy, when " +
      "glycaemic targets are not reached after an adequate trial.",
    sources: [
      { source: "ICMR_GuidelinesType2diabetes2018_0.pdf", page: 42,
        snippet: "Metformin remains the first-line drug therapy for type 2 diabetes mellitus and should be initiated at diagnosis along with lifestyle interventions, subject to contraindications." },
      { source: "BTN_D1_Diabetes Management guidelines.pdf", page: 18,
        snippet: "First-line therapy consists of lifestyle measures plus metformin; add a second agent when target HbA1c is not achieved after three months." }
    ]
  },
  {
    match: /hba1c|glycated|target/i,
    answer:
      "**HbA1c should be measured roughly every three months** while therapy is being " +
      "adjusted, and every six months once the patient is stable at target.\n\n" +
      "- Most guidelines set a general target of **below 7% (53 mmol/mol)** for many " +
      "adults, individualised upward for older patients or those prone to hypoglycaemia.\n" +
      "- A result above target prompts review of adherence, diet, activity and the " +
      "current regimen before intensification.",
    sources: [
      { source: "ICMR_GuidelinesType2diabetes2018_0.pdf", page: 51,
        snippet: "Glycaemic control should be assessed with HbA1c every three months until the target is reached, and every six months thereafter in stable patients." }
    ]
  },
  {
    match: /hypoglyc|hypoglyca|low blood sugar/i,
    answer:
      "Hypoglycaemia is generally defined as a glucose reading **below 70 mg/dL " +
      "(3.9 mmol/L)**.\n\n" +
      "- **Early warning signs:** sweating, trembling, palpitations, hunger, anxiety.\n" +
      "- **Neuroglycopenic signs:** confusion, blurred vision, drowsiness, slurred speech.\n" +
      "- **Treatment — the 15/15 rule:** take 15 g of fast-acting carbohydrate, wait " +
      "15 minutes, re-check, and repeat if still low.",
    sources: [
      { source: "T1DSelfCareManual.pdf", page: 34,
        snippet: "Recognise the early signs — shakiness, sweating, hunger, palpitations. Treat a low with 15 grams of fast-acting carbohydrate, wait 15 minutes and re-check." }
    ]
  }
];

const MOCK_FALLBACK = {
  answer:
    "I could not find enough in the indexed guidelines to answer that confidently, so I " +
    "would rather not guess.\n\nTry rephrasing with more specific terminology.",
  sources: []
};

function mockRespond(question) {
  const hit = MOCK.find((m) => m.match.test(question)) || MOCK_FALLBACK;
  return new Promise((resolve) =>
    setTimeout(() => resolve(hit), 550 + Math.random() * 500)
  );
}

/* ── DOM helpers ──────────────────────────────────────────── */

function el(tag, className, html) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (html != null) node.innerHTML = html;
  return node;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

/** Minimal, safe markdown: **bold**, *italic*, line breaks, bullet lists. */
function renderRich(text) {
  const safe = escapeHtml(text);
  return safe.split(/\n{2,}/).map((block) => {
    const lines = block.split("\n");
    if (lines.length && lines.every((l) => /^[-•]\s+/.test(l.trim()))) {
      const items = lines
        .map((l) => `<li>${inline(l.trim().replace(/^[-•]\s+/, ""))}</li>`)
        .join("");
      return `<ul>${items}</ul>`;
    }
    return `<p>${lines.map(inline).join("<br>")}</p>`;
  }).join("");
}

function inline(str) {
  return str
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
}

/* ── scrolling: follow only when already at the bottom ────── */

function atBottom() {
  return chat.scrollHeight - chat.scrollTop - chat.clientHeight < 160;
}

function scrollDown(force = false) {
  if (!force && !following) return;
  chat.scrollTop = chat.scrollHeight;
}

chat.addEventListener("scroll", () => { if (atBottom()) following = true; });
["wheel", "touchmove"].forEach((evt) =>
  chat.addEventListener(evt, () => { if (!atBottom()) following = false; }, { passive: true })
);

/* ── message nodes ────────────────────────────────────────── */

function sourceMarkup(sources) {
  if (!sources || !sources.length) return "";
  const items = sources.map((s) => `
    <div class="source">
      <div class="source-head">
        <span class="source-name">${escapeHtml(s.source || "document.pdf")}</span>
        ${s.page ? `<span class="source-page">p. ${escapeHtml(s.page)}</span>` : ""}
      </div>
      ${s.snippet ? `<p class="source-text">${escapeHtml(s.snippet)}</p>` : ""}
    </div>`).join("");

  return `
    <details class="sources">
      <summary>${sources.length} source${sources.length > 1 ? "s" : ""}</summary>
      <div class="source-list">${items}</div>
    </details>`;
}

function controlsMarkup(entry) {
  const up = entry.vote === "up" ? " active-up" : "";
  const down = entry.vote === "down" ? " active-down" : "";
  const last = conversation[conversation.length - 1] === entry;
  return `
    <div class="controls">
      <button class="ctrl" data-act="copy" type="button">Copy</button>
      ${last ? `<button class="ctrl" data-act="regen" type="button">↻ Regenerate</button>` : ""}
      <button class="ctrl${up}" data-act="up" type="button">👍 Helpful</button>
      <button class="ctrl${down}" data-act="down" type="button">👎 Not helpful</button>
    </div>`;
}

function buildUserNode(entry) {
  const node = el("div", "msg user");
  node.dataset.id = entry.id;
  node.innerHTML = `
    <div class="avatar" aria-hidden="true">You</div>
    <div class="body">
      <p class="who">You</p>
      <div class="bubble">${escapeHtml(entry.text).replace(/\n/g, "<br>")}</div>
    </div>`;
  return node;
}

function buildAssistantNode(entry) {
  const node = el("div", "msg bot");
  node.dataset.id = entry.id;
  const sources = entry.sources || [];
  const bits = [];
  if (entry.elapsed != null) bits.push(`${entry.elapsed}s`);
  if (entry.stopped) bits.push("stopped");
  bits.push(`${sources.length} source${sources.length === 1 ? "" : "s"}`);
  if (entry.model) bits.push(entry.model);

  node.innerHTML = `
    <div class="avatar" aria-hidden="true">✚</div>
    <div class="body">
      <p class="who">CareQuery</p>
      <div class="bubble">${renderRich(entry.answer)}</div>
      <div class="meta-line">
        ${bits.map((b) => `<span>${escapeHtml(String(b))}</span>`).join('<span>·</span>')}
      </div>
      ${sourceMarkup(sources)}
      ${controlsMarkup(entry)}
    </div>`;
  return node;
}

function appendShell() {
  const node = el("div", "msg bot");
  node.innerHTML = `
    <div class="avatar" aria-hidden="true">✚</div>
    <div class="body">
      <p class="who">CareQuery</p>
      <div class="bubble thinking">
        <span class="dots"><i></i><i></i><i></i></span>
        <span class="thinking-label">Searching the knowledge base…</span>
      </div>
    </div>`;
  messages.appendChild(node);
  scrollDown(true);
  return node;
}

function appendError(text, question) {
  const node = el("div", "msg error");
  node.innerHTML = `
    <div class="avatar" aria-hidden="true" style="background:#fed7aa;color:#9a3412">!</div>
    <div class="body">
      <p class="who">Error</p>
      <div class="bubble">
        <p>${escapeHtml(text)}</p>
        <button class="retry" type="button">Try again</button>
      </div>
    </div>`;
  node.querySelector(".retry").addEventListener("click", () => {
    node.remove();
    runAnswer(question);
  });
  messages.appendChild(node);
  scrollDown(true);
}

function renderMessages() {
  messages.innerHTML = "";
  welcome.hidden = conversation.length > 0;
  for (const entry of conversation) {
    messages.appendChild(
      entry.role === "user" ? buildUserNode(entry) : buildAssistantNode(entry)
    );
  }
}

/* ── answer controls (copy / regenerate / vote) ───────────── */

messages.addEventListener("click", async (e) => {
  const btn = e.target.closest(".ctrl");
  if (!btn || busy) return;

  const node = btn.closest(".msg");
  const entry = conversation.find((x) => x.id === node?.dataset.id);
  if (!entry) return;

  const act = btn.dataset.act;

  if (act === "copy") {
    try {
      await navigator.clipboard.writeText(entry.answer);
      const old = btn.textContent;
      btn.textContent = "Copied ✓";
      btn.classList.add("ok");
      setTimeout(() => { btn.textContent = old; btn.classList.remove("ok"); }, 1400);
    } catch {
      btn.textContent = "Copy failed";
    }
    return;
  }

  if (act === "up" || act === "down") {
    entry.vote = entry.vote === act ? null : act;
    saveConversation();

    node.querySelectorAll(".ctrl").forEach((b) => {
      if (b.dataset.act === "up") b.classList.toggle("active-up", entry.vote === "up");
      if (b.dataset.act === "down") b.classList.toggle("active-down", entry.vote === "down");
    });

    if (entry.vote) {
      fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          vote: entry.vote,
          model: entry.model,
          question: questionBefore(entry),
          answer: entry.answer
        })
      }).catch(() => {});
    }
    return;
  }

  if (act === "regen") {
    const idx = conversation.indexOf(entry);
    const userEntry = [...conversation.slice(0, idx)].reverse()
      .find((x) => x.role === "user");
    if (!userEntry) return;

    // Keep everything up to and including the question, drop the old answer.
    conversation = conversation.slice(0, idx);
    saveConversation();
    renderMessages();
    runAnswer(userEntry.text);
  }
});

/** The question that produced `entry` (its nearest preceding user message). */
function questionBefore(entry) {
  const idx = conversation.indexOf(entry);
  for (let i = idx - 1; i >= 0; i--) {
    if (conversation[i].role === "user") return conversation[i].text;
  }
  return "";
}

/* ── asking ───────────────────────────────────────────────── */

/** Question text sent as the current turn: everything except the live question. */
function historyFor() {
  return conversation.slice(0, -1).slice(-HISTORY_TURNS).map((e) => ({
    role: e.role,
    content: e.role === "user" ? e.text : e.answer
  }));
}

async function ask(question) {
  if (busy) return;
  const userEntry = { id: uid(), role: "user", text: question };
  conversation.push(userEntry);
  saveConversation();

  welcome.hidden = true;
  const node = buildUserNode(userEntry);
  messages.appendChild(node);
  scrollDown(true);

  await runAnswer(question);
}

async function runAnswer(question) {
  busy = true;
  controller = new AbortController();
  setBusyUI(true);
  lastQuestion = question;

  const shell = appendShell();
  const bubble = shell.querySelector(".bubble");

  let partial = "";
  let sources = [];
  let model = selectedModel || "";
  let elapsed = null;
  let frame = 0;

  const paint = () => {
    frame = 0;
    bubble.classList.remove("thinking");
    bubble.innerHTML = renderRich(partial);
    scrollDown();
  };

  const finish = (stopped) => {
    const entry = {
      id: uid(),
      role: "assistant",
      answer: partial,
      sources,
      model,
      elapsed,
      stopped: !!stopped
    };
    conversation.push(entry);
    saveConversation();
    shell.replaceWith(buildAssistantNode(entry));
    scrollDown();
  };

  try {
    if (!STREAM_ENDPOINT) {
      const data = await mockRespond(question);
      partial = data.answer;
      sources = data.sources;
      model = "mock";
      elapsed = 0.8;
    } else {
      const res = await fetch(STREAM_ENDPOINT, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          model: selectedModel || undefined,
          encounter_id: selectedPatient || undefined,
          history: historyFor()
        }),
        signal: controller.signal
      });

      const type = res.headers.get("content-type") || "";
      if (!res.ok || !type.includes("text/event-stream")) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || `Request failed (${res.status}).`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop();

        for (const part of frames) {
          const line = part.split("\n").find((l) => l.startsWith("data:"));
          if (!line) continue;
          let ev;
          try { ev = JSON.parse(line.slice(5).trim()); } catch { continue; }

          if (ev.type === "sources") {
            sources = ev.sources || [];
          } else if (ev.type === "delta") {
            partial += ev.text || "";
            if (!frame) frame = requestAnimationFrame(paint);
          } else if (ev.type === "done") {
            model = ev.model || model;
            elapsed = ev.elapsed;
          } else if (ev.type === "error") {
            throw new Error(ev.error || "The stream failed.");
          }
        }
      }
    }

    if (!partial.trim()) throw new Error("The model returned an empty answer.");
    finish(false);
  } catch (err) {
    if (err.name === "AbortError") {
      if (partial.trim()) finish(true);
      else shell.remove();
    } else {
      shell.remove();
      appendError(err.message || "Something went wrong.", question);
    }
  } finally {
    busy = false;
    controller = null;
    setBusyUI(false);
  }
}

function stopStream() {
  if (controller) controller.abort();
}

/* ── composer ─────────────────────────────────────────────── */

function setBusyUI(state) {
  sendBtn.classList.toggle("stop", state);
  sendBtn.innerHTML = state ? STOP_ICON : SEND_ICON;
  sendBtn.setAttribute("aria-label", state ? "Stop generating" : "Send question");
  sendBtn.disabled = state ? false : !input.value.trim();
}

function autosize() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 160) + "px";
}

input.addEventListener("input", () => {
  autosize();
  counter.textContent = `${input.value.length} / ${MAX_CHARS}`;
  sendBtn.disabled = busy ? false : !input.value.trim();
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!busy && !sendBtn.disabled) composer.requestSubmit();
  }
});

composer.addEventListener("submit", (e) => {
  e.preventDefault();
  if (busy) { stopStream(); return; }      // the button acts as Stop while busy
  const q = input.value.trim();
  if (!q) return;
  input.value = "";
  autosize();
  counter.textContent = `0 / ${MAX_CHARS}`;
  ask(q);
});

/* ── suggestions, cards, new question ─────────────────────── */

function pick(text) {
  if (busy) return;
  input.value = text;
  autosize();
  counter.textContent = `${text.length} / ${MAX_CHARS}`;
  sendBtn.disabled = false;
  input.focus();
  if (window.innerWidth <= 900) closeSidebar();
}

document.getElementById("suggestions").addEventListener("click", (e) => {
  const btn = e.target.closest(".suggestion");
  if (btn) pick(btn.textContent.trim());
});

document.getElementById("cards").addEventListener("click", (e) => {
  const card = e.target.closest(".card");
  if (card) pick(card.dataset.q);
});

newChat.addEventListener("click", () => {
  if (busy) stopStream();
  conversation = [];
  saveConversation();
  renderMessages();
  input.value = "";
  autosize();
  counter.textContent = `0 / ${MAX_CHARS}`;
  sendBtn.disabled = true;
  chat.scrollTop = 0;
  following = true;
  input.focus();
  if (window.innerWidth <= 900) closeSidebar();
});

/* ── mobile sidebar ───────────────────────────────────────── */

function openSidebar() { sidebar.classList.add("open"); scrim.classList.add("show"); }
function closeSidebar() { sidebar.classList.remove("open"); scrim.classList.remove("show"); }

document.getElementById("sidebarOpen").addEventListener("click", openSidebar);
document.getElementById("sidebarClose").addEventListener("click", closeSidebar);
scrim.addEventListener("click", closeSidebar);
window.addEventListener("keydown", (e) => { if (e.key === "Escape") closeSidebar(); });

/* ── model picker ─────────────────────────────────────────── */

function formatBytes(n) {
  if (typeof n !== "number") return "";
  const gb = n / 1024 ** 3;
  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${Math.round(n / 1024 ** 2)} MB`;
}

async function loadModels() {
  modelSelect.disabled = true;
  modelSelect.innerHTML = '<option value="">Loading models…</option>';

  try {
    const res = await fetch("/api/models", { cache: "no-store" });
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.error || "unavailable");

    const models = data.models || [];
    // Skip embedding-only models (e.g. nomic-embed-text): they cannot answer.
    const chatModels = models.filter((m) => !/embed/i.test(m.name));
    const usable = chatModels.length ? chatModels : models;

    if (!usable.length) {
      modelSelect.innerHTML = '<option value="">No local models</option>';
      modelHint.textContent = "Ollama has no models installed.";
      return;
    }

    const saved = localStorage.getItem("carequery.model");
    const chosen = [saved, selectedModel, data.default].find(
      (m) => m && usable.some((x) => x.name === m)
    ) || usable[0].name;

    selectedModel = chosen;
    modelSelect.innerHTML = "";
    for (const m of usable) {
      const opt = document.createElement("option");
      opt.value = m.name;
      const bits = [m.parameters, formatBytes(m.size)].filter(Boolean).join(" · ");
      opt.textContent = bits ? `${m.name}  —  ${bits}` : m.name;
      modelSelect.appendChild(opt);
    }
    modelSelect.value = chosen;
    modelSelect.disabled = false;
    modelPill.textContent = chosen;
    modelHint.textContent = data.loaded && data.loaded.includes(chosen)
      ? "Loaded and ready."
      : "Loads on your next question.";
  } catch {
    modelSelect.innerHTML = '<option value="">unavailable</option>';
    modelHint.textContent = "Could not list local models.";
  }
}

modelSelect.addEventListener("change", () => {
  selectedModel = modelSelect.value;
  localStorage.setItem("carequery.model", selectedModel);
  modelPill.textContent = selectedModel || "default";
  modelHint.textContent = "Saved — used for your next question.";
});

/* ── patient context panel ─────────────────────────────────── */

function statusChip(field) {
  const info = field.status === "recorded"
    ? { text: escapeHtml(field.value), cls: "" }
    : { text: STATUS_LABELS[field.status] || field.status, cls: " is-blank" };
  return `
    <div class="pfield${info.cls}">
      <span class="pfield-name">${escapeHtml(FIELD_LABELS[field.field] || field.field)}</span>
      <span class="pfield-value">${info.text}</span>
    </div>`;
}

async function loadPatients() {
  patientSelect.disabled = true;
  patientSelect.innerHTML = '<option value="">Loading patients…</option>';
  try {
    const res = await fetch("/api/patients", { cache: "no-store" });
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.error || "unavailable");

    const patients = data.patients || [];
    if (!patients.length) {
      patientSelect.innerHTML = '<option value="">No encounters</option>';
      patientHint.textContent = "No encounters found in diabetic_data.csv.";
      return;
    }

    patientSelect.innerHTML = '<option value="">No patient selected</option>';
    for (const p of patients) {
      const opt = document.createElement("option");
      opt.value = p.encounter_id;
      opt.textContent = p.label;
      patientSelect.appendChild(opt);
    }
    patientSelect.disabled = false;
    patientHint.textContent =
      `${patients.length} adult diabetes encounter${patients.length > 1 ? "s" : ""} available.`;
  } catch {
    patientSelect.innerHTML = '<option value="">unavailable</option>';
    patientHint.textContent = "Could not load the patient list.";
  }
}

async function showPatient(encounterId) {
  if (!encounterId) {
    patientCard.hidden = true;
    patientPill.hidden = true;
    patientSelect.value = "";
    return;
  }
  patientCard.hidden = false;
  patientId.textContent = "Loading…";
  patientSub.textContent = "";
  patientGroups.innerHTML = "";
  patientPill.hidden = false;
  patientPill.textContent = `patient ${encounterId}`;

  try {
    const res = await fetch(`/api/patients/${encodeURIComponent(encounterId)}`, {
      cache: "no-store",
    });
    const data = await res.json();
    if (!res.ok || !data.ok) throw new Error(data.error || "unavailable");

    patientId.textContent = data.label;
    const shown = Object.values(data.groups)
      .flat()
      .filter((f) => f.status === "recorded" || f.status === "explicit_negative");
    patientSub.textContent = `${shown.length} recorded field${shown.length === 1 ? "" : "s"}`;

    patientGroups.innerHTML = Object.entries(data.groups).map(([key, fields]) => {
      const body = fields.map(statusChip).join("");
      return `
        <details class="pgroup" ${key === "diagnoses" ? "open" : ""}>
          <summary>${escapeHtml(FIELD_GROUPS_LABELS[key] || key)}
            <span class="pgroup-count">${fields.length}</span></summary>
          <div class="pgroup-body">${body}</div>
        </details>`;
    }).join("");
  } catch (err) {
    patientId.textContent = "Could not load encounter";
    patientSub.textContent = err.message || "";
  }
}

patientSelect.addEventListener("change", () => {
  selectedPatient = patientSelect.value;
  showPatient(selectedPatient);
});

patientClear.addEventListener("click", () => {
  selectedPatient = "";
  patientSelect.value = "";
  showPatient("");
});

/* ── backend status ───────────────────────────────────────── */

const statusDot  = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const modelPill  = document.getElementById("modelPill");
const dbPill     = document.getElementById("dbPill");

function setStatus(kind, text) {
  statusDot.className = `dot ${kind}`;
  statusText.textContent = text;
}

async function checkHealth() {
  if (!HEALTH_ENDPOINT) {
    setStatus("warn", "Demo mode — mock answers");
    modelPill.textContent = "mock";
    dbPill.textContent = "demo sources";
    modelPicker.hidden = true;
    return;
  }

  setStatus("busy", "Contacting backend…");
  try {
    const res = await fetch(HEALTH_ENDPOINT, { cache: "no-store" });
    const data = await res.json();
    if (data.database) dbPill.textContent = data.database;

    if (!data.ollama) setStatus("off", "Ollama is not running");
    else if (!data.database_present) setStatus("warn", "Vector database missing");
    else setStatus("ok", `Ready · ${selectedModel || data.model || "model loaded"}`);

    await loadModels();
    if (data.ollama && data.database_present) {
      setStatus("ok", `Ready · ${selectedModel || data.model}`);
    }
  } catch {
    setStatus("off", "Backend unreachable");
    modelSelect.innerHTML = '<option value="">unavailable</option>';
    modelHint.textContent = "Could not reach the backend.";
  }
}

/* ── init ─────────────────────────────────────────────────── */

renderMessages();
autosize();
checkHealth();
loadPatients();
input.focus();
