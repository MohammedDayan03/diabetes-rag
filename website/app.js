/* ============================================================
   CareQuery front-end
   ------------------------------------------------------------
   Set API_ENDPOINT to "/api/ask" once the backend from
   fun_web/server.py (or any equivalent) is running, and the
   page will call it instead of the built-in mock responder.
   ============================================================ */

const API_ENDPOINT = "/api/ask";   // set to null to run against the built-in mock
const HEALTH_ENDPOINT = API_ENDPOINT ? "/api/health" : null;
const MAX_CHARS = 600;

/* ── elements ─────────────────────────────────────────────── */

const chat      = document.getElementById("chat");
const messages  = document.getElementById("messages");
const welcome   = document.getElementById("welcome");
const composer  = document.getElementById("composer");
const input     = document.getElementById("input");
const sendBtn   = document.getElementById("send");
const counter   = document.getElementById("counter");
const newChat   = document.getElementById("newChat");
const sidebar   = document.getElementById("sidebar");
const scrim     = document.getElementById("scrim");
const modelSelect = document.getElementById("modelSelect");
const modelHint   = document.getElementById("modelHint");
const modelPicker = document.getElementById("modelPicker");

let busy = false;
let lastQuestion = "";
let selectedModel = "";   // "" = backend default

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
      "patient's comorbidities — heart failure, chronic kidney disease and " +
      "atherosclerotic cardiovascular disease each point toward a different class.\n" +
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
    match: /hba1c|glycated haemoglobin|glycated hemoglobin|target/i,
    answer:
      "**HbA1c should be measured roughly every three months** while therapy is being " +
      "adjusted, and every six months once the patient is stable at target.\n\n" +
      "- Most guidelines set a general target of **below 7% (53 mmol/mol)** for many " +
      "adults, individualised upward for older patients or those prone to hypoglycaemia, " +
      "and downward for young patients with a short duration of disease.\n" +
      "- A result above target prompts review of adherence, diet, activity and the " +
      "current regimen before intensification.\n" +
      "- HbA1c does not replace self-monitoring of blood glucose in patients on " +
      "insulin, and it can be unreliable in haemoglobinopathies, anaemia and pregnancy.",
    sources: [
      { source: "ICMR_GuidelinesType2diabetes2018_0.pdf", page: 51,
        snippet: "Glycaemic control should be assessed with HbA1c every three months until the target is reached, and every six months thereafter in stable patients." },
      { source: "Diabetes Care Booklet.pdf", page: 7,
        snippet: "An HbA1c below 7% is the usual goal for most adults; your clinician may set a different target depending on age, duration of diabetes and hypoglycaemia risk." }
    ]
  },
  {
    match: /hypoglyc|hypoglyca|low blood sugar/i,
    answer:
      "Hypoglycaemia is generally defined as a glucose reading **below 70 mg/dL " +
      "(3.9 mmol/L)**, with neuroglycopenic symptoms appearing below 54 mg/dL.\n\n" +
      "- **Early warning signs:** sweating, trembling, palpitations, hunger, " +
      "anxiety, pallor.\n" +
      "- **Neuroglycopenic signs:** confusion, blurred vision, drowsiness, slurred " +
      "speech, seizure or loss of consciousness.\n" +
      "- **Treatment — the 15/15 rule:** take 15 g of fast-acting carbohydrate " +
      "(glucose tablets, fruit juice, sugar), wait 15 minutes, re-check, and repeat " +
      "if still low. Follow with a longer-acting snack if the next meal is not due.\n" +
      "- Severe episodes requiring third-party help are an emergency: use glucagon " +
      "and seek medical attention, then review the regimen that caused it.",
    sources: [
      { source: "T1DSelfCareManual.pdf", page: 34,
        snippet: "Recognise the early signs — shakiness, sweating, hunger, palpitations. Treat a low with 15 grams of fast-acting carbohydrate, wait 15 minutes and re-check." },
      { source: "DiabetesEducation.pdf", page: 22,
        snippet: "Hypoglycaemia is blood glucose below 70 mg/dL. Neuroglycopenic symptoms occur as glucose falls further and may progress to confusion, seizure or coma." }
    ]
  },
  {
    match: /diet|nutrition|exercise|physical activity|lifestyle|pyramid/i,
    answer:
      "**Diet and physical activity are the foundation of management** and continue " +
      "at every stage of treatment.\n\n" +
      "- **Eating pattern:** a balanced, portion-controlled diet rich in fibre — " +
      "whole grains, vegetables, legumes and pulses — with limited refined " +
      "carbohydrates, added sugars, salt and saturated fat. Carbohydrate amount and " +
      "distribution should be consistent across meals.\n" +
      "- **Activity:** at least **150 minutes per week** of moderate-intensity " +
      "aerobic activity spread over at least three days, with no more than two " +
      "consecutive days without activity, plus resistance training twice a week.\n" +
      "- **Weight:** a sustained loss of 5–10% of body weight improves glycaemic " +
      "control and cardiovascular risk factors.\n" +
      "- Reduce prolonged sitting by breaking up sitting time every 30 minutes, and " +
      "check glucose before and after exercise if you are on insulin or a " +
      "sulfonylurea.",
    sources: [
      { source: "Living-Well-eith-Type-2-with-updated-Pyramid-June-2017.pdf", page: 12,
        snippet: "The diabetes plate and food pyramid emphasise non-starchy vegetables, whole grains and lean protein while limiting added sugars and refined starches." },
      { source: "ICMR_GuidelinesType2diabetes2018_0.pdf", page: 29,
        snippet: "Adults with type 2 diabetes should perform at least 150 minutes per week of moderate-intensity aerobic activity, spread over at least three days, with no more than two consecutive days without activity." }
    ]
  },
  {
    match: /kidney|renal|contraindicat|hold|stop|withhold/i,
    answer:
      "**Metformin should be reviewed or withheld** in the following situations:\n\n" +
      "- **Renal impairment** — eGFR below 30 mL/min/1.73m² is a contraindication; " +
      "between 30 and 45 the dose is reduced and the drug used with caution. Renal " +
      "function should be checked before starting and at least annually afterwards.\n" +
      "- **Acute illness** with dehydration, sepsis, or hypoxic states — stop " +
      "temporarily and restart when the patient is stable.\n" +
      "- **Before contrast-enhanced imaging** or major surgery, metformin is paused " +
      "because of the small risk of lactic acidosis.\n" +
      "- **Severe hepatic impairment** and conditions predisposing to lactic " +
      "acidosis are also reasons to avoid it.\n\n" +
      "Gastrointestinal intolerance is common at initiation; slow titration or a " +
      "modified-release formulation usually resolves it.",
    sources: [
      { source: "ICMR_GuidelinesType2diabetes2018_0.pdf", page: 45,
        snippet: "Metformin is contraindicated when eGFR is below 30 mL/min/1.73m² and should be used with dose reduction at eGFR 30–45. Withhold during acute illness, iodinated contrast exposure and hypoxic states." },
      { source: "BTN_D1_Diabetes Management guidelines.pdf", page: 21,
        snippet: "Review renal function before initiating metformin and at least annually; temporarily discontinue in patients with acute kidney injury or dehydration." }
    ]
  }
];

const MOCK_FALLBACK = {
  answer:
    "I could not find enough in the indexed guidelines to answer that confidently, so I " +
    "would rather not guess.\n\n" +
    "Try rephrasing with more specific terminology — for example naming a drug class, " +
    "a complication, or a measurement such as HbA1c, blood pressure or eGFR. In demo " +
    "mode only a handful of topics are mocked; connect the backend for the full " +
    "knowledge base.",
  sources: []
};

function mockRespond(question) {
  const hit = MOCK.find((m) => m.match.test(question)) || MOCK_FALLBACK;
  const delay = 550 + Math.random() * 500;
  return new Promise((resolve) => setTimeout(() => resolve(hit), delay));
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
  const blocks = safe.split(/\n{2,}/);
  return blocks.map((block) => {
    const lines = block.split("\n");
    if (lines.every((l) => /^[-•]\s+/.test(l.trim()))) {
      const items = lines.map((l) => `<li>${inline(l.trim().replace(/^[-•]\s+/, ""))}</li>`).join("");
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

/* Auto-scroll only while the reader is already at the bottom. Once you scroll
   up to read, the page never yanks itself back down. */
let following = true;

function atBottom() {
  return chat.scrollHeight - chat.scrollTop - chat.clientHeight < 160;
}

function scrollDown(force = false) {
  if (!force && !following) return;
  chat.scrollTop = chat.scrollHeight;
}

chat.addEventListener("scroll", () => {
  if (atBottom()) following = true;
});

["wheel", "touchmove"].forEach((evt) =>
  chat.addEventListener(evt, () => {
    if (!atBottom()) following = false;
  }, { passive: true })
);

/* ── message rendering ────────────────────────────────────── */

function addUserMessage(text) {
  const node = el("div", "msg user");
  node.innerHTML = `
    <div class="avatar" aria-hidden="true">You</div>
    <div class="body">
      <p class="who">You</p>
      <div class="bubble">${escapeHtml(text).replace(/\n/g, "<br>")}</div>
    </div>`;
  messages.appendChild(node);
  scrollDown(true);
  return node;
}

function addBotShell() {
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

function fillBotMessage(node, data, elapsed) {
  const body = node.querySelector(".body");
  const sources = data.sources || [];
  body.innerHTML = `
    <p class="who">CareQuery</p>
    <div class="bubble">${renderRich(data.answer)}</div>
    <div class="meta-line">
      <span>${elapsed != null ? elapsed.toFixed(1) + "s" : ""}</span>
      <span>·</span>
      <span>${sources.length} source${sources.length === 1 ? "" : "s"}</span>
      <span>·</span>
      <span>${escapeHtml(data.model || "gemma4")}</span>
    </div>
    ${sourceMarkup(sources)}`;
  scrollDown();
}

function addErrorMessage(text, onRetry) {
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
  node.querySelector(".retry").addEventListener("click", onRetry);
  messages.appendChild(node);
  scrollDown(true);
}

/* ── asking ───────────────────────────────────────────────── */

async function ask(question) {
  if (busy) return;
  busy = true;
  lastQuestion = question;
  setBusyUI(true);

  welcome.hidden = true;
  addUserMessage(question);
  const shell = addBotShell();

  try {
    let data, elapsed;

    if (API_ENDPOINT) {
      const started = performance.now();
      const res = await fetch(API_ENDPOINT, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, model: selectedModel || undefined })
      });
      const payload = await res.json().catch(() => ({}));
      elapsed = (performance.now() - started) / 1000;

      if (!res.ok || !payload.ok) {
        throw new Error(payload.error || `Request failed (${res.status}).`);
      }
      data = { answer: payload.answer, sources: payload.sources, model: payload.model };
    } else {
      const started = performance.now();
      data = await mockRespond(question);
      elapsed = (performance.now() - started) / 1000;
    }

    if (!data.answer || !data.answer.trim()) {
      throw new Error("The model returned an empty answer.");
    }

    fillBotMessage(shell, data, elapsed);
  } catch (err) {
    shell.remove();
    addErrorMessage(err.message || "Something went wrong.", () => {
      const retry = document.querySelector(".msg.error");
      if (retry) retry.remove();
      ask(lastQuestion);
    });
  } finally {
    busy = false;
    setBusyUI(false);
    input.focus();
  }
}

function setBusyUI(state) {
  sendBtn.disabled = state || !input.value.trim();
  input.disabled = state;
}

/* ── composer behaviour ───────────────────────────────────── */

function autosize() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 160) + "px";
}

input.addEventListener("input", () => {
  autosize();
  counter.textContent = `${input.value.length} / ${MAX_CHARS}`;
  sendBtn.disabled = busy || !input.value.trim();
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!sendBtn.disabled) composer.requestSubmit();
  }
});

composer.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = input.value.trim();
  if (!q || busy) return;
  input.value = "";
  autosize();
  counter.textContent = `0 / ${MAX_CHARS}`;
  ask(q);
});

/* ── suggestions & cards ──────────────────────────────────── */

function pick(text) {
  input.value = text;
  autosize();
  counter.textContent = `${text.length} / ${MAX_CHARS}`;
  sendBtn.disabled = busy;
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
  if (busy) return;
  messages.innerHTML = "";
  welcome.hidden = false;
  input.value = "";
  autosize();
  counter.textContent = `0 / ${MAX_CHARS}`;
  sendBtn.disabled = true;
  chat.scrollTop = 0;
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

/* ── backend status ───────────────────────────────────────── */

const statusDot  = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const modelPill  = document.getElementById("modelPill");
const dbPill     = document.getElementById("dbPill");

function setStatus(kind, text) {
  statusDot.className = `dot ${kind}`;
  statusText.textContent = text;
}

function formatBytes(n) {
  if (typeof n !== "number") return "";
  const gb = n / 1024 ** 3;
  return gb >= 1 ? `${gb.toFixed(1)} GB` : `${Math.round(n / 1024 ** 2)} MB`;
}

/** Fill the sidebar dropdown with the models installed in Ollama. */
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

    // Prefer the saved choice, then the last used one, then the backend default.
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

    if (!data.ollama) {
      setStatus("off", "Ollama is not running");
    } else if (!data.database_present) {
      setStatus("warn", "Vector database missing");
    } else {
      setStatus("ok", `Ready · ${selectedModel || data.model || "model loaded"}`);
    }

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

autosize();
checkHealth();
input.focus();
