# CareQuery — website front-end

Static chat UI for the diabetes/clinical-guidelines RAG assistant.

```
index.html     markup: sidebar, welcome screen, chat, composer
styles.css     design system (light, teal, responsive)
app.js         chat logic, streaming client, controls, mock responder
server.py      static file server + RAG API (streaming, history, feedback)
feedback.jsonl created on demand: thumbs up/down votes
```

## Features

- **Streaming answers** — `POST /api/ask/stream` sends the sources first, then
  one SSE event per token, so text starts appearing in seconds.
- **Multi-turn chat** — the last 6 messages are sent as `history` and injected
  into the prompt, so follow-up questions work. The whole conversation is
  persisted in `localStorage` and restored on reload.
- **Answer controls** — Copy, Regenerate (re-runs the last question), and
  👍/👎 votes. Votes are appended to `feedback.jsonl`.
- **Stop button** — the send button turns into ■ while an answer is generating
  and aborts the request; partial text is kept.
- **Model picker** — choose any local Ollama model per question.
- **Scroll that behaves** — auto-scroll only follows when you are at the
  bottom; scrolling up to read is never interrupted.

## Run

```powershell
& "..\..\.venv\Scripts\python.exe" server.py     # full stack: site + API
# open http://127.0.0.1:8080
```

For the UI only (mock answers, no backend): `python -m http.server 8099`.
There is no build step.

## Running with the real RAG backend

`server.py` serves this folder **and** exposes the API, so everything runs
same-origin from one process:

```powershell
# Ollama must be running with your model store:
$env:OLLAMA_MODELS = "D:\Apps\Ollama"
# optional overrides (defaults: gemma4:latest, port 8080)
$env:OLLAMA_MODEL = "qwen3.5:4b"

& "..\..\.venv\Scripts\python.exe" server.py     # -> http://127.0.0.1:8080
```

The first question is slow (~2 min) while the embedding model and LLM load;
later answers are much faster.

## Model picker

The sidebar has a **Local model** dropdown. It is filled from `GET /api/models`
(every model in the local Ollama store, embedding-only ones filtered out) and
the choice is remembered in `localStorage`. It is sent with each question as
`{"question": "...", "model": "..."}`; the server keeps one chain per model, so
switching only reloads the LLM.

Useful env vars when starting `server.py`:

| Var | Default | Purpose |
|---|---|---|
| `PORT` | `8080` | site + API port |
| `OLLAMA_MODEL` | `gemma4:latest` | model used when the client sends none |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama endpoint for health/model lists |

## Demo mode

In `app.js` set `const API_ENDPOINT = null;` and the page answers from a
built-in mock with example citations instead of calling the backend. Leave it
as `"/api/ask"` (the current value) for the real chain.

The sidebar status light reads `GET /api/health` on load and reports whether
Ollama and the Chroma database are reachable.

### API shapes

`POST /api/ask` — body `{"question": "...", "model": "...", "history": [...]}`

```json
{
  "ok": true,
  "answer": "…markdown…",
  "sources": [{ "source": "file.pdf", "page": 42, "snippet": "…" }],
  "elapsed": 3.2,
  "model": "qwen3.5:4b"
}
```

`POST /api/ask/stream` — same body, replies `text/event-stream`:

```
data: {"type":"sources","sources":[…]}
data: {"type":"delta","text":"Bas"}
data: {"type":"delta","text":"ed on"}
…
data: {"type":"done","model":"qwen3.5:4b","elapsed":87.3}
```

`POST /api/feedback` — `{"vote":"up"|"down","question":"…","answer":"…","model":"…"}`
appends a JSON line to `feedback.jsonl`.

`GET /api/patients` — encounters offered by the sidebar patient panel:

```json
{
  "ok": true,
  "count": 500,
  "patients": [{ "encounter_id": "28236", "label": "28236 · [40-50) · Female · diag 250.7" }]
}
```

`GET /api/patients/{encounter_id}` — one encounter's fields grouped for
display, plus `limitations` and `excluded_fields`. The list is the adult
diabetes subset of `diabetic_data.csv` (age band ≥ 20, `diag_1` starting
`250`, `diabetesMed=Yes`), capped at 500; identifiers such as `patient_nbr`
are dropped at load time and never sent to the browser or the model.

Pass `"encounter_id": "…"` in an `/api/ask` or `/api/ask/stream` body and the
encounter is serialized into the prompt as a `<patient_context>` block; an
unknown id is rejected with 400. Without it the model is told no patient
context was supplied.

Errors on the JSON endpoints: `{"ok": false, "error": "…"}` with a 4xx/5xx
status; errors inside the stream arrive as `{"type":"error","error":"…"}`.
