# CareQuery — website front-end

Static chat UI for the diabetes/clinical-guidelines RAG assistant.

```
index.html   markup: sidebar, welcome screen, chat, composer
styles.css   design system (light, teal, responsive)
app.js       chat logic + mock responder
```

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

### Expected API shape

`POST /api/ask` — body `{"question": "..."}`

```json
{
  "ok": true,
  "answer": "…markdown…",
  "sources": [{ "source": "file.pdf", "page": 42, "snippet": "…" }],
  "elapsed": 3.2,
  "model": "gemma4:latest"
}
```

Errors: `{"ok": false, "error": "…"}` with a 4xx/5xx status.
