"""Generation wrapper for the v2 experiment.

Verbatim extraction of ``ragmed.ipynb`` cell 48 (``generate_reply``), so the
experiment can be launched from a script as well as from the notebook without
diverging generation behaviour. Behaviour, options, error classification and
return shape are byte-compatible with the notebook function; only the
module-level fallbacks differ (they are read from constants here instead of
notebook globals).

Rules preserved from the original:
* single entry point shared by all three history modes;
* backend/model/timeout problems become structured error records — never
  fabricated text (``ok=False, text=None``);
* ``error_kind`` in {backend_unavailable, model_not_found, timeout,
  empty_response, backend_error, generation_error};
* loopback-only host is enforced by the experiment runner
  (``evaluation_runner._is_local_endpoint``).

The original notebook cell remains the authority for the original experiment;
this module must not be used to re-run or modify that experiment's outputs.
"""

from __future__ import annotations

import time

import httpx as _httpx  # noqa: F401  (kept: notebook imported it too)
import ollama as _ollama

OLLAMA_HOST = "http://127.0.0.1:11434"

# Defaults mirror notebook cell 48 fallbacks / cell 44 production_config.
GENERATION_SETTINGS = {
    "think": False,
    "temperature": 0,
    "num_predict": 900,
}
TARGET_MODEL = "gemma4:latest"
GENERATION_TIMEOUT_S = 180  # notebook default; v2 protocol overrides via args


def generate_reply(
    prompt,
    *,
    system=None,
    model=None,
    timeout_s=None,
    settings=None,
    label=None,
):
    """Send one chat completion to the local backend.

    Returns a structured record:
    ok, text, model, error_kind, error_detail, elapsed_s,
    prompt_tokens, completion_tokens, settings_used, label
    Never raises for backend problems; never invents text (ok=False, text=None).
    error_kind in {backend_unavailable, model_not_found, timeout,
                   empty_response, backend_error, generation_error}
    """
    cfg = dict(GENERATION_SETTINGS)
    if settings:
        cfg.update(settings)
    model_name = model or TARGET_MODEL
    timeout_s = float(timeout_s or GENERATION_TIMEOUT_S)

    opts = {
        "temperature": int(cfg.get("temperature", 0)),
        "num_predict": int(cfg.get("num_predict", 900)),
    }
    messages = (
        [{"role": "system", "content": system}] if system else []
    ) + [{"role": "user", "content": prompt}]

    rec = {
        "ok": False,
        "text": None,
        "model": model_name,
        "error_kind": None,
        "error_detail": None,
        "elapsed_s": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "settings_used": {"think": cfg.get("think", False), **opts},
        "label": label,
    }

    t0 = time.perf_counter()
    try:
        client = _ollama.Client(host=OLLAMA_HOST, timeout=timeout_s)
        resp = client.chat(
            model=model_name,
            messages=messages,
            options=opts,
            think=cfg.get("think", False),
            stream=False,
        )
    except Exception as e:  # classify; never fabricate a fallback answer
        _name, _status = type(e).__name__, getattr(e, "status_code", None)
        if _status == 404 or "not found" in str(e).lower():
            kind = "model_not_found"
            hint = (
                " Model '{}' is not available; run: ollama pull {}".format(
                    model_name, model_name
                )
            )
        elif "Connect" in _name or "Connection" in _name:
            kind = "backend_unavailable"
            hint = " Cannot reach {}. Start Ollama.".format(OLLAMA_HOST)
        elif "Timeout" in _name:
            kind = "timeout"
            hint = " No response within {:.0f}s.".format(timeout_s)
        else:
            kind, hint = "backend_error", ""
        rec.update(
            error_kind=kind,
            error_detail="{}: {}.{}".format(_name, e, hint),
        )
    else:
        text = ((resp.get("message") or {}).get("content") or "")
        rec.update(
            ok=bool(text.strip()),
            text=text if text.strip() else None,
            prompt_tokens=resp.get("prompt_eval_count"),
            completion_tokens=resp.get("eval_count"),
            error_kind=None if text.strip() else "empty_response",
            error_detail=(
                None if text.strip() else "Backend returned no content."
            ),
        )
    finally:
        rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return rec
