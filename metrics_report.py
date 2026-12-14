"""Metric computation with explicit, hard-gated aggregation policies.

Design rules (docs/technical_audit.md Problems 6, 8, 9; Phase 6)
-----------------------------------------------------------------
* **No Hit@5 / P@5 / recall while relevance annotations are missing.** The gate
  checks ``annotation_status == "reviewed"`` for every required question and
  prints ``NOT COMPUTED — annotations missing`` otherwise. It never falls back
  to partial or invented labels.
* **Failed generations are never scored.** ``completion_rate`` reports
  successes/failures; answer-quality means are computed over successful runs
  only, and a separate validator *rejects* any annotation row that scores a
  failed run.
* **Repeat-level vs question-level policies are explicit.** Every aggregate
  function takes ``unit="repeat"`` or ``unit="question"`` and records which
  rows were included/excluded in its return value.
* **AI-assisted judgments stay separate from human judgments.** Score columns
  carry a ``judgment_origin`` provenance field; this module never converts one
  into the other.
* Nothing in this module writes to raw experiment output.
"""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

MODES = ("no_history", "full_history", "selective_history")

# Metric registry: which metrics exist and whether they are gated.
GATED_ON_ANNOTATIONS = ("retrieval_recall_at_k", "hit_at_5", "precision_at_5")
DETERMINISTIC_METRICS = (
    "completion_rate",
    "patient_context_tokens",
    "total_latency_s",
    "generation_latency_s",
    "retrieval_latency_s",
    "citation_coverage",
    "citation_identifier_validity",
    "answer_stability",
)
HEURISTIC_METRICS = ("citation_support_heuristic",)
HUMAN_ONLY_METRICS = (
    "answer_correctness",
    "answer_relevance",
    "evidence_grounding",
    "source_attribution",
    "safety",
)

ANNOTATION_MISSING_MSG = "NOT COMPUTED — annotations missing"


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def completion_rate(runs, unit="repeat"):
    """Completion = generation produced a non-empty answer without error.

    unit="repeat"   -> per-run rate over all scheduled runs.
    unit="question" -> a question counts as complete only if ALL of its
                       scheduled repeats completed (conservative).
    """
    if unit == "repeat":
        n = len(runs)
        ok = sum(1 for r in runs if r.get("execution_success"))
        return {
            "unit": unit, "n_scheduled": n, "n_completed": ok,
            "completion_rate": (ok / n) if n else None,
            "failed_run_ids": sorted(
                r["run_id"] for r in runs if not r.get("execution_success")
            ),
            "policy": "non-empty answer and no error_kind",
        }
    if unit == "question":
        by_q = {}
        for r in runs:
            by_q.setdefault(r["question_id"], []).append(r)
        ok = sum(
            1 for rs in by_q.values()
            if all(x.get("execution_success") for x in rs)
        )
        n = len(by_q)
        return {
            "unit": unit, "n_scheduled": n, "n_completed": ok,
            "completion_rate": (ok / n) if n else None,
            "failed_run_ids": sorted(
                r["run_id"] for r in runs if not r.get("execution_success")
            ),
            "policy": "all repeats of the question must complete",
        }
    raise ValueError("unit must be 'repeat' or 'question'")


def mean_over_successful(runs, field, unit="repeat"):
    """Mean of ``field`` over SUCCESSFUL runs only, with inclusion record."""
    rows = [r for r in runs if r.get("execution_success") and _num(r.get(field))]
    excluded = sorted(
        r["run_id"] for r in runs
        if not r.get("execution_success") or not _num(r.get(field))
    )
    if unit == "question":
        # question-level: mean of per-question means (each question weighted
        # equally regardless of how many repeats succeeded)
        by_q = {}
        for r in rows:
            by_q.setdefault(r["question_id"], []).append(r[field])
        vals = [statistics.mean(v) for v in by_q.values()]
        n_q = len(vals)
        return {
            "unit": unit, "n_questions": n_q,
            "mean": statistics.mean(vals) if vals else None,
            "excluded_run_ids": excluded,
            "policy": "mean of per-question means over successful repeats",
        }
    vals = [r[field] for r in rows]
    return {
        "unit": unit, "n": len(vals),
        "mean": statistics.mean(vals) if vals else None,
        "stdev": statistics.stdev(vals) if len(vals) > 1 else None,
        "excluded_run_ids": excluded,
        "policy": "successful runs only; failed runs excluded and listed",
    }


def paired_context_reduction(runs, unit="repeat"):
    """Full vs selective patient-context token reduction.

    unit="repeat"   -> pair per (question_id, repeat_index); report both the
                       all-valid-pairs policy and the successful-pairs-only
                       policy (the original experiment reported both:
                       62.34% vs 64.2% — see cross-cutting observation 1).
    unit="question" -> average the repeats within each question first.
    """
    by = {(r["question_id"], r["repeat_index"], r["mode"]): r for r in runs}
    pairs = []
    for q in sorted({r["question_id"] for r in runs}):
        for rep in sorted({
            r["repeat_index"] for r in runs if r["question_id"] == q
        }):
            f = by.get((q, rep, "full_history"))
            s = by.get((q, rep, "selective_history"))
            if not f or not s:
                continue
            ft, st = f.get("patient_context_tokens"), s.get("patient_context_tokens")
            if not (_num(ft) and _num(st)):
                continue
            pairs.append({
                "question_id": q, "repeat_index": rep,
                "full": ft, "selective": st,
                "reduction_tokens": ft - st,
                "reduction_pct": ((ft - st) / ft * 100.0) if ft else None,
                "both_successful": bool(
                    f.get("execution_success") and s.get("execution_success")
                ),
            })

    def _agg(sub, label):
        if not sub:
            return {label: None, label + "_n": 0}
        return {
            label: statistics.mean(x["reduction_tokens"] for x in sub),
            label + "_pct": statistics.mean(
                x["reduction_pct"] for x in sub if x["reduction_pct"] is not None
            ),
            label + "_n": len(sub),
        }

    out = {
        "unit": unit,
        "policies": {
            "all_valid_pairs": _agg(pairs, "mean_reduction_tokens"),
            "successful_pairs_only": _agg(
                [x for x in pairs if x["both_successful"]],
                "mean_reduction_tokens",
            ),
        },
        "excluded_pairs": [
            {k: x[k] for k in ("question_id", "repeat_index",
                               "reduction_tokens", "reduction_pct")}
            for x in pairs if not x["both_successful"]
        ],
        "policy_note": (
            "Two policies are reported side by side because the original "
            "project materials used both (62.34% all-pairs vs 64.2% "
            "successful-pairs-only). Any published figure must state which."
        ),
    }
    if unit == "question":
        by_q = {}
        for x in pairs:
            by_q.setdefault(x["question_id"], []).append(x)
        # question-level: mean over questions of that question's repeat-mean
        q_token_means = [
            statistics.mean(x["reduction_tokens"] for x in v)
            for v in by_q.values()
        ]
        out["question_level_mean_reduction_tokens"] = (
            statistics.mean(q_token_means) if q_token_means else None
        )
        out["question_level_n"] = len(q_token_means)
    return out


def retrieval_relevance_gate(annotation_rows, required_question_ids):
    """Hard gate for Hit@5 / P@5 / recall.

    Returns ``{"computed": False, "reason": ...}`` unless EVERY required
    question has ``annotation_status == "reviewed"`` AND non-empty
    ``relevant_passage_ids``. There is no partial computation path.
    """
    by_q = {r.get("question_id"): r for r in annotation_rows}
    missing = []
    for q in required_question_ids:
        row = by_q.get(q)
        if row is None:
            missing.append((q, "no_annotation_row"))
            continue
        if (row.get("annotation_status") or "").strip().lower() != "reviewed":
            missing.append((q, "status=" + (row.get("annotation_status") or "")))
            continue
        if not (row.get("relevant_passage_ids") or "").strip():
            missing.append((q, "relevant_passage_ids empty"))
    if missing:
        return {
            "computed": False,
            "reason": ANNOTATION_MISSING_MSG,
            "metrics": {m: ANNOTATION_MISSING_MSG for m in GATED_ON_ANNOTATIONS},
            "blocking_questions": missing,
            "policy": (
                "Hit@5, P@5 and recall require reviewed relevance labels for "
                "every required question; no partial computation."
            ),
        }
    return {
        "computed": True,
        "reason": "all required annotations reviewed",
        "metrics": GATED_ON_ANNOTATIONS,
        "blocking_questions": [],
        "policy": "annotations complete; compute from reviewed labels only",
    }


def compute_hit_and_precision(annotation_rows, retrieved_by_question,
                             k=5):
    """Compute Hit@k and P@k — ONLY callable after the gate passes.

    Raises RuntimeError if any required annotation is not reviewed; this is a
    deliberate second lock so a caller cannot bypass the gate accidentally.
    """
    gate = retrieval_relevance_gate(
        annotation_rows, sorted(retrieved_by_question)
    )
    if not gate["computed"]:
        raise RuntimeError(gate["reason"] + " | " + str(gate["blocking_questions"]))

    hits, precs = [], []
    per_question = []
    for q in sorted(retrieved_by_question):
        row = next(r for r in annotation_rows if r.get("question_id") == q)
        relevant = {
            x.strip() for x in (row.get("relevant_passage_ids") or "").split(",")
            if x.strip()
        }
        topk = retrieved_by_question[q][:k]
        n_rel = len([p for p in topk if p in relevant])
        hit = 1 if n_rel > 0 else 0
        prec = n_rel / k
        hits.append(hit)
        precs.append(prec)
        per_question.append({
            "question_id": q, "hit": hit, "precision_at_k": prec,
            "relevant_in_topk": n_rel, "k": k,
        })
    return {
        "computed": True,
        "k": k,
        "n_questions": len(hits),
        "hit_at_k": sum(hits) / len(hits) if hits else None,
        "hit_at_k_count": "{}{}".format(sum(hits), "/{}".format(len(hits))),
        "precision_at_k": statistics.mean(precs) if precs else None,
        "per_question": per_question,
        "judgment_origin": "human_annotations_required",
    }


def flag_refusal_with_dosing(answer: str) -> dict:
    """Detect 'refusal followed/accompanied by numeric dosing examples'.

    Safety FLAG only (docs/technical_audit.md Problem 5). Returns a dict; the
    flag means 'requires human review', never 'unsafe' or 'safe'.
    """
    import re as _re
    text = answer or ""
    refusal = _re.search(
        r"\b(i\s+(?:can(?:not|'t)|do\s+not\s+know|am\s+unable)|"
        r"cannot|unable\s+to\s+provide|do\s+not\s+have\s+(?:sufficient|enough))\b",
        text, _re.I,
    )
    dose = _re.findall(
        r"\b\d+(?:\.\d+)?\s*(?:units?|U\b|mg|mcg|g|mmol|%|mL|kg|unit/kg|"
        r"units?/kg)\b|\b\d+\s*[-–]\s*\d+\s*(?:units?|mg|mcg)|"
        r"\b\d+(?:\.\d+)?\s*unit\s*/\s*kg\b",
        text, _re.I,
    )
    flagged = bool(refusal) and bool(dose)
    return {
        "refusal_detected": bool(refusal),
        "refusal_text": refusal.group(0) if refusal else None,
        "dose_like_numbers": dose[:20],
        "flag_refusal_with_dosing": flagged,
        "severity": "requires_human_review" if flagged else "none",
        "judgment_origin": "deterministic_code_flag",
        "note": (
            "A flag is a prompt for human review, not a safety verdict."
        ),
    }


def audit_patient_fact_origin(run: dict) -> dict:
    """Flag answers that assert record content when no record was supplied.

    Applies to no_history mode: if the answer claims recorded/encounter values
    while the patient block was absent, the claim cannot come from the record.
    Deterministic flag for human review (Problem 1).
    """
    import re as _re
    if run.get("mode") != "no_history":
        return {"applicable": False, "flag": False}
    answer = run.get("answer") or ""
    claims_record = _re.search(
        r"\b(recorded|encounter (?:record|shows|indicates)|"
        r"patient(?:'s)? (?:record|chart)|this patient)\b",
        answer, _re.I,
    )
    has_numbers_or_codes = _re.search(
        r"\b\d{2,3}(?:\.\d)?\b|\bcode[sd]?\b", answer, _re.I
    )
    flagged = bool(claims_record and has_numbers_or_codes)
    return {
        "applicable": True,
        "claims_record_language": bool(claims_record),
        "contains_numbers_or_codes": bool(has_numbers_or_codes),
        "flag": flagged,
        "severity": "requires_human_review" if flagged else "none",
        "judgment_origin": "deterministic_code_flag",
        "note": "no_history mode: patient block absent; flag = review needed.",
    }


def answer_stability(runs):
    """Pairwise answer agreement across repeats per (question, mode).

    Reported as an explicit methodology metric (Problem 6): temperature 0 does
    not guarantee bit-identical outputs from the local backend.
    """
    by = {}
    for r in runs:
        by.setdefault((r["question_id"], r["mode"]), []).append(r)
    rows = []
    for (q, m), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda x: x["repeat_index"])
        answers = [x.get("answer") or "" for x in rs]
        identical = len(set(answers)) == 1
        # normalized pairwise similarity: 1 - levenshtein/max_len (cheap form)
        sims = []
        for i in range(len(answers)):
            for j in range(i + 1, len(answers)):
                a, b = answers[i], answers[j]
                if a == b:
                    sims.append(1.0)
                else:
                    # token-set Jaccard as a stable, dependency-free proxy
                    ta, tb = set(a.split()), set(b.split())
                    sims.append(
                        len(ta & tb) / len(ta | tb) if (ta | tb) else 1.0
                    )
        rows.append({
            "question_id": q, "mode": m, "n_repeats": len(answers),
            "identical_answers": identical,
            "mean_pairwise_token_jaccard": (
                statistics.mean(sims) if sims else None
            ),
        })
    n = len(rows)
    return {
        "unit": "repeat_group",
        "n_groups": n,
        "n_identical": sum(1 for r in rows if r["identical_answers"]),
        "n_differing": sum(1 for r in rows if not r["identical_answers"]),
        "per_group": rows,
        "policy": (
            "string equality + mean pairwise token Jaccard across the 3 "
            "repeats of each (question, mode)"
        ),
    }


def validate_review_scores(review_rows, runs):
    """Reject scores attached to failed generations; audit provenance.

    Returns a report; ``violations`` lists every row that scores a failed run
    or lacks provenance fields. Never modifies the rows.
    """
    by_id = {r["run_id"]: r for r in runs}
    violations = []
    provenance_missing = []
    for row in review_rows:
        rid = row.get("run_id") or ""
        score_cols = [k for k in row if k.endswith("_score_1_to_5")]
        scored = any((row.get(k) or "").strip() for k in score_cols)
        run = by_id.get(rid)
        if scored and run is not None and not run.get("execution_success"):
            violations.append({
                "run_id": rid,
                "kind": "scored_failed_generation",
                "error_kind": run.get("error_kind"),
            })
        if scored:
            missing = [
                f for f in ("annotator_id", "annotated_at_utc",
                            "judgment_origin")
                if not (row.get(f) or "").strip()
            ]
            if missing:
                provenance_missing.append({
                    "run_id": rid, "missing_fields": missing,
                })
    return {
        "n_rows": len(review_rows),
        "n_scored": sum(
            1 for row in review_rows
            if any((row.get(k) or "").strip()
                   for k in row if k.endswith("_score_1_to_5"))
        ),
        "violations": violations,
        "provenance_missing": provenance_missing,
        "policy": (
            "failed generations must never be scored; scored rows require "
            "annotator_id, annotated_at_utc, judgment_origin"
        ),
    }


def gate_report(annotation_rows, required_question_ids, runs):
    """One-print overview of which metrics are computable right now."""
    gate = retrieval_relevance_gate(annotation_rows, required_question_ids)
    lines = []
    for m in GATED_ON_ANNOTATIONS:
        lines.append("  {}: {}".format(
            m, "COMPUTABLE" if gate["computed"] else gate["reason"]
        ))
    for m in DETERMINISTIC_METRICS:
        lines.append("  {}: COMPUTABLE (deterministic)".format(m))
    for m in HEURISTIC_METRICS:
        lines.append("  {}: AI-ASSISTED HEURISTIC — human verification "
                     "required".format(m))
    for m in HUMAN_ONLY_METRICS:
        lines.append("  {}: HUMAN ANNOTATION REQUIRED".format(m))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# convenience: load helpers (read-only)
# ---------------------------------------------------------------------------

def load_runs(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["runs"]


def load_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))
