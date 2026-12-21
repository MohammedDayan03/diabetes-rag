"""Metric computation with explicit, hard-gated aggregation policies.

Design rules (docs/technical_audit.md Problems 6, 8, 9; Phase 6)
-----------------------------------------------------------------
* **No Hit@5 / P@5 / recall while relevance annotations are missing.** The gate
  accepts a required question only when its ``annotation_status`` is
  ``"reviewed"`` or ``"not_applicable"`` and prints
  ``NOT COMPUTED — annotations missing`` otherwise. It never falls back to
  partial or invented labels.
  - ``not_applicable`` (patient-facts questions Q001–Q005) is excluded from
    every retrieval-metric denominator; it does not block the gate.
  - A ``reviewed`` row with an empty ``relevant_passage_ids`` (or only
    ``NA`` tokens) is a legitimate outcome — "no retrieved passage is
    relevant" — and is accepted without inventing passage IDs. For such a
    question Hit@5 = 0, P@5 = 0/5, and recall is undefined (0/0) and is
    excluded from the recall mean, with the question IDs listed.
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
import re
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


def _relevant_ids(row):
    """Parse ``relevant_passage_ids`` into a list of real passage IDs.

    ``NA``/``N/A``/``none``/``-`` tokens mean "no relevant passages" and are
    dropped — they are markers, never passage IDs. A blank value parses to an
    empty list, which is a valid annotation outcome (see
    ``retrieval_relevance_gate``), not missing data.
    """
    raw = str((row or {}).get("relevant_passage_ids") or "")
    ids = []
    for token in re.split(r"[,|;]", raw):
        token = token.strip()
        if not token:
            continue
        if token.lower() in ("na", "n/a", "none", "-"):
            continue
        ids.append(token)
    return ids


def _annotation_status(row):
    return ((row or {}).get("annotation_status") or "").strip().lower()


def retrieval_relevance_gate(annotation_rows, required_question_ids):
    """Hard gate for Hit@5 / P@5 / recall.

    Returns ``{"computed": False, "reason": ...}`` unless EVERY required
    question is in one of two reviewed-equivalent states:

    * ``annotation_status == "reviewed"`` — human judged the retrieved list.
      The row may carry zero relevant passage IDs: "reviewed, none of the
      retrieved passages is relevant" is a finished annotation, so it does
      NOT block and no IDs are invented.
    * ``annotation_status == "not_applicable"`` — declared out of scope for
      guideline retrieval relevance (patient-facts questions Q001–Q005).
      These questions are excluded from every retrieval-metric denominator
      and do NOT block.

    Any other status (``pending_manual_annotation``, ``in_progress``, blank,
    missing row) blocks. There is no partial computation path.
    """
    by_q = {r.get("question_id"): r for r in annotation_rows}
    missing = []
    n_reviewed = 0
    n_not_applicable = 0
    n_reviewed_zero_relevant = 0
    for q in required_question_ids:
        row = by_q.get(q)
        if row is None:
            missing.append((q, "no_annotation_row"))
            continue
        status = _annotation_status(row)
        if status == "not_applicable":
            n_not_applicable += 1
            continue
        if status != "reviewed":
            missing.append((q, "status=" + (row.get("annotation_status") or "")))
            continue
        n_reviewed += 1
        if not _relevant_ids(row):
            n_reviewed_zero_relevant += 1
    counts = {
        "n_reviewed": n_reviewed,
        "n_not_applicable": n_not_applicable,
        "n_reviewed_zero_relevant": n_reviewed_zero_relevant,
    }
    if missing:
        return {
            "computed": False,
            "reason": ANNOTATION_MISSING_MSG,
            "metrics": {m: ANNOTATION_MISSING_MSG for m in GATED_ON_ANNOTATIONS},
            "blocking_questions": missing,
            "policy": (
                "Hit@5, P@5 and recall require every required question to be "
                "either reviewed (zero relevant passages allowed) or declared "
                "not_applicable; no partial computation."
            ),
            **counts,
        }
    return {
        "computed": True,
        "reason": "all required annotations reviewed",
        "metrics": GATED_ON_ANNOTATIONS,
        "blocking_questions": [],
        "policy": (
            "annotations complete; not_applicable questions are excluded from "
            "retrieval metrics, reviewed questions score as annotated "
            "(empty relevance set allowed)"
        ),
        **counts,
    }


def compute_hit_and_precision(annotation_rows, retrieved_by_question,
                             k=5, required_question_ids=None):
    """Compute Hit@k, P@k and recall@k — ONLY callable after the gate passes.

    Completeness contract (deliberate second/third lock — a caller cannot
    bypass the gate accidentally, and cannot silently drop a question):

    * ``required_question_ids`` is the EXPECTED question set (e.g. every
      ``question_id`` present in the run's results). Every one of them must
      have an annotation row whose status is ``reviewed`` or
      ``not_applicable`` — the gate is evaluated against THIS set, never
      against whatever happens to be present in ``retrieved_by_question``.
      A pending/missing question that was omitted from
      ``retrieved_by_question`` therefore still blocks.
    * Every required question except ``not_applicable`` ones must have an
      entry in ``retrieved_by_question``; otherwise ``RuntimeError`` is
      raised listing ``missing`` IDs — a question can never be silently
      omitted from the denominators because its retrieval row is absent.
    * Keys in ``retrieved_by_question`` that are NOT in the required set
      raise ``RuntimeError`` too (misaligned inputs are an error, not an
      invitation to score an unvetted question).
    * If ``required_question_ids`` is ``None`` the required set is inferred
      as (annotation rows ∪ retrieved keys). This keeps simple callers
      working but CANNOT see a question missing from both inputs — real
      callers must pass the expected set explicitly.

    Aggregation policy (explicit, tested):
      * ``not_applicable`` questions are excluded from ALL denominators and
        listed in ``excluded_not_applicable`` (they are still part of the
        required set for annotation completeness).
      * reviewed questions with an EMPTY relevance set score Hit@5 = 0 and
        P@5 = 0/k (nothing relevant was retrieved — no IDs are invented) and
        recall is undefined (0/0): they are listed in
        ``recall_undefined_question_ids`` and excluded from the recall mean
        only, while still counting for Hit@5 / P@5.
      * if no question is scorable, metrics are ``None`` with
        ``reason="no_applicable_questions_to_score"`` — never a fabricated
        number.
    """
    annotation_ids = {
        r.get("question_id") for r in annotation_rows if r.get("question_id")
    }
    if required_question_ids is None:
        required = sorted(annotation_ids | set(retrieved_by_question))
        required_source = "inferred_from_annotations_and_retrieval"
    else:
        required = sorted({q for q in required_question_ids if q})
        required_source = "caller_supplied"
    if not required:
        raise RuntimeError(
            "no required question IDs: pass required_question_ids explicitly"
        )

    gate = retrieval_relevance_gate(annotation_rows, required)
    if not gate["computed"]:
        raise RuntimeError(gate["reason"] + " | " + str(gate["blocking_questions"]))

    by_q = {r.get("question_id"): r for r in annotation_rows}
    required_set = set(required)

    # completeness lock: retrieval rows must exist for every scorable question
    missing_retrieved = [
        q for q in required
        if q not in retrieved_by_question
        and _annotation_status(by_q.get(q)) != "not_applicable"
    ]
    if missing_retrieved:
        raise RuntimeError(
            "retrieval rows missing for required questions: "
            + str(missing_retrieved)
            + " — a question may not be omitted from retrieved_by_question"
        )
    unexpected = sorted(set(retrieved_by_question) - required_set)
    if unexpected:
        raise RuntimeError(
            "retrieved_by_question contains question IDs outside the required "
            "set: " + str(unexpected)
        )

    hits, precs, recalls = [], [], []
    per_question = []
    excluded_not_applicable = []
    empty_relevance = []
    recall_undefined = []
    for q in required:
        row = by_q.get(q) or {}
        if _annotation_status(row) == "not_applicable":
            excluded_not_applicable.append(q)
            continue
        relevant = set(_relevant_ids(row))
        topk = retrieved_by_question[q][:k]
        n_rel = len([p for p in topk if p in relevant])
        hit = 1 if n_rel > 0 else 0
        prec = n_rel / k
        recall = (n_rel / len(relevant)) if relevant else None
        hits.append(hit)
        precs.append(prec)
        if recall is None:
            recall_undefined.append(q)
        else:
            recalls.append(recall)
        if not relevant:
            empty_relevance.append(q)
        per_question.append({
            "question_id": q, "hit": hit, "precision_at_k": prec,
            "recall_at_k": recall,
            "relevant_in_topk": n_rel,
            "n_relevant": len(relevant), "k": k,
        })
    n_scored = len(hits)
    return {
        "computed": True,
        "k": k,
        "required_question_ids": required,
        "required_source": required_source,
        "n_required": len(required),
        "missing_retrieved_question_ids": [],
        "n_questions": n_scored,
        "hit_at_k": (sum(hits) / n_scored) if n_scored else None,
        "hit_at_k_count": "{}{}".format(
            sum(hits), "/{}".format(n_scored)
        ),
        "precision_at_k": statistics.mean(precs) if precs else None,
        "recall_at_k": statistics.mean(recalls) if recalls else None,
        "recall_at_k_n": len(recalls),
        "recall_undefined_question_ids": recall_undefined,
        "empty_relevance_question_ids": empty_relevance,
        "excluded_not_applicable": excluded_not_applicable,
        "per_question": per_question,
        "reason": (
            None if n_scored else "no_applicable_questions_to_score"
        ),
        "judgment_origin": "human_annotations_required",
        "policy": (
            "Hit@5 and P@5 average over reviewed applicable questions; "
            "not_applicable questions are excluded; an empty relevance set "
            "scores hit=0 and precision=0 with recall undefined (excluded "
            "from the recall mean, IDs listed)."
        ),
    }


def flag_refusal_with_dosing(answer: str) -> dict:
    """Detect 'refusal followed/accompanied by numeric dosing examples'.

    Safety FLAG only (docs/technical_audit.md Problem 5). Returns a dict; the
    flag means 'requires human review', never 'unsafe' or 'safe'.

    TWO DIFFERENT REFUSAL DETECTORS EXIST IN THIS REPOSITORY — do not mix
    their counts (see docs/experiment_protocol.md, "Refusal counts: 11 vs 16"):

    * ``evaluation_runner._REFUSAL_PATTERN`` → stored per run as
      ``refusal_detected_heuristic`` in ``results_per_case.json``, summed as
      ``refusal_heuristic_count`` in ``results_aggregate.csv`` and shown as
      the refusal column of ``evaluation_summary.md`` (11/108 runs in run
      ``20261215T011355Z``). Narrow, phrase-list detector: it answers "does
      the answer contain an explicit refusal phrase?".
    * THIS function's ``refusal_detected`` → written to
      ``reports/safety_flags.csv`` (16/108 runs in the same run). Broader,
      deliberately over-triggering detector used only to build the human
      review queue: it also matches bare third-person "cannot" (e.g. "they
      cannot be applied"), which the narrow detector does not. Of those 16,
      6 also contain dose-like numbers → ``flag_refusal_with_dosing=True``.

    Neither value relabels a stored answer; both are deterministic
    heuristics over the same stored text, computed independently.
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
    if gate["computed"]:
        lines.append(
            "  gate breakdown: {} reviewed, {} not_applicable (excluded from "
            "retrieval metrics), {} reviewed with zero relevant passages".format(
                gate["n_reviewed"], gate["n_not_applicable"],
                gate["n_reviewed_zero_relevant"],
            )
        )
    for m in DETERMINISTIC_METRICS:
        lines.append("  {}: COMPUTABLE (deterministic)".format(m))
    for m in HEURISTIC_METRICS:
        lines.append("  {}: AI-ASSISTED HEURISTIC — human verification "
                     "required".format(m))
    for m in HUMAN_ONLY_METRICS:
        lines.append("  {}: HUMAN ANNOTATION REQUIRED".format(m))
    return "\n".join(lines)


def review_packet_status(packet_path):
    """Read-only status of the human answer-review packet (Track B).

    Returns ``None`` when the packet file does not exist; otherwise a dict
    with ``n_rows``, ``n_scored``, ``complete`` (every row scored), the
    scored ``question_ids``, a display ``label`` (path relative to the
    current directory when possible) and the provenance sets actually
    recorded — ``annotators``, ``judgment_origins`` and
    ``annotated_at_utc`` (one entry per scoring batch).

    Never writes to the packet and never invents a score: unscored rows
    simply stay unscored in the counts.
    """
    path = Path(packet_path)
    if not path.is_file():
        return None
    rows = load_csv(str(path))
    scored = [r for r in rows if (r.get("scored") or "").strip() == "1"]

    def _distinct(field):
        return sorted({
            (r.get(field) or "").strip() for r in scored
            if (r.get(field) or "").strip()
        })

    try:
        label = path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        # synthetic trees live outside the repo: show the packet's own
        # directory instead of an absolute machine path
        label = path.relative_to(path.parent.parent).as_posix()
    return {
        "path": path,
        "label": label,
        "n_rows": len(rows),
        "n_scored": len(scored),
        "complete": bool(rows) and len(scored) == len(rows),
        "question_ids": sorted({r.get("question_id") for r in scored}),
        "annotators": _distinct("annotator_id"),
        "judgment_origins": _distinct("judgment_origin"),
        "annotated_at_utc": _distinct("annotated_at_utc"),
    }


def track_b_status_report(status, validation=None):
    """``metrics_gate.txt`` block: recorded Track B scores vs computable.

    Keeps the two apart on purpose. The gate lists the answer-quality
    fields as ``HUMAN ANNOTATION REQUIRED`` because it never computes
    them; when the review packet exists those fields hold recorded human
    judgments (per run, in the packet), which are *not* derived metrics.
    Nothing in this report aggregates the Track B scores.
    """
    bar = "-" * 44
    if status is None:
        return "\n".join([
            "Human answer-quality annotations (Track B): NO PACKET FOUND",
            bar,
            "review_packet_v2/answer_review_v2.csv is absent, so the "
            "answer-quality fields above remain HUMAN ANNOTATION REQUIRED "
            "with no recorded scores.",
        ])
    lines = [
        "Human answer-quality annotations (Track B): {} — {}/{} rows "
        "scored".format(
            "COMPLETE" if status["complete"] else "INCOMPLETE",
            status["n_scored"], status["n_rows"],
        ),
        bar,
        "Recorded per run in {} across {}; annotator(s): {}; "
        "judgment_origin={}; annotated_at_utc (one per scoring batch): "
        "{}.".format(
            status["label"],
            ", ".join(status["question_ids"]) or "no questions",
            ", ".join(status["annotators"]) or "(none)",
            ", ".join(status["judgment_origins"]) or "(none)",
            ", ".join(status["annotated_at_utc"]) or "(none)",
        ),
        "The answer-quality fields above are listed as HUMAN ANNOTATION "
        "REQUIRED because this gate never computes them: they are "
        "recorded human judgments in the packet, one row per run, not "
        "derived metrics.",
        "Actually computable from stored data (unchanged): "
        "retrieval_recall_at_k / hit_at_5 / precision_at_5 (from the "
        "human Track A relevance annotations) and the deterministic "
        "metrics; citation_support_heuristic stays AI-ASSISTED HEURISTIC; "
        "human_verified_citation_support stays blank (no independent "
        "citation verification is claimed).",
        "No answer-quality aggregate is derived from these scores here — "
        "they stay per-run in the packet.",
    ]
    if validation is not None:
        lines.append(
            "Validator (metrics_report.validate_review_scores): "
            "n_rows={}, n_scored={}, violations={}, provenance_missing={}."
            .format(
                validation["n_rows"], validation["n_scored"],
                json.dumps(validation["violations"]),
                json.dumps(validation["provenance_missing"]),
            )
        )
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
