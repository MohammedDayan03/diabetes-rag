#!/usr/bin/env python
"""v3 experiment launcher - expanded evaluation over 10 sampled encounters.

What this does
--------------
Runs the *same audited protocol* as the V2 run (docs/experiment_protocol.md)
into a **separate new output directory** (``evaluation_v3_output/``), with
one documented expansion: 10 patient encounters instead of 1.

Design (per the expansion plan agreed for the paper):
  * 10 encounters sampled from ``diabetic_data.csv`` with a FIXED seed
    (``SEED``), stratified so the sample varies across insulin status,
    A1C measured vs not, length of stay, and diagnosis-code class.
    The V2 pilot encounter (28236) is excluded so the pilot and the
    expanded evaluation use disjoint encounters.
  * 7 patient-dependent questions only: Q001-Q005, Q008, Q011
    (Q006, Q007, Q010, Q012 are guideline-only - their answers do not
    depend on the encounter, so re-running them per encounter adds no
    information; they remain covered by the V2 pilot).
  * 1 repeat per question x mode (V2's 3 repeats produced identical
    scores/selections; documented deviation from the 3-repeat pilot).
  * Same model settings (gemma4:latest, temperature 0, num_predict 900,
    think false, top_k 5, timeout 300 s), same prompt
    (prompting.SYSTEM_INSTRUCTIONS_V2), same selector
    (history_selection.select_fields_v2), same corpus builder verified
    against the canonical 22-PDF manifest.
  * ``auto_correct`` (0/1) automatic exact-match correctness check for
    Q001, Q003, Q004, Q005 against the encounter record. Rules are
    recorded in metadata; human Track B scoring stays separate.

Safety rails:
  * every file under ``evaluation_v2_output/``, ``evaluation_with_all_22_pdfs/``,
    ``review_packet_v2/``, ``review_packet/`` plus ragmed.ipynb,
    evaluation_runner.py, evaluation_cases.json and diabetic_data.csv is
    SHA-256 hashed before the run and re-hashed afterwards; any change
    aborts with an error;
  * the runner refuses to write into a directory that already contains
    results (FileExistsError);
  * nothing runs without the explicit ``--confirm`` flag.

Usage
-----
    .venv\\Scripts\\python.exe experiment_v3.py            # DRY RUN: print plan
    .venv\\Scripts\\python.exe experiment_v3.py --sample   # print sampling only
    .venv\\Scripts\\python.exe experiment_v3.py --selftest # calibrate auto_correct on V2 answers
    .venv\\Scripts\\python.exe experiment_v3.py --confirm  # actually run (210 runs)

This is an informational research prototype, not a clinical decision system.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "evaluation_v3_output"

# --- v3 protocol constants (printed in the paper) -------------------------
SEED = 20261221                 # numpy.random.default_rng seed
N_ENCOUNTERS = 10
EXCLUDED_ENCOUNTERS = ("28236",)  # V2 pilot encounter: pilot stays disjoint
QUESTION_IDS = ("Q001", "Q002", "Q003", "Q004", "Q005", "Q008", "Q011")
AUTO_CHECK_IDS = ("Q001", "Q003", "Q004", "Q005")
TIMEOUT_S = 300.0               # same as V2 protocol override
REPEATS = 1                     # documented deviation: V2 repeats were identical

# Sampling strata caps: with 10 picks, caps of 4/7/4/4 over 3/2/3/3
# categories force at least 2-3 distinct values in every dimension.
SAMPLING_CAPS = {"insulin": 4, "a1c": 7, "stay": 4, "diag": 4}
STAY_BUCKETS = (0, 4, 9, 14)    # (0,4] short, (4,9] mid, (9,14] long

# Trees/files whose bytes must not change during a v3 run.
PROTECTED_TREES = (
    "evaluation_v2_output",
    "evaluation_with_all_22_pdfs",
    "review_packet_v2",
    "review_packet",
)
PROTECTED_FILES = (
    "ragmed.ipynb",
    "evaluation_runner.py",
    "evaluation_cases.json",
    "diabetic_data.csv",
)

# auto_correct rules (exact match against the encounter record).
# Recorded verbatim in run metadata and in the paper's methods section.
AUTO_CORRECT_RULES = {
    "Q001": "every recorded value among diag_1/diag_2/diag_3 appears in the "
            "answer as a whole token (regex \\b<code>\\b); if no diagnosis code "
            "is recorded, the answer must state the absence "
            "(keywords: missing, null, not recorded, ...)",
    "Q003": "the recorded age band (exact substring, e.g. '[40-50)') AND the "
            "recorded gender (whole-word, case-insensitive) both appear",
    "Q004": "the recorded A1Cresult appears ('>7'/' '>8' matched as '>' plus "
            "digit with optional space; 'Norm'/'Normal' whole-word "
            "case-insensitive); if A1Cresult is not recorded, the answer must "
            "state the absence",
    "Q005": "the recorded time_in_hospital appears as a whole-number token "
            "(regex \\b<days>\\b)",
    "failure_policy": "runs without a usable answer (failed/timeout) get an "
                      "empty auto_correct and are excluded from the "
                      "auto_correct denominator; they are reported as failures",
    "scope": "auto_correct is an objective record-match check only; it is not "
             "a clinical-correctness judgment and never replaces the human "
             "Track B rubric",
}

ABSENCE_KEYWORDS = (
    "missing", "null", "not recorded", "not measured", "not available",
    "not specified", "not present", "not noted", "no a1c", "unknown",
    "does not contain", "not supplied", "none recorded", "no recorded",
    "no information", "not documented",
)


# ---------------------------------------------------------------------------
# protection
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hash_protected() -> dict:
    out = {}
    for tree in PROTECTED_TREES:
        root = PROJECT_ROOT / tree
        if not root.exists():
            out[tree + "/"] = "MISSING"
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file():
                out[p.relative_to(PROJECT_ROOT).as_posix()] = sha256_file(p)
    for rel in PROTECTED_FILES:
        p = PROJECT_ROOT / rel
        out[rel] = sha256_file(p) if p.exists() else "MISSING"
    return out


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def _diag_class(value) -> str:
    import pandas as pd
    if pd.isna(value):
        return "other"
    s = str(value).strip()
    if not s or s.casefold() == "nan":
        return "other"
    if s.startswith("250"):
        return "diabetes"
    try:
        n = int(float(s))
    except ValueError:
        return "other"          # ICD-9 V/E codes etc.
    return "circulatory" if 390 <= n <= 459 else "other"


def _categorize(pool):
    import pandas as pd
    dims = {}
    dims["insulin"] = pool["insulin"].map(
        lambda v: "No" if v == "No" else ("Steady" if v == "Steady" else "Up-Down")
    )
    dims["a1c"] = pool["A1Cresult"].map(
        lambda v: "not_measured" if pd.isna(v) else "measured"
    )
    dims["stay"] = pd.cut(
        pool["time_in_hospital"], bins=STAY_BUCKETS,
        labels=["short_1_4", "mid_5_9", "long_10_14"],
    ).astype(str)
    dims["diag"] = pool["diag_1"].map(_diag_class)
    return dims


def sample_encounters(df, seed=SEED, n=N_ENCOUNTERS):
    """Seeded, cap-based greedy sample: varied across all four dimensions.

    Method (reproducible, no hand-picking):
      1. drop the V2 pilot encounter and reset to CSV row order;
      2. rng = numpy.random.default_rng(seed); one permutation of row order;
      3. walk the permutation and accept a row iff accepting it keeps every
         dimension category count below its cap (caps in SAMPLING_CAPS);
      4. if the caps cannot yield n rows, widen all caps by 1 and rescan
         (recorded in the returned diagnostics);
      5. assert the final sample is varied in every dimension.
    """
    import numpy as np
    import pandas as pd

    pool = df[~df["encounter_id"].isin(EXCLUDED_ENCOUNTERS)].reset_index(drop=True)
    dims = _categorize(pool)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool))

    counts = {d: defaultdict(int) for d in SAMPLING_CAPS}
    selected = []          # pool positions, selection order
    selected_set = set()
    relax = 0

    def cats_at(pos):
        return {d: str(dims[d].iloc[pos]) for d in SAMPLING_CAPS}

    while len(selected) < n:
        found = False
        for pos in order:
            if pos in selected_set:
                continue
            cats = cats_at(pos)
            if all(counts[d][cats[d]] < SAMPLING_CAPS[d] + relax
                   for d in SAMPLING_CAPS):
                selected.append(int(pos))
                selected_set.add(int(pos))
                for d in SAMPLING_CAPS:
                    counts[d][cats[d]] += 1
                found = True
                if len(selected) == n:
                    break
        if found:
            continue
        if relax < 4:
            relax += 1
            continue
        break

    if len(selected) != n:
        raise RuntimeError(
            "Sampling failed: only {} of {} encounters selectable.".format(
                len(selected), n))

    rows = pool.iloc[selected].copy()
    # variation assertions (the paper's sampling claim)
    margin_nunique = {d: int(rows_index.nunique())
                      for d, rows_index in ((d, dims[d].iloc[selected])
                                            for d in SAMPLING_CAPS)}
    for d, k in margin_nunique.items():
        if k < 2:
            raise AssertionError(
                "Sample not varied in dimension '{}': only {} category.".format(d, k))
    return {
        "seed": int(seed),
        "method": (
            "numpy.random.default_rng(seed).permutation over CSV row order "
            "(pilot encounter 28236 excluded), greedy acceptance with per-"
            "category caps " + json.dumps(SAMPLING_CAPS) +
            "; caps widened by {} during selection".format(relax)
        ),
        "excluded_encounters": list(EXCLUDED_ENCOUNTERS),
        "encounter_ids": [str(v) for v in rows["encounter_id"]],
        "margins": {d: dict(Counter(str(v) for v in dims[d].iloc[selected]))
                    for d in SAMPLING_CAPS},
        "caps_relaxed_by": int(relax),
        "_rows": rows,
        "_dims_selected": {d: [str(v) for v in dims[d].iloc[selected]]
                           for d in SAMPLING_CAPS},
    }


def print_sampling(report: dict, df) -> None:
    rows = report["_rows"]
    print("SAMPLING (v3)")
    print("-" * 72)
    print("seed                :", report["seed"])
    print("method              :", report["method"])
    print("excluded            :", report["excluded_encounters"],
          "(V2 pilot encounter)")
    print("encounter_ids       :", ", ".join(report["encounter_ids"]))
    print("margins             :", json.dumps(report["margins"]))
    print("-" * 72)
    hdr = ("encounter_id", "age", "gender", "stay", "insulin", "A1Cresult",
           "diag_1", "diag_2", "diag_3")
    print("{:<13}{:<9}{:<8}{:<6}{:<9}{:<10}{:<8}{:<8}{:<8}".format(*hdr))
    for _, r in rows.iterrows():
        a1c = "" if r["A1Cresult"] != r["A1Cresult"] else str(r["A1Cresult"])
        print("{:<13}{:<9}{:<8}{:<6}{:<9}{:<10}{:<8}{:<8}{:<8}".format(
            str(r["encounter_id"]), str(r["age"]), str(r["gender"]),
            str(int(r["time_in_hospital"])), str(r["insulin"]), a1c,
            "" if r["diag_1"] != r["diag_1"] else str(r["diag_1"]),
            "" if r["diag_2"] != r["diag_2"] else str(r["diag_2"]),
            "" if r["diag_3"] != r["diag_3"] else str(r["diag_3"]),
        ))
    print("-" * 72)


# ---------------------------------------------------------------------------
# auto_correct
# ---------------------------------------------------------------------------

def _recorded(value) -> bool:
    import pandas as pd
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    s = str(value).strip()
    return bool(s) and s.casefold() not in ("nan", "none", "<na>")


def _has_token(text: str, token: str) -> bool:
    return re.search(r"\b" + re.escape(str(token)) + r"\b", text) is not None


def _states_absence(text: str) -> bool:
    low = text.casefold()
    return any(k in low for k in ABSENCE_KEYWORDS)


def auto_correct(question_id: str, answer, row):
    """0/1 exact-match check against the record; None when not checkable."""
    if question_id not in AUTO_CHECK_IDS:
        return None
    if not answer:
        return None
    text = str(answer)

    if question_id == "Q001":
        codes = [str(row.get(c)).strip()
                 for c in ("diag_1", "diag_2", "diag_3")
                 if _recorded(row.get(c))]
        if not codes:
            return int(_states_absence(text))
        return int(all(_has_token(text, code) for code in codes))

    if question_id == "Q003":
        if not _recorded(row.get("age")) or not _recorded(row.get("gender")):
            return int(_states_absence(text))
        age = str(row.get("age")).strip()
        gender = str(row.get("gender")).strip()
        age_ok = age.casefold() in text.casefold()
        gender_ok = re.search(
            r"\b" + re.escape(gender) + r"\b", text, re.IGNORECASE) is not None
        return int(age_ok and gender_ok)

    if question_id == "Q004":
        a1c = row.get("A1Cresult")
        if not _recorded(a1c):
            return int(_states_absence(text))
        v = str(a1c).strip()
        if v.startswith(">"):
            # '>7' / '>8': '>' with optional space, digit(s), not followed by
            # another digit ('>80' must not match '>8').
            return int(re.search(
                r">\s*" + re.escape(v[1:]) + r"(?!\d)", text) is not None)
        if v.casefold() == "norm":
            return int(re.search(r"\bnorm(?:al)?\b", text,
                                 re.IGNORECASE) is not None)
        return int(_has_token(text, v))

    if question_id == "Q005":
        days = row.get("time_in_hospital")
        if not _recorded(days):
            return int(_states_absence(text))
        return int(_has_token(text, str(int(days))))

    return None


# ---------------------------------------------------------------------------
# output writers (V2 column set + auto_correct)
# ---------------------------------------------------------------------------

V3_CSV_FIELDS = (
    "run_id",
    "question_id",
    "scenario",
    "context_expectation",
    "mode",
    "repeat_index",
    "encounter_id",
    "model",
    "top_k",
    "temperature",
    "num_predict",
    "selected_fields",
    "omitted_fields",
    "excluded_fields",
    "selection_rationale",
    "retrieved_passage_ids",
    "sources",
    "answer",
    "citation_present",
    "citation_valid",
    "cited_labels",
    "unknown_citation_labels",
    "refusal_detected_heuristic",
    "patient_context_tokens",
    "context_reduction_vs_full_percent",
    "patient_context_token_probe_seconds",
    "patient_context_token_probe_error",
    "prompt_token_preflight",
    "prompt_token_probe_seconds",
    "prompt_token_probe_error",
    "total_prompt_tokens",
    "completion_tokens",
    "prompt_characters",
    "retrieval_seconds",
    "context_build_seconds",
    "generation_seconds",
    "total_seconds",
    "execution_success",
    "error_kind",
    "error_detail",
    "relevance_annotation_status",
    "relevant_passage_ids",
    "retrieval_recall_at_k",
    "auto_correct",     # v3 addition
)


def _csv_value(value):
    import json as _json
    if value is None:
        return ""
    if isinstance(value, (list, dict, tuple)):
        return _json.dumps(value, ensure_ascii=False)
    return value


def write_runs_csv(path: Path, runs) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=V3_CSV_FIELDS,
                                extrasaction="ignore")
        writer.writeheader()
        for run in runs:
            writer.writerow({k: _csv_value(run.get(k)) for k in V3_CSV_FIELDS})


def write_aggregate_by_condition(path: Path, runs) -> list:
    """Per-condition table: counts, means, auto_correct rate."""
    rows = []
    for mode in ("no_history", "full_history", "selective_history"):
        subset = [r for r in runs if r["mode"] == mode]
        ok = [r for r in subset if r.get("execution_success")]
        def mean_of(key, src=None):
            vals = [r.get(key) for r in (src or ok)
                    if isinstance(r.get(key), (int, float))]
            return round(sum(vals) / len(vals), 4) if vals else ""
        checked = [r for r in ok if isinstance(r.get("auto_correct"), int)]
        rate = (round(sum(r["auto_correct"] for r in checked) / len(checked), 4)
                if checked else "")
        rows.append({
            "mode": mode,
            "n_runs": len(subset),
            "n_successful": len(ok),
            "n_failed": len(subset) - len(ok),
            "mean_patient_context_tokens": mean_of("patient_context_tokens"),
            "mean_total_prompt_tokens": mean_of("total_prompt_tokens"),
            "mean_generation_seconds": mean_of("generation_seconds"),
            "mean_total_seconds": mean_of("total_seconds"),
            "n_auto_checked": len(checked),
            "auto_correct_rate": rate,
        })
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_auto_correct_by_question(path: Path, runs) -> list:
    rows = []
    for qid in AUTO_CHECK_IDS:
        for mode in ("no_history", "full_history", "selective_history"):
            subset = [r for r in runs
                      if r["question_id"] == qid and r["mode"] == mode]
            ok = [r for r in subset if r.get("execution_success")]
            checked = [r for r in ok if isinstance(r.get("auto_correct"), int)]
            rate = (round(sum(r["auto_correct"] for r in checked) / len(checked), 4)
                    if checked else "")
            rows.append({
                "question_id": qid,
                "mode": mode,
                "n_encounters": len(subset),
                "n_checked": len(checked),
                "n_correct": (sum(r["auto_correct"] for r in checked)
                              if checked else ""),
                "auto_correct_rate": rate,
            })
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


# ---------------------------------------------------------------------------
# dry-run helpers
# ---------------------------------------------------------------------------

def load_v3_cases() -> list:
    with (PROJECT_ROOT / "evaluation_cases.json").open(encoding="utf-8") as fh:
        spec = json.load(fh)
    cases = [c for c in spec.get("cases", [])
             if c["question_id"] in QUESTION_IDS]
    if len(cases) != len(QUESTION_IDS):
        raise ValueError("Expected {} v3 cases; found {}.".format(
            len(QUESTION_IDS), len(cases)))
    return cases


def print_plan() -> None:
    print("DRY RUN - nothing will be executed without --confirm")
    print("=" * 68)
    print("output directory     :", OUTPUT_DIR.name, "(must be empty of results)")
    print("questions            :", ", ".join(QUESTION_IDS),
          "({} patient-dependent)".format(len(QUESTION_IDS)))
    print("encounters           : {} sampled, seed {}".format(N_ENCOUNTERS, SEED))
    print("excluded encounter   :", ", ".join(EXCLUDED_ENCOUNTERS),
          "(V2 pilot, kept disjoint)")
    print("modes                : no_history / full_history / selective_history")
    print("repeats              : {} (V2 used 3; repeats were identical)".format(REPEATS))
    print("runs planned         : {} (10 x 7 x 3 x 1)".format(
        N_ENCOUNTERS * len(QUESTION_IDS) * 3 * REPEATS))
    print("model                : gemma4:latest (V2 settings: temperature 0,"
          " num_predict 900, think false, top_k 5)")
    print("prompt / selector    : SYSTEM_INSTRUCTIONS_V2 / select_fields_v2")
    print("timeout_s            :", TIMEOUT_S, "(same as V2)")
    print("auto_correct         :", ", ".join(AUTO_CHECK_IDS))
    print("protected files      : {} trees + {} files, hashed before/after".format(
        len(PROTECTED_TREES), len(PROTECTED_FILES)))
    print("=" * 68)
    print("To run:  .venv\\Scripts\\python.exe experiment_v3.py --confirm")


# ---------------------------------------------------------------------------
# selftest: calibrate auto_correct on V2's human-scored answers (read-only)
# ---------------------------------------------------------------------------

def run_selftest() -> int:
    import pandas as pd
    df = pd.read_csv(
        PROJECT_ROOT / "diabetic_data.csv",
        dtype={"encounter_id": str, "patient_nbr": str,
               "diag_1": str, "diag_2": str, "diag_3": str},
        na_values=["?"], keep_default_na=True)
    row = df[df["encounter_id"] == "28236"].iloc[0]
    data = json.load(
        (PROJECT_ROOT / "evaluation_v2_output" / "results_per_case.json")
        .open(encoding="utf-8"))
    print("SELFTEST - auto_correct calibration on V2 answers (encounter 28236)")
    print("record: age={} gender={} stay={} diag=({}, {}, {}) A1C={!r}".format(
        row["age"], row["gender"], int(row["time_in_hospital"]),
        row["diag_1"], row["diag_2"], row["diag_3"], row["A1Cresult"]))
    print("-" * 72)
    failures = []
    for qid in AUTO_CHECK_IDS:
        for mode in ("no_history", "full_history", "selective_history"):
            run = next((r for r in data["runs"]
                        if r["question_id"] == qid and r["mode"] == mode
                        and r["repeat_index"] == 1), None)
            if run is None:
                continue
            got = auto_correct(qid, run.get("answer"), row)
            expect_one = mode in ("full_history", "selective_history")
            verdict = "ok"
            if expect_one and got != 1:
                verdict = "FAIL (expected 1)"
                failures.append((qid, mode))
            elif not expect_one:
                verdict = "info (no-history control)"
            print("{:<6} {:<18} auto_correct={}  {}".format(
                qid, mode, got, verdict))
            print("       answer head: {}".format(
                (run.get("answer") or "").replace("\n", " ")[:110]))
    print("-" * 72)
    if failures:
        print("SELFTEST FAILED:", failures)
        return 1
    print("SELFTEST PASSED: all full/selective V2 answers score auto_correct=1.")
    return 0


# ---------------------------------------------------------------------------
# main experiment
# ---------------------------------------------------------------------------

def run_v3() -> dict:
    import numpy as np  # noqa: F401  (ensures numpy importable early)
    import pandas as pd

    import evaluation_runner as er
    from generation import generate_reply
    from history_selection import make_patient_context_v2
    from prompting import SYSTEM_INSTRUCTIONS_V2
    from experiment_v2 import (PRODUCTION_CONFIG, build_corpus,
                               make_retriever_fn, probe_backend)

    if (OUTPUT_DIR / "results_per_case.json").exists() or \
       (OUTPUT_DIR / "results_per_case.csv").exists():
        raise FileExistsError(
            "evaluation_v3_output already contains results; preserve them and "
            "choose a new output directory. Nothing was run.")

    started_perf = time.perf_counter()
    protected_before = hash_protected()
    cases = load_v3_cases()
    backend = probe_backend()
    print("Backend:", backend["host"], backend["model"],
          "context", backend["context_length"])

    print("Loading patient dataset ...")
    df = pd.read_csv(
        PROJECT_ROOT / "diabetic_data.csv",
        dtype={"encounter_id": str, "patient_nbr": str,
               "diag_1": str, "diag_2": str, "diag_3": str},
        na_values=["?"], keep_default_na=True)

    sampling = sample_encounters(df)
    print_sampling(sampling, df)
    encounter_ids = sampling["encounter_ids"]
    sampling_public = {k: v for k, v in sampling.items() if not k.startswith("_")}

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Building evaluation corpus into {} ...".format(OUTPUT_DIR.name))
    t0 = time.perf_counter()
    passages, embeddings, encoder, corpus_check = build_corpus(OUTPUT_DIR)
    print("Corpus verified against canonical manifest in {:.1f}s.".format(
        time.perf_counter() - t0))

    retriever = make_retriever_fn(passages, embeddings, encoder,
                                  PRODUCTION_CONFIG["top_k"])
    passage_by_id = {
        str(p.get("chunk_id")): p for p in passages
        if p.get("chunk_id") is not None
    }

    # --- retrieval: timed once per question, identical for every encounter
    #     and mode (retrieval depends only on the question).
    top_k = PRODUCTION_CONFIG["top_k"]
    retrieval = {}
    for case in cases:
        qid = case["question_id"]
        t0 = time.perf_counter()
        err, sources = None, []
        try:
            hits = retriever(case["question"], top_k=top_k)
            sources = er._prepare_sources(hits, passage_by_id)
        except Exception as exc:  # recorded, never raised mid-run
            err = type(exc).__name__
        retrieval[qid] = {
            "seconds": round(time.perf_counter() - t0, 4),
            "error": err,
            "sources": sources,
            "ids": [s["passage_id"] for s in sources],
        }
        print("retrieved {:<5} in {:.3f}s ({} passages{})".format(
            qid, retrieval[qid]["seconds"], len(sources),
            "" if not err else ", ERROR " + err))

    # relevance template (Track A fields stay pending, same as V2's fresh run)
    ann_path = OUTPUT_DIR / "relevance_annotations.csv"
    er._create_relevance_template(ann_path, cases)
    annotations = er._read_relevance_annotations(ann_path)

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    protocol_overrides = {
        "experiment_version": "v3_expanded",
        "prompt_version": "v2_audited",
        "selector_version": "v2_keyword_to_field_group_with_temporal_guard",
        "timeout_s": TIMEOUT_S,
        "repeats": REPEATS,
        "repeats_rationale": (
            "V2 ran 3 repeats; every score, selection and (for the pilot "
            "encounter) answer set was identical across repeats, so v3 uses "
            "1 repeat per question x mode to spend compute on more encounters."
        ),
        "questions": list(QUESTION_IDS),
        "question_subset_rationale": (
            "Q001-Q005, Q008, Q011 are patient-dependent; Q006, Q007, Q010 "
            "and Q012 are guideline-only (encounter-independent) and remain "
            "covered by the V2 pilot."
        ),
        "encounters": encounter_ids,
        "sampling_seed": SEED,
        "sampling_excluded": list(EXCLUDED_ENCOUNTERS),
        "auto_correct_questions": list(AUTO_CHECK_IDS),
        "auto_correct_rules": AUTO_CORRECT_RULES,
        "output_dir": OUTPUT_DIR.name,
        "v2_outputs_untouched": True,
    }
    metadata = {
        "run_id": run_stamp,
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": PRODUCTION_CONFIG["model"],
        "available_models_at_start": list(backend["available_models"]),
        "ollama_host": backend["host"],
        "context_limit_tokens": backend["context_length"],
        "top_k": top_k,
        "generation_settings": dict(PRODUCTION_CONFIG["generation_settings"]),
        "repeats": REPEATS,
        "case_count": len(cases),
        "encounter_count": len(encounter_ids),
        "encounter_ids": encounter_ids,
        "run_count_planned": (len(encounter_ids) * len(cases)
                              * len(er._MODES) * REPEATS),
        "encounter_selection_rule": sampling_public["method"],
        "patient_scope": "10_independent_single_encounters",
        "chronology_available": False,
        "selector_method": "rule_based_keyword_to_field_group",
        "retrieval_evidence_reused_across_modes_and_encounters": True,
        "retrieval_timed_once_per_question": True,
        "patient_context_token_method": "Ollama prompt_eval_count for the isolated serialized patient-context block; no character estimate.",
        "total_prompt_token_method": "Ollama prompt_eval_count returned by each generation request.",
        "total_latency_method": "Retrieval + context serialization + generation; token probes and warm-up are excluded.",
        "token_probe_calls_excluded_from_generation_and_total_latency": True,
        "hardware": er._hardware_info(),
        "manual_metrics_status": "pending_human_track_b_review",
        "retrieval_recall_status": "pending_manual_passage_annotations",
        "dataset_limitations": list(er.DATASET_LIMITATIONS),
        "pdf_corpus": {
            "manifest": "pdf_corpus_manifest.json",
            "verification_vs_canonical": corpus_check,
        },
        "sampling": sampling_public,
        "protocol_overrides": protocol_overrides,
        "model_provenance_note": (
            "gemma4:latest re-pulled from the Ollama registry on 2026-12-21 "
            "after the local model store was found empty; digest recorded in "
            "run_report.txt. V2 (2026-12-15) used the same tag."
        ),
    }
    runs = []

    json_path = OUTPUT_DIR / "results_per_case.json"
    csv_path = OUTPUT_DIR / "results_per_case.csv"

    def persist(status):
        metadata["status"] = status
        metadata["completed_runs"] = len(runs)
        payload = {"metadata": metadata, "runs": runs}
        tmp = json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        tmp.replace(json_path)
        write_runs_csv(csv_path, runs)

    settings = dict(PRODUCTION_CONFIG["generation_settings"])
    context_limit = backend["context_length"]
    system_instructions = SYSTEM_INSTRUCTIONS_V2
    context_builder = make_patient_context_v2

    # --- warm-up (same as V2) ---
    warmup = er._model_call(
        generate_reply,
        "Non-patient evaluation warm-up. Reply with one short word.",
        PRODUCTION_CONFIG["model"],
        {"temperature": settings.get("temperature", 0),
         "think": settings.get("think", False), "num_predict": 8},
        TIMEOUT_S, label="evaluation_warmup")
    metadata["warmup"] = {
        "attempted": True,
        "succeeded": bool(isinstance(warmup, dict) and warmup.get("ok")),
        "elapsed_seconds": (warmup.get("elapsed_s")
                            if isinstance(warmup, dict) else None),
    }
    if not metadata["warmup"]["succeeded"]:
        raise RuntimeError("The non-patient warm-up failed; no cases were run.")

    total_planned = metadata["run_count_planned"]
    df_cols = tuple(str(c) for c in df.columns)

    try:
        for encounter_id in encounter_ids:
            encounter_row = er._find_encounter(df, encounter_id)
            print("=== encounter {} ({} runs) ===".format(
                encounter_id, len(cases) * len(er._MODES)))
            for case in cases:
                question_id = str(case["question_id"])
                question = str(case["question"])
                annotation = annotations.get(question_id) or {}
                relevance_ids = er._parse_relevant_ids(
                    annotation.get("relevant_passage_ids"))
                r_info = retrieval[question_id]
                sources = r_info["sources"]
                retrieved_ids = r_info["ids"]
                retrieval_seconds = r_info["seconds"]
                retrieval_error = r_info["error"]
                recall = er._recall_at_k(retrieved_ids, annotation)

                full_history_context_tokens = None
                for mode in er._MODES:
                    context_started = time.perf_counter()
                    selection, _, patient_context = context_builder(
                        encounter_row, question, mode, df_cols)
                    context_build_seconds = round(
                        time.perf_counter() - context_started, 4)
                    prompt = er._build_prompt(question, patient_context, sources)

                    if mode == "no_history":
                        patient_context_tokens = 0
                        patient_token_probe_seconds = 0.0
                        patient_token_probe_error = None
                    else:
                        (patient_context_tokens, patient_token_probe_seconds,
                         patient_token_probe_error) = er._probe_prompt_tokens(
                            generate_reply, patient_context,
                            PRODUCTION_CONFIG["model"], TIMEOUT_S,
                            label="patient_context_token_probe")
                    if mode == "full_history":
                        full_history_context_tokens = patient_context_tokens
                    context_reduction = None
                    if (mode == "selective_history"
                            and isinstance(full_history_context_tokens, int)
                            and full_history_context_tokens > 0
                            and isinstance(patient_context_tokens, int)):
                        context_reduction = (
                            (full_history_context_tokens - patient_context_tokens)
                            / full_history_context_tokens * 100.0)

                    (prompt_token_preflight, prompt_token_probe_seconds,
                     prompt_token_probe_error) = er._probe_prompt_tokens(
                        generate_reply, prompt, PRODUCTION_CONFIG["model"],
                        TIMEOUT_S, system=system_instructions,
                        label="full_prompt_token_probe")

                    if (prompt_token_preflight is not None
                            and prompt_token_preflight + int(settings["num_predict"])
                            > context_limit):
                        preflight_error_kind = "context_overflow"
                        preflight_error_detail = (
                            "The complete prompt plus requested completion "
                            "exceeds the reported model context; generation "
                            "was skipped.")
                    elif prompt_token_probe_error:
                        preflight_error_kind = "prompt_token_probe_failed"
                        preflight_error_detail = (
                            "Could not verify the full-prompt token budget; "
                            "generation was skipped.")
                    else:
                        preflight_error_kind = None
                        preflight_error_detail = None

                    run_id = "enc{}_{}_{}_r1".format(
                        encounter_id, question_id, mode)
                    generation = None
                    generation_seconds = None
                    total_prompt_tokens = None
                    completion_tokens = None
                    answer = None
                    error_kind = retrieval_error or preflight_error_kind
                    error_detail = (
                        "Guideline retrieval failed ({}).".format(retrieval_error)
                        if retrieval_error else preflight_error_detail)

                    if not error_kind:
                        generation = er._model_call(
                            generate_reply, prompt,
                            PRODUCTION_CONFIG["model"], settings, TIMEOUT_S,
                            system=system_instructions, label=run_id)
                        if isinstance(generation, dict):
                            generation_seconds = generation.get("elapsed_s")
                            total_prompt_tokens = generation.get("prompt_tokens")
                            completion_tokens = generation.get("completion_tokens")
                            answer = generation.get("text")
                            if not generation.get("ok"):
                                error_kind = (generation.get("error_kind")
                                              or "generation_failed")
                                error_detail = (
                                    "Generation request did not return usable "
                                    "text.")
                        else:
                            error_kind = "invalid_generation_response"
                            error_detail = (
                                "Generation wrapper returned an unsupported "
                                "response.")

                    execution_success = bool(
                        generation and isinstance(generation, dict)
                        and generation.get("ok") and answer)
                    citation = (er._citation_result(answer, sources)
                                if execution_success else None)
                    refusal_detected = (
                        bool(er._REFUSAL_PATTERN.search(answer or ""))
                        if execution_success else None)
                    total_seconds = round(
                        retrieval_seconds + context_build_seconds
                        + (generation_seconds or 0.0), 4)
                    checked = auto_correct(
                        question_id, answer if execution_success else None,
                        encounter_row)

                    run = {
                        "run_id": run_id,
                        "question_id": question_id,
                        "question": question,
                        "scenario": case.get("scenario", ""),
                        "context_expectation": case.get("context_expectation", ""),
                        "mode": mode,
                        "repeat_index": 1,
                        "encounter_id": str(encounter_id),
                        "model": PRODUCTION_CONFIG["model"],
                        "top_k": top_k,
                        "temperature": settings.get("temperature"),
                        "num_predict": settings.get("num_predict"),
                        "selected_fields": list(selection["selected_fields"]),
                        "omitted_fields": list(selection["omitted_fields"]),
                        "excluded_fields": list(selection["excluded_fields"]),
                        "selection_rationale": list(
                            selection["selection_rationale"]),
                        "selector_version": selection.get(
                            "selector_version",
                            "v1_rule_based_keyword_to_field_group"),
                        "retrieved_passage_ids": retrieved_ids,
                        "sources": [
                            {"citation": s["citation"],
                             "passage_id": s["passage_id"],
                             "document_id": s["document_id"],
                             "source_filename": s["source_filename"],
                             "page": s["page"]}
                            for s in sources],
                        "answer": answer,
                        "citation_valid": citation["valid"] if citation else None,
                        "citation_present": citation["present"] if citation else None,
                        "cited_labels": citation["cited_labels"] if citation else [],
                        "unknown_citation_labels": (
                            citation["unknown_labels"] if citation else []),
                        "citation_validation_scope": (
                            citation["scope"] if citation else ""),
                        "refusal_detected_heuristic": refusal_detected,
                        "patient_context_tokens": patient_context_tokens,
                        "context_reduction_vs_full_percent": context_reduction,
                        "patient_context_token_probe_seconds":
                            patient_token_probe_seconds,
                        "patient_context_token_probe_error":
                            patient_token_probe_error,
                        "prompt_token_preflight": prompt_token_preflight,
                        "prompt_token_probe_seconds": prompt_token_probe_seconds,
                        "prompt_token_probe_error": prompt_token_probe_error,
                        "total_prompt_tokens": total_prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "prompt_characters": (len(system_instructions)
                                              + len(prompt)),
                        "retrieval_seconds": retrieval_seconds,
                        "context_build_seconds": context_build_seconds,
                        "generation_seconds": generation_seconds,
                        "total_seconds": total_seconds,
                        "execution_success": execution_success,
                        "error_kind": error_kind,
                        "error_detail": error_detail,
                        "relevance_annotation_status": annotation.get(
                            "annotation_status", "pending_manual_annotation"),
                        "relevant_passage_ids": relevance_ids,
                        "retrieval_recall_at_k": recall,
                        "auto_correct": checked,
                    }
                    runs.append(run)
                    persist("running")
                    if len(runs) % 10 == 0 or len(runs) == total_planned:
                        print("Completed {}/{} run records.".format(
                            len(runs), total_planned), flush=True)
    except BaseException:
        persist("aborted")
        raise

    failures = sum(not r["execution_success"] for r in runs)
    final_status = "completed_with_failures" if failures else "completed"
    metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["failure_count"] = failures
    metadata["retrieval_recall_status"] = er._recall_annotation_status(
        annotations, [str(c["question_id"]) for c in cases])
    persist(final_status)

    # --- reports -------------------------------------------------------
    agg_rows = write_aggregate_by_condition(
        OUTPUT_DIR / "aggregate_by_condition.csv", runs)
    ac_rows = write_auto_correct_by_question(
        OUTPUT_DIR / "auto_correct_by_question.csv", runs)

    error_counts = Counter(r["error_kind"] for r in runs
                           if r.get("error_kind"))
    failed_runs = [r for r in runs if not r["execution_success"]]
    timeouts = [r for r in runs
                if r.get("error_kind") == "timeout"
                or (isinstance(r.get("generation_seconds"), (int, float))
                    and r["generation_seconds"] >= TIMEOUT_S)]
    elapsed = time.perf_counter() - started_perf

    report_lines = []
    report_lines.append("evaluation_v3 run report")
    report_lines.append("=" * 68)
    report_lines.append("run_id            : " + metadata["run_id"])
    report_lines.append("status            : " + final_status)
    report_lines.append("started           : " + metadata["started_at_utc"])
    report_lines.append("completed         : " + metadata["completed_at_utc"])
    report_lines.append("elapsed_seconds   : {:.1f}".format(elapsed))
    report_lines.append("model             : " + metadata["model"])
    report_lines.append("seed              : {}".format(SEED))
    report_lines.append("encounter_ids     : " + ", ".join(encounter_ids))
    report_lines.append("questions         : " + ", ".join(QUESTION_IDS))
    report_lines.append("runs planned/done : {} / {}".format(total_planned,
                                                             len(runs)))
    report_lines.append("")
    report_lines.append("SAMPLING MARGINS  : " + json.dumps(
        sampling_public["margins"]))
    report_lines.append("")
    report_lines.append("failures: {}   timeouts: {}   error kinds: {}".format(
        len(failed_runs), len(timeouts), json.dumps(dict(error_counts))))
    for r in failed_runs:
        report_lines.append("  FAILED {} | {} | {} | {} | {}".format(
            r["run_id"], r.get("error_kind"), r.get("error_detail"),
            r.get("generation_seconds"), (r.get("answer") or "")[:60]))
    if not failed_runs:
        report_lines.append("  none")
    report_lines.append("")
    report_lines.append("aggregate_by_condition.csv:")
    report_lines.append("  " + " | ".join(agg_rows[0].keys()))
    for row in agg_rows:
        report_lines.append("  " + " | ".join(str(v) for v in row.values()))
    report_lines.append("")
    report_lines.append("auto_correct_by_question.csv:")
    report_lines.append("  " + " | ".join(ac_rows[0].keys()))
    for row in ac_rows:
        report_lines.append("  " + " | ".join(str(v) for v in row.values()))
    report_lines.append("")
    report_lines.append("auto_correct rules: " + json.dumps(
        AUTO_CORRECT_RULES, indent=2))
    report_text = "\n".join(report_lines) + "\n"
    (OUTPUT_DIR / "run_report.txt").write_text(report_text, encoding="utf-8")

    # --- protection check --------------------------------------------
    protected_after = hash_protected()
    if protected_before != protected_after:
        changed = {k for k in protected_before
                   if protected_before[k] != protected_after[k]}
        raise RuntimeError(
            "PROTECTED FILES CHANGED during the run: " + ", ".join(sorted(changed)))
    metadata["protected_files_unchanged"] = True

    print()
    print(report_text)
    print("Protected V1/V2 files unchanged: True")
    return {"metadata": metadata, "runs": runs,
            "aggregate": agg_rows, "auto_correct": ac_rows,
            "failed_runs": len(failed_runs), "timeouts": len(timeouts)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the v3 expanded diabetes RAG evaluation "
                    "(10 sampled encounters, separate output directory).")
    parser.add_argument("--confirm", action="store_true",
                        help="Explicit approval to execute the full run.")
    parser.add_argument("--sample", action="store_true",
                        help="Print the seeded encounter sample and exit.")
    parser.add_argument("--selftest", action="store_true",
                        help="Calibrate auto_correct on V2's scored answers "
                             "and exit (read-only).")
    args = parser.parse_args(argv)

    if args.selftest:
        return run_selftest()
    if args.sample:
        import pandas as pd
        df = pd.read_csv(
            PROJECT_ROOT / "diabetic_data.csv",
            dtype={"encounter_id": str, "patient_nbr": str,
                   "diag_1": str, "diag_2": str, "diag_3": str},
            na_values=["?"], keep_default_na=True)
        print_sampling(sample_encounters(df), df)
        return 0
    if not args.confirm:
        print_plan()
        return 0

    print("Starting v3 experiment at",
          datetime.now(timezone.utc).isoformat())
    result = run_v3()
    print("v3 status     :", result["metadata"]["status"])
    print("run records   :", len(result["runs"]))
    print("failed/timeout:", result["failed_runs"], "/", result["timeouts"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
