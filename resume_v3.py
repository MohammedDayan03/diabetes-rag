#!/usr/bin/env python
"""Resume the aborted evaluation_v3 run without rebuilding the corpus.

Context
-------
The first ``experiment_v3.py --confirm`` run was stopped at 143/210 records
(status "running", one timeout: ``enc23033874_Q005_no_history_r1``). This
script completes THAT run in place:

  * keeps every good record verbatim (142 records),
  * reruns the failed/timeout record(s) (the old failed record is archived
    in metadata["resume"]["rerun_records"], never silently dropped),
  * fills the missing (encounter, question, mode) triples (67),
  * reuses the corpus artifacts already verified in run 1
    (pdf_extension_passages.json / pdf_extension_embeddings.npy +
     final_passages.json / guideline_embeddings.npy) - no 9-minute rebuild,
  * rewrites results_per_case.json/.csv, aggregate_by_condition.csv,
    auto_correct_by_question.csv and run_report.txt for the full 210 records,
  * re-hashes every protected V1/V2 file before and after (same guard as
    experiment_v3.py).

Same protocol, model settings and selector as V2/V3: gemma4:latest,
temperature 0, num_predict 900, think false, top_k 5, timeout 300 s,
SYSTEM_INSTRUCTIONS_V2, select_fields_v2, seed 20261221.

Usage
-----
    .venv\\Scripts\\python.exe resume_v3.py            # dry-run plan
    .venv\\Scripts\\python.exe resume_v3.py --confirm  # execute the resume
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import experiment_v3 as v3

PROJECT_ROOT = v3.PROJECT_ROOT
OUTPUT_DIR = v3.OUTPUT_DIR
TIMEOUT_S = v3.TIMEOUT_S


def _load_dataset():
    import pandas as pd
    return pd.read_csv(
        PROJECT_ROOT / "diabetic_data.csv",
        dtype={"encounter_id": str, "patient_nbr": str,
               "diag_1": str, "diag_2": str, "diag_3": str},
        na_values=["?"], keep_default_na=True)


def load_payload() -> dict:
    path = OUTPUT_DIR / "results_per_case.json"
    if not path.exists():
        raise FileNotFoundError(
            "No results_per_case.json in {}; nothing to resume.".format(
                OUTPUT_DIR.name))
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def plan(payload: dict) -> dict:
    """Split existing records into keep / rerun / missing."""
    runs = payload["runs"]
    metadata = payload["metadata"]
    encounter_ids = [str(e) for e in metadata["encounter_ids"]]
    if encounter_ids != [str(s) for s in
                         v3.sample_encounters(_load_dataset())["encounter_ids"]]:
        raise RuntimeError("Seeded sample no longer matches run metadata.")

    good = [r for r in runs if r.get("execution_success")]
    failed = [r for r in runs if not r.get("execution_success")]
    good_keys = {(r["encounter_id"], r["question_id"], r["mode"])
                 for r in good}
    planned = [(eid, qid, mode)
               for eid in encounter_ids
               for qid in v3.QUESTION_IDS
               for mode in ("no_history", "full_history", "selective_history")]
    missing = [t for t in planned if t not in good_keys]
    rerun_keys = {(r["encounter_id"], r["question_id"], r["mode"])
                  for r in failed}
    to_run = [t for t in planned if t in missing or t in rerun_keys]
    return {
        "planned": planned,
        "keep": good,
        "failed": failed,
        "to_run": to_run,
        "metadata": metadata,
        "encounter_ids": encounter_ids,
    }


def print_plan(p: dict) -> None:
    print("RESUME PLAN (dry run - nothing executed without --confirm)")
    print("=" * 68)
    print("output directory     :", OUTPUT_DIR.name)
    print("records to keep      : {} (verbatim)".format(len(p["keep"])))
    print("records to rerun     : {} (failed/timeout)".format(len(p["failed"])))
    for r in p["failed"]:
        print("   {} | {}".format(r["run_id"], r.get("error_kind")))
    print("records missing      : {}".format(
        len(p["planned"]) - len({(r["encounter_id"], r["question_id"],
                                  r["mode"]) for r in p["keep"]})
        - len({(r["encounter_id"], r["question_id"], r["mode"])
               for r in p["failed"]})))
    print("records to run total : {} (of {} planned)".format(
        len(p["to_run"]), len(p["planned"])))
    print("corpus               : reloaded from saved artifacts (no rebuild)")
    print("=" * 68)
    print("To run:  .venv\\Scripts\\python.exe resume_v3.py --confirm")


def resume(p: dict) -> dict:
    import numpy as np
    import pandas as pd
    from sentence_transformers import SentenceTransformer

    import evaluation_runner as er
    from generation import generate_reply
    from history_selection import make_patient_context_v2
    from prompting import SYSTEM_INSTRUCTIONS_V2
    from experiment_v2 import (PRODUCTION_CONFIG, make_retriever_fn,
                               probe_backend, verify_corpus_against_canonical)

    metadata = p["metadata"]
    runs = list(p["keep"])
    started_perf = time.perf_counter()
    protected_before = v3.hash_protected()

    backend = probe_backend()
    print("Backend:", backend["host"], backend["model"],
          "context", backend["context_length"])

    df = _load_dataset()
    sampling = v3.sample_encounters(df)
    encounter_ids = [str(e) for e in sampling["encounter_ids"]]
    assert encounter_ids == p["encounter_ids"], "sample mismatch"

    # --- corpus: reload run-1 artifacts (identical to what build returned)
    print("Reloading corpus artifacts (no rebuild) ...")
    with (PROJECT_ROOT / "final_passages.json").open(encoding="utf-8") as fh:
        base_passages = json.load(fh)
    base_embeddings = np.load(PROJECT_ROOT / "guideline_embeddings.npy")
    with (OUTPUT_DIR / "pdf_extension_passages.json").open(
            encoding="utf-8") as fh:
        supp_passages = json.load(fh)
    supp_embeddings = np.load(OUTPUT_DIR / "pdf_extension_embeddings.npy")
    if supp_embeddings.ndim != 2 or supp_embeddings.shape[0] != len(supp_passages):
        raise RuntimeError("Saved extension embeddings misaligned.")
    passages = list(base_passages) + list(supp_passages)
    embeddings = np.vstack((base_embeddings, supp_embeddings))
    if embeddings.shape[0] != len(passages) or not np.isfinite(embeddings).all():
        raise RuntimeError("Combined corpus failed validation.")
    corpus_check = verify_corpus_against_canonical(
        OUTPUT_DIR / "pdf_corpus_manifest.json")
    if not corpus_check.get("verified"):
        raise RuntimeError("Corpus manifest check failed: {}".format(
            corpus_check))
    print("Corpus reloaded: {} passages ({} base + {} supplemental).".format(
        len(passages), len(base_passages), len(supp_passages)))

    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    top_k = PRODUCTION_CONFIG["top_k"]
    retriever = make_retriever_fn(passages, embeddings, encoder, top_k)
    passage_by_id = {str(pg.get("chunk_id")): pg for pg in passages
                     if pg.get("chunk_id") is not None}

    # --- retrieval: recompute once per question; must match run 1 exactly
    cases = v3.load_v3_cases()
    retrieval = {}
    for case in cases:
        qid = case["question_id"]
        t0 = time.perf_counter()
        err, sources = None, []
        try:
            hits = retriever(case["question"], top_k=top_k)
            sources = er._prepare_sources(hits, passage_by_id)
        except Exception as exc:
            err = type(exc).__name__
        ids = [s["passage_id"] for s in sources]
        prior = {tuple(r["retrieved_passage_ids"])
                 for r in p["keep"] + p["failed"]
                 if r["question_id"] == qid}
        if prior and tuple(ids) not in prior:
            raise RuntimeError(
                "Retrieval for {} differs from run 1: {} vs {}".format(
                    qid, ids, sorted(prior)))
        retrieval[qid] = {"seconds": round(time.perf_counter() - t0, 4),
                          "error": err, "sources": sources, "ids": ids}
        print("retrieved {:<5} in {:.3f}s (matches run 1)".format(
            qid, retrieval[qid]["seconds"]))

    annotations = er._read_relevance_annotations(
        OUTPUT_DIR / "relevance_annotations.csv")

    # --- full-history context tokens already known for completed records
    full_tok = {(r["encounter_id"], r["question_id"]):
                r.get("patient_context_tokens")
                for r in runs if r["mode"] == "full_history"}

    settings = dict(PRODUCTION_CONFIG["generation_settings"])
    context_limit = backend["context_length"]
    system_instructions = SYSTEM_INSTRUCTIONS_V2
    context_builder = make_patient_context_v2
    df_cols = tuple(str(c) for c in df.columns)

    # --- warm-up (same as V2/V3 protocol)
    warmup = er._model_call(
        generate_reply,
        "Non-patient evaluation warm-up. Reply with one short word.",
        PRODUCTION_CONFIG["model"],
        {"temperature": settings.get("temperature", 0),
         "think": settings.get("think", False), "num_predict": 8},
        TIMEOUT_S, label="evaluation_warmup")
    if not (isinstance(warmup, dict) and warmup.get("ok")):
        raise RuntimeError("The non-patient warm-up failed; nothing was run.")
    print("Warm-up ok in {:.1f}s.".format(warmup.get("elapsed_s", -1)))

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
        v3.write_runs_csv(csv_path, runs)

    metadata["resume"] = {
        "resumed_at_utc": datetime.now(timezone.utc).isoformat(),
        "reason": ("first run stopped at {} records with {} failure(s); "
                   "this resume keeps good records verbatim, reruns "
                   "failures and fills missing triples".format(
                       len(p["keep"]) + len(p["failed"]), len(p["failed"]))),
        "records_kept": len(p["keep"]),
        "rerun_records": [{"run_id": r["run_id"],
                           "prior_error_kind": r.get("error_kind"),
                           "prior_error_detail": r.get("error_detail")}
                          for r in p["failed"]],
        "corpus_rebuild_skipped": True,
    }
    persist("running")

    total_planned = len(p["planned"])
    to_run = set(p["to_run"])
    mode_index = {m: i for i, m in enumerate(er._MODES)}
    q_index = {q: i for i, q in enumerate(v3.QUESTION_IDS)}
    e_index = {e: i for i, e in enumerate(encounter_ids)}

    print("Running {} records ({} kept + {} = {})...".format(
        len(p["to_run"]), len(p["keep"]), len(p["to_run"]), total_planned))

    try:
        for encounter_id in encounter_ids:
            todo = [t for t in p["to_run"] if t[0] == encounter_id]
            if not todo:
                continue
            encounter_row = er._find_encounter(df, encounter_id)
            print("=== encounter {} ({} runs) ===".format(
                encounter_id, len(todo)))
            for case in cases:
                question_id = str(case["question_id"])
                question = str(case["question"])
                for mode in er._MODES:
                    if (encounter_id, question_id, mode) not in to_run:
                        continue
                    annotation = annotations.get(question_id) or {}
                    relevance_ids = er._parse_relevant_ids(
                        annotation.get("relevant_passage_ids"))
                    r_info = retrieval[question_id]
                    sources = r_info["sources"]
                    retrieved_ids = r_info["ids"]
                    retrieval_seconds = r_info["seconds"]
                    retrieval_error = r_info["error"]
                    recall = er._recall_at_k(retrieved_ids, annotation)

                    context_started = time.perf_counter()
                    selection, _, patient_context = context_builder(
                        encounter_row, question, mode, df_cols)
                    context_build_seconds = round(
                        time.perf_counter() - context_started, 4)
                    prompt = er._build_prompt(question, patient_context,
                                              sources)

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
                        full_tok[(encounter_id, question_id)] = (
                            patient_context_tokens)
                    context_reduction = None
                    if mode == "selective_history":
                        ft = full_tok.get((encounter_id, question_id))
                        if (isinstance(ft, int) and ft > 0
                                and isinstance(patient_context_tokens, int)):
                            context_reduction = (
                                (ft - patient_context_tokens) / ft * 100.0)

                    (prompt_token_preflight, prompt_token_probe_seconds,
                     prompt_token_probe_error) = er._probe_prompt_tokens(
                        generate_reply, prompt, PRODUCTION_CONFIG["model"],
                        TIMEOUT_S, system=system_instructions,
                        label="full_prompt_token_probe")

                    if (prompt_token_preflight is not None
                            and prompt_token_preflight
                            + int(settings["num_predict"]) > context_limit):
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
                        "Guideline retrieval failed ({}).".format(
                            retrieval_error)
                        if retrieval_error else preflight_error_detail)

                    if not error_kind:
                        generation = er._model_call(
                            generate_reply, prompt,
                            PRODUCTION_CONFIG["model"], settings, TIMEOUT_S,
                            system=system_instructions, label=run_id)
                        if isinstance(generation, dict):
                            generation_seconds = generation.get("elapsed_s")
                            total_prompt_tokens = generation.get(
                                "prompt_tokens")
                            completion_tokens = generation.get(
                                "completion_tokens")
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
                    checked = v3.auto_correct(
                        question_id, answer if execution_success else None,
                        encounter_row)

                    run = {
                        "run_id": run_id,
                        "question_id": question_id,
                        "question": question,
                        "scenario": case.get("scenario", ""),
                        "context_expectation": case.get("context_expectation",
                                                        ""),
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
                        "citation_valid": (citation["valid"]
                                           if citation else None),
                        "citation_present": (citation["present"]
                                             if citation else None),
                        "cited_labels": (citation["cited_labels"]
                                         if citation else []),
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
                        "prompt_token_probe_seconds":
                            prompt_token_probe_seconds,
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
                            "annotation_status",
                            "pending_manual_annotation"),
                        "relevant_passage_ids": relevance_ids,
                        "retrieval_recall_at_k": recall,
                        "auto_correct": checked,
                    }
                    # replace a prior failed record with the rerun, else append
                    runs[:] = [r for r in runs if r["run_id"] != run_id]
                    runs.append(run)
                    runs.sort(key=lambda r: (
                        e_index.get(r["encounter_id"], 999),
                        q_index.get(r["question_id"], 999),
                        mode_index.get(r["mode"], 999)))
                    persist("running")
                    print("  done {} ({}/{} total)".format(
                        run_id, len(runs), total_planned), flush=True)
    except BaseException:
        persist("aborted")
        raise

    # --- finalization ------------------------------------------------
    failures = sum(not r["execution_success"] for r in runs)
    final_status = "completed_with_failures" if failures else "completed"
    metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["failure_count"] = failures
    metadata["retrieval_recall_status"] = er._recall_annotation_status(
        annotations, [str(c["question_id"]) for c in cases])
    metadata["resume"]["records_final"] = len(runs)
    persist(final_status)

    if len(runs) != total_planned:
        raise RuntimeError("Expected {} records, have {}.".format(
            total_planned, len(runs)))

    agg_rows = v3.write_aggregate_by_condition(
        OUTPUT_DIR / "aggregate_by_condition.csv", runs)
    ac_rows = v3.write_auto_correct_by_question(
        OUTPUT_DIR / "auto_correct_by_question.csv", runs)

    error_counts = Counter(r["error_kind"] for r in runs if r.get("error_kind"))
    failed_runs = [r for r in runs if not r["execution_success"]]
    timeouts = [r for r in runs
                if r.get("error_kind") == "timeout"
                or (isinstance(r.get("generation_seconds"), (int, float))
                    and r["generation_seconds"] >= TIMEOUT_S)]
    elapsed = time.perf_counter() - started_perf

    report_lines = []
    report_lines.append("evaluation_v3 run report (resumed)")
    report_lines.append("=" * 68)
    report_lines.append("run_id            : " + metadata["run_id"])
    report_lines.append("status            : " + final_status)
    report_lines.append("started           : " + metadata["started_at_utc"])
    report_lines.append("resumed           : "
                        + metadata["resume"]["resumed_at_utc"])
    report_lines.append("completed         : " + metadata["completed_at_utc"])
    report_lines.append("resume elapsed    : {:.1f}s".format(elapsed))
    report_lines.append("model             : " + metadata["model"])
    report_lines.append("seed              : {}".format(v3.SEED))
    report_lines.append("encounter_ids     : " + ", ".join(encounter_ids))
    report_lines.append("questions         : " + ", ".join(v3.QUESTION_IDS))
    report_lines.append("runs planned/done : {} / {}".format(total_planned,
                                                             len(runs)))
    report_lines.append("records kept verbatim from the first run: {}".format(
        metadata["resume"]["records_kept"]))
    report_lines.append("records rerun (prior failures):")
    for r in metadata["resume"]["rerun_records"]:
        report_lines.append("   {} (prior: {})".format(
            r["run_id"], r["prior_error_kind"]))
    report_lines.append("corpus rebuild skipped: True (run-1 artifacts "
                        "reloaded, retrieval verified identical)")
    report_lines.append("")
    report_lines.append("SAMPLING MARGINS  : " + json.dumps(
        metadata["sampling"]["margins"]))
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
        v3.AUTO_CORRECT_RULES, indent=2))
    report_text = "\n".join(report_lines) + "\n"
    (OUTPUT_DIR / "run_report.txt").write_text(report_text, encoding="utf-8")

    protected_after = v3.hash_protected()
    if protected_before != protected_after:
        changed = {k for k in protected_before
                   if protected_before[k] != protected_after[k]}
        raise RuntimeError(
            "PROTECTED FILES CHANGED during the resume: "
            + ", ".join(sorted(changed)))
    metadata["protected_files_unchanged"] = True
    persist(final_status)  # persist the protection flag too

    print()
    print(report_text)
    print("Protected V1/V2 files unchanged: True")
    return {"metadata": metadata, "runs": runs,
            "failed_runs": len(failed_runs), "timeouts": len(timeouts)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Resume the aborted v3 run: rerun failures and fill "
                    "missing records without rebuilding the corpus.")
    parser.add_argument("--confirm", action="store_true",
                        help="Explicit approval to execute the resume.")
    args = parser.parse_args(argv)

    payload = load_payload()
    p = plan(payload)
    if not args.confirm:
        print_plan(p)
        return 0
    print("Starting v3 resume at",
          datetime.now(timezone.utc).isoformat())
    result = resume(p)
    print("v3 status     :", result["metadata"]["status"])
    print("run records   :", len(result["runs"]))
    print("failed/timeout:", result["failed_runs"], "/", result["timeouts"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
