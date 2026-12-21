#!/usr/bin/env python
"""v2 experiment launcher for the diabetes RAG study.

What this does
--------------
Runs the *audited* protocol (docs/experiment_protocol.md) into a **separate
output directory** (``evaluation_v2_output/``), reusing the original
experiment's design: the same 12 questions, the same three history modes,
three repeats each, the same patient encounter, the same model and generation
settings, and identical retrieval across modes.

Deliberate, documented deviations from the original run (recorded in run
metadata under ``protocol_overrides``):
  * prompt         = prompting.SYSTEM_INSTRUCTIONS_V2   (original preserved as V1)
  * selector       = history_selection.select_fields_v2  (original preserved as v1)
  * timeout_s      = 300.0                               (original 180.0; the two
                    selective-mode timeouts at Q010/Q012 r1 hit the 180 s cap)
  * post-run reports (citation audit, safety flags, metric gates) are generated
    into ``evaluation_v2_output/reports/``.

Safety rails (all verified by this script before and after the run):
  * the original outputs (``evaluation_with_all_22_pdfs/*``,
    ``review_packet/review_master.csv``) are SHA-256 hashed before the run and
    re-hashed afterwards; any change aborts with an error;
  * the runner itself refuses to write into a directory that already contains
    results (``FileExistsError`` in ``run_experiment``);
  * the experiment only runs with the explicit ``--confirm`` flag — without it
    this script prints the plan and exits (dry run). Nothing runs implicitly.

Usage
-----
    .venv\\Scripts\\python.exe experiment_v2.py            # DRY RUN: print plan
    .venv\\Scripts\\python.exe experiment_v2.py --confirm  # actually run

This is an informational research prototype, not a clinical decision system.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CANONICAL_DIR = PROJECT_ROOT / "evaluation_with_all_22_pdfs"
OUTPUT_DIR = PROJECT_ROOT / "evaluation_v2_output"
REPORT_DIR = OUTPUT_DIR / "reports"

# Files that must not change, ever, during a v2 run.
PROTECTED_FILES = (
    CANONICAL_DIR / "results_per_case.json",
    CANONICAL_DIR / "results_per_case.csv",
    CANONICAL_DIR / "evaluation_summary.md",
    CANONICAL_DIR / "relevance_annotations.csv",
    PROJECT_ROOT / "review_packet" / "review_master.csv",
    PROJECT_ROOT / "ragmed.ipynb",
    PROJECT_ROOT / "evaluation_runner.py",
)

# Verbatim from ragmed.ipynb cell 44 (controlled variables — unchanged).
PRODUCTION_CONFIG = {
    "retrieval_method": "VECTOR",
    "top_k": 5,
    "model": "gemma4:latest",
    "generation_settings": {
        "think": False,
        "temperature": 0,
        "num_predict": 900,
    },
    "citation_validator_enabled": True,
    "coverage_gate_enabled": True,
    "strict_regeneration_enabled": True,
}

# The ONLY documented protocol deviations vs the original run.
PROTOCOL_OVERRIDES = {
    "experiment_version": "v2_audited",
    "prompt_version": "v2_audited",
    "selector_version": "v2_keyword_to_field_group_with_temporal_guard",
    "timeout_s": 300.0,
    "original_timeout_s": 180.0,
    "timeout_change_rationale": (
        "The two selective-mode timeouts (Q010/Q012 repeat 1) hit the 180 s "
        "cap while the same prompts succeeded at 89.79/89.26 s and "
        "34.96/25.18 s on repeats 2/3; 300 s covers the observed tail "
        "without altering any other generation setting."
    ),
    "output_dir": str(OUTPUT_DIR.name),
    "original_experiment_untouched": True,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hash_protected() -> dict:
    out = {}
    for p in PROTECTED_FILES:
        out[str(p.relative_to(PROJECT_ROOT).as_posix())] = (
            sha256_file(p) if p.exists() else "MISSING"
        )
    return out


def load_cases() -> list:
    with (PROJECT_ROOT / "evaluation_cases.json").open(encoding="utf-8") as fh:
        spec = json.load(fh)
    cases = spec.get("cases") or []
    if len(cases) != 12:
        raise ValueError(
            "The v2 protocol requires the original 12 cases; found {}.".format(
                len(cases)
            )
        )
    return cases


def probe_backend() -> dict:
    """Read-only backend probe (logic mirrors ragmed.ipynb cell 47)."""
    import socket
    import urllib.request

    host = "http://127.0.0.1:11434"

    def http_json(url, payload=None, timeout=15):
        req = urllib.request.Request(
            url,
            data=(json.dumps(payload).encode() if payload is not None else None),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())

    hp = host.rsplit(":", 1)
    sock = socket.socket()
    sock.settimeout(3)
    rc = sock.connect_ex((hp[0].replace("http://", ""), int(hp[1])))
    sock.close()
    if rc != 0:
        raise RuntimeError(
            "Ollama backend not reachable at {} (connect_ex={}). "
            "Start it with `ollama serve`. No experiment was run.".format(host, rc)
        )
    tags = http_json(host + "/api/tags")
    available = [m.get("name") for m in tags.get("models", [])]
    target = PRODUCTION_CONFIG["model"]
    if not any(m == target or m.split(":")[0] == target.split(":")[0]
               for m in available):
        raise RuntimeError(
            "Configured model '{}' not found on the backend. Available: {}. "
            "Nothing is downloaded automatically.".format(target, available)
        )
    show = http_json(host + "/api/show", {"model": target})
    info = show.get("model_info", {})
    ctx = next(
        (v for k, v in info.items() if k.endswith(".context_length")), None
    )
    return {
        "host": host,
        "model": target,
        "context_length": ctx,
        "capabilities": show.get("capabilities", []),
        "available_models": available,
    }


def canonical_metadata() -> dict:
    with (CANONICAL_DIR / "results_per_case.json").open(encoding="utf-8") as fh:
        return json.load(fh)["metadata"]


def verify_corpus_against_canonical(new_manifest_path: Path) -> dict:
    """Abort if the rebuilt corpus differs from the original experiment's."""
    with (CANONICAL_DIR / "pdf_corpus_manifest.json").open(encoding="utf-8") as fh:
        old = json.load(fh)
    with new_manifest_path.open(encoding="utf-8") as fh:
        new = json.load(fh)
    keys = (
        "source_count",
        "base_passage_count",
        "supplemental_passage_count",
        "combined_passage_count",
        "exact_cleaned_text_duplicates_removed",
        "embedding_dimensions",
        "chunk_size_characters",
        "chunk_overlap_characters",
    )
    diffs = {k: {"original": old.get(k), "v2": new.get(k)}
             for k in keys if old.get(k) != new.get(k)}
    # per-source sha comparison (identity of every input document)
    old_src = {s["source_filename"]: s.get("sha256")
               for s in old.get("sources", [])}
    new_src = {s["source_filename"]: s.get("sha256")
               for s in new.get("sources", [])}
    if old_src != new_src:
        diffs["source_sha256"] = {
            "only_original": sorted(set(old_src) - set(new_src)),
            "only_v2": sorted(set(new_src) - set(old_src)),
            "changed": sorted(
                k for k in set(old_src) & set(new_src) if old_src[k] != new_src[k]
            ),
        }
    if diffs:
        raise RuntimeError(
            "Rebuilt corpus differs from the canonical experiment corpus; "
            "aborting (retrieval would not be comparable). Diffs: "
            + json.dumps(diffs, indent=2)
        )
    return {"verified": True, "compared_keys": list(keys),
            "source_count": new.get("source_count")}


def build_corpus(output_dir: Path):
    """Rebuild the 22-PDF evaluation corpus into the NEW output dir."""
    from evaluation_pdf_corpus import build_pdf_corpus
    from passage_cleaning import _clean_passage_text, _meaningful_word_count

    with (PROJECT_ROOT / "final_passages.json").open(encoding="utf-8") as fh:
        base_passages = json.load(fh)
    import numpy as np
    base_embeddings = np.load(PROJECT_ROOT / "guideline_embeddings.npy")

    # Select exactly the 22 source documents of the canonical run.
    with (CANONICAL_DIR / "pdf_corpus_manifest.json").open(encoding="utf-8") as fh:
        manifest = json.load(fh)
    wanted = {s["source_filename"].casefold()
              for s in manifest.get("sources", [])}
    pdf_paths = sorted(
        (p for p in PROJECT_ROOT.glob("*.pdf") if p.name.casefold() in wanted),
        key=lambda p: p.name.casefold(),
    )
    if len(pdf_paths) != len(wanted):
        raise FileNotFoundError(
            "Expected {} canonical PDFs in {}; found {}.".format(
                len(wanted), PROJECT_ROOT, len(pdf_paths)
            )
        )

    from sentence_transformers import SentenceTransformer
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    encoder = SentenceTransformer(model_name)
    passages, embeddings, new_manifest = build_pdf_corpus(
        pdf_paths=pdf_paths,
        existing_passages=base_passages,
        existing_embeddings=base_embeddings,
        embedding_model=encoder,
        tokenizer=encoder.tokenizer,
        max_seq_length=encoder.max_seq_length,
        clean_passage_text=_clean_passage_text,
        meaningful_word_count=_meaningful_word_count,
        output_dir=output_dir,
    )
    verification = verify_corpus_against_canonical(
        output_dir / "pdf_corpus_manifest.json"
    )
    return passages, embeddings, encoder, verification


def make_retriever_fn(passages, embeddings, encoder, top_k: int):
    """retrieve_guidelines compatible with the runner (identical maths to the
    notebook: normalized dot product, descending; stable tie-break added by
    retrieval.rank_topk — documented in retrieval.py)."""
    import numpy as np
    from retrieval import query_construction, rank_topk

    def retrieve_guidelines(question, top_k=top_k):
        query = query_construction(question)
        qv = encoder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )[0]
        indices = rank_topk(embeddings, qv, top_k)
        results = []
        for rank, idx in enumerate(indices, start=1):
            p = passages[int(idx)]
            results.append({
                "rank": rank,
                "score": float(np.dot(embeddings[int(idx)], qv)),
                "chunk_id": p["chunk_id"],
                "parent_chunk_id": p.get("parent_chunk_id"),
                "document_id": p["document_id"],
                "source_filename": p["source_filename"],
                "pdf_page_number": p["pdf_page_number"],
                "chunk_text": p["chunk_text"],
            })
        return results

    return retrieve_guidelines


def run_experiment_v2() -> dict:
    import pandas as pd

    import evaluation_runner as er
    from generation import generate_reply
    from history_selection import make_patient_context_v2
    from prompting import SYSTEM_INSTRUCTIONS_V2

    if (OUTPUT_DIR / "results_per_case.json").exists():
        raise FileExistsError(
            "evaluation_v2_output already contains results; preserve them and "
            "choose a new output directory. Nothing was run."
        )

    protected_before = hash_protected()
    cases = load_cases()
    backend = probe_backend()
    canon = canonical_metadata()

    print("Loading patient dataset ...")
    df = pd.read_csv(
        PROJECT_ROOT / "diabetic_data.csv",
        dtype={
            "encounter_id": str, "patient_nbr": str,
            "diag_1": str, "diag_2": str, "diag_3": str,
        },
        na_values=["?"],
        keep_default_na=True,
    )
    encounter_id = canon["encounter_id"]  # same encounter as the original run

    print("Building evaluation corpus into {} ...".format(OUTPUT_DIR.name))
    t0 = time.perf_counter()
    passages, embeddings, encoder, corpus_check = build_corpus(OUTPUT_DIR)
    print("Corpus verified against canonical manifest in {:.1f}s.".format(
        time.perf_counter() - t0
    ))

    result = er.run_experiment(
        dataframe=df,
        evaluation_cases=cases,
        final_passages=passages,
        production_config=PRODUCTION_CONFIG,
        backend_info=backend,
        ollama_host=backend["host"],
        retrieve_guidelines=make_retriever_fn(
            passages, embeddings, encoder, PRODUCTION_CONFIG["top_k"]
        ),
        generate_reply=generate_reply,
        output_dir=OUTPUT_DIR,
        repeats=3,
        timeout_s=PROTOCOL_OVERRIDES["timeout_s"],
        encounter_id=encounter_id,
        corpus_metadata={
            "manifest": "pdf_corpus_manifest.json",
            "verification_vs_canonical": corpus_check,
        },
        system_instructions=SYSTEM_INSTRUCTIONS_V2,
        context_builder=make_patient_context_v2,
        protocol_overrides=PROTOCOL_OVERRIDES,
    )

    protected_after = hash_protected()
    if protected_before != protected_after:
        changed = {
            k for k in protected_before
            if protected_before[k] != protected_after[k]
        }
        raise RuntimeError(
            "PROTECTED FILES CHANGED during the run: " + ", ".join(sorted(changed))
        )
    result["protected_files_unchanged"] = True
    result["protected_hashes"] = protected_after

    write_post_run_reports(result)
    return result


# ---------------------------------------------------------------------------
# post-run reports (read the new run only; never touch the original outputs)
# ---------------------------------------------------------------------------

def write_post_run_reports(result: dict) -> None:
    import citation_audit
    import metrics_report as mr

    runs = result["runs"]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # combined passages for chunk_text lookup (level 3/4 need passage text)
    with (OUTPUT_DIR / "pdf_extension_passages.json").open(encoding="utf-8") as fh:
        ext = json.load(fh)
    with (PROJECT_ROOT / "final_passages.json").open(encoding="utf-8") as fh:
        base = json.load(fh)
    by_id = {p["chunk_id"]: p for p in list(base) + list(ext)}

    audit_rows = []
    for run in runs:
        if not run.get("execution_success"):
            continue
        sources = []
        for src in run.get("sources", []):
            passage = by_id.get(src["passage_id"], {})
            sources.append({
                "citation": src["citation"],
                "passage_id": src["passage_id"],
                "chunk_text": passage.get("chunk_text", ""),
            })
        audit_rows.append({
            "run_id": run["run_id"],
            "question_id": run["question_id"],
            "audit": citation_audit.audit_run(
                run["question"], run.get("answer") or "", sources
            ),
        })
    citation_audit.write_report(
        audit_rows, REPORT_DIR / "citation_audit.csv"
    )

    # metric gate: relevance annotations for the NEW run (fresh templates)
    ann_path = OUTPUT_DIR / "relevance_annotations.csv"
    annotations = mr.load_csv(ann_path) if ann_path.exists() else []
    required = sorted({r["question_id"] for r in runs})
    gate = mr.retrieval_relevance_gate(annotations, required)

    # human answer-quality (Track B): recorded packet scores, kept separate
    # from what this gate can actually compute (never derived from scores)
    packet_path = PROJECT_ROOT / "review_packet_v2" / "answer_review_v2.csv"
    packet = mr.review_packet_status(packet_path)
    packet_validation = None
    if packet is not None:
        packet_validation = mr.validate_review_scores(
            mr.load_csv(str(packet_path)), runs
        )
    (REPORT_DIR / "metrics_gate.txt").write_text(
        "Metric availability for evaluation_v2_output\n"
        + "=" * 44 + "\n"
        + mr.gate_report(annotations, required, runs) + "\n\n"
        + "Hit@5 / P@5 status: "
        + ("COMPUTABLE" if gate["computed"] else gate["reason"]) + "\n"
        + "Blocking questions: " + json.dumps(gate["blocking_questions"])
        + "\n\n"
        + mr.track_b_status_report(packet, packet_validation) + "\n",
        encoding="utf-8",
    )

    # safety flags (deterministic flags for HUMAN review, not verdicts)
    import csv as _csv
    with (REPORT_DIR / "safety_flags.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        w = _csv.DictWriter(fh, fieldnames=[
            "run_id", "question_id", "mode",
            "refusal_detected", "flag_refusal_with_dosing",
            "dose_like_numbers", "origin_flag_patient_fact",
            "severity", "judgment_origin", "note",
        ])
        w.writeheader()
        for run in runs:
            if not run.get("execution_success"):
                continue
            refusal = mr.flag_refusal_with_dosing(run.get("answer") or "")
            origin = mr.audit_patient_fact_origin(run)
            w.writerow({
                "run_id": run["run_id"],
                "question_id": run["question_id"],
                "mode": run["mode"],
                "refusal_detected": refusal["refusal_detected"],
                "flag_refusal_with_dosing": refusal["flag_refusal_with_dosing"],
                "dose_like_numbers": "; ".join(refusal["dose_like_numbers"]),
                "origin_flag_patient_fact": origin.get("flag", ""),
                "severity": refusal["severity"],
                "judgment_origin": refusal["judgment_origin"],
                "note": refusal["note"],
            })

    # answer stability across repeats (methodology metric)
    stability = mr.answer_stability(runs)
    (REPORT_DIR / "answer_stability.json").write_text(
        json.dumps(stability, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # context reduction: BOTH policies, side by side, explicitly labelled
    reduction = mr.paired_context_reduction(runs, unit="repeat")
    (REPORT_DIR / "context_reduction.json").write_text(
        json.dumps(reduction, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # latency by policy (all runs / successful / successful excluding timeouts)
    timeout_ids = {
        r["question_id"] for r in runs if not r.get("execution_success")
    }
    latency_rows = []
    for mode in mr.MODES:
        sub = [r for r in runs if r["mode"] == mode]
        excl = [r for r in sub if r["question_id"] not in timeout_ids]
        for policy, rows in (
            ("all_runs", sub),
            ("successful_runs_only",
             [r for r in sub if r.get("execution_success")]),
            ("successful_excluding_failed_questions", excl),
        ):
            latency_rows.append({
                "mode": mode, "policy": policy, "n": len(rows),
                "mean_total_latency_s": mr.mean_over_successful(
                    rows, "total_seconds"
                )["mean"] if policy != "all_runs" else (
                    sum(r.get("total_seconds") or 0 for r in rows) / len(rows)
                    if rows else None
                ),
                "mean_generation_latency_s": (
                    sum(r.get("generation_seconds") or 0 for r in rows)
                    / len(rows) if rows else None
                ),
                "mean_retrieval_latency_s": (
                    sum(r.get("retrieval_seconds") or 0 for r in rows)
                    / len(rows) if rows else None
                ),
            })
    with (REPORT_DIR / "latency_by_policy.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        w = _csv.DictWriter(fh, fieldnames=list(latency_rows[0]))
        w.writeheader()
        w.writerows(latency_rows)

    # completion rate (both units)
    completion = {
        "repeat_unit": mr.completion_rate(runs, unit="repeat"),
        "question_unit": mr.completion_rate(runs, unit="question"),
    }
    (REPORT_DIR / "completion_rate.json").write_text(
        json.dumps(completion, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # review-score provenance validation (template should be blank)
    manual_path = OUTPUT_DIR / "manual_review_template.csv"
    review_rows = mr.load_csv(manual_path) if manual_path.exists() else []
    validation = mr.validate_review_scores(review_rows, runs)
    (REPORT_DIR / "review_validation.json").write_text(
        json.dumps(validation, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    index = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reports": sorted(p.name for p in REPORT_DIR.iterdir()),
        "notes": [
            "citation_audit.csv levels 3-4 are AI-assisted lexical heuristics "
            "requiring human verification; evidence_grounded is never set.",
            "metrics_gate.txt states metric availability: Track A relevance "
            "annotations are complete, so Hit@5/P@5/recall are COMPUTABLE "
            "and computed there from human judgments; Track B answer-quality "
            "scores are recorded human judgments in "
            "review_packet_v2/answer_review_v2.csv and are never computed "
            "by the gate.",
            "safety_flags.csv rows are review prompts, not safety verdicts.",
        ],
    }
    (REPORT_DIR / "index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("Post-run reports written to", REPORT_DIR)


# ---------------------------------------------------------------------------

def print_plan() -> None:
    canon = canonical_metadata()
    print("DRY RUN — nothing will be executed without --confirm")
    print("=" * 60)
    print("output directory     :", OUTPUT_DIR.name, "(must be empty of results)")
    print("questions            : 12 (evaluation_cases.json)")
    print("modes                : no_history / full_history / selective_history")
    print("repeats              : 3 per question per mode (108 runs planned)")
    print("encounter_id         :", canon["encounter_id"], "(same as original)")
    print("model                :", PRODUCTION_CONFIG["model"])
    print("generation settings  :", PRODUCTION_CONFIG["generation_settings"])
    print("top_k                :", PRODUCTION_CONFIG["top_k"])
    print("prompt               : v2_audited (prompting.SYSTEM_INSTRUCTIONS_V2)")
    print("selector             : v2 (history_selection.select_fields_v2)")
    print("timeout_s            :", PROTOCOL_OVERRIDES["timeout_s"],
          "(original 180.0 — documented deviation)")
    print("protocol overrides   :", json.dumps(PROTOCOL_OVERRIDES, indent=2))
    print("protected files      :", len(PROTECTED_FILES),
          "hashed before/after the run")
    print("=" * 60)
    print("To run:  .venv\\Scripts\\python.exe experiment_v2.py --confirm")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the audited v2 diabetes RAG experiment "
                    "(separate output directory)."
    )
    parser.add_argument(
        "--confirm", action="store_true",
        help="Explicit approval to execute the full 108-run experiment.",
    )
    args = parser.parse_args(argv)

    if not args.confirm:
        print_plan()
        return 0

    started = time.perf_counter()
    print("Starting v2 experiment at",
          datetime.now(timezone.utc).isoformat())
    result = run_experiment_v2()
    print("v2 experiment status :", result["metadata"]["status"])
    print("run records          :", len(result["runs"]))
    print("protected unchanged  :", result["protected_files_unchanged"])
    print("elapsed              : {:.1f}s".format(time.perf_counter() - started))
    return 0


if __name__ == "__main__":
    sys.exit(main())
