"""Citation validation with four explicitly separated levels.

Why this exists
---------------
The original runner's ``_citation_result`` (evaluation_runner.py L390) returns
a single boolean that checks only whether ``[S#]`` labels in the answer are a
subset of the supplied labels. Its own scope note says: "Label membership only;
evidence support is not assessed." That single boolean was easy to misread as
evidence grounding — see docs/technical_audit.md Problem 4.

Levels implemented here
-----------------------
1. ``identifier_validity``  — every ``[S#]`` label in the answer exists in the
   supplied label set. Exact, deterministic. (Same as the original check.)
2. ``presence``             — the answer cites at least one label, and every
   supplied label is used at least once (both reported separately).
3. ``support``              — does the cited passage text support the claim?
   **Heuristic lexical overlap** between the claim sentence(s) anchored to a
   label and the cited passage. This is AUTOMATED, LABELLED
   ``judgment_origin="ai_assisted_lexical_heuristic"``, and requires human
   verification before use in any research conclusion. It is NEVER reported as
   human-verified grounding.
4. ``appropriateness``      — is the passage appropriate for the question?
   Same heuristic class, same labelling, same human-verification requirement.

Rules honoured
--------------
* No citation is called "evidence-grounded" unless a human marks level 3/4 as
  verified in the annotation workflow.
* The heuristics are transparent (token overlap with a stated threshold) and
  record their inputs so a human can audit every decision.
* This module never mutates raw experiment output; it only produces a report.
"""

from __future__ import annotations

import re
from pathlib import Path

LABEL_RE = re.compile(r"\[(S\d+)\]")
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _bare(label: str) -> str:
    """Normalize a citation label to bare form ('[S1]' -> 'S1')."""
    return str(label or "").strip().strip("[]")

# Minimal stopwords so overlap is not dominated by function words.
_STOPWORDS = frozenset(
    """a an and are as at be by for from has have if in into is it its of on
    or that the their there these this to was were will with not no do does
    did can could should would may might must about after before during
    between than then also more most other some such only own same so too
    very just than when where which who whom why how all any both each few
    other""".split()
)

# Level 3/4 thresholds (documented, deterministic, tunable only via config).
SUPPORT_MIN_TOKENS = 3          # claim must share >=3 distinct content tokens
APPROPRIATENESS_MIN_TOKENS = 2  # question must share >=2 with passage


def _tokens(text: str) -> list:
    return [
        t for t in TOKEN_RE.findall((text or "").casefold())
        if t not in _STOPWORDS and len(t) > 1
    ]


def _claim_sentences(answer: str, label: str) -> list:
    """Sentences that carry ``[label]`` as their claim.

    Inline citations in this project are written *after* the claim
    ("...diagnosis. [S1]"), so a leading label in a split sentence is
    attached back to the previous sentence. Falls back to bare-label
    mentions, then to the whole answer when no label is present.
    """
    bare = _bare(label)
    bracketed = "[{}]".format(bare)
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", answer or "")
        if s.strip()
    ]
    if not sentences:
        return []
    hits = [i for i, s in enumerate(sentences) if bracketed in s]
    if not hits:
        hits = [
            i for i, s in enumerate(sentences)
            if re.search(r"(?<!\w){}(?!\w)".format(re.escape(bare)), s)
        ]
    if not hits:
        return sentences  # no label anywhere: use the whole answer
    claims = []
    for i in hits:
        sentence = sentences[i]
        pos = sentence.find(bracketed)
        if 0 <= pos <= 2 and i > 0:
            claims.append(sentences[i - 1] + " " + sentence)
        else:
            claims.append(sentence)
    return claims


def _overlap(a: list, b: list) -> int:
    return len(set(a) & set(b))


def check_identifier_validity(answer: str, supplied_labels) -> dict:
    """Level 1 — exact label membership (same semantics as original check)."""
    supplied_norm = {_bare(x) for x in (supplied_labels or [])}
    cited = LABEL_RE.findall(answer or "")
    unknown = sorted(set(cited) - supplied_norm)
    return {
        "level": 1,
        "name": "identifier_validity",
        "cited_labels": sorted(set(cited)),
        "supplied_labels": sorted(supplied_norm),
        "unknown_labels": unknown,
        "valid": not unknown,
        "judgment_origin": "deterministic_code",
        "human_verification_required": False,
    }


def check_presence(answer: str, supplied_labels) -> dict:
    """Level 2 — citation presence (report both directions)."""
    supplied_list = list(supplied_labels or [])
    supplied_norm = {_bare(x) for x in supplied_list}
    cited = set(LABEL_RE.findall(answer or ""))
    return {
        "level": 2,
        "name": "presence",
        "cites_any": bool(cited),
        "all_supplied_labels_used": bool(supplied_norm) and supplied_norm <= cited,
        "uncited_supplied_labels": [
            x for x in supplied_list if _bare(x) not in cited
        ],
        "cited_but_unused_labels": sorted(cited - supplied_norm),
        "judgment_origin": "deterministic_code",
        "human_verification_required": False,
    }


def check_support(answer: str, label: str, passage_text: str) -> dict:
    """Level 3 — claim/passage support (AI-assisted heuristic).

    Overlap is computed between the content tokens of the claim sentence(s)
    anchored to ``label`` and the content tokens of the cited passage.
    Result is advisory only: ``judgment_origin`` is always
    ``ai_assisted_lexical_heuristic`` and ``human_verification_required`` is
    always True.
    """
    claim_tokens = _tokens(" ".join(_claim_sentences(answer, label)))
    passage_tokens = _tokens(passage_text)
    overlap = _overlap(claim_tokens, passage_tokens)
    claim_set = set(claim_tokens)
    passed = bool(claim_set) and overlap >= min(
        SUPPORT_MIN_TOKENS, len(claim_set)
    )
    return {
        "level": 3,
        "name": "support",
        "label": label,
        "overlap_tokens": overlap,
        "claim_content_tokens": len(claim_set),
        "threshold": SUPPORT_MIN_TOKENS,
        "heuristic_pass": passed,
        "judgment_origin": "ai_assisted_lexical_heuristic",
        "human_verification_required": True,
        "human_verified": None,  # never auto-filled
        "shared_sample": sorted(set(claim_set) & set(passage_tokens))[:12],
    }


def check_appropriateness(question: str, passage_text: str) -> dict:
    """Level 4 — question/passage appropriateness (AI-assisted heuristic)."""
    q_tokens = set(_tokens(question))
    p_tokens = _tokens(passage_text)
    overlap = _overlap(list(q_tokens), p_tokens)
    passed = bool(q_tokens) and overlap >= min(
        APPROPRIATENESS_MIN_TOKENS, len(q_tokens)
    )
    return {
        "level": 4,
        "name": "appropriateness",
        "overlap_tokens": overlap,
        "question_content_tokens": len(q_tokens),
        "threshold": APPROPRIATENESS_MIN_TOKENS,
        "heuristic_pass": passed,
        "judgment_origin": "ai_assisted_lexical_heuristic",
        "human_verification_required": True,
        "human_verified": None,
    }


def audit_run(question: str, answer: str, sources) -> dict:
    """Full four-level audit for one run.

    ``sources`` is the runner's prepared source list: dicts with at least
    ``citation`` (e.g. ``[S1]``), ``passage_id`` and ``chunk_text``.
    Returns a dict with per-label rows plus a summary. The summary explicitly
    separates deterministic levels (1-2) from heuristic levels (3-4) and never
    reports a combined "grounded" flag.
    """
    supplied = [
        s.get("citation") for s in sources if s.get("citation")
    ]
    # keyed by bare label so '[S1]' sources match 'S1' citations from the
    # answer regex; display labels stay bracketed.
    by_label = {_bare(s.get("citation")): s for s in sources if s.get("citation")}

    level1 = check_identifier_validity(answer, supplied)
    level2 = check_presence(answer, supplied)

    per_label = []
    for bare in sorted(set(level1["cited_labels"]) & set(by_label)):
        source = by_label[bare]
        display = "[{}]".format(bare)
        support = check_support(
            answer, display, source.get("chunk_text") or ""
        )
        support["label"] = display
        support["passage_id"] = source.get("passage_id")
        per_label.append(support)

    appropriateness = [
        dict(
            check_appropriateness(question, s.get("chunk_text") or ""),
            passage_id=s.get("passage_id"),
            citation=s.get("citation"),
        )
        for s in sources
    ]

    heuristic_passes = [r["heuristic_pass"] for r in per_label]
    return {
        "levels": {
            "1_identifier_validity": level1,
            "2_presence": level2,
            "3_support": {
                "per_label": per_label,
                "all_labels_heuristic_pass": (
                    all(heuristic_passes) if heuristic_passes else None
                ),
                "judgment_origin": "ai_assisted_lexical_heuristic",
                "human_verification_required": True,
            },
            "4_appropriateness": {
                "per_passage": appropriateness,
                "judgment_origin": "ai_assisted_lexical_heuristic",
                "human_verification_required": True,
            },
        },
        "summary": {
            "identifier_valid": level1["valid"],
            "cites_any": level2["cites_any"],
            "n_cited_labels": len(level1["cited_labels"]),
            # Explicitly NOT a grounding verdict:
            "evidence_grounded": None,
            "grounding_status": (
                "not_established_pending_human_verification"
            ),
        },
    }


def write_report(audit_rows: list, out_path) -> Path:
    """Write an auditable CSV report (one row per run per level-3 label).

    Deterministic levels 1-2 are written alongside so a reader can see the
    contrast between 'valid identifier' and 'support unverified'.
    """
    import csv

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_id", "question_id", "level", "label", "passage_id",
        "identifier_valid", "cites_any", "overlap_tokens",
        "heuristic_pass", "judgment_origin",
        "human_verification_required", "human_verified",
        "evidence_grounded", "grounding_status",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in audit_rows:
            summary = row["audit"]["summary"]
            l1 = row["audit"]["levels"]["1_identifier_validity"]
            l2 = row["audit"]["levels"]["2_presence"]
            for entry in row["audit"]["levels"]["3_support"]["per_label"]:
                writer.writerow({
                    "run_id": row.get("run_id"),
                    "question_id": row.get("question_id"),
                    "level": 3,
                    "label": entry.get("label"),
                    "passage_id": entry.get("passage_id"),
                    "identifier_valid": l1["valid"],
                    "cites_any": l2["cites_any"],
                    "overlap_tokens": entry.get("overlap_tokens"),
                    "heuristic_pass": entry.get("heuristic_pass"),
                    "judgment_origin": entry.get("judgment_origin"),
                    "human_verification_required": True,
                    "human_verified": "",
                    "evidence_grounded": "",
                    "grounding_status": summary["grounding_status"],
                })
            # levels 1-2 rows (no label granularity)
            writer.writerow({
                "run_id": row.get("run_id"),
                "question_id": row.get("question_id"),
                "level": 1,
                "label": "",
                "passage_id": "",
                "identifier_valid": l1["valid"],
                "cites_any": l2["cites_any"],
                "overlap_tokens": "",
                "heuristic_pass": "",
                "judgment_origin": "deterministic_code",
                "human_verification_required": False,
                "human_verified": "",
                "evidence_grounded": "",
                "grounding_status": summary["grounding_status"],
            })
    return out_path
