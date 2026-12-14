"""Passage-cleaning helpers extracted verbatim from ``ragmed.ipynb`` cell 29.

Only the two *pure functions* are extracted; the surrounding cell also builds
passages from notebook globals and writes ``guideline_passage_review.json``,
so the cell itself is never executed by the v2 script (that would modify
files). The function bodies below are byte-identical to the notebook
definitions — do not "improve" them, or the v2 corpus would silently differ
from the original experiment's corpus.

Used by ``experiment_v2.build_corpus`` when rebuilding the evaluation corpus
for a *new* output directory.
"""

from __future__ import annotations

import re


def _meaningful_word_count(text):
    return len(re.findall(r"\b[A-Za-z0-9][A-Za-z0-9'/-]*\b", text))


def _repeat_fragment_detected(text):
    words = re.findall(r"\b[A-Za-z0-9][A-Za-z0-9'/-]*\b", text.lower())
    windows = {}
    for i in range(max(0, len(words) - 7)):
        phrase = " ".join(words[i:i + 8])
        windows[phrase] = windows.get(phrase, 0) + 1
    return any(count >= 2 for count in windows.values())


def _clean_passage_text(original_text):
    text = " ".join(original_text.split())
    cleaned = text
    patterns = []
    nice_footer_matches = list(re.finditer(r"Type 2 diabetes in adults: management \(NG28\)", cleaned, flags=re.IGNORECASE))
    if nice_footer_matches:
        candidate_footer = cleaned[nice_footer_matches[-1].start():].lower()
        if "all rights reserved" in candidate_footer or "subject to notice of rights" in candidate_footer or "page " in candidate_footer:
            patterns.append("nice_copyright_footer")
            cleaned = cleaned[:nice_footer_matches[-1].start()].rstrip()
    if "nice_copyright_footer" not in patterns:
        nice_notice = re.search(r"\s*Subject to Notice of rights \(https?://www\.nice\.org\.uk/.*$", cleaned, flags=re.IGNORECASE)
        if nice_notice:
            patterns.append("nice_notice_of_rights")
            cleaned = cleaned[:nice_notice.start()].rstrip()
    page_footer = re.search(r"\s*Page\s+\d+\s+of\s+\d+\s*$", cleaned, flags=re.IGNORECASE)
    if page_footer:
        patterns.append("page_footer")
        cleaned = cleaned[:page_footer.start()].rstrip()
    lower_cleaned = cleaned.lower()
    who_markers = ["? world health organization", "copyright world health organization", "world health organization"]
    who_positions = [lower_cleaned.find(marker) for marker in who_markers if lower_cleaned.find(marker) >= 0]
    if who_positions and min(who_positions) > len(cleaned) // 2:
        patterns.append("who_copyright_or_license")
        cleaned = cleaned[:min(who_positions)].rstrip()
    lower = cleaned.lower()
    if "evidence review" in lower:
        patterns.append("evidence_review")
    if "how the recommendation might affect practice" in lower:
        patterns.append("practice_effect")
    if _repeat_fragment_detected(cleaned):
        patterns.append("repeated_fragment")
    return cleaned, sorted(set(patterns))
