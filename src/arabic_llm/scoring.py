"""Provisional label suggestions. Exact normalized match only; a non-match is not incorrect."""

from __future__ import annotations

import re
import unicodedata

from arabic_llm.protocol import ABSTENTION_STRINGS


def normalize(value) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold().strip()
    text = re.sub(r"[\u064b-\u065f\u0670\u0640]", "", text)
    text = "".join(str(unicodedata.decimal(char)) if char.isdecimal() else char for char in text)
    text = re.sub(r"[.!؟?،,؛;]+$", "", text).strip()
    return re.sub(r"\s+", " ", text)


def suggest(record: dict) -> str:
    """Suggest a label for one technically finished response.

    `ok` and `generation_issue` are the only statuses that should reach this
    function. `api_error` stays a missing request and is not a semantic label.
    Any non-ok status that does arrive is reported as generation_issue so it
    cannot be counted as a factual error.
    """
    if record.get("status") != "ok":
        return "generation_issue"
    alternatives = [record.get("Verified correct answer", "")]
    alternatives.extend(re.split(r"[؛;\n]", str(record.get("Acceptable alternative answers", ""))))
    accepted = {normalize(item) for item in alternatives if str(item).strip()}
    answer = normalize(record.get("response", ""))
    if answer and answer in accepted:
        return "correct"
    abstentions = {normalize(item) for item in ABSTENTION_STRINGS}
    if answer in abstentions:
        return "abstention"
    return "needs_review"


def is_abstention(response: str) -> bool:
    return normalize(response) in {normalize(item) for item in ABSTENTION_STRINGS}
