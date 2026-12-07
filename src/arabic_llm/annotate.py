"""Annotation files for one completed model. Reviewer files omit model and variant ids."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from arabic_llm.protocol import SEED
from arabic_llm.review import add_suggestions, attach_answer_key

REVIEWER_COLUMNS = [
    "blind_id",
    "question",
    "response",
    "Verified correct answer",
    "Acceptable alternative answers",
    "Scoring notes",
    "Source or verification link",
    "Additional verification sources",
    "status",
    "finish_reason",
]

INSTRUCTIONS = """\
These files are for human factuality review.

Labels: correct, incorrect, incomplete, abstention, misunderstood, ambiguous, generation_issue.
An unmatched answer is not automatically incorrect. Use the scoring notes and sources.
"I don't know" and the other listed abstention phrases are abstentions when they add no false claim.
The question wording can reveal the script. Model name and variant columns are withheld.
Fill final_label on review_A.csv and review_B.csv. Fill overlap_A.csv and overlap_B.csv independently.
Do not open private_mapping.csv or the other reviewer's file before you finish.
Suggested labels are provisional exact matches only. They are not final findings.
"""


def export_annotations(
    provider: str,
    responses: pd.DataFrame,
    answer_key: pd.DataFrame,
    folder: Path,
) -> dict:
    """Write blinded review files. Existing files are left untouched."""
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "private_mapping.csv").exists():
        return {"provider": provider, "written": [], "folder": str(folder), "skipped": True}
    review = attach_answer_key(responses, answer_key)
    if review["Question ID"].isna().any():
        raise RuntimeError(f"{provider}: a response did not join to the answer key.")
    review = add_suggestions(review)
    review = review.sample(frac=1, random_state=SEED).reset_index(drop=True)
    review["blind_id"] = [f"R{i:04d}" for i in range(len(review))]
    review[["blind_id", "request_id", "provider", "variant", "question_id"]].to_csv(
        folder / "private_mapping.csv",
        index=False,
    )
    primary = review[REVIEWER_COLUMNS + ["suggested_label"]].copy()
    primary["final_label"] = primary["suggested_label"].where(primary["suggested_label"].ne("needs_review"), "")
    primary["reviewer_notes"] = ""
    primary["new_acceptable_answer"] = ""
    overlap = review.sample(frac=0.20, random_state=SEED + 1)[REVIEWER_COLUMNS].copy()
    overlap["label"] = ""
    overlap["notes"] = ""
    written = []
    for name, frame in (
        ("review_A.csv", primary.iloc[::2]),
        ("review_B.csv", primary.iloc[1::2]),
        ("overlap_A.csv", overlap),
        ("overlap_B.csv", overlap),
    ):
        path = folder / name
        if path.exists():
            continue
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        written.append(name)
    instructions = folder / "review_instructions.txt"
    if not instructions.exists():
        instructions.write_text(INSTRUCTIONS, encoding="utf-8")
    counts = review["suggested_label"].value_counts().to_dict()
    summary = folder / "provisional_suggestion_counts.csv"
    if not summary.exists():
        rows = [
            {"label": label, "n": count, "status": "provisional_not_a_finding"}
            for label, count in counts.items()
        ]
        pd.DataFrame(rows).to_csv(summary, index=False)
    return {
        "provider": provider,
        "rows": int(len(review)),
        "overlap": int(len(overlap)),
        "suggestions": counts,
        "written": written,
        "folder": str(folder),
        "skipped": False,
    }
