"""Join saved responses to the answer key and describe a recovered pilot."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from arabic_llm.scoring import is_abstention, suggest


KEY_COLUMNS = [
    "Question ID",
    "Verified correct answer",
    "Acceptable alternative answers",
    "Scoring notes",
    "Source or verification link",
    "Additional verification sources",
]


def attach_answer_key(results: pd.DataFrame, answer_key: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Join on string question IDs. Many responses may match one key row."""
    left = results.copy()
    right = answer_key.copy()
    left["question_id"] = left["question_id"].astype(str)
    right["Question ID"] = right["Question ID"].astype(str)
    use = columns or KEY_COLUMNS
    missing = [column for column in use if column not in right.columns]
    if missing:
        raise KeyError(f"Answer key is missing {missing}.")
    return left.merge(
        right[use],
        left_on="question_id",
        right_on="Question ID",
        how="left",
        validate="many_to_one",
    )


def question_mismatches(results: pd.DataFrame, planned: pd.DataFrame) -> pd.DataFrame:
    """Rows whose logged question text is not the planned prompt."""
    compared = results[["request_id", "question"]].merge(
        planned[["request_id", "question"]],
        on="request_id",
        how="left",
        suffixes=("_logged", "_planned"),
        validate="one_to_one",
    )
    logged = compared["question_logged"].fillna("").astype(str)
    expected = compared["question_planned"].fillna("").astype(str)
    return compared.loc[logged.ne(expected)].copy()


def pilot_distribution(results: pd.DataFrame) -> dict:
    responses = results["response"].fillna("").astype(str) if "response" in results.columns else pd.Series(dtype=str)
    by_variant = []
    if len(results) and "variant" in results.columns:
        for variant, group in results.groupby("variant", sort=True):
            text = group["response"].fillna("").astype(str)
            by_variant.append(
                {
                    "variant": variant,
                    "n": int(len(group)),
                    "abstentions": int(text.map(is_abstention).sum()),
                    "unique_responses": int(text.nunique()),
                }
            )
    return {
        "n": int(len(results)),
        "status_counts": results["status"].value_counts().to_dict() if "status" in results.columns else {},
        "unique_responses": int(responses.nunique()) if len(responses) else 0,
        "all_responses_identical": bool(len(responses) and responses.nunique() == 1),
        "response_counts": responses.value_counts().to_dict() if len(responses) else {},
        "by_variant": by_variant,
        "finish_reasons": results["finish_reason"].value_counts().to_dict() if "finish_reason" in results.columns else {},
        "models_returned": sorted(results["model_returned"].dropna().astype(str).unique()) if "model_returned" in results.columns else [],
    }


def add_suggestions(review: pd.DataFrame) -> pd.DataFrame:
    frame = review.copy()
    frame["suggested_label"] = frame.apply(lambda row: suggest(row.to_dict()), axis=1)
    return frame


def write_pilot_review(review: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    review.to_csv(path, index=False, encoding="utf-8-sig")
