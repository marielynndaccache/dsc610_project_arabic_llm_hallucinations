"""Load and check the approved 265-question dataset. This module does not rewrite it."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from arabic_llm.paths import audit_path, dataset_path, prompts_path
from arabic_llm.protocol import (
    ANSWER_KEY_RENAMES,
    DATASET_SHA256,
    PROMPTS_SHA256,
    QCOLS,
    VARIANT_MAP,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_prompts(path: Path | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path or prompts_path(), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    frame["Variant"] = frame["Variant"].str.strip().map(VARIANT_MAP)
    return frame


def load_triplets(path: Path | None = None) -> pd.DataFrame:
    return pd.read_excel(
        path or dataset_path(),
        sheet_name="Question triplets",
        dtype=str,
        keep_default_na=False,
    )


def load_answer_key(path: Path | None = None) -> pd.DataFrame:
    """Return the answer key with the notebook's internal column names.

    The dataframe is named answer_key everywhere so a secrets loop cannot
    overwrite it the way the Colab name `key` did.
    """
    frame = pd.read_excel(
        path or dataset_path(),
        sheet_name="Answer key",
        dtype=str,
        keep_default_na=False,
    )
    return frame.rename(columns=ANSWER_KEY_RENAMES)


def validate_frames(
    prompts: pd.DataFrame,
    triplets: pd.DataFrame,
    answer_key: pd.DataFrame,
) -> list[str]:
    problems: list[str] = []
    if len(triplets) != 265:
        problems.append(f"Question triplets has {len(triplets)} rows, expected 265.")
    if len(answer_key) != 265:
        problems.append(f"Answer key has {len(answer_key)} rows, expected 265.")
    if len(prompts) != 795:
        problems.append(f"Prompts has {len(prompts)} rows, expected 795.")
    if "Prompt ID" not in prompts.columns or not prompts["Prompt ID"].is_unique:
        problems.append("Prompt IDs are missing or not unique.")
    if prompts["Variant"].isna().any() or not set(prompts["Variant"].dropna()) == set(QCOLS):
        problems.append(f"Variants must be exactly {sorted(QCOLS)}.")
    if "Question ID" not in prompts.columns or prompts["Question ID"].nunique() != 265:
        problems.append("Prompts do not cover 265 question IDs.")
    if prompts.duplicated(["Question ID", "Variant"]).any():
        problems.append("A question ID has a repeated variant.")
    if not prompts.groupby("Question ID").size().eq(3).all():
        problems.append("A question ID does not have exactly three variants.")
    required_prompt_cols = ["Prompt ID", "Question ID", "Variant", "Question"]
    problems.extend(_blank_problems(prompts, required_prompt_cols, "prompts"))
    problems.extend(
        _blank_problems(
            triplets,
            ["Question ID", *QCOLS.values()],
            "question triplets",
        )
    )
    problems.extend(
        _blank_problems(
            answer_key,
            [
                "Question ID",
                "Verified correct answer",
                "Acceptable alternative answers",
                "Scoring notes",
                "Source or verification link",
                "Validation status",
                "Human sign-off",
            ],
            "answer key",
        )
    )
    for frame, label in ((triplets, "triplets"), (answer_key, "answer key")):
        if "Question ID" in frame.columns and not frame["Question ID"].is_unique:
            problems.append(f"{label} Question IDs are not unique.")
    if {"Question ID"}.issubset(triplets.columns) and {"Question ID"}.issubset(answer_key.columns):
        if set(triplets["Question ID"]) != set(answer_key["Question ID"]):
            problems.append("Triplet IDs and answer-key IDs differ.")
        if "Question ID" in prompts.columns and set(prompts["Question ID"]) != set(triplets["Question ID"]):
            problems.append("Prompt IDs and triplet IDs differ.")
    for variant, column in QCOLS.items():
        if column not in triplets.columns or "Question ID" not in prompts.columns:
            continue
        expected = triplets.set_index("Question ID")[column]
        actual = prompts.loc[prompts["Variant"].eq(variant)].set_index("Question ID")["Question"]
        if not actual.sort_index().equals(expected.sort_index()):
            problems.append(f"Prompt text does not match the {variant} triplet column.")
    if "Prompt ID" in prompts.columns and "Question ID" in prompts.columns:
        suffix = {"MSA": "msa", "Lebanese": "leb", "Arabizi": "arabizi"}
        expected_ids = prompts["Question ID"] + "_" + prompts["Variant"].map(suffix)
        if not prompts["Prompt ID"].equals(expected_ids):
            problems.append("A Prompt ID is not {Question ID}_{msa|leb|arabizi}.")
    return problems


def validate_repository() -> list[str]:
    problems: list[str] = []
    data = dataset_path()
    prompts_file = prompts_path()
    if not data.exists():
        problems.append(f"Missing dataset: {data}")
    if not prompts_file.exists():
        problems.append(f"Missing prompts: {prompts_file}")
    if problems:
        return problems
    data_hash = sha256_file(data)
    prompts_hash = sha256_file(prompts_file)
    if data_hash != DATASET_SHA256:
        problems.append(f"Dataset SHA-256 changed: {data_hash}")
    if prompts_hash != PROMPTS_SHA256:
        problems.append(f"Prompts SHA-256 changed: {prompts_hash}")
    if problems:
        return problems
    prompts = load_prompts(prompts_file)
    triplets = load_triplets(data)
    answer_key = load_answer_key(data)
    return validate_frames(prompts, triplets, answer_key)


def shared_reference_groups(answer_key: pd.DataFrame) -> int:
    """How many reference strings are used by more than one question.

    Shared strings such as a year or a city are allowed. They are not treated
    as data errors. Scoring still requires the question-specific notes.
    """
    from arabic_llm.scoring import normalize

    normalized = answer_key["Verified correct answer"].map(normalize)
    sizes = normalized.value_counts()
    return int((sizes > 1).sum())


def audit_is_present() -> bool:
    return audit_path().exists()


def _blank_problems(frame: pd.DataFrame, columns: list[str], label: str) -> list[str]:
    problems = []
    for column in columns:
        if column not in frame.columns:
            problems.append(f"{label} is missing column {column}.")
            continue
        if frame[column].astype(str).str.strip().eq("").any():
            problems.append(f"{label} column {column} has a blank value.")
    return problems
