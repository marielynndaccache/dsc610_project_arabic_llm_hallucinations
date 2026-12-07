"""Files for the responses collected today. This module does not call a model."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from arabic_llm.analysis import collection_pairs
from arabic_llm.annotate import export_annotations
from arabic_llm.checkpoints import is_complete, read_log
from arabic_llm.data import load_answer_key
from arabic_llm.google_extension import GOOGLE_RUN_NAME, google_run_dir, package_archive
from arabic_llm.paths import repo_root
from arabic_llm.scoring import suggest

ORIGINAL_ARCHIVE = "experiment_results_two_models.zip"
ORIGINAL_RESPONSES = "arabic-llm-run-265-two-models-v1/responses.jsonl"
CLOSURE_NAME = "GEMINI_COLLECTION_CLOSED.json"

LIMITATION = """\
# Gemini collection limitation

Gemini 3.5 Flash-Lite collection stopped on 6 December 2026 because the Gemini Developer API returned a free-tier daily limit:

`generativelanguage.googleapis.com/generate_content_free_tier_requests`, limit 500, for model `gemini-3.5-flash-lite`.

The message said the per-day limit was exceeded and named a retry of about 20 hours 48 minutes from 2026-12-06 11:11 UTC, which is about 10:00 on 7 December 2026 Asia/Beirut.

473 technically complete responses were saved (all status ok). 322 planned responses were not collected. One logged row is the quota error and is not an answer. Collection will not resume when the quota resets. The submission deadline is 6 December 2026, and the free tier was not bypassed. Paid billing was not enabled.

This is an API-quota and deadline limitation. It is not a property of the questions that were not sent. A missing Gemini response must not be coded as abstention, incorrect, or a generation failure.

Gemma collection continues until 795 responses are saved or Gemma's own free-tier quota is reached. Qwen and ALLaM responses are unchanged.

Paired comparisons use only questions for which both linguistic variants were collected. The sample size is the number of those questions. Questions missing either variant are excluded and are not imputed.
"""

REVIEW_NOTE = """\
This Gemini folder contains the responses collected before the free-tier daily cap, not all 795 planned responses.

Missing questions were never sent. Do not treat a missing row as abstention, an error, or a generation failure.
Suggested labels are provisional exact matches or exact abstention phrases. An unmatched answer is needs_review, not incorrect.
Human labels and these suggestions stay distinct.
"""


def write_available_results(folder: Path | None = None) -> dict:
    """Write Gemini review files, preliminary counts, and the downloadable archive.

    Reads the response log and the original Qwen/ALLaM archive. It does not
    append to responses.jsonl and it does not call an API.
    """
    run = folder or google_run_dir()
    log_path = run / "responses.jsonl"
    latest, report = read_log(log_path)
    collected = pd.DataFrame([row for row in latest.values() if is_complete(row)])
    gemini = collected[collected["provider"].eq("Gemini")].copy()
    if len(gemini) == 0:
        raise RuntimeError("No complete Gemini responses are available to annotate.")
    closure = {
        "decision": "Gemini collection is closed for this experiment.",
        "do_not_resume": True,
        "closed_on": "2026-12-06",
        "reason": (
            "The free-tier daily limit of 500 generateContent requests for gemini-3.5-flash-lite "
            "was reached, and the submission deadline is 2026-12-06. Collection will not resume at the quota reset."
        ),
        "responses_preserved": int(len(gemini)),
        "planned_responses": 795,
        "responses_not_collected": int(795 - len(gemini)),
        "quota_metric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
        "quota_limit": 500,
        "quota_model": "gemini-3.5-flash-lite",
        "quota_reset_asia_beirut": "2026-12-07 10:00 Asia/Beirut",
        "billing": "Paid billing was not enabled.",
    }
    (run / CLOSURE_NAME).write_text(json.dumps(closure, indent=2), encoding="utf-8")
    (run / "LIMITATION_GEMINI_QUOTA.md").write_text(LIMITATION, encoding="utf-8")

    answer_key = load_answer_key()
    _write_response_csv(run / "responses_Gemini.csv", gemini)
    _write_provisional_file(run / "provisional_classifications_Gemini.csv", gemini, answer_key)
    exported = export_annotations("Gemini", gemini, answer_key, run / "review" / "Gemini")
    note = run / "review" / "Gemini" / "partial_collection_note.txt"
    note.write_text(REVIEW_NOTE, encoding="utf-8")

    gemma = collected[collected["provider"].eq("Gemma")].copy()
    if len(gemma) and len(gemma) == 795 and not (run / "review" / "Gemma" / "private_mapping.csv").exists():
        _write_response_csv(run / "responses_Gemma.csv", gemma)
        _write_provisional_file(run / "provisional_classifications_Gemma.csv", gemma, answer_key)
        export_annotations("Gemma", gemma, answer_key, run / "review" / "Gemma")

    counts = _preliminary_counts(collected, answer_key, gemini_closed=True)
    original = _original_counts()
    if len(original):
        counts = pd.concat([original, counts], ignore_index=True)
    counts_path = run / "preliminary_counts_by_model_variant.csv"
    counts.to_csv(counts_path, index=False, encoding="utf-8-sig")

    pairs = collection_pairs(collected)
    original_pairs = _original_pairs()
    if len(original_pairs):
        pairs = pd.concat([original_pairs, pairs], ignore_index=True)
    pairs_path = run / "analysis" / "paired_sample_sizes.csv"
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(pairs_path, index=False, encoding="utf-8-sig")
    (run / "analysis" / "PAIRED_ANALYSIS.txt").write_text(
        "\n".join(
            [
                "Paired comparisons keep the original definitions: MSA versus Lebanese Arabic, and Lebanese Arabic versus Lebanese Arabizi, within each model.",
                "A question enters a comparison only when both variants were collected. The sample size is n_with_both_variants.",
                "After human labeling, McNemar and the bootstrap use the subset of those questions whose labels are both evaluable. That smaller count is n_pairs.",
                "Questions that were not sent because of the Gemini quota are excluded. They are not coded as abstentions or errors.",
                "The four Qwen and ALLaM comparisons remain the primary Holm family. The Gemini and Gemma comparisons remain a separate exploratory Holm family.",
                "Counts in preliminary_counts_by_model_variant.csv are provisional automatic classes, not findings.",
                "Gemma files in this package are a snapshot while collection is still running, unless gemma_collection_status says complete.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    archive = package_archive(run)
    snapshot = archive.parent / "arabic_llm_available_results.zip"
    snapshot.write_bytes(archive.read_bytes())
    return {
        "gemini_rows": int(len(gemini)),
        "gemma_rows": int(len(gemma)),
        "log_duplicates": report["duplicate_overwrites"],
        "annotation": exported,
        "counts": str(counts_path),
        "pairs": str(pairs_path),
        "archive": str(archive),
        "snapshot": str(snapshot),
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _write_response_csv(path: Path, frame: pd.DataFrame) -> None:
    exported = frame.copy()
    for column in ("usage", "raw_response"):
        if column in exported.columns:
            exported[column] = exported[column].apply(
                lambda value: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
            )
    exported.to_csv(path, index=False, encoding="utf-8-sig")


def _write_provisional_file(path: Path, frame: pd.DataFrame, answer_key: pd.DataFrame) -> None:
    review = frame.merge(
        answer_key[["Question ID", "Verified correct answer", "Acceptable alternative answers"]],
        left_on="question_id",
        right_on="Question ID",
        how="left",
    )
    review["suggested_label"] = review.apply(lambda row: suggest(row.to_dict()), axis=1)
    review["suggestion_status"] = "provisional_not_a_finding"
    columns = [
        "request_id",
        "question_id",
        "variant",
        "provider",
        "response",
        "status",
        "finish_reason",
        "suggested_label",
        "suggestion_status",
    ]
    review[columns].to_csv(path, index=False, encoding="utf-8-sig")


def _preliminary_counts(collected: pd.DataFrame, answer_key: pd.DataFrame, gemini_closed: bool) -> pd.DataFrame:
    rows = []
    labeled = collected.merge(
        answer_key[["Question ID", "Verified correct answer", "Acceptable alternative answers"]],
        left_on="question_id",
        right_on="Question ID",
        how="left",
    )
    labeled["suggested_label"] = labeled.apply(lambda row: suggest(row.to_dict()), axis=1)
    for (provider, variant), part in labeled.groupby(["provider", "variant"]):
        labels = part["suggested_label"].value_counts().to_dict()
        n = int(len(part))
        abstention = int(labels.get("abstention", 0))
        status = "complete"
        if provider == "Gemini":
            status = "closed_partial_quota_and_deadline" if gemini_closed else "partial"
        elif provider == "Gemma" and n < 265:
            status = "collection_in_progress"
        rows.append(
            {
                "model": provider,
                "variant": variant,
                "n_collected": n,
                "n_planned": 265,
                "provisional_exact_match": int(labels.get("correct", 0)),
                "provisional_abstention": abstention,
                "needs_human_review": int(labels.get("needs_review", 0)),
                "generation_issue": int(labels.get("generation_issue", 0)),
                "provisional_abstention_rate": abstention / n if n else None,
                "collection_status": status,
                "status": "provisional_not_a_finding",
                "note": "Abstention rate uses collected responses only. needs_human_review is not an incorrect label. Missing Gemini rows are excluded.",
            }
        )
    return pd.DataFrame(rows)


def _original_counts() -> pd.DataFrame:
    archive = repo_root() / ORIGINAL_ARCHIVE
    member = "arabic-llm-run-265-two-models-v1/provisional_by_model_variant.csv"
    if not archive.exists():
        return pd.DataFrame()
    with zipfile.ZipFile(archive) as handle:
        if member not in handle.namelist():
            return pd.DataFrame()
        frame = pd.read_csv(handle.open(member))
    rows = []
    for _, row in frame.iterrows():
        n = int(row["n"])
        abstention = int(row["provisional_abstention"])
        rows.append(
            {
                "model": row["model"],
                "variant": row["variant"],
                "n_collected": n,
                "n_planned": 265,
                "provisional_exact_match": int(row["provisional_exact_match"]),
                "provisional_abstention": abstention,
                "needs_human_review": int(row["needs_human_review"]),
                "generation_issue": int(row["generation_issue"]) if "generation_issue" in frame.columns else 0,
                "provisional_abstention_rate": abstention / n if n else None,
                "collection_status": "complete_original_experiment",
                "status": "provisional_not_a_finding",
                "note": "Read from the preserved Qwen and ALLaM archive. That archive was not modified.",
            }
        )
    return pd.DataFrame(rows)


def _original_pairs() -> pd.DataFrame:
    """Qwen and ALLaM collected every variant, so each comparison has 265 pairs."""
    rows = []
    for provider in ("ALLaM", "Qwen"):
        for comparison in ("Lebanese minus MSA", "Arabizi minus Lebanese"):
            rows.append(
                {
                    "provider": provider,
                    "comparison": comparison,
                    "n_with_both_variants": 265,
                    "n_first_variant": 265,
                    "n_second_variant": 265,
                    "n_first_only": 0,
                    "n_second_only": 0,
                    "planned_questions": 265,
                    "rule": "Original experiment collected all 265 questions in every variant. Archive was not modified.",
                }
            )
    return pd.DataFrame(rows)


def run_name() -> str:
    return GOOGLE_RUN_NAME
