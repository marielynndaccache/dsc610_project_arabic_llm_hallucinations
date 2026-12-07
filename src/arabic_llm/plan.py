"""Build the frozen request plan and manifest without calling a model."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from arabic_llm.protocol import (
    ACTIVE_MODELS,
    DATASET_SHA256,
    EXCLUDED_BEFORE_INFERENCE,
    INSTRUCTION,
    MAX_TOKENS,
    MODELS,
    PILOT_N,
    PROMPTS_SHA256,
    SEED,
    TEMPERATURE,
)


def build_requests(prompts: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in prompts.iterrows():
        for provider, model in MODELS.items():
            records.append(
                {
                    "request_id": f"{row['Question ID']}|{row['Variant']}|{provider}",
                    "prompt_id": row["Prompt ID"],
                    "question_id": row["Question ID"],
                    "variant": row["Variant"],
                    "provider": provider,
                    "model_requested": model,
                    "question": row["Question"],
                }
            )
    planned = pd.DataFrame(records).sample(frac=1, random_state=SEED).reset_index(drop=True)
    expected = 265 * 3 * len(MODELS)
    if len(planned) != expected or not planned["request_id"].is_unique:
        raise RuntimeError(f"Request plan is not the expected {expected} unique rows.")
    return planned


def pilot_ids(triplets: pd.DataFrame) -> list[str]:
    """15 question IDs, sampled from sheet order with random_state 42, then sorted."""
    chosen = triplets.sample(PILOT_N, random_state=SEED)["Question ID"]
    return sorted(chosen.astype(str))


def build_manifest(selected_pilot_ids: list[str]) -> dict:
    return {
        "dataset_sha256": DATASET_SHA256,
        "prompts_sha256": PROMPTS_SHA256,
        "dataset_approved_by_researcher": True,
        "models": dict(MODELS),
        "instruction": INSTRUCTION,
        "temperature": TEMPERATURE,
        "max_output_tokens": MAX_TOKENS,
        "qwen_reasoning_effort": "none",
        "allam_reasoning_effort": "not_supported_by_provider",
        "seed": SEED,
        "pilot_ids": list(selected_pilot_ids),
        "tools_enabled": False,
        "scope": "two_models_groq",
        "excluded_before_inference": dict(EXCLUDED_BEFORE_INFERENCE),
    }


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_diff(saved: dict, expected: dict) -> list[str]:
    differences = []
    keys = set(saved) | set(expected)
    for key in sorted(keys):
        if saved.get(key) != expected.get(key):
            differences.append(key)
    return differences


def subset(planned: pd.DataFrame, providers: list[str] | None = None, question_ids: list[str] | None = None) -> pd.DataFrame:
    frame = planned
    if providers is not None:
        frame = frame[frame["provider"].isin(providers)]
    if question_ids is not None:
        wanted = set(question_ids)
        frame = frame[frame["question_id"].isin(wanted)]
    return frame


def active_request_count() -> int:
    return 265 * 3 * len(ACTIVE_MODELS)
