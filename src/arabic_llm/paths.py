"""Locate the repository, the approved inputs, and the run directory."""

from __future__ import annotations

import os
from pathlib import Path

from arabic_llm.protocol import RUN_NAME


def repo_root() -> Path:
    env = os.environ.get("ARABIC_LLM_REPO")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        dataset = candidate / "ArabicCulturalQA_265_Experimental_Dataset.xlsx"
        prompts = candidate / "ArabicCulturalQA_795_Prompts_Only.csv"
        if dataset.exists() and prompts.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find the approved dataset files. Set ARABIC_LLM_REPO to the repository root."
    )


def dataset_path() -> Path:
    return repo_root() / "ArabicCulturalQA_265_Experimental_Dataset.xlsx"


def prompts_path() -> Path:
    return repo_root() / "ArabicCulturalQA_795_Prompts_Only.csv"


def audit_path() -> Path:
    return repo_root() / "ArabicCulturalQA_Final_Validation_Audit.xlsx"


def run_dir() -> Path:
    env = os.environ.get("ARABIC_LLM_RUN_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / "runs" / RUN_NAME


def diagnostics_dir() -> Path:
    return repo_root() / "runs" / "diagnostics"
