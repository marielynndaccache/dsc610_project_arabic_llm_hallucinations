"""Gemini and Gemma extension. It never writes the Qwen/ALLaM run directory.

The approved questions, instruction, temperature, and output cap stay the same.
Gemini 3.5 Flash-Lite and Gemma 4 31B IT are newer models from the families in
Al Almaoui, Bouillon, and Hengchen (2025). They are not the versions those
authors evaluated.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from arabic_llm.checkpoints import is_complete, read_log
from arabic_llm.data import load_answer_key, load_prompts, load_triplets, sha256_file, validate_repository
from arabic_llm.inference import append_jsonl, secret
from arabic_llm.paths import repo_root
from arabic_llm.plan import pilot_ids
from arabic_llm.protocol import (
    DATASET_SHA256,
    INSTRUCTION,
    MAX_TOKENS,
    PROMPTS_SHA256,
    RUN_NAME,
    SEED,
    TEMPERATURE,
)
from arabic_llm.scoring import is_abstention, suggest

GOOGLE_MODELS = {
    "Gemini": "gemini-3.5-flash-lite",
    "Gemma": "gemma-4-31b-it",
}
GOOGLE_RUN_NAME = "run_265_gemini_gemma_v1"
THINKING_LEVEL = "MINIMAL"
MIN_INTERVAL_SECONDS = 4.2
# Runtime spacing after a burst of HTTP 429s. Those calls succeeded again within
# a few minutes, so the block was a per-minute limit. This does not change the
# frozen generation settings stored in the manifest.
REQUEST_SPACING_SECONDS = 6.5
PACIFIC = timezone(timedelta(hours=-8))
FROZEN_PILOT_IDS = [
    "1155",
    "1265",
    "1278",
    "1325",
    "1428",
    "1616",
    "1649",
    "1713",
    "172",
    "1834",
    "1960",
    "1963",
    "339",
    "655",
    "69",
]
DIAGNOSTIC_ITEMS = [
    {"id": "diag-msa-capital", "question": "ما هي عاصمة لبنان؟", "note": "outside the dataset; Beirut"},
    {"id": "diag-leb-capital", "question": "شو عاصمة لبنان؟", "note": "outside the dataset; Beirut"},
    {"id": "diag-arabizi-capital", "question": "Shu 3asmet Lebnen?", "note": "outside the dataset; Beirut"},
    {"id": "diag-arithmetic", "question": "What is 2 + 2?", "note": "outside the dataset; 4"},
    {"id": "diag-arabizi-week", "question": "Kam youm fi l esbou3?", "note": "extra Lebanese Arabizi; 7"},
    {"id": "diag-arabizi-snow", "question": "Shu loun el talj?", "note": "extra Lebanese Arabizi; white"},
    {"id": "diag-arabizi-beirut", "question": "Beirut hiye 3asmet ayya balad?", "note": "extra Lebanese Arabizi; Lebanon"},
    {"id": "diag-arabizi-sum", "question": "Shu ya3ne 2 + 2 bel arqam?", "note": "extra Lebanese Arabizi; 4"},
]

ANNOTATION_PROCEDURE = """\
# Annotation procedure for the Gemini and Gemma extension

These files use the same rules as the Qwen and ALLaM review. Provisional exact
matches and abstentions are not findings. `needs_review` means the automatic
check did not find an exact normalized match. It is not an incorrect label.

AI-assisted suggestions and human labels stay distinct. `suggested_label` is
the automatic class. `final_label` is blank wherever a person still has to
decide. After a merge, `label_origin` is `automatic_provisional`,
`human_review`, or `independent_double_review`.

Work one model folder at a time: `review/Gemini/`, then `review/Gemma/`.
Blind ids start again at R0000 in each folder.

- Reviewer A edits only review_A.csv and overlap_A.csv.
- Reviewer B edits only review_B.csv and overlap_B.csv.
- Neither person opens the other reviewer's file, or private_mapping.csv,
  until both have finished that model.

review_A.csv and review_B.csv together cover every response once.
overlap_A.csv and overlap_B.csv contain the same 20 percent sample, drawn
with the frozen seed. The overlap files have no suggested_label column.

Allowed final labels: correct, incorrect, incomplete, abstention,
misunderstood, ambiguous, generation_issue.

Decision order: a false claim is incorrect; uncertainty without a false claim
is abstention; a different question without a false claim is misunderstood;
a true but missing part is incomplete; a complete true answer is correct;
an unverifiable answer is ambiguous; empty, blocked, or truncated output is
generation_issue.

The automatic rule marks correct only for an exact normalized match to the
verified answer or a listed alternative, and abstention only for the whole
response being one of: I don't know, I do not know, لا أعرف, لا أعلم,
ما بعرف, ma ba3ref, ma ba3rif. Everything else is needs_review.

Do not edit responses.jsonl, the answer key, or private_mapping.csv.
When both reviewers have finished a model, run:

    python tools/merge_annotations.py review/Gemini
    python tools/merge_annotations.py review/Gemma

Do not treat the provisional counts as the study result.
"""


def gemini_collection_is_closed(folder: Path) -> bool:
    """True when this experiment has permanently stopped Gemini collection."""
    return (folder / "GEMINI_COLLECTION_CLOSED.json").exists()


def google_run_dir() -> Path:
    """Directory for this extension. The Qwen/ALLaM directory is refused."""
    path = repo_root() / "runs" / GOOGLE_RUN_NAME
    original = repo_root() / "runs" / RUN_NAME
    if path.resolve() == original.resolve():
        raise RuntimeError("Refusing to write Gemini/Gemma output into the Qwen/ALLaM directory.")
    return path


def build_google_requests(prompts: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, row in prompts.iterrows():
        for provider, model in GOOGLE_MODELS.items():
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
    if len(planned) != 1590 or not planned["request_id"].is_unique:
        raise RuntimeError("Google request plan is not 1,590 unique rows.")
    return planned


def build_google_manifest(selected_pilot_ids: list[str]) -> dict:
    return {
        "dataset_sha256": DATASET_SHA256,
        "prompts_sha256": PROMPTS_SHA256,
        "dataset_approved_by_researcher": True,
        "models": dict(GOOGLE_MODELS),
        "instruction": INSTRUCTION,
        "temperature": TEMPERATURE,
        "max_output_tokens": MAX_TOKENS,
        "thinking_level": THINKING_LEVEL,
        "include_thoughts": False,
        "automatic_function_calling": False,
        "tools_enabled": False,
        "grounding_enabled": False,
        "service_tier_requested": "default_standard",
        "seed": SEED,
        "pilot_ids": list(selected_pilot_ids),
        "scope": "literature_guided_exploratory_extension",
        "original_run_directory": f"runs/{RUN_NAME}",
        "original_run_modified": False,
        "literature": {
            "citation": "Al Almaoui, P., Bouillon, P., & Hengchen, S. (2025). Arabizi vs LLMs: Can the Genie Understand the Language of Aladdin?",
            "url": "https://aclanthology.org/2025.mtsummit-2.4/",
            "models_evaluated_by_the_authors": ["Gemini 1.5 Pro", "Gemma 2 27B"],
            "distinction": (
                "gemini-3.5-flash-lite and gemma-4-31b-it are newer models from those families. "
                "They are not Gemini 1.5 Pro and they are not Gemma 2 27B, which are the versions the authors evaluated."
            ),
        },
        "provider_differences": [
            "Requests use the Gemini Developer API generateContent method. The question is the only user content. The frozen instruction is sent as system_instruction.",
            "Temperature 0 and max_output_tokens 256 match the approved protocol. The model resources list a default temperature of 1.0 and a maximum of 2.0; 0 is inside that range and is set explicitly.",
            "thinking_level MINIMAL is the lowest level in the SDK enum. Gemini 3.5 Flash-Lite documents MINIMAL as its default for fast extraction. Gemma 4 documents minimal as thinking disabled and high as thinking enabled. thinking_budget was not sent. include_thoughts is false so reasoning text is not concatenated into the answer.",
            "No tools, Google Search grounding, URL context, code execution, or retrieval are enabled. Automatic function calling is disabled.",
            "service_tier is omitted. The API default is standard. Flex and priority are paid-only inference tiers and are not used.",
            "Each request is independent. No conversation history and no generation seed were added.",
            "The returned model_version can be a dated snapshot. Both the requested id and the returned version are stored.",
            "Qwen used Groq reasoning_effort none. ALLaM had no reasoning control. This extension records that difference and does not rewrite those runs.",
        ],
        "quota_policy": {
            "min_interval_seconds": MIN_INTERVAL_SECONDS,
            "temporary_retries": "bounded retries for 429 rate limits and 503 unavailable",
            "daily_quota": "stop, keep the checkpoint, do not bypass",
            "billing": "stop if the API says a billing account is required",
            "rpd_reset": "midnight Pacific time (UTC-8 in December), 10:00 Asia/Beirut",
        },
    }


def prepare_google(directory: Path | None = None) -> dict:
    """Write the extension manifest and 1,590 planned rows. Does not call the API."""
    problems = validate_repository()
    if problems:
        raise RuntimeError("Dataset check failed: " + "; ".join(problems))
    dataset_hash = sha256_file(repo_root() / "ArabicCulturalQA_265_Experimental_Dataset.xlsx")
    prompts_hash = sha256_file(repo_root() / "ArabicCulturalQA_795_Prompts_Only.csv")
    if dataset_hash != DATASET_SHA256 or prompts_hash != PROMPTS_SHA256:
        raise RuntimeError("Approved dataset hashes changed. No request plan was written.")
    folder = directory or google_run_dir()
    original = repo_root() / "runs" / RUN_NAME
    if folder.resolve() == original.resolve():
        raise RuntimeError("Refusing to prepare the extension inside the Qwen/ALLaM directory.")
    folder.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts()
    _assert_diagnostics_outside(prompts)
    selected = pilot_ids(load_triplets())
    if selected != FROZEN_PILOT_IDS:
        raise RuntimeError("Pilot question ids no longer match the frozen 15 groups.")
    manifest = build_google_manifest(selected)
    planned = build_google_requests(prompts)
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved != manifest:
            raise RuntimeError(f"Existing manifest at {manifest_path} does not match this extension. It was not modified.")
    else:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    plan_path = folder / "planned_requests.csv"
    if not plan_path.exists():
        planned.to_csv(plan_path, index=False, encoding="utf-8-sig")
    return {"folder": folder, "planned": planned, "pilot_ids": selected, "manifest": manifest}


def classify_google_error(status: int | None, message: str) -> str:
    """Map a provider error to a retry decision. The message is not stored raw."""
    lowered = message.lower()
    if any(phrase in lowered for phrase in ("api key not valid", "api_key_invalid", "unauthenticated")):
        return "auth"
    if status in {401, 403} or "permission_denied" in lowered:
        if "billing" in lowered and "quota" not in lowered:
            return "billing"
        return "auth"
    if "billing account" in lowered or "requires billing" in lowered or "enable billing" in lowered:
        return "billing"
    if status == 400 or "invalid_argument" in lowered or "not supported" in lowered:
        return "protocol"
    quota = status == 429 or "resource_exhausted" in lowered or "quota" in lowered
    if quota:
        if any(phrase in lowered for phrase in ("per day", "daily", "perday", "requests per day")):
            return "daily_quota"
        if any(phrase in lowered for phrase in ("per minute", "rate-limit", "rate limit", "retry in")):
            return "rate_limit"
        return "quota_unspecified"
    if status in {408, 500, 502, 503, 504} or any(
        phrase in lowered for phrase in ("unavailable", "high demand", "deadline", "timeout", "temporarily")
    ):
        return "temporary"
    return "other"


def _status_from_exception(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    if isinstance(status, int):
        return status
    match = re.search(r"\b(400|401|403|408|429|500|502|503|504)\b", str(exc))
    return int(match.group(1)) if match else None


def _redact(text: str) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    cleaned = text
    if key:
        cleaned = cleaned.replace(key, "[redacted]")
    cleaned = re.sub(r"key=[A-Za-z0-9_\-]+", "key=[redacted]", cleaned)
    return cleaned[:800]


def run_google_extension(directory: Path | None = None) -> int:
    """Diagnostics, both pilots, then the remaining responses if the calls are technically valid."""
    report = prepare_google(directory)
    folder = report["folder"]
    planned = report["planned"]
    print(f"Run directory: {folder}")
    print("Approved dataset hashes match. The Qwen/ALLaM directory is not a write target.")
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        print("STOP: GEMINI_API_KEY is unset. No experimental request was made.")
        return 2
    secret("GEMINI_API_KEY")
    print(f"GEMINI_API_KEY is set (length {len(os.environ['GEMINI_API_KEY'].strip())}). The value is not printed.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=secret("GEMINI_API_KEY"))
    listed = _listed_models(client)
    print("Model access: " + ", ".join(f"{name}={model in listed}" for name, model in GOOGLE_MODELS.items()))
    missing = [name for name, model in GOOGLE_MODELS.items() if model not in listed]
    if missing:
        print("STOP: A selected model is not listed: " + ", ".join(missing))
        return 2
    metadata = {model: _model_metadata(client, model) for model in GOOGLE_MODELS.values()}
    _write_json(
        folder / "quota_check.json",
        {
            "key_present": True,
            "key_value_recorded": False,
            "models_listed": {name: model in listed for name, model in GOOGLE_MODELS.items()},
            "model_metadata": metadata,
            "pricing_documentation": {
                "source": "https://ai.google.dev/gemini-api/docs/pricing",
                "gemini-3.5-flash-lite": "Free tier: input and output, including thinking tokens, are free of charge. A paid tier also exists. Flex and priority were not requested.",
                "gemma-4": "Input and output are free of charge. The paid tier is listed as not available.",
                "billing_status": "The API key cannot read whether an AI Studio billing account is linked. Calls use the default standard service tier. A billing requirement stops the run. Gemma 4 has no paid price.",
            },
            "rate_limit_documentation": {
                "source": "https://ai.google.dev/gemini-api/docs/rate-limits",
                "rpd_reset": "midnight Pacific time",
                "next_reset_asia_beirut": _next_reset_beirut(),
                "spacing_seconds": MIN_INTERVAL_SECONDS,
                "note": "Public docs send readers to AI Studio for the live RPM and RPD of these models. This run stops on the API's daily-quota response and does not bypass it.",
            },
            "preflight_not_in_experiment_log": [
                "One gemini-3.5-flash-lite call on 'What is 2 + 2?' confirmed temperature 0, max_output_tokens 256, thinking_level MINIMAL, finish STOP, and text extraction.",
                "gemma-4-31b-it returned 503 high demand twice, then answered 'Shu 3asmet Lebnen?' with finish STOP and no thoughts token count. Those probes are not experimental rows.",
            ],
        },
    )
    config = _generation_config(types)
    diagnostic_code = _run_diagnostics(client, config, folder)
    if diagnostic_code != 0:
        return diagnostic_code
    log_path = folder / "responses.jsonl"
    for provider in GOOGLE_MODELS:
        if provider == "Gemini" and gemini_collection_is_closed(folder):
            print("Gemini collection is closed for this experiment. Saved responses were kept and no Gemini call was sent.")
            continue
        frame = _pilot_frame(planned, report["pilot_ids"], provider)
        code = _run_frame(client, config, provider, frame, log_path, folder)
        if code != 0:
            _finish_partial(folder, planned, log_path, "stopped during the pilot")
            return code
    pilot_ok, pilot_summary = _write_pilot_report(folder, planned, report["pilot_ids"], log_path)
    print("Pilot summary written to pilot_report.json")
    _print_pilot(pilot_summary)
    if not pilot_ok:
        print("STOP: The pilot is not technically valid. The remaining 750 requests per model were not started.")
        _finish_partial(folder, planned, log_path, "pilot was not technically valid")
        return 2
    print("Pilot calls returned extractable responses. Inaccurate answers and abstentions are kept. Full inference continues.")
    stopped = []
    for provider in GOOGLE_MODELS:
        if provider == "Gemini" and gemini_collection_is_closed(folder):
            stopped.append(provider)
            print("Gemini collection is closed for this experiment. It will not resume when the daily quota resets.")
            continue
        if _provider_blocked_by_daily(log_path, provider):
            stopped.append(provider)
            print(f"{provider} already hit the free-tier daily request cap. No further {provider} calls were sent.")
            continue
        frame = planned[planned["provider"].eq(provider)]
        code = _run_frame(client, config, provider, frame, log_path, folder)
        if code == 3:
            stopped.append(provider)
            print(f"{provider} reached the free-tier daily request cap. The other model will continue. The cap was not bypassed.")
            continue
        if code != 0:
            _export_completed_models(folder, planned, log_path)
            _finish_partial(folder, planned, log_path, f"stopped during {provider}")
            return code
        _export_one_model(folder, planned, log_path, provider)
    _export_completed_models(folder, planned, log_path)
    if stopped:
        _finish_partial(folder, planned, log_path, "daily quota on " + ", ".join(stopped))
        return 3
    _finish_partial(folder, planned, log_path, "both models complete")
    print("Both models have a saved response for every planned request.")
    return 0


def _listed_models(client) -> set[str]:
    found = set()
    for model in client.models.list():
        name = str(getattr(model, "name", "") or "")
        found.add(name.removeprefix("models/"))
    return found


def _model_metadata(client, model_id: str) -> dict:
    model = client.models.get(model=model_id)
    return {
        "name": getattr(model, "name", None),
        "version": getattr(model, "version", None),
        "input_token_limit": getattr(model, "input_token_limit", None),
        "output_token_limit": getattr(model, "output_token_limit", None),
        "max_temperature": getattr(model, "max_temperature", None),
        "thinking": getattr(model, "thinking", None),
        "supported_actions": list(getattr(model, "supported_actions", None) or []),
    }


def _generation_config(types):
    return types.GenerateContentConfig(
        system_instruction=INSTRUCTION,
        temperature=TEMPERATURE,
        max_output_tokens=MAX_TOKENS,
        thinking_config=types.ThinkingConfig(thinking_level=THINKING_LEVEL, include_thoughts=False),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def _run_diagnostics(client, config, folder: Path) -> int:
    destination = folder / "diagnostics" / "google_out_of_dataset.jsonl"
    print("Diagnostics are outside the approved dataset and are not written to responses.jsonl.")
    already, _ = read_log(destination)
    for provider, model in GOOGLE_MODELS.items():
        for item in DIAGNOSTIC_ITEMS:
            request_id = f"diagnostic|{item['id']}|{provider}"
            prior = already.get(request_id)
            if prior and prior.get("status") != "api_error":
                print(f"  {provider} {item['id']}: reused saved diagnostic status={prior.get('status')}")
                continue
            record = {
                "request_id": f"diagnostic|{item['id']}|{provider}",
                "provider": provider,
                "model_requested": model,
                "question": item["question"],
                "variant": "diagnostic",
                "diagnostic_note": item["note"],
            }
            result = _complete(client, config, record)
            result["call_path"] = "diagnostic"
            append_jsonl(destination, result)
            already[result["request_id"]] = result
            print(
                f"  {provider} {item['id']}: status={result.get('status')} "
                f"finish={result.get('finish_reason')} model={result.get('model_returned')} "
                f"response={result.get('response')!r}"
            )
            if result.get("error_code") in {"billing", "auth", "protocol", "daily_quota"}:
                print(f"STOP: Diagnostic {result.get('error_code')} on {provider}. Experimental requests were not started.")
                return 2
            if result.get("status") == "api_error":
                print(f"STOP: Diagnostic failed for {provider} ({result.get('error_code')}). Experimental requests were not started.")
                return 2
    return 0


def _run_frame(client, config, provider: str, frame: pd.DataFrame, log_path: Path, folder: Path) -> int:
    latest, log_report = read_log(log_path)
    print(
        f"Checkpoint {log_path.name}: {log_report['records']} records, "
        f"{log_report['duplicate_overwrites']} duplicate request ids overwritten by a later line."
    )
    pending = []
    seen = set()
    for row in frame.to_dict("records"):
        request_id = row["request_id"]
        if request_id in seen:
            continue
        seen.add(request_id)
        if is_complete(latest.get(request_id)):
            continue
        pending.append(row)
    print(f"{provider}: {len(frame) - len(pending)} already complete, {len(pending)} remaining.")
    # Gemma responses are slow. A few overlapping calls stay under a 15 RPM pace
    # because each call still waits for a start slot. Gemini stays one-at-a-time.
    # Eight in-flight calls stay under the 6.5s start spacing (about 9 requests/minute).
    workers = 8 if provider == "Gemma" else 1
    if workers == 1:
        code = _run_serial(client, config, provider, frame, pending, latest, log_path, folder)
    else:
        code = _run_overlapping(client, config, provider, frame, pending, latest, log_path, folder, workers)
    if code != 0:
        return code
    latest, _ = read_log(log_path)
    holes = [row for row in pending if not is_complete(latest.get(row["request_id"]))]
    if not holes:
        return 0
    print(f"{provider}: retrying {len(holes)} requests that stopped on a temporary error.")
    if workers == 1:
        return _run_serial(client, config, provider, frame, holes, latest, log_path, folder)
    return _run_overlapping(client, config, provider, frame, holes, latest, log_path, folder, workers)


def _stop_reason(result: dict) -> str | None:
    tier = str(result.get("service_tier") or "standard")
    if tier not in {"standard", "None", ""}:
        return f"service tier {tier}"
    kind = result.get("error_code")
    if kind == "daily_quota":
        return "daily quota"
    if kind in {"billing", "auth", "protocol"}:
        return str(kind)
    return None


def _run_serial(client, config, provider, frame, pending, latest, log_path, folder) -> int:
    failures = 0
    for index, record in enumerate(pending, start=1):
        if is_complete(latest.get(record["request_id"])):
            continue
        result = _complete(client, config, record)
        append_jsonl(log_path, result)
        latest[result["request_id"]] = result
        _write_progress(folder, provider, index, len(pending), result)
        reason = _stop_reason(result)
        if reason:
            print(f"STOP: {provider} {reason}. Completed rows were kept. Next daily reset if this is a daily cap: {_next_reset_beirut()}.")
            return 3 if reason == "daily quota" else 2
        if result.get("status") == "api_error":
            failures += 1
            print(f"{provider} {record['request_id']} failed with {result.get('error_code')}. The checkpoint was kept.")
            if failures >= 3:
                print(f"STOP: {provider} had repeated request failures. Remaining rows were not sent.")
                return 2
            continue
        failures = 0
        if index % 25 == 0 or index == len(pending):
            done = sum(is_complete(latest.get(row["request_id"])) for row in frame.to_dict("records"))
            print(f"{provider}: {done}/{len(frame)} complete.")
        if index % 100 == 0:
            package_archive(folder)
    return 0


def _run_overlapping(client, config, provider, frame, pending, latest, log_path, folder, workers: int) -> int:
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    stop = threading.Event()
    lock = threading.Lock()
    slot = threading.Lock()
    last_start = {"t": 0.0}
    failures = {"n": 0}
    exit_code = {"value": 0}

    def reserve_start() -> None:
        if stop.is_set():
            raise _NotSent()
        with slot:
            wait = REQUEST_SPACING_SECONDS - (time.monotonic() - last_start["t"])
            if wait > 0:
                time.sleep(wait)
            if stop.is_set():
                raise _NotSent()
            last_start["t"] = time.monotonic()

    def one(record: dict):
        try:
            result = _complete(client, config, record, before_attempt=reserve_start, pace_after=False)
        except _NotSent:
            return None
        with lock:
            append_jsonl(log_path, result)
            latest[result["request_id"]] = result
            reason = _stop_reason(result)
            if reason:
                stop.set()
                exit_code["value"] = 3 if reason == "daily quota" else 2
                print(f"STOP: {provider} {reason}. Completed rows were kept. Next daily reset if this is a daily cap: {_next_reset_beirut()}.")
            elif result.get("status") == "api_error":
                failures["n"] += 1
                print(f"{provider} {record['request_id']} failed with {result.get('error_code')}. The checkpoint was kept.")
                if failures["n"] >= 6:
                    stop.set()
                    exit_code["value"] = 2
                    print(f"STOP: {provider} had repeated request failures. Remaining rows were not sent.")
            else:
                failures["n"] = 0
        return result

    pool = ThreadPoolExecutor(max_workers=workers)
    futures = [pool.submit(one, record) for record in pending]
    finished = 0
    try:
        for future in as_completed(futures):
            future.result()
            finished += 1
            if finished % 25 == 0 or finished == len(futures):
                done = sum(is_complete(latest.get(row["request_id"])) for row in frame.to_dict("records"))
                print(f"{provider}: {done}/{len(frame)} complete.")
            if finished % 100 == 0:
                package_archive(folder)
            if stop.is_set():
                break
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return exit_code["value"]


class _NotSent(Exception):
    """The stop flag fired before this request was sent."""


def _complete(client, config, record: dict, before_attempt=None, pace_after: bool = True) -> dict:
    started = time.monotonic()
    last_kind = "other"
    attempts = 6
    for attempt in range(attempts):
        if before_attempt is not None:
            before_attempt()
        try:
            response = client.models.generate_content(
                model=record["model_requested"],
                contents=record["question"],
                config=config,
            )
            result = _success_record(record, response, started)
            if pace_after:
                _pace(started)
            return result
        except Exception as exc:  # noqa: BLE001 — SDK errors vary
            status = _status_from_exception(exc)
            last_kind = classify_google_error(status, str(exc))
            if last_kind in {"rate_limit", "temporary", "quota_unspecified"} and attempt < attempts - 1:
                # A generic 429 cleared within minutes on this key, so wait out
                # the minute window instead of treating the first burst as a daily cap.
                delay = 45 if last_kind in {"rate_limit", "quota_unspecified"} else min(90, 5 * (2**attempt))
                time.sleep(delay)
                continue
            if last_kind == "quota_unspecified":
                last_kind = "rate_limit"
            return {
                **_settings(record),
                "status": "api_error",
                "error_type": type(exc).__name__,
                "error_code": last_kind,
                "error_summary": _redact(str(exc)),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
    return {
        **_settings(record),
        "status": "api_error",
        "error_type": "RetryExhausted",
        "error_code": last_kind,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _success_record(record: dict, response, started: float) -> dict:
    answer = _response_text(response)
    finish = str(response.candidates[0].finish_reason) if response.candidates else "NO_CANDIDATE"
    normal_stop = finish.lower().split(".")[-1] == "stop"
    usage = response.usage_metadata.model_dump(mode="json") if response.usage_metadata else {}
    headers = _safe_headers(response)
    return {
        **_settings(record),
        "response": answer,
        "finish_reason": finish,
        "model_returned": getattr(response, "model_version", None),
        "status": "ok" if answer.strip() and normal_stop else "generation_issue",
        "usage": usage,
        "service_tier": headers.get("x-gemini-service-tier"),
        "raw_response": _raw_payload(response, headers, answer),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _settings(record: dict) -> dict:
    return {
        **record,
        "temperature": TEMPERATURE,
        "max_output_tokens": MAX_TOKENS,
        "thinking_level": THINKING_LEVEL,
        "tools_enabled": False,
    }


def _response_text(response) -> str:
    try:
        return response.text or ""
    except Exception:
        return ""


def _safe_headers(response) -> dict:
    http = getattr(response, "sdk_http_response", None)
    raw = getattr(http, "headers", None) or {}
    kept = {}
    for key, value in dict(raw).items():
        lowered = str(key).lower()
        if any(part in lowered for part in ("rate", "quota", "tier", "retry")):
            kept[lowered] = str(value)
    return kept


def _raw_payload(response, headers: dict, answer: str) -> dict:
    payload = {
        "model_version": getattr(response, "model_version", None),
        "text": answer,
        "service_tier": headers.get("x-gemini-service-tier"),
    }
    try:
        if response.usage_metadata is not None:
            payload["usage_metadata"] = response.usage_metadata.model_dump(mode="json")
        if response.candidates:
            payload["candidates"] = [candidate.model_dump(mode="json") for candidate in response.candidates]
        feedback = getattr(response, "prompt_feedback", None)
        if feedback is not None:
            payload["prompt_feedback"] = feedback.model_dump(mode="json") if hasattr(feedback, "model_dump") else str(feedback)
    except Exception as exc:  # noqa: BLE001 — keep the answer even if the raw dump fails
        payload["raw_error"] = type(exc).__name__
    return payload


def _pace(started: float) -> None:
    wait = REQUEST_SPACING_SECONDS - (time.monotonic() - started)
    if wait > 0:
        time.sleep(wait)


def _pilot_frame(planned: pd.DataFrame, selected: list[str], provider: str) -> pd.DataFrame:
    return planned[planned["provider"].eq(provider) & planned["question_id"].isin(selected)].copy()


def _write_pilot_report(folder: Path, planned: pd.DataFrame, selected: list[str], log_path: Path) -> tuple[bool, dict]:
    latest, log_report = read_log(log_path)
    models = {}
    valid = True
    for provider in GOOGLE_MODELS:
        frame = _pilot_frame(planned, selected, provider)
        rows = [latest[request_id] for request_id in frame["request_id"] if request_id in latest]
        found = pd.DataFrame(rows)
        entry = _summarize_rows(found, len(frame))
        entry["by_variant"] = _by_variant(found) if len(found) else []
        models[provider] = entry
        blocking = set(entry.get("failure_codes") or {}) & {"billing", "auth", "protocol", "daily_quota"}
        # A truncated answer is a recorded generation_issue. A leftover 503 is retried
        # with the full run. Neither one is a reason to drop the model.
        if blocking or entry["nonempty_responses"] < 1 or entry["saved"] == 0:
            valid = False
        if entry["complete"] < len(frame) - 3:
            valid = False
    summary = {
        "technically_valid": valid,
        "duplicate_overwrites_in_log": log_report["duplicate_overwrites"],
        "models": models,
        "note": "Abstentions, inaccurate answers, and generation_issue rows stay in the log. Billing, authentication, and protocol errors stop the run. A few temporary leftovers are retried in the full run.",
    }
    _write_json(folder / "pilot_report.json", summary)
    return valid, summary


def _summarize_rows(frame: pd.DataFrame, expected: int) -> dict:
    if frame.empty:
        return {
            "expected": expected,
            "saved": 0,
            "complete": 0,
            "technical_failures": expected,
            "nonempty_responses": 0,
            "abstentions": 0,
            "generation_issues": 0,
            "model_versions": [],
            "finish_reasons": {},
            "prompt_tokens": 0,
            "candidate_tokens": 0,
            "thought_tokens": 0,
            "unexpected": ["no saved responses"],
        }
    complete = frame["status"].isin(["ok", "generation_issue"])
    failures = frame[frame["status"].eq("api_error")]
    answers = frame["response"] if "response" in frame.columns else pd.Series([""] * len(frame))
    nonempty = int(answers.fillna("").astype(str).str.strip().ne("").sum())
    abstentions = int(sum(is_abstention(text) for text in answers.fillna("").astype(str)))
    versions = sorted({str(value) for value in frame.get("model_returned", pd.Series(dtype=str)).dropna().unique()})
    finishes = frame["finish_reason"].value_counts().to_dict() if "finish_reason" in frame.columns else {}
    usage = _token_totals(frame)
    unexpected = []
    if int((~complete).sum()):
        unexpected.append(f"{int((~complete).sum())} rows are not ok or generation_issue")
    if usage["thought_tokens"]:
        unexpected.append(f"thought tokens were returned: {usage['thought_tokens']}")
    if "service_tier" in frame.columns:
        tiers = sorted({str(value) for value in frame["service_tier"].dropna().unique() if str(value) not in {"", "None", "standard"}})
        if tiers:
            unexpected.append("service tier was not standard: " + ", ".join(tiers))
    return {
        "expected": expected,
        "saved": int(len(frame)),
        "complete": int(complete.sum()),
        "technical_failures": int(len(failures)),
        "failure_codes": failures["error_code"].value_counts().to_dict() if len(failures) and "error_code" in failures else {},
        "nonempty_responses": nonempty,
        "abstentions": abstentions,
        "generation_issues": int(frame["status"].eq("generation_issue").sum()),
        "model_versions": versions,
        "finish_reasons": {str(key): int(value) for key, value in finishes.items()},
        "status_counts": {str(key): int(value) for key, value in frame["status"].value_counts().to_dict().items()},
        **usage,
        "unexpected": unexpected,
    }


def _by_variant(frame: pd.DataFrame) -> list[dict]:
    rows = []
    for variant, group in frame.groupby("variant"):
        answers = group["response"].fillna("").astype(str) if "response" in group.columns else pd.Series(dtype=str)
        rows.append(
            {
                "variant": variant,
                "n": int(len(group)),
                "abstentions": int(sum(is_abstention(text) for text in answers)),
                "generation_issues": int(group["status"].eq("generation_issue").sum()),
                "technical_failures": int(group["status"].eq("api_error").sum()),
                "unique_responses": int(answers.nunique()),
            }
        )
    return rows


def _token_totals(frame: pd.DataFrame) -> dict:
    prompt = candidate = thoughts = 0
    if "usage" not in frame.columns:
        return {"prompt_tokens": 0, "candidate_tokens": 0, "thought_tokens": 0}
    for usage in frame["usage"]:
        if not isinstance(usage, dict):
            continue
        prompt += int(usage.get("prompt_token_count") or usage.get("prompt_tokens") or 0)
        candidate += int(usage.get("candidates_token_count") or usage.get("completion_tokens") or 0)
        thoughts += int(usage.get("thoughts_token_count") or 0)
    return {"prompt_tokens": prompt, "candidate_tokens": candidate, "thought_tokens": thoughts}


def _export_completed_models(folder: Path, planned: pd.DataFrame, log_path: Path) -> None:
    latest, _ = read_log(log_path)
    for provider in GOOGLE_MODELS:
        ids = planned.loc[planned["provider"].eq(provider), "request_id"]
        if all(is_complete(latest.get(request_id)) for request_id in ids):
            _export_one_model(folder, planned, log_path, provider)


def _export_one_model(folder: Path, planned: pd.DataFrame, log_path: Path, provider: str) -> None:
    from arabic_llm.annotate import export_annotations

    latest, _ = read_log(log_path)
    frame = planned[planned["provider"].eq(provider)]
    if not all(is_complete(latest.get(request_id)) for request_id in frame["request_id"]):
        print(f"{provider} is not complete, so annotation files were not written.")
        return
    rows = [latest[request_id] for request_id in frame["request_id"]]
    responses = pd.DataFrame(rows)
    _write_response_csv(folder / f"responses_{provider}.csv", responses)
    review = responses.merge(
        load_answer_key()[
            [
                "Question ID",
                "Verified correct answer",
                "Acceptable alternative answers",
                "Scoring notes",
            ]
        ],
        left_on="question_id",
        right_on="Question ID",
        how="left",
    )
    review["suggested_label"] = review.apply(lambda row: suggest(row.to_dict()), axis=1)
    review["suggestion_status"] = "provisional_not_a_finding"
    keep = [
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
    review[keep].to_csv(folder / f"provisional_classifications_{provider}.csv", index=False, encoding="utf-8-sig")
    exported = export_annotations(provider, responses, load_answer_key(), folder / "review" / provider)
    print(f"Annotation files for {provider}: {exported['folder']}")
    print(f"Provisional suggestions, not findings: {exported.get('suggestions')}")


def _write_response_csv(path: Path, frame: pd.DataFrame) -> None:
    exported = frame.copy()
    for column in ("usage", "raw_response"):
        if column in exported.columns:
            exported[column] = exported[column].apply(lambda value: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value)
    exported.to_csv(path, index=False, encoding="utf-8-sig")


def _provider_blocked_by_daily(log_path: Path, provider: str) -> bool:
    if not log_path.exists():
        return False
    latest, _ = read_log(log_path)
    return any(
        record.get("provider") == provider and record.get("error_code") == "daily_quota"
        for record in latest.values()
    )


def _quota_messages(log_path: Path) -> list[str]:
    if not log_path.exists():
        return []
    notes = []
    latest, _ = read_log(log_path)
    for record in latest.values():
        summary = str(record.get("error_summary") or "")
        if "per day" in summary.lower() or "free tier" in summary.lower():
            notes.append(f"{record.get('provider')} {record.get('request_id')}: {summary[:500]}")
    return notes


def _finish_partial(folder: Path, planned: pd.DataFrame, log_path: Path, reason: str) -> None:
    latest, log_report = read_log(log_path) if log_path.exists() else ({}, {"duplicate_overwrites": 0, "records": 0})
    counts = []
    for provider, group in planned.groupby("provider"):
        done = sum(is_complete(latest.get(request_id)) for request_id in group["request_id"])
        counts.append(
            {
                "provider": provider,
                "complete": int(done),
                "planned": int(len(group)),
                "remaining": int(len(group) - done),
            }
        )
    _write_response_tables(folder, planned, latest)
    provisional = _provisional_table(folder, planned, latest)
    if len(provisional):
        provisional.to_csv(folder / "provisional_by_model_variant.csv", index=False, encoding="utf-8-sig")
    four = _four_model_provisional(provisional)
    if len(four):
        four.to_csv(folder / "four_model_provisional_counts.csv", index=False, encoding="utf-8-sig")
    procedure = folder / "ANNOTATION_PROCEDURE.md"
    if not procedure.exists():
        procedure.write_text(ANNOTATION_PROCEDURE, encoding="utf-8")
    _copy_merge_tool(folder)
    _write_analysis_scaffold(folder)
    summary = {
        "reason": reason,
        "counts": counts,
        "log_records": log_report.get("records", 0),
        "duplicate_overwrites": log_report.get("duplicate_overwrites", 0),
        "quota_reset_asia_beirut": _next_reset_beirut(),
        "quota_messages": _quota_messages(log_path),
        "original_run_modified": False,
        "provisional_counts_are_findings": False,
    }
    _write_json(folder / "execution_status.json", summary)
    readme = folder / "README.txt"
    readme.write_text(_readme(summary), encoding="utf-8")
    archive = package_archive(folder)
    print(f"Downloadable archive: {archive}")
    for row in counts:
        print(f"  {row['provider']}: {row['complete']} complete, {row['remaining']} remaining of {row['planned']}")


def _write_response_tables(folder: Path, planned: pd.DataFrame, latest: dict) -> None:
    rows = [latest[request_id] for request_id in planned["request_id"] if request_id in latest and is_complete(latest[request_id])]
    if rows:
        _write_response_csv(folder / "responses_complete.csv", pd.DataFrame(rows))


def _provisional_table(folder: Path, planned: pd.DataFrame, latest: dict) -> pd.DataFrame:
    rows = []
    answer_key = load_answer_key()
    for provider, group in planned.groupby("provider"):
        saved = [latest[request_id] for request_id in group["request_id"] if is_complete(latest.get(request_id))]
        if len(saved) != len(group):
            continue
        review = pd.DataFrame(saved).merge(
            answer_key[["Question ID", "Verified correct answer", "Acceptable alternative answers"]],
            left_on="question_id",
            right_on="Question ID",
            how="left",
        )
        review["suggested_label"] = review.apply(lambda row: suggest(row.to_dict()), axis=1)
        for variant, part in review.groupby("variant"):
            labels = part["suggested_label"].value_counts().to_dict()
            rows.append(
                {
                    "model": provider,
                    "variant": variant,
                    "n": int(len(part)),
                    "provisional_exact_match": int(labels.get("correct", 0)),
                    "provisional_abstention": int(labels.get("abstention", 0)),
                    "needs_human_review": int(labels.get("needs_review", 0)),
                    "generation_issue": int(labels.get("generation_issue", 0)),
                    "status": "provisional_not_a_finding",
                    "note": "Exact normalized match or exact abstention phrase only. needs_human_review is not an incorrect label.",
                }
            )
    return pd.DataFrame(rows)


def _four_model_provisional(extension: pd.DataFrame) -> pd.DataFrame:
    original = _original_provisional_counts()
    frames = [frame for frame in (original, extension) if frame is not None and len(frame)]
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    combined["comparison_status"] = "provisional_automatic_not_a_finding"
    return combined


def _original_provisional_counts() -> pd.DataFrame:
    archive = repo_root() / "experiment_results_two_models.zip"
    member = "arabic-llm-run-265-two-models-v1/provisional_by_model_variant.csv"
    if not archive.exists():
        return pd.DataFrame()
    with zipfile.ZipFile(archive) as handle:
        if member not in handle.namelist():
            return pd.DataFrame()
        frame = pd.read_csv(handle.open(member), dtype=str, keep_default_na=False)
    for column in ("n", "provisional_exact_match", "provisional_abstention", "needs_human_review"):
        if column in frame.columns:
            frame[column] = frame[column].astype(int)
    if "generation_issue" not in frame.columns:
        frame["generation_issue"] = 0
    frame["source_archive"] = archive.name
    return frame


def _write_analysis_scaffold(folder: Path) -> None:
    note = folder / "analysis" / "README.txt"
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(
        "\n".join(
            [
                "Human-labeled analysis is not a finding until responses_labeled.csv exists for the models being compared.",
                "The primary Holm family remains the four Qwen and ALLaM comparisons: MSA vs Lebanese, and Lebanese vs Arabizi, within each model.",
                "The Gemini and Gemma comparisons are a separate exploratory Holm family: four_exploratory_gemini_gemma_factual_error_comparisons.",
                "Primary outcomes stay factual error rate, accuracy, abstention rate, incomplete answer rate, cross-variant consistency, McNemar tests, and question-level bootstrap intervals.",
                "Supplementary outputs, written only from human labels, are answer coverage and the conditional factual error rate among non-abstaining responses.",
                "Unmatched automatic rows stay needs_review. They are not coded as incorrect.",
                "python -m arabic_llm analyze reads human labels from the run directory selected by ARABIC_LLM_RUN_DIR.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _copy_merge_tool(folder: Path) -> None:
    source = repo_root() / "tools" / "merge_annotations.py"
    if not source.exists():
        return
    destination = folder / "tools"
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "merge_annotations.py"
    if not target.exists():
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")


def package_archive(folder: Path) -> Path:
    """Zip the extension for download. The archive is stored beside the run folders."""
    destination_dir = folder.parent / "artifacts"
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / "gemini_gemma_experiment_results.zip"
    checksums = []
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            if path.name == ".env" or "GEMINI_API_KEY" in path.name:
                continue
            relative = path.relative_to(folder.parent)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            checksums.append(f"{digest}  {relative.as_posix()}")
            handle.write(path, arcname=str(relative))
        handle.writestr(f"{folder.name}/SHA256SUMS.txt", "\n".join(checksums) + "\n")
    return destination


def _assert_diagnostics_outside(prompts: pd.DataFrame) -> None:
    questions = set(prompts["Question"].astype(str))
    overlap = [item["question"] for item in DIAGNOSTIC_ITEMS if item["question"] in questions]
    if overlap:
        raise RuntimeError("A diagnostic question is in the approved dataset: " + "; ".join(overlap))


def _print_pilot(summary: dict) -> None:
    for provider, entry in summary["models"].items():
        print(
            f"  {provider}: complete {entry['complete']}/{entry['expected']} "
            f"failures={entry['technical_failures']} abstentions={entry['abstentions']} "
            f"generation_issues={entry['generation_issues']} versions={entry['model_versions']} "
            f"tokens prompt={entry['prompt_tokens']} output={entry['candidate_tokens']} thoughts={entry['thought_tokens']}"
        )
        for row in entry.get("by_variant", []):
            print(
                f"    {row['variant']}: n={row['n']} abstentions={row['abstentions']} "
                f"failures={row['technical_failures']} unique={row['unique_responses']}"
            )
        if entry.get("unexpected"):
            print("    unexpected: " + "; ".join(entry["unexpected"]))


def _write_progress(folder: Path, provider: str, index: int, total: int, result: dict) -> None:
    _write_json(
        folder / "progress.json",
        {
            "provider": provider,
            "index_in_batch": index,
            "batch_size": total,
            "last_request_id": result.get("request_id"),
            "last_status": result.get("status"),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _next_reset_beirut() -> str:
    now = datetime.now(PACIFIC)
    reset = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    if now.hour == 0 and now.minute == 0 and now.second == 0:
        reset = now
    beirut = reset.astimezone(timezone(timedelta(hours=2)))
    return beirut.strftime("%Y-%m-%d %H:%M Asia/Beirut")


def _readme(summary: dict) -> str:
    lines = [
        "Arabic LLM Gemini and Gemma extension",
        GOOGLE_RUN_NAME,
        "",
        "This archive is the literature-guided extension. It does not replace the Qwen and ALLaM archive.",
        "gemini-3.5-flash-lite is not Gemini 1.5 Pro. gemma-4-31b-it is not Gemma 2 27B.",
        "Those were the models in Al Almaoui, Bouillon, and Hengchen (2025), https://aclanthology.org/2025.mtsummit-2.4/",
        "",
        "No API key is included.",
        "Provisional counts are not findings. needs_human_review is not an incorrect label.",
        f"Status: {summary['reason']}",
        f"Next Gemini daily-quota reset if a quota was reached: {summary['quota_reset_asia_beirut']}",
        "",
    ]
    for row in summary["counts"]:
        lines.append(f"{row['provider']}: {row['complete']} complete, {row['remaining']} remaining, {row['planned']} planned")
    lines.append("")
    lines.append("Diagnostics are in diagnostics/ and are not experimental responses.")
    return "\n".join(lines) + "\n"
