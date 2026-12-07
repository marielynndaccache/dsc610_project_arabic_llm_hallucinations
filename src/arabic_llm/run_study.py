"""Prepare the two-model run and, when a free Groq quota is confirmed, collect responses."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from arabic_llm.checkpoints import is_complete, read_log
from arabic_llm.data import load_prompts, load_triplets, validate_repository
from arabic_llm.inference import append_jsonl, secret
from arabic_llm.paths import diagnostics_dir, repo_root, run_dir
from arabic_llm.plan import build_manifest, build_requests, pilot_ids
from arabic_llm.protocol import (
    DIAGNOSTIC_ITEMS,
    INSTRUCTION,
    MAX_TOKENS,
    MIN_REQUEST_INTERVAL_SECONDS,
    MODELS,
    PREVIOUS_RUN_NAME,
    TEMPERATURE,
)

PAID_TOKEN_LIMIT = 100_000


def prepare(directory: Path | None = None) -> dict:
    """Write the two-model manifest and 1,590 planned rows. Does not call Groq."""
    problems = validate_repository()
    if problems:
        raise RuntimeError("Dataset check failed: " + "; ".join(problems))
    folder = directory or run_dir()
    folder.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts()
    selected = pilot_ids(load_triplets())
    manifest = build_manifest(selected)
    planned = build_requests(prompts)
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved != manifest:
            raise RuntimeError(f"Existing manifest at {manifest_path} does not match the two-model protocol. It was not modified.")
    else:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    plan_path = folder / "planned_requests.csv"
    if not plan_path.exists():
        planned.to_csv(plan_path, index=False, encoding="utf-8-sig")
    imported, invalid = import_prior_qwen(folder, planned)
    log_path = folder / "responses.jsonl"
    latest, log_report = read_log(log_path)
    counts = _counts(planned, latest)
    return {
        "folder": folder,
        "planned": planned,
        "pilot_ids": selected,
        "imported_qwen_rows": imported,
        "invalid_prior_rows": invalid,
        "log_report": log_report,
        "counts": counts,
        "prior_log_found": _prior_log() is not None,
    }


def import_prior_qwen(folder: Path, planned: pd.DataFrame) -> tuple[int, list[str]]:
    """Copy valid Qwen rows from the earlier five-model log. The old file is not deleted."""
    prior = _prior_log()
    if prior is None:
        return 0, []
    latest, _report = read_log(prior)
    destination = folder / "responses.jsonl"
    already, _ = read_log(destination)
    qwen = planned[planned["provider"].eq("Qwen")].set_index("request_id")
    copied = 0
    invalid = []
    for request_id, row in qwen.iterrows():
        record = latest.get(request_id)
        if record is None or not is_complete(record):
            continue
        if str(record.get("question", "")) != str(row["question"]):
            invalid.append(str(request_id))
            continue
        returned = str(record.get("model_returned") or "")
        if "qwen/qwen3.8-27b" not in returned:
            invalid.append(str(request_id))
            continue
        if not _prior_settings_match(record):
            invalid.append(str(request_id))
            continue
        if request_id in already and is_complete(already[request_id]):
            continue
        append_jsonl(destination, record)
        copied += 1
    return copied, invalid


def classify_quota(headers: dict) -> str:
    """Return free, paid, or unknown from Groq rate-limit headers. No secret values."""
    lowered = {str(key).lower(): value for key, value in headers.items()}
    raw = lowered.get("x-ratelimit-limit-tokens")
    if raw in (None, ""):
        return "unknown"
    try:
        limit = int(str(raw).split(",")[0])
    except ValueError:
        return "unknown"
    if limit >= PAID_TOKEN_LIMIT:
        return "paid"
    return "free"


def run_collection(directory: Path | None = None) -> int:
    """Collect responses after a free-quota check. Stops rather than starting a billed run."""
    report = prepare(directory)
    _print_prepare(report)
    if report["invalid_prior_rows"]:
        print("STOP: Imported Qwen rows disagree with the planned question text.")
        print("The existing pilot was not treated as valid, and no new model call was made.")
        return 2
    if not os.environ.get("GROQ_API_KEY", "").strip():
        print("STOP: GROQ_API_KEY is unset. No API call was made.")
        print("Add it to .env in this repository. Do not paste the key into chat.")
        if not report["prior_log_found"]:
            print("The 45 Qwen pilot responses are not on this machine, so they cannot be reused yet.")
            print("With the key set, rerun `python -m arabic_llm run` and those 45 will be regenerated under the same settings.")
        return 2

    from groq import Groq

    client = Groq(api_key=secret("GROQ_API_KEY"), timeout=60, max_retries=0)
    listed, list_headers = _listed_models(client)
    quota = classify_quota(list_headers)
    _write_quota(report["folder"], {"source": "models.list", "quota": quota, "limits": _public_limits(list_headers)})
    print(f"Models visible on this Groq account: Qwen={MODELS['Qwen'] in listed}, ALLaM={MODELS['ALLaM'] in listed}")
    print(f"Quota class from list headers: {quota}")
    missing = [name for name, model_id in MODELS.items() if model_id not in listed]
    if missing:
        print("STOP: A selected model is not listed for this account: " + ", ".join(missing))
        print("No substitute was called.")
        return 2
    if quota == "paid":
        print("STOP: The token limit on this key is in the paid Groq range. The 1,590 requests were not started.")
        return 2
    if quota == "unknown":
        print("List headers did not include a token limit. One diagnostic call will be used to read the quota, then the run stops if it is not free.")

    try:
        diagnostic_headers = run_qwen_diagnostics(client)
    except RuntimeError as exc:
        print(str(exc))
        return 2
    if diagnostic_headers:
        diagnostic_quota = classify_quota(diagnostic_headers)
        _write_quota(report["folder"], {"source": "diagnostic", "quota": diagnostic_quota, "limits": _public_limits(diagnostic_headers)})
        print(f"Quota class from diagnostic headers: {diagnostic_quota}")
        if diagnostic_quota == "paid":
            print("STOP: Diagnostic headers show a paid token limit. Experiment requests were not started.")
            return 2
        if diagnostic_quota == "unknown" and quota == "unknown":
            print("STOP: Free quota could not be confirmed. Experiment requests were not started.")
            return 2
    return _run_both_models(client, report)


def run_qwen_diagnostics(client) -> dict:
    """Four out-of-dataset prompts. Stored outside responses.jsonl."""
    destination = diagnostics_dir() / "qwen_out_of_dataset.jsonl"
    headers = {}
    print("Qwen diagnostics are not experiment records.")
    for item in DIAGNOSTIC_ITEMS:
        record = {
            "request_id": f"diagnostic|{item['id']}|Qwen",
            "provider": "Qwen",
            "model_requested": MODELS["Qwen"],
            "question": item["question"],
            "diagnostic_note": item["note"],
        }
        result, headers = _complete(client, record)
        result["call_path"] = "experiment_client"
        append_jsonl(destination, result)
        print(
            f"  {item['id']}: status={result.get('status')} finish={result.get('finish_reason')} "
            f"response={result.get('response')!r}"
        )
    arithmetic = _last_diagnostic(destination, "diag-arithmetic")
    if arithmetic and _looks_like_abstention(arithmetic.get("response", "")):
        direct, headers = _complete(
            client,
            {
                "request_id": "diagnostic|diag-arithmetic-direct|Qwen",
                "provider": "Qwen",
                "model_requested": MODELS["Qwen"],
                "question": "What is 2 + 2?",
                "diagnostic_note": "direct SDK comparison",
            },
        )
        direct["call_path"] = "direct_sdk"
        append_jsonl(destination, direct)
        print(f"  direct arithmetic: status={direct.get('status')} response={direct.get('response')!r}")
        if _looks_like_abstention(arithmetic.get("response", "")) and not _looks_like_abstention(direct.get("response", "")):
            raise RuntimeError("STOP: The experiment client abstained on 2+2 while a direct call did not. The Qwen pilot configuration needs review before more calls.")
    return headers


def _run_both_models(client, report: dict) -> int:
    folder = report["folder"]
    planned = report["planned"]
    log_path = folder / "responses.jsonl"
    for provider in ("Qwen", "ALLaM"):
        frame = planned[planned["provider"].eq(provider)]
        code = _run_frame(client, provider, frame, log_path)
        if code != 0:
            return code
        from arabic_llm.annotate import export_annotations
        from arabic_llm.data import load_answer_key

        latest, _ = read_log(log_path)
        rows = [latest[request_id] for request_id in frame["request_id"] if is_complete(latest.get(request_id))]
        if len(rows) != len(frame):
            print(f"STOP: {provider} is incomplete ({len(rows)}/{len(frame)}). Annotation export is waiting for a complete model.")
            return 2
        exported = export_annotations(provider, pd.DataFrame(rows), load_answer_key(), folder / "review" / provider)
        print(f"Annotation files for {provider}: {exported['folder']}")
        print(f"Provisional suggestions, not findings: {exported.get('suggestions')}")
    print("Both models have a saved response for every planned request.")
    return 0


def _run_frame(client, provider: str, frame: pd.DataFrame, log_path: Path) -> int:
    latest, _report = read_log(log_path)
    pending = [row for row in frame.to_dict("records") if not is_complete(latest.get(row["request_id"]))]
    print(f"{provider}: {len(frame) - len(pending)} already complete, {len(pending)} remaining.")
    if provider == "ALLaM" and pending:
        smoke = pending[0]
        result, headers = _complete(client, smoke)
        append_jsonl(log_path, result)
        latest[result["request_id"]] = result
        if classify_quota(headers) == "paid":
            print("STOP: ALLaM headers show a paid token limit. Further ALLaM calls were not sent.")
            return 2
        if result.get("status") == "api_error":
            print(f"STOP: ALLaM smoke failed with {result.get('error_type')} code {result.get('error_code')}.")
            return 2
        pending = pending[1:]
        print(f"ALLaM smoke {smoke['request_id']}: status={result.get('status')} response={str(result.get('response', ''))[:120]!r}")
    for index, record in enumerate(pending, start=1):
        result, headers = _complete(client, record)
        append_jsonl(log_path, result)
        latest[result["request_id"]] = result
        if result.get("error_code") == "daily_quota":
            print(f"STOP: {provider} hit a daily Groq quota after {index} new calls in this batch. Completed rows were kept.")
            return 2
        if result.get("status") == "api_error" and result.get("error_code") in {"401", "403"}:
            print(f"STOP: {provider} returned {result.get('error_code')}. No substitute model was called.")
            return 2
        if result.get("status") == "api_error":
            print(f"STOP: {provider} request {record['request_id']} failed with {result.get('error_type')} code {result.get('error_code')}.")
            return 2
        if index % 25 == 0 or index == len(pending):
            done = sum(is_complete(latest.get(row["request_id"])) for row in frame.to_dict("records"))
            print(f"{provider}: {done}/{len(frame)} complete.")
    return 0


def _complete(client, record: dict) -> tuple[dict, dict]:
    started = time.monotonic()
    provider = record["provider"]
    kwargs = {
        "model": record["model_requested"],
        "messages": [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": record["question"]},
        ],
        "temperature": TEMPERATURE,
        "max_completion_tokens": MAX_TOKENS,
    }
    if provider == "Qwen":
        kwargs["reasoning_effort"] = "none"
    last_error = None
    for attempt in range(6):
        try:
            raw = client.chat.completions.with_raw_response.create(**kwargs)
            headers = {str(key).lower(): value for key, value in raw.headers.items()}
            parsed = raw.parse()
            choice = parsed.choices[0]
            answer = choice.message.content or ""
            finish = str(choice.finish_reason)
            normal_stop = finish.lower().split(".")[-1] == "stop"
            result = {
                **record,
                "response": answer,
                "finish_reason": finish,
                "model_returned": parsed.model,
                "status": "ok" if answer.strip() and normal_stop else "generation_issue",
                "usage": parsed.usage.model_dump() if parsed.usage else {},
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            _pace(headers, started)
            return result, headers
        except Exception as exc:  # noqa: BLE001 — provider SDK errors vary
            last_error = exc
            status = getattr(exc, "status_code", getattr(exc, "code", None))
            kind = _error_kind(exc, status)
            if kind == "rate_limit" and attempt < 5:
                time.sleep(MIN_REQUEST_INTERVAL_SECONDS * (attempt + 2))
                continue
            result = {
                **record,
                "status": "api_error",
                "error_type": type(exc).__name__,
                "error_code": "daily_quota" if kind == "daily_quota" else str(status),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            return result, {}
    raise RuntimeError("request failed without a stored result") from last_error


def _listed_models(client) -> tuple[set[str], dict]:
    raw = client.with_raw_response.models.list()
    headers = {str(key).lower(): value for key, value in raw.headers.items()}
    payload = raw.parse()
    return {item.id for item in payload.data}, headers


def _pace(headers: dict, started: float) -> None:
    elapsed = time.monotonic() - started
    wait = MIN_REQUEST_INTERVAL_SECONDS - elapsed
    remaining = headers.get("x-ratelimit-remaining-tokens")
    try:
        if remaining is not None and int(str(remaining).split(",")[0]) < 1000:
            wait = max(wait, 15)
    except ValueError:
        pass
    if wait > 0:
        time.sleep(wait)


def _error_kind(exc: Exception, status) -> str:
    text = str(exc).lower()
    if "per day" in text or "daily" in text or "quota" in text:
        return "daily_quota"
    if str(status) == "429":
        return "rate_limit"
    return str(status)


def _public_limits(headers: dict) -> dict:
    keys = [
        "x-ratelimit-limit-requests",
        "x-ratelimit-remaining-requests",
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-tokens",
    ]
    return {key: headers.get(key) for key in keys if key in headers}


def _write_quota(folder: Path, payload: dict) -> None:
    path = folder / "quota_check.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _counts(planned: pd.DataFrame, latest: dict) -> dict:
    counts = {}
    for provider, group in planned.groupby("provider"):
        done = sum(is_complete(latest.get(request_id)) for request_id in group["request_id"])
        counts[provider] = {"complete": done, "planned": int(len(group)), "remaining": int(len(group) - done)}
    return counts


def _print_prepare(report: dict) -> None:
    print(f"Run directory: {report['folder']}")
    print(f"Planned rows: {len(report['planned'])}")
    print(f"Prior Qwen log found: {report['prior_log_found']}")
    print(f"Qwen rows copied from the earlier log: {report['imported_qwen_rows']}")
    for provider, counts in report["counts"].items():
        print(f"  {provider}: {counts['complete']} complete, {counts['remaining']} remaining, {counts['planned']} planned")


def _prior_settings_match(record: dict) -> bool:
    """Reject a saved Qwen row when it records a different generation setting.

    Older logs may omit these fields. A present field that is not the frozen
    value makes the row invalid, and the run stops instead of mixing settings.
    """
    if "temperature" in record and float(record["temperature"]) != float(TEMPERATURE):
        return False
    if "reasoning_effort" in record and record["reasoning_effort"] != "none":
        return False
    for key in ("max_completion_tokens", "max_output_tokens"):
        if key in record and int(record[key]) != int(MAX_TOKENS):
            return False
    return True


def _prior_log() -> Path | None:
    override = os.environ.get("ARABIC_LLM_PRIOR_LOG", "").strip()
    candidates = []
    if override:
        candidates.append(Path(override))
    candidates.append(repo_root() / "runs" / PREVIOUS_RUN_NAME / "responses.jsonl")
    for path in candidates:
        if path.exists():
            return path
    return None


def _last_diagnostic(path: Path, item_id: str) -> dict | None:
    latest, _report = read_log(path)
    return latest.get(f"diagnostic|{item_id}|Qwen")


def _looks_like_abstention(text: str) -> bool:
    from arabic_llm.scoring import is_abstention

    return is_abstention(text)
