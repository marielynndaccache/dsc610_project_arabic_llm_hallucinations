"""Read append-only response logs. The latest record for each request_id wins."""

from __future__ import annotations

import json
from pathlib import Path

from arabic_llm.protocol import COMPLETE_STATUSES


def read_log(path: Path) -> tuple[dict[str, dict], dict]:
    """Return latest records and a small recovery report.

    A truncated final line is skipped so a crash during append does not hide
    the earlier complete records. A truncated line in the middle is an error.
    """
    report = {
        "exists": path.exists(),
        "lines": 0,
        "records": 0,
        "duplicate_overwrites": 0,
        "skipped_partial_final_line": False,
        "missing_request_id": 0,
    }
    latest: dict[str, dict] = {}
    if not path.exists():
        return latest, report
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    report["lines"] = len(lines)
    for index, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            if index == len(lines):
                report["skipped_partial_final_line"] = True
                continue
            raise ValueError(f"Invalid JSON on {path} line {index}.") from exc
        request_id = record.get("request_id")
        if not request_id:
            report["missing_request_id"] += 1
            continue
        if request_id in latest:
            report["duplicate_overwrites"] += 1
        latest[str(request_id)] = record
        report["records"] += 1
    return latest, report


def is_complete(record: dict | None) -> bool:
    return bool(record) and record.get("status") in COMPLETE_STATUSES


def records_for(latest: dict[str, dict], request_ids: list[str]) -> list[dict]:
    return [latest[request_id] for request_id in request_ids if request_id in latest]
