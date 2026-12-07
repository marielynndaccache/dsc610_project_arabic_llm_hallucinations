"""Command line for validation, checkpoint status, and pilot review. No calls by default."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from arabic_llm import __version__
from arabic_llm.data import (
    audit_is_present,
    load_answer_key,
    load_prompts,
    load_triplets,
    shared_reference_groups,
    validate_repository,
)
from arabic_llm.paths import audit_path, diagnostics_dir, run_dir
from arabic_llm.plan import (
    active_request_count,
    build_manifest,
    build_requests,
    load_manifest,
    manifest_diff,
    pilot_ids,
    subset,
)
from arabic_llm.protocol import ACTIVE_MODELS, DIAGNOSTIC_ITEMS, EXCLUDED_BEFORE_INFERENCE, INSTRUCTION, MODELS, SECRET_NAMES


IMPORT_HELP = """
Import the Colab checkpoint before any new model call.

In Colab, with Drive mounted:

  %cd /content/drive/MyDrive/Arabic_LLM_Research
  !zip -r /content/run_265_five_models_v2.zip run_265_five_models_v2

Download that zip, then from this repository:

  mkdir -p runs
  unzip -o run_265_five_models_v2.zip -d runs
  python -m arabic_llm status
  python -m arabic_llm pilot-review --provider Qwen

The zip should unpack to runs/run_265_five_models_v2/ and contain
manifest.json, planned_requests.csv, and responses.jsonl.
Do not delete or rewrite responses.jsonl. Latest line per request_id wins.
""".strip()


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="arabic-llm", description="Local runner for the frozen Arabic factual-reliability experiment.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("validate", help="Check the approved files, hashes, and schema.")
    commands.add_parser("status", help="Show the two-model plan. Makes no API calls.")
    commands.add_parser("prepare", help="Write the two-model manifest and 1,590 planned rows. Makes no API calls.")
    commands.add_parser("run", help="Collect Qwen and ALLaM responses when the free Groq quota is confirmed.")
    commands.add_parser(
        "run-google",
        help="Collect the Gemini and Gemma extension in its own run directory. Does not write the Qwen/ALLaM directory.",
    )
    commands.add_parser("analyze", help="Summarize completed reviewer files. Does not call a model or invent labels.")

    review = commands.add_parser("pilot-review", help="Export a pilot review CSV from a saved log. Makes no API calls.")
    review.add_argument("--provider", default="Qwen", choices=list(MODELS))

    diagnose = commands.add_parser(
        "diagnose-qwen",
        help="Show the four out-of-dataset Qwen checks. Add --approve-api-calls to send them.",
    )
    diagnose.add_argument(
        "--approve-api-calls",
        action="store_true",
        help="Send 8 Groq requests (notebook path and direct SDK path). Results stay out of responses.jsonl.",
    )
    args = parser.parse_args(argv)
    handlers = {
        "validate": command_validate,
        "status": command_status,
        "prepare": command_prepare,
        "run": command_run,
        "run-google": command_run_google,
        "analyze": command_analyze,
        "pilot-review": command_pilot_review,
        "diagnose-qwen": command_diagnose,
    }
    return handlers[args.command](args)


def command_prepare(_args: argparse.Namespace) -> int:
    from arabic_llm.run_study import _print_prepare, prepare

    report = prepare()
    _print_prepare(report)
    if report["invalid_prior_rows"]:
        print("STOP: Prior Qwen rows do not match the planned questions.")
        return 2
    if not report["prior_log_found"]:
        print("Qwen checkpoint: not found. The earlier 45 responses cannot be reused until that log is copied here.")
    return 0


def command_run(_args: argparse.Namespace) -> int:
    from arabic_llm.run_study import run_collection

    return run_collection()


def command_run_google(_args: argparse.Namespace) -> int:
    from arabic_llm.google_extension import run_google_extension

    return run_google_extension()


def command_analyze(_args: argparse.Namespace) -> int:
    from arabic_llm.analysis import (
        cross_variant_consistency,
        paired_tests,
        representative_errors,
        summary_metrics,
        write_factual_error_chart,
    )

    folder = run_dir() / "review"
    frames = []
    if folder.exists():
        for path in sorted(folder.glob("*/responses_labeled.csv")):
            frames.append(pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig"))
    if not frames:
        print("No human-labeled responses_labeled.csv files yet.")
        print("Provisional exact-match suggestions are not findings and are not analyzed here.")
        return 0
    labeled = pd.concat(frames, ignore_index=True)
    if "final_label" not in labeled.columns or labeled["final_label"].eq("").any():
        print("STOP: A labeled file still has a blank final_label. Analysis was not written.")
        return 2
    destination = run_dir() / "analysis"
    destination.mkdir(parents=True, exist_ok=True)
    counts = summary_metrics(labeled)
    tests = paired_tests(labeled)
    consistency = cross_variant_consistency(labeled)
    examples = representative_errors(labeled)
    from arabic_llm.analysis import supplementary_rates

    counts.to_csv(destination / "summary_metrics.csv")
    supplementary_rates(counts).to_csv(destination / "supplementary_rates.csv")
    tests.to_csv(destination / "paired_tests.csv", index=False)
    consistency.to_csv(destination / "cross_variant_consistency.csv", index=False)
    examples.to_csv(destination / "representative_factual_errors.csv", index=False)
    write_factual_error_chart(counts, destination / "factual_error_rates.png")
    print(f"Wrote analysis files from {len(labeled)} labeled rows to {destination}")
    print(f"Holm family: {', '.join(sorted(set(tests['holm_family'])))}")
    return 0


def command_validate(_args: argparse.Namespace) -> int:
    problems = validate_repository()
    if problems:
        print("Dataset check failed.")
        for problem in problems:
            print(f"- {problem}")
        return 2
    print("Dataset check passed: 265 groups, 795 prompts, hashes match the approved files.")
    return 0


def command_status(_args: argparse.Namespace) -> int:
    problems = validate_repository()
    print(f"arabic-llm {__version__}")
    print(f"pandas {pd.__version__}")
    print("API calls made: 0")
    print()
    if problems:
        print("Dataset check failed.")
        for problem in problems:
            print(f"- {problem}")
        return 2

    prompts = load_prompts()
    triplets = load_triplets()
    answer_key = load_answer_key()
    selected = pilot_ids(triplets)
    planned = build_requests(prompts)
    manifest = build_manifest(selected)
    smoke = subset(planned, ["Qwen"], selected)
    smoke = smoke[smoke["variant"].eq("MSA")].sort_values("question_id").iloc[0]

    print("Dataset")
    print("  question groups: 265")
    print("  prompts: 795 (265 MSA, 265 Lebanese, 265 Arabizi)")
    print(f"  dataset sha256: {manifest['dataset_sha256']}")
    print(f"  prompts sha256: {manifest['prompts_sha256']}")
    print(f"  shared reference strings: {shared_reference_groups(answer_key)} (allowed; different questions may share an answer)")
    print("  human sign-off:")
    for label, count in answer_key["Human sign-off"].value_counts().items():
        print(f"    {count:3d}  {label}")
    if audit_is_present():
        print(f"  validation audit: {audit_path()}")
    else:
        print("  validation audit: MISSING ArabicCulturalQA_Final_Validation_Audit.xlsx")
        print("    Inference can use the approved 265-file. The audit is still needed to document exclusions.")

    print()
    print("Protocol")
    print("  manifest models: " + ", ".join(f"{name}={model}" for name, model in MODELS.items()))
    print("  active models: " + ", ".join(ACTIVE_MODELS))
    for name, reason in EXCLUDED_BEFORE_INFERENCE.items():
        print(f"  excluded: {name}. {reason}")
    print(f"  active full requests: {active_request_count()} (265 x 3 x {len(ACTIVE_MODELS)})")
    print(f"  active pilot requests: {15 * 3 * len(ACTIVE_MODELS)} (15 groups x 3 x {len(ACTIVE_MODELS)})")
    print("  pilot ids: " + ", ".join(selected))
    print(f"  Qwen smoke request: {smoke['request_id']}")
    print("  Qwen uses reasoning_effort=none. ALLaM does not support that setting.")

    print()
    print("Checkpoint")
    folder = run_dir()
    print(f"  run dir: {folder}")
    manifest_path = folder / "manifest.json"
    plan_path = folder / "planned_requests.csv"
    log_path = folder / "responses.jsonl"
    exit_code = 0
    if not manifest_path.exists():
        print("  manifest.json: missing")
        print("  Qwen checkpoint is not in the two-model folder yet. Run prepare, then place the old responses.jsonl if you have it.")
    else:
        saved = load_manifest(manifest_path)
        differences = manifest_diff(saved, manifest)
        if differences:
            print("  manifest.json: DIFFERS from the frozen protocol on " + ", ".join(differences))
            print("  The saved manifest was not modified.")
            exit_code = 2
        else:
            print("  manifest.json: matches the two-model protocol")
    print(f"  planned_requests.csv: {'present' if plan_path.exists() else 'missing'}")
    if plan_path.exists() and exit_code == 0:
        saved_plan = pd.read_csv(plan_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if set(saved_plan["request_id"]) != set(planned["request_id"]):
            print("  planned request ids differ from the rebuilt plan. The file was not modified.")
            exit_code = 2
        elif not saved_plan["request_id"].equals(planned["request_id"]):
            print("  planned request ids match, but row order differs. Responses are keyed by request_id.")
        else:
            print("  planned request ids and order match.")
    if not log_path.exists():
        print("  responses.jsonl: missing")
    else:
        from arabic_llm.checkpoints import read_log

        latest, report = read_log(log_path)
        print(
            f"  responses.jsonl: {report['records']} records, "
            f"{len(latest)} unique request ids, {report['duplicate_overwrites']} overwritten duplicates"
        )
        if report["skipped_partial_final_line"]:
            print("  recovered: skipped a truncated final line")
        _print_log_counts(latest, planned, selected)

    print()
    print("Credentials (presence only)")
    for name in SECRET_NAMES:
        state = "set" if os.environ.get(name, "").strip() else "unset"
        note = ""
        if name == "GROQ_API_KEY" and state == "unset":
            note = " required for Qwen and ALLaM"
        if name != "GROQ_API_KEY":
            note = " not used in this two-model run"
        print(f"  {name}: {state}{note}")
    print()
    print(IMPORT_HELP)
    return exit_code


def command_pilot_review(args: argparse.Namespace) -> int:
    problems = validate_repository()
    if problems:
        print("Dataset check failed.")
        for problem in problems:
            print(f"- {problem}")
        return 2
    prompts = load_prompts()
    triplets = load_triplets()
    answer_key = load_answer_key()
    selected = pilot_ids(triplets)
    planned = build_requests(prompts)
    provider = args.provider
    expected = subset(planned, [provider], selected).copy()
    print(f"API calls made: 0")
    print(f"{provider} pilot requests in the frozen plan: {len(expected)}")
    log_path = run_dir() / "responses.jsonl"
    if not log_path.exists():
        print(f"responses.jsonl is not at {log_path}.")
        print(IMPORT_HELP)
        return 2

    from arabic_llm.checkpoints import is_complete, read_log
    from arabic_llm.review import (
        add_suggestions,
        attach_answer_key,
        pilot_distribution,
        question_mismatches,
        write_pilot_review,
    )

    latest, report = read_log(log_path)
    found_ids = [request_id for request_id in expected["request_id"] if request_id in latest]
    missing = sorted(set(expected["request_id"]) - set(found_ids))
    rows = [latest[request_id] for request_id in expected["request_id"] if request_id in latest]
    frame = pd.DataFrame(rows)
    print(
        f"log records: {report['records']}; unique ids: {len(latest)}; "
        f"duplicate overwrites: {report['duplicate_overwrites']}"
    )
    if frame.empty:
        print(f"No saved {provider} pilot responses in the log.")
        return 2
    distribution = pilot_distribution(frame)
    _print_distribution(distribution)
    complete_ids = [request_id for request_id in expected["request_id"] if is_complete(latest.get(request_id))]
    print(f"complete (ok or generation_issue): {len(complete_ids)} / {len(expected)}")
    if missing:
        print(f"missing request ids: {len(missing)}")
        for request_id in missing[:10]:
            print(f"  {request_id}")
    incomplete = [
        request_id
        for request_id in found_ids
        if not is_complete(latest.get(request_id))
    ]
    if incomplete:
        print(f"not complete: {len(incomplete)}")
        for request_id in incomplete[:10]:
            record = latest[request_id]
            print(f"  {request_id} status={record.get('status')} error_type={record.get('error_type')} error_code={record.get('error_code')}")
    if len(complete_ids) != len(expected):
        print("Pilot review file was not written because the recovered pilot is incomplete.")
        return 2

    finished = pd.DataFrame([latest[request_id] for request_id in complete_ids])
    mismatches = question_mismatches(finished, expected)
    if len(mismatches):
        print(f"Logged question text differs from the planned prompt on {len(mismatches)} rows. No review file written.")
        for _, row in mismatches.head(5).iterrows():
            print(f"  {row['request_id']}")
            print(f"    logged:  {str(row['question_logged'])[:180]}")
            print(f"    planned: {str(row['question_planned'])[:180]}")
        return 2
    print("Logged questions match the planned prompts.")
    review = attach_answer_key(
        finished,
        answer_key,
        ["Question ID", "Verified correct answer", "Acceptable alternative answers", "Scoring notes"],
    )
    review = add_suggestions(review)
    unmatched = review["Question ID"].isna().sum() if "Question ID" in review.columns else len(review)
    if unmatched:
        print(f"{unmatched} responses did not join to the answer key. No review file written.")
        return 2
    destination = run_dir() / f"pilot_review_{provider}.csv"
    write_pilot_review(review, destination)
    suggestions = review["suggested_label"].value_counts().to_dict()
    print(f"Suggested labels (provisional, not ground truth): {suggestions}")
    print(f"Wrote {len(review)} rows to {destination}")
    return 0


def command_diagnose(args: argparse.Namespace) -> int:
    print("These prompts are out of dataset. They are not research records and are not written to responses.jsonl.")
    print("Frozen system instruction:")
    print(INSTRUCTION)
    print("Settings: model qwen/qwen3.8-27b, temperature 0, max_completion_tokens 256, reasoning_effort none.")
    for item in DIAGNOSTIC_ITEMS:
        print(f"- {item['id']}: {item['question']} ({item['note']})")
    if not args.approve_api_calls:
        print("No API call made.")
        print("`python -m arabic_llm run` sends these four prompts before the experiment and keeps them out of responses.jsonl.")
        return 0
    if not os.environ.get("GROQ_API_KEY", "").strip():
        print("GROQ_API_KEY is unset. No call was made.")
        return 2
    from groq import Groq

    from arabic_llm.inference import secret
    from arabic_llm.run_study import run_qwen_diagnostics

    client = Groq(api_key=secret("GROQ_API_KEY"), timeout=60, max_retries=0)
    run_qwen_diagnostics(client)
    print(f"Diagnostic log: {diagnostics_dir() / 'qwen_out_of_dataset.jsonl'}")
    return 0


def load_dotenv() -> None:
    from arabic_llm.paths import repo_root

    path = repo_root() / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, value = stripped.split("=", 1)
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if name and name not in os.environ:
            os.environ[name] = value


def _print_log_counts(latest: dict, planned: pd.DataFrame, selected: list[str]) -> None:
    from arabic_llm.checkpoints import is_complete

    print("  saved complete responses:")
    for provider in list(MODELS):
        ids = planned.loc[planned["provider"].eq(provider), "request_id"]
        done = sum(is_complete(latest.get(request_id)) for request_id in ids)
        pilot = planned.loc[planned["provider"].eq(provider) & planned["question_id"].isin(selected), "request_id"]
        pilot_done = sum(is_complete(latest.get(request_id)) for request_id in pilot)
        print(f"    {provider}: pilot {pilot_done}/45, full {done}/795")


def _print_distribution(distribution: dict) -> None:
    print(f"responses in scope: {distribution['n']}")
    print(f"status counts: {distribution['status_counts']}")
    print(f"unique response texts: {distribution['unique_responses']}")
    print(f"all response texts identical: {distribution['all_responses_identical']}")
    print(f"finish reasons: {distribution['finish_reasons']}")
    print(f"models returned: {distribution['models_returned']}")
    for row in distribution["by_variant"]:
        print(
            f"  {row['variant']}: n={row['n']} abstentions={row['abstentions']} "
            f"unique={row['unique_responses']}"
        )
    print("response text counts:")
    for text, count in list(distribution["response_counts"].items())[:12]:
        shown = text.replace("\n", " ")
        if len(shown) > 120:
            shown = shown[:117] + "..."
        print(f"  {count:3d}  {shown}")


if __name__ == "__main__":
    sys.exit(main())
