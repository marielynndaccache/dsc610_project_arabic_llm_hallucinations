"""Paired factual-error summaries. Inputs must already be human-adjudicated labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from arabic_llm.protocol import ALLOWED_LABELS, EVALUABLE_LABELS, SEED

COMPARISONS = [("MSA", "Lebanese"), ("Lebanese", "Arabizi")]
PRIMARY_PROVIDERS = ("ALLaM", "Qwen")
EXPLORATORY_PROVIDERS = ("Gemini", "Gemma")
PRIMARY_COMPARISON_KEYS = {
    (provider, f"{second} minus {first}")
    for provider in PRIMARY_PROVIDERS
    for first, second in COMPARISONS
}
EXPLORATORY_COMPARISON_KEYS = {
    (provider, f"{second} minus {first}")
    for provider in EXPLORATORY_PROVIDERS
    for first, second in COMPARISONS
}


def summary_metrics(labeled: pd.DataFrame) -> pd.DataFrame:
    """Rates over evaluable labels. Ambiguous and generation_issue stay in the excluded count."""
    counts = pd.crosstab([labeled["provider"], labeled["variant"]], labeled["final_label"])
    counts = counts.reindex(columns=sorted(ALLOWED_LABELS), fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts["evaluable"] = counts[sorted(EVALUABLE_LABELS)].sum(axis=1)
    denominator = counts["evaluable"].replace(0, np.nan)
    for label, column in (
        ("incorrect", "factual_error_rate"),
        ("correct", "correct_rate"),
        ("abstention", "abstention_rate"),
        ("incomplete", "incomplete_rate"),
        ("misunderstood", "misunderstood_rate"),
    ):
        counts[column] = counts[label] / denominator
    counts["excluded"] = counts["total"] - counts["evaluable"]
    return counts


def holm_adjust(p_values: pd.Series) -> pd.Series:
    """Holm step-down adjustment. Missing p-values stay missing."""
    valid = p_values.dropna().sort_values()
    adjusted = pd.Series(np.nan, index=p_values.index, dtype=float)
    count = len(valid)
    if count:
        products = valid.to_numpy(dtype=float) * np.arange(count, 0, -1)
        adjusted.loc[valid.index] = np.minimum(1, np.maximum.accumulate(products))
    return adjusted


def paired_tests(labeled: pd.DataFrame, rng: np.random.Generator | None = None) -> pd.DataFrame:
    """McNemar tests and question-level bootstrap CIs within each model.

    Qwen and ALLaM keep the original four comparisons. Their bootstrap stream
    is the historical seed-42 stream in provider-name order, and their Holm
    correction is computed only inside that family. Gemini and Gemma use a
    separate stream and a separate Holm family. Adding those rows does not
    change the primary intervals or the primary adjusted p-values.
    Pairs that are not evaluable on both sides are dropped and reported via n_pairs.
    """
    primary_rng = rng if rng is not None else np.random.default_rng(SEED)
    exploratory_rng = np.random.default_rng(SEED + 1)
    other_rng = np.random.default_rng(SEED + 2)
    present = list(labeled.groupby("provider", sort=True).groups)
    primary = [provider for provider in PRIMARY_PROVIDERS if provider in present]
    exploratory = [provider for provider in EXPLORATORY_PROVIDERS if provider in present]
    other = [provider for provider in present if provider not in set(PRIMARY_PROVIDERS) | set(EXPLORATORY_PROVIDERS)]
    rows = []
    rows.extend(_provider_rows(labeled, primary, primary_rng))
    rows.extend(_provider_rows(labeled, exploratory, exploratory_rng))
    rows.extend(_provider_rows(labeled, other, other_rng))
    tests = pd.DataFrame(rows)
    if len(tests) == 0:
        return tests
    tests["p_holm"] = np.nan
    tests["holm_family"] = "incomplete"
    _apply_holm_family(
        tests,
        PRIMARY_COMPARISON_KEYS,
        "four_primary_factual_error_comparisons",
    )
    _apply_holm_family(
        tests,
        EXPLORATORY_COMPARISON_KEYS,
        "four_exploratory_gemini_gemma_factual_error_comparisons",
    )
    return tests


def _apply_holm_family(tests: pd.DataFrame, keys: set[tuple[str, str]], family: str) -> None:
    observed = set(zip(tests["provider"], tests["comparison"]))
    if not keys <= observed:
        return
    mask = pd.Series(
        [(provider, comparison) in keys for provider, comparison in zip(tests["provider"], tests["comparison"])],
        index=tests.index,
    )
    selected = tests.loc[mask, "p"]
    if selected.isna().any():
        return
    adjusted = holm_adjust(selected)
    tests.loc[adjusted.index, "p_holm"] = adjusted.to_numpy()
    tests.loc[adjusted.index, "holm_family"] = family


def _provider_rows(labeled: pd.DataFrame, providers: list[str], generator: np.random.Generator) -> list[dict]:
    rows = []
    for provider in providers:
        group = labeled[labeled["provider"].eq(provider)]
        wide = group.pivot(index="question_id", columns="variant", values="final_label")
        for first, second in COMPARISONS:
            rows.append(_one_comparison(provider, wide, first, second, generator))
    return rows


def collection_pairs(responses: pd.DataFrame) -> pd.DataFrame:
    """Questions that can enter a paired comparison because both variants were collected.

    A missing response is not an abstention or an error. It is excluded, and
    n_with_both_variants is the sample size available for that comparison.
    """
    rows = []
    if responses.empty:
        return pd.DataFrame(rows)
    for provider, group in responses.groupby("provider", sort=True):
        wide = group.pivot_table(index="question_id", columns="variant", values="request_id", aggfunc="count")
        for first, second in COMPARISONS:
            left = wide[first].fillna(0).gt(0) if first in wide.columns else pd.Series(False, index=wide.index)
            right = wide[second].fillna(0).gt(0) if second in wide.columns else pd.Series(False, index=wide.index)
            both = left & right
            rows.append(
                {
                    "provider": provider,
                    "comparison": f"{second} minus {first}",
                    "n_with_both_variants": int(both.sum()),
                    "n_first_variant": int(left.sum()),
                    "n_second_variant": int(right.sum()),
                    "n_first_only": int((left & ~right).sum()),
                    "n_second_only": int((right & ~left).sum()),
                    "planned_questions": 265,
                    "rule": "Paired tests use only questions with both variants. Missing collection is not imputed.",
                }
            )
    return pd.DataFrame(rows)


def _one_comparison(provider: str, wide: pd.DataFrame, first: str, second: str, generator: np.random.Generator) -> dict:
    if first not in wide.columns or second not in wide.columns:
        return _empty_row(provider, first, second)
    collected = wide[[first, second]]
    n_with_both = int(collected.notna().all(axis=1).sum())
    pair = collected[collected.notna().all(axis=1)]
    pair = pair[pair.isin(EVALUABLE_LABELS).all(axis=1)]
    first_error = pair[first].eq("incorrect").to_numpy(dtype=int)
    second_error = pair[second].eq("incorrect").to_numpy(dtype=int)
    difference = second_error - first_error
    worse = int((difference == 1).sum())
    better = int((difference == -1).sum())
    n_pairs = int(len(difference))
    if n_pairs:
        bootstrap = generator.choice(difference, size=(10000, n_pairs), replace=True).mean(axis=1) * 100
        low, high = np.quantile(bootstrap, [0.025, 0.975])
        delta = float(100 * difference.mean())
    else:
        low = high = delta = np.nan
    if worse + better:
        p_value = float(binomtest(worse, worse + better, 0.5).pvalue)
    elif n_pairs:
        p_value = 1.0
    else:
        p_value = np.nan
    return {
        "provider": provider,
        "comparison": f"{second} minus {first}",
        "n_with_both_variants": n_with_both,
        "n_pairs": n_pairs,
        "worse": worse,
        "better": better,
        "delta_pp": delta,
        "ci_low_pp": low,
        "ci_high_pp": high,
        "p": p_value,
    }


def supplementary_rates(counts: pd.DataFrame) -> pd.DataFrame:
    """Answer coverage and the factual error rate among non-abstaining responses.

    These columns are supplementary. The primary factual error rate stays
    incorrect / evaluable, with abstentions retained in that denominator.
    """
    frame = counts.copy()
    answered = frame["evaluable"] - frame["abstention"]
    frame["non_abstaining"] = answered
    frame["answer_coverage"] = answered / frame["evaluable"].replace(0, np.nan)
    frame["conditional_factual_error_rate"] = frame["incorrect"] / answered.replace(0, np.nan)
    return frame


def cross_variant_consistency(labeled: pd.DataFrame) -> pd.DataFrame:
    """Share of questions whose three variants agree on the factual-error bit.

    A question counts only when MSA, Lebanese, and Arabizi are all evaluable.
    Agreement means all three are incorrect, or all three are not incorrect.
    """
    rows = []
    for provider, group in labeled.groupby("provider", sort=True):
        wide = group.pivot(index="question_id", columns="variant", values="final_label")
        needed = ["MSA", "Lebanese", "Arabizi"]
        if any(column not in wide.columns for column in needed):
            rows.append({"provider": provider, "n_complete": 0, "n_consistent": 0, "consistency": np.nan})
            continue
        trio = wide[needed]
        complete = trio[trio.isin(EVALUABLE_LABELS).all(axis=1)]
        if len(complete) == 0:
            rows.append({"provider": provider, "n_complete": 0, "n_consistent": 0, "consistency": np.nan})
            continue
        errors = complete.apply(lambda column: column.eq("incorrect"))
        consistent = errors.nunique(axis=1).eq(1)
        rows.append(
            {
                "provider": provider,
                "n_complete": int(len(complete)),
                "n_consistent": int(consistent.sum()),
                "consistency": float(consistent.mean()),
            }
        )
    return pd.DataFrame(rows)


def write_factual_error_chart(counts: pd.DataFrame, path: Path) -> None:
    """Grouped bar chart from human-labeled summary rates. Nothing is imputed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rates = counts["factual_error_rate"].unstack("provider").reindex(["MSA", "Lebanese", "Arabizi"]) * 100
    figure, axis = plt.subplots(figsize=(7, 4))
    rates.plot.bar(ax=axis, rot=0)
    axis.set_ylabel("Factual error rate (%)")
    axis.set_xlabel("Question variant")
    axis.set_title("Factual errors by model and language variant")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def representative_errors(labeled: pd.DataFrame, limit: int = 8) -> pd.DataFrame:
    """Human-labeled incorrect rows, in stable order. Empty when none exist."""
    columns = ["provider", "variant", "question_id", "question", "response", "final_label"]
    incorrect = labeled[labeled["final_label"].eq("incorrect")].copy()
    if incorrect.empty:
        return pd.DataFrame(columns=columns)
    available = [column for column in columns if column in incorrect.columns]
    return incorrect.sort_values(["provider", "question_id", "variant"]).head(limit)[available]


def _empty_row(provider: str, first: str, second: str) -> dict:
    return {
        "provider": provider,
        "comparison": f"{second} minus {first}",
        "n_with_both_variants": 0,
        "n_pairs": 0,
        "worse": 0,
        "better": 0,
        "delta_pp": np.nan,
        "ci_low_pp": np.nan,
        "ci_high_pp": np.nan,
        "p": np.nan,
    }
