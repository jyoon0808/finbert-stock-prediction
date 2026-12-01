"""Evaluate the three locked forecast families on an identical chronological test panel.

Run with no arguments from any directory. Use --self-test for deterministic fixtures.
Decimal returns are converted to basis points only after calculating RMSE.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PRIMARY = ("conditional_mean", "calibrated_head", "direction")
BOOT_SEED, DRAWS, BLOCK = 20261202, 5000, 21
KEY = ["date", "ticker"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(panel):
    with np.load(panel, allow_pickle=False) as data:
        mask = (data["date"] >= "2024-01-02") & (data["label_date"] != "")
        dates, labels, names = data["date"][mask], data["label_date"][mask], data["ticker"]
        table = pd.DataFrame({
            "date": np.repeat(dates, len(names)), "label_date": np.repeat(labels, len(names)),
            "ticker": np.tile(names, len(dates)), "count": data["count"][mask].ravel(),
            "target": data["target"][mask].ravel()}).set_index(KEY)
    if (len(table) != 21170 or len(dates) != 730 or len(names) != 29 or dates[0] != "2024-01-02"
            or dates[-1] != "2026-11-27" or labels[-1] != "2026-11-30"):
        raise ValueError("Unexpected common evaluation dates or panel size")
    return table


def read_forecasts(root, path, benchmark):
    frame = pd.read_csv(root / path, float_precision="round_trip").set_index(KEY).sort_index()
    if not frame.index.is_unique or not frame.index.equals(benchmark.index):
        raise ValueError(f"Stock-date keys differ from the complete registered population in {path}")
    np.testing.assert_allclose(frame.target, benchmark.target, atol=1e-12, rtol=1e-7)
    if "label_date" in frame:
        np.testing.assert_array_equal(frame.label_date, benchmark.label_date)
    for name in ["count", "n_articles"]:
        if name in frame:
            np.testing.assert_array_equal(frame[name], benchmark["count"])
    return frame


def lock(root, name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def read_inputs(root):
    panel = root / "data/panel.npz"
    benchmark = canonical(panel)
    locations = {"conditional_mean": "mean_results/predictions.csv.gz",
                 "calibrated_head": "frozen_results/predictions.csv.gz",
                 "direction": "direction_results/holdout_predictions.csv.gz"}
    lockfiles = ["mean_results/selection.json", "frozen_results/selection.json",
                 "direction_results/frozen_selection.json"]
    chosen = lock(root, lockfiles[0])["semantic_winner"]
    dense = lock(root, lockfiles[1])["selection"]["text"][0]
    direct = lock(root, lockfiles[2])
    frames = {family: read_forecasts(root, path, benchmark) for family, path in locations.items()}
    # The direction pipeline uses development-selected classes and thresholds.
    # A zero abnormal return is classified with the nonpositive group.
    np.testing.assert_array_equal(frames["direction"]["actual"], benchmark.target.to_numpy() > 0)
    if direct["validation_last_outcome"] >= "2024-01-02":
        raise ValueError("Direction model selection used a holdout outcome")
    direction = frames["direction"]
    for role in ["price", "coverage", "finbert", "price_matched", "coverage_matched"]:
        setting = "finbert" if role.endswith("_matched") else role
        threshold = direct["choices"][setting]["threshold"]
        # Saved probabilities are float32. A probability within its rounding
        # precision of the threshold can be decided by the original logits.
        probs = direction[role + "_prob"].to_numpy()
        clear = np.abs(probs - threshold) > np.finfo(np.float32).eps
        np.testing.assert_array_equal(direction[role + "_decision"].to_numpy()[clear], probs[clear] >= threshold)
    np.testing.assert_allclose(frames["conditional_mean"].price_lstm, frames["calibrated_head"].frozen_price,
                               atol=2e-9, rtol=1e-5)
    engines = {"conditional_mean": ("return", frames["conditional_mean"],
               {"text": chosen, "price": "price_lstm", "coverage": "coverage",
                "calibrated_price": "calibrated_price", "zero": "zero"}),
               "calibrated_head": ("return", frames["calibrated_head"],
               {"text": "text", "price": "price", "coverage": "coverage"}),
               "direction": ("direction", frames["direction"],
               {"text": "finbert_decision", "price": "price_decision", "coverage": "coverage_decision",
                "price_matched": "price_matched_decision", "coverage_matched": "coverage_matched_decision"}),
               "original_transfer": ("return", frames["calibrated_head"],
               {"text": "frozen_dense", "price": "frozen_price"})}
    sources = {str(p): digest(root / p) for p in [*locations.values(), *lockfiles, "data/panel.npz"]}
    return benchmark, engines, sources, {"conditional_mean_text": chosen, "calibrated_head_text": dense,
                                         "direction_choices": direct.get("choices", {})}


def daily_values(rows, preds, mapping, task, with_news):
    include = rows["count"].to_numpy() > 0 if with_news else np.ones(len(rows), dtype=bool)
    y = rows.target.to_numpy()[include]
    outputs = {}
    for name, column in mapping.items():
        prediction = preds[column].to_numpy()[include]
        if not np.isfinite(prediction).all():
            raise ValueError(f"Missing prediction in {column}")
        if task == "return":
            outputs[name] = (prediction - y) ** 2
        else:
            if not np.isin(prediction, [0, 1]).all():
                raise ValueError(f"Invalid direction decisions in {column}")
            outputs[name] = (prediction == (y > 0)).astype(float)
    df = pd.DataFrame(outputs, index=rows.index.get_level_values("date")[include])
    grouped = df.groupby(level="date", sort=True)
    daily = grouped.mean()
    daily["stock_days"] = grouped.size()
    return daily


def bootstrap_dates(values, reps=DRAWS, block=BLOCK, seed=BOOT_SEED):
    """Resample entire ordered date clusters; the final partial block is truncated."""
    n = len(values)
    if n == 0:
        raise ValueError("Empty evaluation group")
    rng = np.random.default_rng(seed)
    samples = np.empty((reps, values.shape[1]), dtype=float)
    blocks = (n + block - 1) // block
    for lo in range(0, reps, 64):
        hi = min(lo + 64, reps)
        starts = rng.integers(n, size=(hi-lo, blocks))
        indices = (starts[:, :, None] + np.arange(block)) % n
        samples[lo:hi] = values[indices.reshape(hi-lo, -1)[:, :n]].mean(axis=1)
    return samples


def display(raw, task):
    return np.sqrt(raw) * 10_000 if task == "return" else raw * 100


def compare(daily, task, primary):
    arms = list(daily.columns.drop("stock_days"))
    raw = daily[arms].to_numpy()
    means = raw.mean(axis=0)
    sampled = bootstrap_dates(raw)
    levels, sample_levels = display(means, task), display(sampled, task)
    metric = "rmse_bp" if task == "return" else "accuracy_percent"
    unit = "return_basis_points" if task == "return" else "accuracy_percentage_points"
    performance, contrasts = [], []
    for i, arm in enumerate(arms):
        lo, hi = np.quantile(sample_levels[:, i], [.025, .975])
        performance.append(dict(arm=arm, metric=metric, estimate=levels[i], ci_low=lo, ci_high=hi))
        if arm == "text":
            continue
        j = arms.index("text")
        sign = 1 if task == "return" else -1
        gain = sign * (levels[i] - levels[j])
        gain_samples = sign * (sample_levels[:, i] - sample_levels[:, j])
        lo, hi = np.quantile(gain_samples, [.025, .975])
        # The null test is based on the date-mean MSE/accuracy gap. Positive is better.
        # For RMSE the MSE-based null has the same sign and equality boundary.
        daily_gain = sign * (raw[:, i] - raw[:, j])
        raw_gain = daily_gain.mean()
        # Compute the paired mean from the differences themselves to avoid cancellation.
        registered = primary and arm in ("price", "coverage")
        pvalue = np.nan
        if registered:
            resampled_gain = bootstrap_dates(daily_gain[:, None])[:, 0]
            adjusted = resampled_gain - raw_gain
            pvalue = float((1 + np.count_nonzero(adjusted >= raw_gain)) / (len(adjusted) + 1))
        contrasts.append(dict(comparator=arm, gain=gain, gain_unit=unit, ci_low=lo, ci_high=hi,
                              positive_gain_favors="text", mean_daily_gain_for_test=raw_gain,
                              test_scale="mse_decimal_squared" if task == "return" else "accuracy_fraction",
                              primary=registered, one_sided_p=pvalue,
                              holm_p=np.nan))
    return performance, contrasts


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return out


def run(root, output):
    rows, engines, sources, choices = read_inputs(root)
    performance, comparisons, daily_rows = [], [], []
    periods = {"2024-26": ("2024-01-02", "2026-11-27"), "2024-25": ("2024-01-02", "2025-12-31"),
               "2026": ("2026-01-02", "2026-11-27")}
    for family, (task, predictions, mapping) in engines.items():
        for subset in ("all", "news"):
            daily = daily_values(rows, predictions, mapping, task, subset == "news")
            tidy = daily.reset_index().melt(id_vars=["date", "stock_days"],
                                            var_name="arm", value_name="date_mean")
            daily_rows.append(tidy.assign(family=family, subset=subset,
                                          daily_measure="mse" if task == "return" else "fraction_correct"))
            for period, (first, last) in periods.items():
                group = daily.loc[first:last]
                context = dict(period=period, subset=subset, family=family, dates=len(group),
                               stock_days=int(group.stock_days.sum()))
                primary = family in PRIMARY and subset == "all" and period == "2024-26"
                scores, effects = compare(group, task, primary)
                performance.extend({**context, **record} for record in scores)
                comparisons.extend({**context, **record} for record in effects)
    perf, diff = pd.DataFrame(performance), pd.DataFrame(comparisons)
    for comparator in ["price", "coverage"]:
        mask = diff.primary & (diff.comparator == comparator)
        if len(diff.loc[mask]) != len(PRIMARY):
            raise AssertionError("Expected three registered comparisons per control family")
        diff.loc[mask, "holm_p"] = holm(diff.loc[mask, "one_sided_p"])
    primary = diff[diff.primary].copy()
    tests = []
    for family in PRIMARY:
        selected = primary[primary.family == family]
        cols = ["comparator", "gain", "gain_unit", "ci_low", "ci_high", "one_sided_p", "holm_p"]
        positive = int((selected.gain > 0).sum())
        supported = int(((selected.holm_p < .05) & (selected.gain > 0)).sum())
        endpoint = "directional accuracy" if family == "direction" else "RMSE"
        interpretation = (f"The observed {endpoint} improved against {positive} of the two controls. "
                          f"{supported} of the two superiority tests passed the registered Holm correction.")
        tests.append(dict(family=family, comparisons=selected[cols].to_dict("records"),
                          summary=interpretation, both_adjusted_p_below_05_and_positive=(supported == 2)))
    output.mkdir(parents=True, exist_ok=True)
    perf.to_csv(output/"performance.csv", index=False)
    diff.to_csv(output/"comparisons.csv", index=False)
    pd.concat(daily_rows, ignore_index=True).to_csv(output/"date_level_scores.csv.gz", index=False)
    result = dict(first_signal="2024-01-02", last_signal="2026-11-27", final_label="2026-11-30",
                  stock_days=len(rows), days=730, news_stock_days=int((rows["count"] > 0).sum()),
                  uncertainty=dict(resamples=DRAWS, circular_block_sessions=BLOCK, seed=BOOT_SEED,
                                   confidence=.95, adjustments="Separate Holm adjustment of three one-sided "
                                   "tests against price and three against coverage. Individual intervals are pointwise."),
                  interpretation="Positive gain means lower RMSE or higher direction accuracy for the "
                                 "locked semantic arm on this historical sample. No holdout results enter selection.",
                  selections=choices, primary=tests, source_sha256=sources)
    (output/"outcomes.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(primary[["family", "comparator", "gain", "ci_low", "ci_high", "one_sided_p", "holm_p"]].to_string(index=False))


def fixtures():
    np.testing.assert_allclose(holm([.03, .001, .02]), [.04, .003, .04])
    np.testing.assert_allclose(holm([1., .75, .5]), np.ones(3))
    sample = np.array([[1., 10.], [3., 30.], [9., 90.]])
    # Every 3-session circular block uses each observation once.
    np.testing.assert_allclose(bootstrap_dates(sample, 19, 3, 7), np.tile(sample.mean(axis=0), (19, 1)))
    dates = ["a", "b", "c"]
    daily = pd.DataFrame({"text": [1., 1., 1.], "price": [4., 4., 4.], "coverage": [1., 1., 1.],
                          "stock_days": [1, 8, 3]}, index=dates)
    _, pairs = compare(daily, "return", True)
    assert pairs[0]["gain"] == 10_000 and pairs[0]["ci_low"] == pairs[0]["ci_high"] == 10_000
    assert pairs[0]["one_sided_p"] == 1/(1+DRAWS)
    assert pairs[1]["gain"] == 0 and pairs[1]["one_sided_p"] == 1
    day = pd.DataFrame({"text": [.5, 1.], "price": [0., .5], "stock_days": [8, 1]})
    _, pairs = compare(day, "direction", True)
    assert pairs[0]["gain"] == pairs[0]["ci_low"] == pairs[0]["ci_high"] == 50
    ix = pd.MultiIndex.from_tuples([("a","A"), ("a","B"), ("b","A"), ("b","B")], names=KEY)
    benchmark = pd.DataFrame({"target": [0., .1, -.1, .2], "count": [1, 0, 1, 1]}, index=ix)
    preds = pd.DataFrame({"cls": [0, 0, 0, 0]}, index=ix)
    both = daily_values(benchmark, preds, {"text": "cls"}, "direction", True)
    np.testing.assert_array_equal(both.stock_days, [1, 2])
    np.testing.assert_allclose(both.text, [1, .5])
    print("Passed dates, ties, subgroup weighting, circular wrap, known gains, null tests and Holm fixtures.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=HERE)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        fixtures()
    else:
        run(args.root, args.output or args.root/"evaluation")
