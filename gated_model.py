"""Validate an additive gated FinBERT tone residual and transfer locked coefficients."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import mean_model as mean
from evaluate_study import bootstrap_dates


HERE = Path(__file__).resolve().parent
WINDOWS = (1, 5)
PENALTIES = (.1, 1., 10.)
THRESHOLD = .30
EXTERNAL = "ADBE AMGN AXP DE IBM MCD MRK NKE QCOM SBUX V VZ".split()


def json_write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint():
    paths = [Path(__file__), HERE/"GATED_PROTOCOL.md", HERE/"mean_model.py", HERE/"evaluate_study.py",
             HERE/"checkpoints/lstm_price.pt", HERE/"checkpoints/lstm_price.json",
             HERE/"checkpoints/transforms.npz", HERE/"mean_results/selection.json"]
    return {p.relative_to(HERE).as_posix(): mean.digest(p) for p in paths}


def read_features(path, last_date, development):
    """Development reconstructs targets only from stock and SPY closes through 2023."""
    with np.load(path, allow_pickle=False) as a:
        stop = np.searchsorted(a["date"], last_date, side="right")
        data = {k: a[k][:stop] for k in ("price", "count", "sentiment", "date", "label_date")}
        data["ticker"] = a["ticker"].astype(str)
        if development:
            stock, spy = a["adj_close"][:stop], a["spy_close"][:stop]
            y = np.full(stock.shape, np.nan)
            y[:-1] = (stock[1:] / stock[:-1] - 1) - (spy[1:] / spy[:-1] - 1)[:, None]
            data["target"] = y
        else:
            data["available"] = a["source_available"][:stop].astype(bool)
    if (not np.all(data["date"][1:] > data["date"][:-1])
            or not np.array_equal(data["label_date"][:-1], data["date"][1:])):
        raise ValueError("Invalid chronological panel")
    return data


def design(data, checkpoints, first_date):
    first = np.searchsorted(data["date"], first_date)
    if first < 29:
        raise ValueError("Need complete price, rolling count and 20-session LSTM history")
    price = data["price"]
    ar = price[:, :, 1]
    shock = np.clip(np.divide(ar, price[:, :, 3], out=np.zeros_like(ar), where=price[:, :, 3] > 0),
                    -4, 4)
    raw = mean.replay(data, checkpoints, first)
    count = data["count"].astype(np.float32)
    present = count > 0
    base = np.concatenate([raw[:, :, None], price[first:],
                           (mean.trailing(np.nan_to_num(ar, nan=0), 5) / 5)[first:, :, None],
                           shock[first:, :, None]], axis=2)
    coverage = np.stack([present, np.log1p(count), mean.trailing(present, 5)/5,
                         np.log1p(mean.trailing(count, 21)), present*shock], axis=2)
    tone = (data["sentiment"][:, :, 0] - data["sentiment"][:, :, 1]) * present
    windows = {}
    for length in WINDOWS:
        signed = mean.article_mean(tone, count, length)[first:].astype(float)
        known = mean.trailing(count, length)[first:] > 0
        gate = known & (np.abs(signed) >= THRESHOLD)
        windows[length] = dict(active=gate,
                               gate=np.stack([np.ones_like(signed), shock[first:]], axis=2),
                               tone=np.stack([signed, signed*shock[first:]], axis=2))
    design = dict(date=data["date"][first:], label_date=data["label_date"][first:], raw=raw,
                  ticker=data["ticker"], coverage=np.concatenate([base, coverage[first:]], axis=2),
                  count=count[first:], windows=windows)
    if "target" in data:
        design["target"] = data["target"][first:]
    return design


def fit_ridge(values, response, valid, active, penalty, center):
    """Fit outside observations have zero weight; within a date retain the original issuer weight."""
    w = np.broadcast_to(1/np.maximum(valid.sum(axis=1), 1)[:, None], valid.shape)
    take = active & valid
    x, y, w = values[take].astype(float), response[take], w[take]
    if not len(y):
        width = values.shape[-1]
        return dict(offset=[0.]*width, scale=[1.]*width, coefficient=[0.]*(width+int(center)),
                    intercept=center, training_active=0)
    w = w / w.sum()
    offset = np.average(x, axis=0, weights=w) if center else np.zeros(x.shape[1])
    scale = np.sqrt(np.average((x-offset)**2, axis=0, weights=w))
    scale[scale < 1e-8] = 1.
    z = np.clip((x-offset)/scale, -5, 5)
    if center:
        z = np.column_stack([np.ones(len(z)), z])
    gram = z.T @ (w[:, None]*z)
    coef = np.linalg.solve(gram + penalty*np.eye(len(gram)), z.T @ (w*y))
    return dict(offset=offset.tolist(), scale=scale.tolist(), coefficient=coef.tolist(),
                intercept=center, training_active=int(len(y)))


def predict_ridge(values, fit):
    z = np.clip((values.astype(float)-fit["offset"])/fit["scale"], -5, 5)
    coef = np.asarray(fit["coefficient"])
    if fit["intercept"]:
        return coef[0] + z @ coef[1:]
    return z @ coef


def coverage_fit(panel, train, penalty):
    x, raw, y = panel["coverage"][train], panel["raw"][train], panel["target"][train]
    valid = np.isfinite(y) & np.isfinite(x).all(axis=2) & np.isfinite(raw)
    return fit_ridge(x, y-raw, valid, valid, penalty, center=True)


def branches(panel, train, coverage, window, penalties):
    w = panel["windows"][window]
    active = w["active"][train]
    y = panel["target"][train]
    base = panel["raw"][train] + predict_ridge(panel["coverage"][train], coverage)
    valid = np.isfinite(y) & np.isfinite(base)
    gate_x, tone_x = w["gate"][train], w["tone"][train]
    gate_fit = fit_ridge(gate_x, y-base, valid, active, 1., center=False)
    residual = y-base-np.where(active, predict_ridge(gate_x, gate_fit), 0.)
    return gate_fit, {a: fit_ridge(tone_x, residual, valid, active, a, center=False) for a in penalties}


def project(panel, dates, window, coverage, gate_fit, tone_fit):
    w = panel["windows"][window]
    active = w["active"][dates]
    raw = panel["raw"][dates].astype(float)
    base = raw + predict_ridge(panel["coverage"][dates], coverage)
    gate = base + np.where(active, predict_ridge(w["gate"][dates], gate_fit), 0.)
    tone = gate + np.where(active, predict_ridge(w["tone"][dates], tone_fit), 0.)
    np.testing.assert_array_equal(tone[~active], base[~active])
    np.testing.assert_array_equal(tone[~active], gate[~active])
    return {"raw_price": raw, "coverage": base, "matched_gate": gate, "signed_tone": tone}


def develop(source, out, checkpoints):
    data = read_features(source, "2023-12-31", development=True)
    if len(data["ticker"]) != 29 or set(data["ticker"]) & set(EXTERNAL):
        raise ValueError("Unexpected development companies or external overlap")
    panel = design(data, checkpoints, "2022-01-01")
    base_lock = json.loads((HERE/"mean_results/selection.json").read_text())
    alpha = float(base_lock["alpha"]["coverage"])
    ledger = []
    for start, stop in mean.FOLDS:
        train = mean.training_days(panel, start)
        dates = mean.evaluation_days(panel, start, stop)
        base = coverage_fit(panel, train, alpha)
        for length in WINDOWS:
            control, fits = branches(panel, train, base, length, PENALTIES)
            active = panel["windows"][length]["active"][dates]
            for penalty, fit in fits.items():
                forecasts = project(panel, dates, length, base, control, fit)
                scores = {name: float(np.mean(np.mean((f-panel["target"][dates])**2, axis=1)))
                          for name, f in forecasts.items()}
                ledger.append(dict(start=start, stop_exclusive=stop, window=length, penalty=penalty,
                                   validation_days=len(dates), last_training_label=panel["label_date"][train[-1]],
                                   last_validation_label=panel["label_date"][dates[-1]],
                                   stock_days=int(active.size), active=int(active.sum()), **scores))
    validation = pd.DataFrame(ledger)
    validation.to_csv(out/"validation.csv", index=False)
    rows = []
    for (window, penalty), sub in validation.groupby(["window", "penalty"]):
        expected = {col: np.average(sub[col], weights=sub.validation_days)
                    for col in ("raw_price", "coverage", "matched_gate", "signed_tone")}
        rows.append(dict(window=window, penalty=penalty, dates=int(sub.validation_days.sum()),
                         stock_days=int(sub.stock_days.sum()), active=int(sub.active.sum()), **expected))
    pooled = pd.DataFrame(rows).sort_values(["signed_tone","penalty","window"], ascending=[True,False,True])
    pooled.to_csv(out/"validation_pooled.csv", index=False)
    chosen = pooled.iloc[0]
    window, penalty = int(chosen.window), float(chosen.penalty)
    train = mean.training_days(panel, "2024-01-01")
    base = coverage_fit(panel, train, alpha)
    gate, tones = branches(panel, train, base, window, [penalty])
    lock = dict(window=window, penalty=penalty, absolute_polarity_threshold=THRESHOLD, coverage_penalty=alpha,
                coverage=base, matched_gate=gate, signed_tone=tones[penalty],
                fitting_dates=int(len(train)), validation_dates=int(chosen.dates),
                first_training_signal=panel["date"][train[0]], last_training_label=panel["label_date"][train[-1]],
                development_tickers=data["ticker"].tolist(), external_tickers=EXTERNAL,
                inputs_sha256=fingerprint(), original_panel_sha256=mean.digest(source),
                validation_sha256=mean.digest(out/"validation.csv"))
    json_write(out/"selection.json", lock)
    print(f"Locked window={window}, penalty={penalty:g}, active validation stock-days={int(chosen.active)}. "
          f"Selection SHA256 {mean.digest(out/'selection.json')}")


def external_scores(y, predictions, active, dates, out):
    rows, pairs = [], []
    for period, time in [("pooled", np.ones(len(dates), bool)), ("2024", dates < "2025"), ("2025", dates >= "2025")]:
        for population, mask in [("all", np.ones_like(active)), ("active", active)]:
            keep = time & mask.any(axis=1)
            if not keep.any():
                continue
            m = mask[keep]
            methods = list(predictions)
            daily = np.stack([np.divide(np.where(m, (p[keep]-y[keep])**2, 0.).sum(axis=1), m.sum(axis=1))
                              for p in predictions.values()], axis=1)
            sampled = bootstrap_dates(daily)
            metric = np.sqrt(daily.mean(axis=0))*10000
            boot = np.sqrt(sampled)*10000
            ctx = dict(period=period, population=population, dates=int(keep.sum()), stock_days=int(m.sum()))
            for j, name in enumerate(methods):
                ci = np.quantile(boot[:, j], [.025,.975])
                rows.append(dict(**ctx, model=name, rmse_bp=metric[j], ci_low=ci[0], ci_high=ci[1]))
                if name == "signed_tone":
                    continue
                k = methods.index("signed_tone")
                gain = daily[:, j] - daily[:, k]
                gain_sample = bootstrap_dates(gain[:,None])[:,0]
                p = (1+np.sum(gain_sample-gain.mean() >= gain.mean()))/(1+len(gain_sample))
                lo, hi = np.quantile(boot[:,j]-boot[:,k],[.025,.975])
                pairs.append(dict(**ctx, comparator=name, gain_rmse_bp=metric[j]-metric[k],
                                  ci_low=lo, ci_high=hi, one_sided_p=p if (period,population)==("pooled","all") else np.nan))
    pd.DataFrame(rows).to_csv(out/"external_performance.csv",index=False)
    pd.DataFrame(pairs).to_csv(out/"external_paired.csv",index=False)


def transfer(source, out, checkpoints):
    lock = json.loads((out/"selection.json").read_text())
    if lock["inputs_sha256"] != fingerprint():
        raise ValueError("Model code, protocol, pretrained weights or development selection changed")
    data = read_features(source, "2025-12-31", development=False)
    if data["ticker"].tolist() != EXTERNAL:
        raise ValueError("External cohort differs from the protocol")
    panel = design(data, checkpoints, "2024-01-02")
    dates = np.flatnonzero((panel["label_date"] != "") & (panel["label_date"] <= "2025-12-31"))
    if len(dates) != 501 or len(data["available"].shape) != 2:
        raise ValueError("Incomplete registered external decision range or availability mask")
    first = np.searchsorted(data["date"], "2024-01-02")
    if not data["available"][first-20:first+dates[-1]+1].all():
        raise ValueError("Missing documented source availability for at least one required indicator")
    predictions = project(panel, dates, lock["window"], lock["coverage"], lock["matched_gate"], lock["signed_tone"])
    active = panel["windows"][lock["window"]]["active"][dates]
    # Read outcomes only after projecting the unchanged coefficients for every issuer and date.
    with np.load(source, allow_pickle=False) as a:
        y = a["target"][first+dates]
    if not np.isfinite(y).all() or not all(np.isfinite(p).all() for p in predictions.values()):
        raise ValueError("Missing external target or forecast")
    frame = pd.DataFrame(dict(date=np.repeat(panel["date"][dates],len(EXTERNAL)), ticker=np.tile(EXTERNAL,len(dates)),
                              label_date=np.repeat(panel["label_date"][dates],len(EXTERNAL)), target=y.ravel(),
                              count=panel["count"][dates].ravel(), active=active.ravel(),
                              **{k:v.ravel() for k,v in predictions.items()}))
    frame.to_csv(out/"external_predictions.csv.gz", index=False)
    external_scores(y,predictions,active,panel["date"][dates],out)
    json_write(out/"external_audit.json", dict(panel_sha256=mean.digest(source), selection_sha256=mean.digest(out/"selection.json"),
               dates=len(dates), stocks=len(EXTERNAL), stock_days=int(y.size), active_stock_days=int(active.sum()),
               inactive_stock_days=int((~active).sum()), max_abs_inactive_difference=0.,
               first_signal=panel["date"][dates[0]], last_signal=panel["date"][dates[-1]],
               last_label=panel["label_date"][dates[-1]]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["develop", "transfer"])
    parser.add_argument("--development-panel", type=Path, default=HERE/"data/panel.npz")
    parser.add_argument("--external-panel", type=Path, default=HERE/"external/data.npz")
    parser.add_argument("--output", type=Path, default=HERE/"gated_results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.stage == "develop":
            develop(args.development_panel, args.output, HERE/"checkpoints")
        else:
            transfer(args.external_panel, args.output, HERE/"checkpoints")
