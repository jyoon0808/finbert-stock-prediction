"""Fit and transfer equal-size readouts from the three original sequence models."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from evaluate_study import bootstrap_dates
from frozen_head import backbone

HERE = Path(__file__).resolve().parent
ARMS = ("price", "coverage", "dense")
PENALTIES = (.01, .1, 1., 10.)
FOLDS = (("2022-07-01", "2023-01-01"), ("2023-01-01", "2023-07-01"), ("2023-07-01", "2024-01-01"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprints(checkpoints):
    paths = [Path(__file__), HERE/"frozen_head.py", HERE/"evaluate_study.py", HERE/"SEQUENCE_TRANSFER.md",
             checkpoints/"transforms.npz", checkpoints/"index.json",
             *(checkpoints/f"lstm_{arm}.{ext}" for arm in ARMS for ext in ("pt", "json"))]
    return {p.name: sha(p) for p in paths}


def json_out(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")


def prepare(panel, dense_panel, checkpoints, first_date, last_date, neutral=False):
    with np.load(panel, allow_pickle=False) as source:
        dates = source["date"].astype(str)
        start = dates.searchsorted(first_date) - 19
        stop = dates.searchsorted(last_date, side="right")
        if start < 0 or stop <= start+19 or not (dates[1:] > dates[:-1]).all():
            raise ValueError("Missing ordered decision and lookback dates.")
        window = slice(start, stop)
        date, label, names = dates[window], source["label_date"][window].astype(str), source["ticker"].astype(str)
        price, count, target = (source[k][window] for k in ("price","count","target"))
        if "source_available" in source and not source["source_available"][window].all():
            raise ValueError("Every ticker and 20-session news lookback needs source coverage.")
    with np.load(dense_panel, allow_pickle=False) as s:
        news_day = s["news_day"].astype(int)
        use = (news_day >= start) & (news_day < stop)
        day, stock = news_day[use] - start, s["news_stock"][use].astype(int)
        vector = s["embedding"][use]
    if (np.any(count < 0) or len(set(names)) != len(names) or
            not np.array_equal(day*len(names)+stock, np.flatnonzero(count>0))):
        raise ValueError("Headline keys do not match the ordered positive-count grid.")
    with np.load(checkpoints/"transforms.npz", allow_pickle=False) as t:
        price = np.clip((price-t["price_mean"])/t["price_sd"], -6, 6).astype(np.float32)
        news = np.zeros((*count.shape, 10), np.float32)
        news[day,stock,0] = 1
        news[day,stock,1] = np.clip((np.log1p(count[day,stock].astype(np.float32))-t["count_mean"])/t["count_sd"], -6, 6)
        pcs = (vector-t["pc_center"]) @ t["pc_axes"].T
        news[day,stock,2:] = np.clip((pcs-t["pc_mean"])/t["pc_sd"], -6, 6)
    inputs = np.concatenate([price, news], axis=2)
    hidden, raw = {}, {}
    for arm, width in zip(ARMS, (4, 6, 14)):
        h, point = backbone(inputs[:,:,:width], arm, checkpoints)
        hidden[arm], raw[arm] = h[19:], point[19:]
    if neutral:
        inputs[:,:,6:] = 0
        h, _ = backbone(inputs, "dense", checkpoints)
        hidden["neutral"] = h[19:]
    if not all(np.isfinite(a).all() for a in (*hidden.values(),*raw.values())):
        raise ValueError("An issuer lacks finite model inputs on the common evaluation grid.")
    if not np.array_equal(label[19:-1], date[20:]):
        raise ValueError("A label date differs from the next trading session.")
    return dict(date=date[19:], label=label[19:], ticker=names, target=target[19:],
                count=count[19:], hidden=hidden, raw=raw)


def fit(h, residual, penalty):
    x = h.reshape(-1, h.shape[-1]).astype(np.float64)
    y = residual.ravel().astype(np.float64)
    if not np.isfinite(y).all():
        raise ValueError("A fitting outcome is missing.")
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1.
    z = np.clip((x-center)/scale, -6, 6)
    xbar, ybar = z.mean(0), y.mean()
    z -= xbar
    coeff = np.linalg.solve(z.T@z/len(y) + penalty*np.eye(z.shape[1]), z.T@(y-ybar)/len(y))
    return dict(center=center, scale=scale, coeff=coeff, intercept=ybar-xbar@coeff)


def predict(h, price, weights):
    z = np.clip((h-weights["center"])/weights["scale"], -6, 6)
    return price + z@weights["coeff"] + weights["intercept"]


def fit_stage(args):
    d = prepare(args.panel, args.panel, args.checkpoints, "2022-01-03", "2023-12-28")
    residual = d["target"] - d["raw"]["price"]
    eligible = (d["label"] != "") & (d["label"] < "2024-01-01")
    rows, splits = [], []
    for lo, hi in FOLDS:
        val = eligible & (d["date"]>=lo) & (d["date"]<hi)
        first = d["date"][val][0]
        train = eligible & (d["date"]<first) & (d["label"]<first)
        splits.append(dict(first_validation=str(first), last_validation_outcome=str(d["label"][val][-1]),
                           last_training_outcome=str(d["label"][train][-1]), training_dates=int(train.sum()),
                           validation_dates=int(val.sum())))
        for arm in ARMS:
            h = d["hidden"][arm]
            for penalty in PENALTIES:
                w = fit(h[train], residual[train], penalty)
                forecasts = predict(h[val], d["raw"]["price"][val], w)
                err = forecasts-d["target"][val]
                rows.append(dict(first_validation=first, arm=arm, penalty=penalty, stock_days=err.size,
                                 squared_error_sum=float(np.square(err).sum())))
    grid = pd.DataFrame(rows)
    grid.to_csv(args.results/"validation.csv", index=False)
    pooled = grid.groupby(["arm","penalty"], as_index=False)[["stock_days", "squared_error_sum"]].sum()
    pooled["rmse_bp"] = np.sqrt(pooled.squared_error_sum / pooled.stock_days)*10_000
    pooled.to_csv(args.results/"validation_pooled.csv", index=False)
    selected, arrays = {}, {}
    for arm in ARMS:
        candidate = pooled[pooled.arm==arm].sort_values(["squared_error_sum","penalty"], ascending=[True, False])
        selected[arm] = float(candidate.penalty.iloc[0])
        w = fit(d["hidden"][arm][eligible], residual[eligible], selected[arm])
        arrays.update({f"{arm}_{name}": v for name,v in w.items()})
    weights_path = args.results/"weights.npz"
    np.savez_compressed(weights_path, **arrays)
    lock = dict(protocol="SEQUENCE_TRANSFER.md", selected_penalties=selected, hidden_coordinates_per_arm=24,
                common_base="original frozen price LSTM", fit_dates=int(eligible.sum()),
                fit_stock_days=int(eligible.sum()*len(d["ticker"])), last_fit_outcome=str(d["label"][eligible][-1]),
                panel_sha256=sha(args.panel), dependencies=fingerprints(args.checkpoints),
                weights_sha256=sha(weights_path), validation=splits)
    json_out(args.results/"lock.json", lock)
    print(f"Frozen {selected} using data ending {lock['last_fit_outcome']}.", flush=True)


def score_stage(args):
    lock = json.loads((args.results/"lock.json").read_text(encoding="utf8"))
    weight_path = args.results/"weights.npz"
    if lock["dependencies"] != fingerprints(args.checkpoints) or lock["weights_sha256"] != sha(weight_path):
        raise ValueError("Registered code, checkpoints or frozen readouts changed.")
    if args.stage == "external":
        panel, dense_panel, last = args.external/"data.npz", args.external/"dense.npz", "2025-12-30"
    else:
        panel, dense_panel, last = args.panel, args.panel, "2026-11-27"
        if sha(panel) != lock["panel_sha256"]:
            raise ValueError("Original cohort data differs from the frozen panel.")
    d = prepare(panel, dense_panel, args.checkpoints, "2024-01-02", last, neutral=True)
    if (d["date"][0]!="2024-01-02" or d["date"][-1]!=last or not np.isfinite(d["target"]).all()
            or d["label"][-1] != {"external":"2025-12-31","primary":"2026-11-30"}[args.stage]):
        raise ValueError("Missing registered test dates or outcomes.")
    base = d["raw"]["price"]
    output = {f"raw_{name}": v for name,v in d["raw"].items()}
    with np.load(weight_path, allow_pickle=False) as array:
        for arm in ARMS:
            w = {k:array[f"{arm}_{k}"] for k in ("center","scale","coeff","intercept")}
            output[arm] = predict(d["hidden"][arm], base, w)
            if arm=="dense":
                output["neutral"] = predict(d["hidden"]["neutral"], base, w)
    sub = args.results/args.stage
    sub.mkdir(exist_ok=True)
    idx = pd.MultiIndex.from_product([d["date"], d["ticker"]], names=["date", "ticker"])
    ledger = pd.DataFrame(dict(label_date=np.repeat(d["label"],len(d["ticker"])),
                               target=d["target"].ravel(), n_articles=d["count"].ravel(),
                               **{k:v.ravel() for k,v in output.items()}), index=idx)
    ledger.to_csv(sub/"predictions.csv.gz")
    daily = pd.DataFrame({k:np.square(v-d["target"]).mean(1) for k,v in output.items()}, index=d["date"])
    daily.index.name = "date"
    daily.to_csv(sub/"daily_mse.csv.gz")
    rmse = np.sqrt(daily.mean())*10_000
    rmse.rename("rmse_bp").to_csv(sub/"metrics.csv", index_label="arm")
    samples = bootstrap_dates(daily.to_numpy(), reps=5000, block=21, seed=20261202)
    sampled = pd.DataFrame(np.sqrt(samples)*10_000, columns=daily.columns)
    contrasts = []
    for reference in ("price", "coverage", "raw_price", "neutral"):
        gain = daily[reference]-daily["dense"]
        simulated = bootstrap_dates(gain.to_numpy()[:,None], reps=5000, block=21, seed=20261202)[:,0]
        lo, hi = (sampled[reference]-sampled.dense).quantile([.025,.975])
        contrasts.append(dict(candidate="dense", reference=reference, gain_bp=rmse[reference]-rmse.dense,
                              ci_low_bp=lo, ci_high_bp=hi, one_sided_p=(1+np.sum(simulated-gain.mean()>=gain.mean()))/5001))
    pd.DataFrame(contrasts).to_csv(sub/"comparisons.csv", index=False)
    print(f"Scored {len(ledger)} paired stock-days in {args.stage}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit","primary","external"])
    parser.add_argument("--panel", type=Path, default=HERE/"data/panel.npz")
    parser.add_argument("--checkpoints", type=Path, default=HERE/"checkpoints")
    parser.add_argument("--external", type=Path, default=HERE/"external")
    parser.add_argument("--results", type=Path, default=HERE/"sequence_results")
    args = parser.parse_args()
    args.results.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        (fit_stage if args.stage=="fit" else score_stage)(args)
