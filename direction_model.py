"""Walk-forward LSTM classification of next-session stock outperformance.

Use select first to freeze settings on pre-2024 data, then evaluate to score the
locked conditions. The common NPZ contract and study design are in this folder.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
WINDOW, BATCH = 20, 512
ARMS = ("price", "coverage", "finbert")
ARCHES = ("early", "late")
CHECKPOINTS = (2, 6)
THRESHOLDS = (.48, .50, .52)
SEEDS = (17, 43)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprints(panel):
    return {p.name: digest(p) for p in (panel, Path(__file__), HERE / "DIRECTION_PROTOCOL.md")}


def load_panel(path, last_date):
    with np.load(path, allow_pickle=False) as source:
        dates = source["date"].astype(str)
        end = int(np.searchsorted(dates, last_date, side="right"))
        d = {k: source[k][:end] for k in ("date", "label_date", "price", "target", "count", "sentiment")}
        d["ticker"] = source["ticker"].astype(str)
        ni = source["news_day"] < end
        for k in ("embedding", "news_day", "news_stock"):
            d[k] = source[k][ni]
    d["date"], d["label_date"] = d["date"].astype(str), d["label_date"].astype(str)
    if np.any(d["date"][1:] <= d["date"][:-1]):
        raise ValueError("Decision sessions must be unique and increasing")
    if not np.array_equal(d["label_date"][:-1], d["date"][1:]):
        raise ValueError("The outcome must fall on the immediately following session")
    price_row = np.isfinite(d["price"]).all(2)
    complete = np.zeros(price_row.shape, bool)
    complete[WINDOW-1:] = np.lib.stride_tricks.sliding_window_view(price_row, WINDOW, axis=0).all(-1)
    known = (d["label_date"] != "") & (d["label_date"] <= last_date)
    d["day"], d["stock"] = np.where(complete & np.isfinite(d["target"]) & known[:, None])
    outcomes = d["target"][d["day"], d["stock"]]
    d["y"] = (outcomes > 0).astype(np.float32)
    if not np.all(d["count"][d["news_day"], d["news_stock"]] > 0):
        raise ValueError("News vectors disagree with coverage")
    return d


def fold_indices(d, year):
    dates = d["date"][d["day"]]
    evaluate = np.flatnonzero(np.char.startswith(dates, str(year)))
    if not len(evaluate):
        raise ValueError(f"Empty evaluation year {year}")
    first = dates[evaluate[0]]
    train = np.flatnonzero((dates < first) & (d["label_date"][d["day"]] < first))
    if not len(train):
        raise ValueError(f"Empty training sample for {year}")
    return train, evaluate


def zscore(values, fitting):
    sample = fitting.astype(np.float64)
    mean, scale = sample.mean(axis=0), sample.std(axis=0)
    return np.clip((values - mean.astype(np.float32)) / np.where(scale > 1e-6, scale, 1).astype(np.float32),
                   -6, 6).astype(np.float32)


def fold_features(d, train):
    used = np.zeros(d["count"].shape, bool)
    for lag in range(WINDOW):
        used[d["day"][train] - lag, d["stock"][train]] = True
    news_day, news_stock = d["news_day"], d["news_stock"]
    observed_train = used[news_day, news_stock]
    fit_ids = np.flatnonzero(observed_train)
    # Sort explicitly by (decision day, stock) before chronological subsampling.
    fit_ids = fit_ids[np.lexsort((news_stock[fit_ids], news_day[fit_ids]))]
    if len(fit_ids) > 8000:
        fit_ids = fit_ids[np.linspace(0, len(fit_ids)-1, 8000, dtype=int)]
    pca = PCA(n_components=8, svd_solver="randomized", random_state=17, iterated_power=5)
    pca.fit(d["embedding"][fit_ids])
    coords = pca.transform(d["embedding"]).astype(np.float32)
    features = np.zeros((*d["count"].shape, 17), np.float32)
    features[:, :, :4] = zscore(d["price"], d["price"][used])
    count = np.log1p(d["count"][news_day, news_stock].astype(np.float32))
    features[news_day, news_stock, 4] = 1
    features[news_day, news_stock, 5] = zscore(count, count[observed_train])
    sentiment = d["sentiment"][news_day, news_stock]
    features[news_day, news_stock, 6:9] = zscore(sentiment, sentiment[observed_train])
    features[news_day, news_stock, 9:] = zscore(coords, coords[observed_train])
    return features


def series_tensors(d, features, arm, train, evaluate):
    x = features.copy()
    if arm == "price":
        x[:, :, 4:] = 0
    elif arm == "coverage":
        x[:, :, 6:] = 0
    windows = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0).transpose(0, 1, 3, 2)
    def take(idx):
        values = windows[d["day"][idx] - WINDOW + 1, d["stock"][idx]]
        if not np.isfinite(values).all():
            raise ValueError("Missing value in a supposedly complete training or evaluation window")
        return torch.from_numpy(np.ascontiguousarray(values))
    return take(train), take(evaluate)


class DirectionNet(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.arch = arch
        if arch == "early":
            self.encoder = nn.LSTM(17, 12, batch_first=True)
        else:
            self.price_encoder = nn.LSTM(4, 8, batch_first=True)
            self.news_encoder = nn.LSTM(13, 4, batch_first=True)
        self.output = nn.Linear(12, 1)

    def forward(self, values):
        if self.arch == "early":
            _, (state, _) = self.encoder(values)
            hidden = state[-1]
        else:
            _, (price, _) = self.price_encoder(values[:, :, :4])
            _, (news, _) = self.news_encoder(values[:, :, 4:])
            hidden = torch.cat([price[-1], news[-1]], dim=1)
        return self.output(hidden).flatten()


def fit_predict(train_x, y, eval_x, arch, checkpoints):
    probabilities = {e: np.zeros(len(eval_x), np.float64) for e in checkpoints}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = DirectionNet(arch)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        shuffle = torch.Generator().manual_seed(seed)
        for epoch in range(1, max(checkpoints) + 1):
            model.train()
            for batch in torch.randperm(len(y), generator=shuffle).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                logits = model(train_x[batch])
                loss = nn.functional.binary_cross_entropy_with_logits(logits, y[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
            if epoch in probabilities:
                model.eval()
                with torch.inference_mode():
                    pred = torch.cat([torch.sigmoid(model(b)) for b in eval_x.split(1024)]).numpy()
                probabilities[epoch] += pred / len(SEEDS)
    return probabilities


def predict_grid(d, year, requested):
    train, evaluate = fold_indices(d, year)
    features = fold_features(d, train)
    y = torch.from_numpy(d["y"][train])
    pred = {}
    for arm in ARMS:
        train_x, eval_x = series_tensors(d, features, arm, train, evaluate)
        for arch in ARCHES:
            epochs = sorted({e for a, h, e in requested if a == arm and h == arch})
            if not epochs:
                continue
            probs = fit_predict(train_x, y, eval_x, arch, epochs)
            pred.update({(arm, arch, e): p for e, p in probs.items()})
            print(f"{year} {arm} {arch} epochs {epochs} complete", flush=True)
        del train_x, eval_x
    day, stock = d["day"][evaluate], d["stock"][evaluate]
    frame = pd.DataFrame({"date": d["date"][day], "label_date": d["label_date"][day],
                          "ticker": d["ticker"][stock], "target": d["target"][day, stock],
                          "actual": d["y"][evaluate].astype(int), "n_articles": d["count"][day, stock],
                          "training_positive_rate": float(y.double().mean())})
    audit = {"year": year, "train_rows": len(train), "evaluation_rows": len(frame),
             "last_training_outcome": max(d["label_date"][d["day"][train]]),
             "first_evaluation_decision": frame.date.min(), "last_evaluation_outcome": frame.label_date.max()}
    assert audit["last_training_outcome"] < audit["first_evaluation_decision"]
    return pred, frame, audit


def metrics(frame, probability, threshold):
    y = frame.actual.to_numpy()
    decisions = probability >= threshold
    return {"rows": len(frame), "dates": frame.date.nunique(), "accuracy": float(np.mean(decisions == y)),
            "balanced_accuracy": float(balanced_accuracy_score(y, decisions)),
            "auc": float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else float("nan"),
            "brier": float(np.mean((probability-y)**2)), "predicted_positive_rate": float(decisions.mean()),
            "actual_positive_rate": float(y.mean())}


def table_for_grid(pred, frame, period):
    return [{"period": period, "arm": arm, "architecture": arch, "epochs": epoch, "threshold": thresh,
             **metrics(frame, p, thresh)} for (arm, arch, epoch), p in pred.items() for thresh in THRESHOLDS]


def select(args):
    d = load_panel(args.panel, "2023-12-31")
    keys = [(a, h, e) for a in ARMS for h in ARCHES for e in CHECKPOINTS]
    frames, audits, ledger = [], [], []
    estimates = {k: [] for k in keys}
    for year in (2021, 2022, 2023):
        p, f, audit = predict_grid(d, year, keys)
        frames.append(f)
        audits.append(audit)
        ledger.extend(table_for_grid(p, f, str(year)))
        for k in keys:
            estimates[k].append(p[k])
    frame = pd.concat(frames, ignore_index=True)
    merged = {k: np.concatenate(ps) for k, ps in estimates.items()}
    pooled = pd.DataFrame(table_for_grid(merged, frame, "pooled"))
    choices = {}
    for arm in ARMS:
        candidates = pooled[pooled.arm == arm].assign(
            arch_order=lambda f: f.architecture.map({"early":0, "late":1}),
            threshold_distance=lambda f: (f.threshold - .5).abs())
        chosen = candidates.sort_values(["accuracy","balanced_accuracy","brier","arch_order","epochs",
                                         "threshold_distance","threshold"],
                                        ascending=[False,False,True,True,True,True,True]).iloc[0]
        key = (arm, chosen.architecture, int(chosen.epochs))
        choices[arm] = {"architecture": key[1], "epochs": key[2], "threshold": float(chosen.threshold)}
        frame[arm + "_prob"] = merged[key]
        frame[arm + "_decision"] = (merged[key] >= chosen.threshold).astype(int)
    pd.concat([pd.DataFrame(ledger), pooled], ignore_index=True).to_csv(args.results/"validation_grid.csv", index=False)
    frame.to_csv(args.results/"validation_predictions.csv.gz", index=False)
    lock = {"sha256": fingerprints(args.panel), "validation_last_outcome": frame.label_date.max(),
            "choices": choices, "seeds": list(SEEDS), "folds": audits}
    (args.results/"frozen_selection.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(json.dumps(choices, indent=2), flush=True)


def paired_intervals(frame, comparisons):
    dates = frame.date.to_numpy()
    correct = {role: (frame[role+"_decision"].to_numpy() == frame.actual.to_numpy()).astype(float)
               for role in set(sum(([a,b] for a,b in comparisons), []))}
    overall = pd.DataFrame(correct).groupby(dates, sort=True).mean()
    if frame.groupby("date").size().nunique() != 1:
        raise ValueError("Unequal stock counts per test date; revise paired aggregation")
    n = len(overall)
    rng = np.random.default_rng(2026)
    starts = rng.integers(n, size=(5000, (n+20)//21))
    ix = ((starts[:,:,None] + np.arange(21)) % n).reshape(5000,-1)[:,:n]
    rows = []
    for a,b in comparisons:
        diff = (overall[a] - overall[b]).to_numpy()
        lower, upper = np.quantile(diff[ix].mean(axis=1), [.025,.975])
        rows.append(dict(candidate=a, reference=b, dates=n, paired_rows=len(frame),
                         accuracy_gain_pp=100*diff.mean(), ci_low_pp=100*lower, ci_high_pp=100*upper,
                         block_sessions=21, draws=5000, seed=2026))
    return pd.DataFrame(rows)


def evaluate(args):
    lock = json.loads((args.results/"frozen_selection.json").read_text(encoding="utf-8"))
    if lock["sha256"] != fingerprints(args.panel):
        raise ValueError("Inputs or source changed after selection; reproduce validation first")
    d = load_panel(args.panel, "2026-11-30")
    roles = {}
    for arm, conf in lock["choices"].items():
        roles[arm] = (arm, conf["architecture"], conf["epochs"], conf["threshold"])
    _, architecture, epochs, threshold = roles["finbert"]
    for arm in ("price", "coverage"):
        roles[arm+"_matched"] = (arm, architecture, epochs, threshold)
    frames, audits = [], []
    for year in (2024, 2025, 2026):
        p, frame, audit = predict_grid(d, year, [r[:3] for r in roles.values()])
        audits.append(audit)
        for role,(arm, arch, epoch, threshold) in roles.items():
            frame[role+"_prob"] = p[(arm,arch,epoch)]
            frame[role+"_decision"] = (p[(arm,arch,epoch)] >= threshold).astype(int)
        for role, probs in (("majority", frame.training_positive_rate), ("always_down", 0.), ("always_up", 1.)):
            frame[role+"_prob"] = probs
            frame[role+"_decision"] = (frame[role+"_prob"] >= .5).astype(int)
        frames.append(frame)
    pred = pd.concat(frames, ignore_index=True)
    pred.to_csv(args.results/"holdout_predictions.csv.gz", index=False)
    ratings = []
    groups = [("all", pred), ("same_day_news", pred[pred.n_articles > 0]),
              ("no_same_day_news", pred[pred.n_articles == 0]), *pred.groupby(pred.date.str[:4], sort=True)]
    for label, part in groups:
        for role in [*roles, "majority", "always_down", "always_up"]:
            if part.empty:
                continue
            threshold = roles[role][3] if role in roles else .5
            ratings.append(dict(period=label, model=role, **metrics(part, part[role+"_prob"].to_numpy(), threshold)))
    pd.DataFrame(ratings).to_csv(args.results/"holdout_metrics.csv", index=False)
    contrasts = [("finbert","price"),("finbert","coverage"),("coverage","price"),
                 ("finbert","price_matched"),("finbert","coverage_matched")]
    pairs = paired_intervals(pred, contrasts)
    pairs.to_csv(args.results/"paired_accuracy.csv", index=False)
    pd.DataFrame(audits).to_csv(args.results/"holdout_splits.csv", index=False)
    print(pairs.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "evaluate"])
    parser.add_argument("--panel", type=Path, default=HERE/"data"/"panel.npz")
    parser.add_argument("--results", type=Path, default=HERE/"direction_results")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        {"select":select, "evaluate":evaluate}[args.stage](args)
