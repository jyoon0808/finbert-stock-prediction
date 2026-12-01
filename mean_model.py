"""Select and evaluate predeclared corrections to a frozen next-day price LSTM.

Run python mean_model.py validate, followed by python mean_model.py evaluate.
The validation stage only uses dates through 2023. See MEAN_PROTOCOL.md.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from torch import nn

HERE = Path(__file__).resolve().parent
FAMILIES = ("calibrated_price", "coverage", "sentiment", "dense_pca", "dense_full")
SEMANTIC = FAMILIES[2:]
ALPHAS = (0.1, 1., 10., 100.)
FOLDS = (("2022-07-01","2023-01-01"), ("2023-01-01","2023-07-01"),
         ("2023-07-01","2024-01-01"))
BOOTSTRAP_SEED = 20261202


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n",encoding="utf8")


def fingerprints(args):
    files = [args.panel, HERE/"MEAN_PROTOCOL.md", Path(__file__),
             *[args.checkpoints/name for name in ("lstm_price.pt","lstm_price.json","transforms.npz")]]
    return {p.name:digest(p) for p in files}


def read_panel(path, through):
    with np.load(path, allow_pickle=False) as a:
        all_dates = a["date"].astype(str)
        stop = all_dates.searchsorted(through, side="right")
        news_day = a["news_day"].astype(int)
        keep = news_day < stop
        data = {name:a[name][:stop] for name in
                ("price","target","label_date","count","sentiment")}
        data.update(date=all_dates[:stop], ticker=a["ticker"].astype(str),
                    day=news_day[keep], stock=a["news_stock"][keep].astype(int),
                    embedding=a["embedding"][keep].astype(np.float32))
    data["label_date"] = data["label_date"].astype(str)
    if (not (data["date"][1:] > data["date"][:-1]).all() or
            data["price"].shape != (*data["target"].shape,4)):
        raise ValueError("invalid panel calendar or price dimensions")
    pairs = data["day"] * len(data["ticker"]) + data["stock"]
    if not np.array_equal(pairs,np.flatnonzero(data["count"]>0)):
        raise ValueError("sparse headline keys do not match positive-count stock-days")
    return data


class PriceLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(4,12,batch_first=True)
        self.out = nn.Linear(12,1)

    def forward(self,x):
        _,(state,_) = self.lstm(x)
        return self.out(state[-1]).squeeze(-1)


@torch.inference_mode()
def replay(data, checkpoints, first):
    settings = json.loads((checkpoints/"lstm_price.json").read_text(encoding="utf8"))
    with np.load(checkpoints/"transforms.npz",allow_pickle=False) as tx:
        x = np.clip((data["price"] - tx["price_mean"]) / tx["price_sd"], -6, 6)
    x = x[first-19:].transpose(1,0,2)
    windows = np.lib.stride_tricks.sliding_window_view(x,20,axis=1).swapaxes(-1,-2)
    batch = torch.from_numpy(np.ascontiguousarray(windows.reshape(-1,20,4),dtype=np.float32))
    if not torch.isfinite(batch).all():
        raise ValueError("missing price inputs in required baseline windows")
    ensemble = []
    for state in torch.load(checkpoints/"lstm_price.pt",map_location="cpu",weights_only=True):
        net = PriceLSTM()
        net.load_state_dict(state)
        net.eval()
        pred = torch.cat([net(chunk) for chunk in batch.split(1024)]).numpy()
        ensemble.append(pred*settings["y_scale"])
    return np.mean(ensemble,axis=0).reshape(x.shape[0],-1).T


def trailing(x, window):
    cumulative = np.cumsum(x,axis=0,dtype=np.float64)
    out = cumulative.copy()
    out[window:] -= cumulative[:-window]
    return out.astype(np.float32)


def article_mean(values, count, window):
    if values.ndim == 3:
        count = count[:,:,None]
    n = trailing(count,window)
    total = trailing(values*count,window)
    return np.divide(total,n,out=np.zeros_like(total),where=n>0)


def innovation(values, count):
    past = article_mean(values,count,63)
    n = trailing(count,63)
    observed = (count[1:] > 0) & (n[:-1] > 0)
    if values.ndim == 3:
        observed = observed[:,:,None]
    diff = np.zeros_like(values)
    diff[1:] = np.where(observed,values[1:] - past[:-1],0)
    return diff


def prepare(data, checkpoints):
    dates = data["date"]
    first = dates.searchsorted("2022-01-01")
    if first < 64:
        raise ValueError("insufficient pre-2022 history")
    baseline = replay(data,checkpoints,first)
    price, count = data["price"], data["count"].astype(np.float32)
    ar = price[:,:,1]
    # Exclude only the undefined initial price return from the trailing sum.
    mean_ar = trailing(np.nan_to_num(ar,nan=0),5)/5
    shock = np.clip(np.divide(ar,price[:,:,3],out=np.zeros_like(ar),where=price[:,:,3]>0),-4,4)
    price_features = np.concatenate([baseline[:,:,None],price[first:],mean_ar[first:,:,None],
                                     shock[first:,:,None]],axis=2)
    mask = count>0
    coverage = np.stack([mask, np.log1p(count), trailing(mask,5)/5,
                         np.log1p(trailing(count,21)), mask*shock],axis=-1)
    valence = (data["sentiment"][:,:,0] - data["sentiment"][:,:,1])*mask
    sent = np.stack([valence,article_mean(valence,count,5),article_mean(valence,count,21),
                     innovation(valence,count),valence*shock,np.abs(valence)*shock],axis=-1)
    n_old = np.searchsorted(data["day"],first)
    if n_old<17:
        raise ValueError("training-only PCA has insufficient pre-2022 news")
    ids = np.linspace(0,n_old-1,min(n_old,8000),dtype=int)
    pca = PCA(16,svd_solver="randomized",random_state=1701,iterated_power=4).fit(data["embedding"][ids])
    pc = np.zeros((*count.shape,16),np.float32)
    pc[data["day"],data["stock"]] = (data["embedding"] - pca.mean_) @ pca.components_.T
    reduced = np.concatenate([pc,article_mean(pc,count,5),innovation(pc,count),pc*shock[:,:,None]],axis=2)
    full = np.zeros((*baseline.shape,768),np.float32)
    active = data["day"]>=first
    full[data["day"][active]-first,data["stock"][active]] = data["embedding"][active]-pca.mean_
    bank = dict(price=price_features,coverage=coverage[first:],sentiment=sent[first:],
                dense_pca=reduced[first:],dense_full=full)
    return dict(date=dates[first:],ticker=data["ticker"],label_date=data["label_date"][first:],
                target=data["target"][first:],baseline=baseline,count=count[first:],bank=bank)


def design(bank, family, days):
    pieces = [bank["price"][days]]
    if family!="calibrated_price":
        pieces.append(bank["coverage"][days])
    if family in SEMANTIC:
        pieces.append(bank[family][days])
    cube = np.concatenate(pieces,axis=-1)
    return cube.reshape(-1,cube.shape[2]).astype(np.float64)


def normalize(values, mean, sd, family, semantic_width):
    out = np.clip((values - mean)/sd, -5,5)
    if family in SEMANTIC and semantic_width>16:
        out[:,-semantic_width:] *= np.sqrt(16/semantic_width)
    return np.column_stack([np.ones(len(out)),out])


def forecast_grid(panel,family,train,evaluate,alphas):
    bank = panel["bank"]
    x = design(bank,family,train)
    residual = (panel["target"][train]-panel["baseline"][train]).reshape(-1)
    valid = np.isfinite(residual) & np.isfinite(x).all(1)
    # Each eligible training session receives equal weight after missing labels.
    n_stock = len(panel["ticker"])
    day_count = valid.reshape(-1,n_stock).sum(1)
    weight = np.repeat(1/np.maximum(day_count,1),n_stock)[valid]
    weight /= weight.sum()
    x, residual = x[valid],residual[valid]
    mean = np.average(x,axis=0,weights=weight)
    sd = np.sqrt(np.average((x-mean)**2,axis=0,weights=weight))
    sd[sd<1e-8] = 1
    width = bank[family].shape[-1] if family in SEMANTIC else 0
    z = normalize(x,mean,sd,family,width)
    gram = z.T @ (weight[:,None]*z)
    rhs = z.T @ (weight*residual)
    future = normalize(design(bank,family,evaluate),mean,sd,family,width)
    base = panel["baseline"][evaluate]
    forecasts = {}
    for alpha in alphas:
        coef = np.linalg.solve(gram+alpha*np.eye(len(rhs)),rhs)
        forecasts[alpha] = base + (future@coef).reshape(base.shape)
    return forecasts


def metrics(y,pred):
    if y.shape!=pred.shape or not np.isfinite(pred).all():
        raise ValueError("unmatched forecast shapes or missing predictions")
    valid = np.isfinite(y)
    err = np.where(valid,pred-y,np.nan)
    daily_mse = np.nanmean(err**2,axis=1)
    mse = daily_mse.mean()
    nonzero = valid & (pred!=0)
    correct = np.where(nonzero,(pred>0)==(y>0),np.nan)
    accuracy = np.nanmean(np.nanmean(correct,axis=1)) if nonzero.any() else np.nan
    return {"rows":int(valid.sum()),"days":len(y),"mse":mse,"rmse_bp":np.sqrt(mse)*10000,
            "mae_bp":np.nanmean(np.nanmean(abs(err),axis=1))*10000,
            "direction_accuracy":accuracy,"direction_coverage":(nonzero.sum()/valid.sum())}


def training_days(panel,start):
    return np.flatnonzero((panel["date"]<start) & (panel["label_date"]!="") &
                          (panel["label_date"]<start) & np.isfinite(panel["target"]).any(1))


def evaluation_days(panel,start,stop):
    return np.flatnonzero((panel["date"]>=start) & (panel["date"]<stop) &
                          (panel["label_date"]!="") & (panel["label_date"]<stop) &
                          np.isfinite(panel["target"]).any(1))


def summary_rows(panel,days,forecasts,fold):
    return [{"fold":fold,"model":family,"alpha":alpha,**metrics(panel["target"][days],pred)}
            for family,grid in forecasts.items() for alpha,pred in grid.items()]


def validate(args):
    destination=args.output
    destination.mkdir(parents=True,exist_ok=True)
    panel = prepare(read_panel(args.panel,"2023-12-31"),args.checkpoints)
    rows,audit = [],[]
    for start,end in FOLDS:
        tr,ev = training_days(panel,start),evaluation_days(panel,start,end)
        audit.append({"validation_start":panel["date"][ev[0]],"validation_end":panel["date"][ev[-1]],
                      "training_last_outcome":panel["label_date"][tr[-1]],"train_days":len(tr),"validation_days":len(ev)})
        forecasts = {"price_lstm":{0.:panel["baseline"][ev]},"zero":{0.:np.zeros_like(panel["baseline"][ev])}}
        for family in FAMILIES:
            forecasts[family] = forecast_grid(panel,family,tr,ev,ALPHAS)
        rows.extend(summary_rows(panel,ev,forecasts,start))
        print(f"Validation {start} done: {len(tr)} fitting dates, {len(ev)} scored dates",flush=True)
    detail=pd.DataFrame(rows)
    detail.to_csv(destination/"validation.csv",index=False)
    pd.DataFrame(audit).to_csv(destination/"splits.csv",index=False)
    detail["sum_daily_mse"]=detail.mse*detail.days
    pooled=detail.groupby(["model","alpha"],as_index=False)[["sum_daily_mse","days","rows"]].sum()
    pooled["mse"]=pooled.sum_daily_mse/pooled.days
    pooled["rmse_bp"]=np.sqrt(pooled.mse)*10000
    pooled=pooled.sort_values(["mse","alpha"],ascending=[True,False],kind="stable")
    selected=pooled.drop_duplicates("model").set_index("model")
    winner=next(f for f in selected.index if f in SEMANTIC)
    pooled.to_csv(destination/"validation_pooled.csv",index=False)
    lock={"semantic_winner":winner,"alpha":{f:float(selected.at[f,"alpha"]) for f in FAMILIES},
          "validation_mse":selected.mse.to_dict(),"validation_dates":int(selected.days.iloc[0]),
          "inputs_sha256":fingerprints(args),"control":"coverage","test_first":"2024-01-01",
          "forecast_end_exclusive":"2026-12-01","selection_metric":"pooled equal-session MSE"}
    write_json(destination/"selection.json",lock)
    print("Frozen semantic selection:",winner,lock["alpha"][winner],flush=True)


def paired(panel,days,forecasts,winner,period):
    y=panel["target"][days]
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    n=len(days)
    starts=rng.integers(0,n,size=(5000,(n+20)//21))
    indices=((starts[:,:,None]+np.arange(21))%n).reshape(5000,-1)[:,:n]
    records=[]
    for reference in ("price_lstm","calibrated_price","coverage","zero"):
        gain=np.nanmean((forecasts[reference][days]-y)**2-(forecasts[winner][days]-y)**2,axis=1)*1e8
        lo,hi=np.quantile(gain[indices].mean(1),[.025,.975])
        records.append(dict(period=period,candidate=winner,reference=reference,
                            mean_mse_gain_bp2=gain.mean(),ci_low_bp2=lo,ci_high_bp2=hi,
                            sessions=n,block_sessions=21,draws=5000))
    return records


def panel_frame(panel,days):
    return pd.DataFrame({"date":np.repeat(panel["date"][days],len(panel["ticker"])),
            "ticker":np.tile(panel["ticker"],len(days)),
            "label_date":np.repeat(panel["label_date"][days],len(panel["ticker"])),
            "target":panel["target"][days].reshape(-1),"n_articles":panel["count"][days].reshape(-1).astype(int),
            "price_lstm":panel["baseline"][days].reshape(-1)})


def evaluate(args):
    out=args.output
    lock=json.loads((out/"selection.json").read_text(encoding="utf8"))
    if fingerprints(args)!=lock["inputs_sha256"]:
        raise ValueError("post-selection input, checkpoint, code or protocol change")
    panel=prepare(read_panel(args.panel,"2026-11-30"),args.checkpoints)
    tr=training_days(panel,"2024-01-01")
    ev=evaluation_days(panel,lock["test_first"],lock["forecast_end_exclusive"])
    forecasts={"price_lstm":panel["baseline"],"zero":np.zeros_like(panel["baseline"])}
    for family in FAMILIES:
        pred=np.full(panel["baseline"].shape,np.nan,np.float64)
        alpha=lock["alpha"][family]
        pred[ev]=forecast_grid(panel,family,tr,ev,[alpha])[alpha]
        forecasts[family]=pred
    per_row=panel_frame(panel,ev)
    for family in ("zero",*FAMILIES): per_row[family]=forecasts[family][ev].reshape(-1)
    per_row.to_csv(out/"predictions.csv.gz",index=False)
    base_days=training_days(panel,"2026-12-01")
    panel_frame(panel,base_days).to_csv(out/"base_forecasts.csv.gz",index=False)
    scores,effects=[],[]
    for name,days in (("pooled",ev),("2024-25",ev[panel["date"][ev]<"2026"]),
                      ("2026",ev[panel["date"][ev]>="2026"])):
        for family,pred in forecasts.items():
            scores.append(dict(period=name,model=family,**metrics(panel["target"][days],pred[days])))
        effects.extend(paired(panel,days,forecasts,lock["semantic_winner"],name))
    table=pd.DataFrame(scores)
    table.to_csv(out/"holdout_metrics.csv",index=False)
    effects=pd.DataFrame(effects); effects.to_csv(out/"paired_effects.csv",index=False)
    best=lock["semantic_winner"]; vs=effects.query("period=='pooled'").set_index("reference")
    validated=all(lock["validation_mse"][best]<lock["validation_mse"][r] for r in ("price_lstm","coverage"))
    passed=validated and all(vs.at[r,"ci_low_bp2"]>0 for r in ("price_lstm","coverage"))
    write_json(out/"conclusion.json",{"semantic_winner":best,"validation_gate":bool(validated),
               "primary_gate_passed":bool(passed),"fitting_first_decision":panel["date"][tr[0]],
               "fitting_last_outcome":panel["label_date"][tr[-1]],"test_first_decision":panel["date"][ev[0]],
               "test_last_decision":panel["date"][ev[-1]],"test_last_outcome":panel["label_date"][ev[-1]],
               "decision_sessions":len(ev),"stock_days":int(np.isfinite(panel["target"][ev]).sum()),
               "selection_sha256":digest(out/"selection.json")})
    print(table.query("period=='pooled'")[["model","rmse_bp","direction_accuracy"]].to_string(index=False))
    print("Primary improvement gate:",passed,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["validate","evaluate"])
    parser.add_argument("--panel",type=Path,default=HERE/"data/panel.npz")
    parser.add_argument("--checkpoints",type=Path,default=HERE/"checkpoints")
    parser.add_argument("--output",type=Path,default=HERE/"mean_results")
    args=parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=2):
        (validate if args.stage=="validate" else evaluate)(args)


if __name__=="__main__":
    main()
