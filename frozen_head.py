"""Walk-forward calibration of a frozen price LSTM, with matched news ablations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from torch import nn


ROOT = Path(__file__).resolve().parent
PENALTIES = (.01, .1, 1.)
ARMS = ("price", "coverage", "polarity", "dense", "both")


def moving(x, length, operation="sum"):
    table = pd.DataFrame(x).rolling(length, min_periods=length)
    return getattr(table, operation)().to_numpy()


def backbone(x, name, folder):
    """Use the archived two-seed model and reconstruct each 20-session sequence."""
    states = torch.load(folder/f"lstm_{name}.pt", map_location="cpu", weights_only=True)
    scale = json.loads((folder/f"lstm_{name}.json").read_text())["y_scale"]
    windows = np.lib.stride_tricks.sliding_window_view(x, 20, axis=0).transpose(0, 1, 3, 2)
    ok_day, ok_name = np.where(np.isfinite(windows).all(axis=(2, 3)))
    hidden = np.full((*x.shape[:2], 12*len(states)), np.nan, dtype=np.float32)
    point = np.full(x.shape[:2], np.nan, dtype=np.float64)
    for seed, state in enumerate(states):
        lstm, head = nn.LSTM(x.shape[-1],12,batch_first=True).eval(), nn.Linear(12,1).eval()
        lstm.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith("lstm.")})
        head.load_state_dict({k[4:]:v for k,v in state.items() if k.startswith("out.")})
        with torch.inference_mode():
            for start in range(0, len(ok_day), 1024):
                d, s = ok_day[start:start+1024], ok_name[start:start+1024]
                xx = torch.from_numpy(np.ascontiguousarray(windows[d,s], dtype=np.float32))
                _, (last, _) = lstm(xx)
                h = last[0]
                hidden[d+19,s,seed*12:(seed+1)*12] = h.numpy()
                pred = head(h).ravel().numpy() * scale / len(states)
                if seed == 0:
                    point[d+19,s] = pred
                else:
                    point[d+19,s] += pred
    return hidden, point


def blocks(data, checkpoints):
    p = data["price"]
    count = data["count"].astype(np.float64)
    with np.load(checkpoints/"transforms.npz", allow_pickle=False) as trans:
        stdprice = np.clip((p - trans["price_mean"]) / trans["price_sd"], -6, 6)
        d, s = data["news_day"], data["news_stock"]
        projected = (data["embedding"] - trans["pc_center"]) @ trans["pc_axes"].T
        pc = np.zeros((*count.shape,8), dtype=np.float32)
        pc[d,s] = np.clip((projected - trans["pc_mean"]) / trans["pc_sd"], -6, 6)
        countz = np.zeros_like(count,dtype=np.float32)
        countz[d,s] = np.clip((np.log1p(count[d,s].astype(np.float32)) - trans["count_mean"]) / trans["count_sd"], -6, 6)
    h, frozen_price = backbone(stdprice, "price", checkpoints)
    original_input = np.concatenate([stdprice, (count>0)[:,:,None],countz[:,:,None],pc],axis=-1)
    _, frozen_text = backbone(original_input, "dense", checkpoints)
    ar = p[:,:,1]
    vol = np.clip(moving(ar,20,"std"), .005, .08)
    reaction = np.clip(ar/vol,-5,5)
    m5, m20 = moving(ar,5), moving(ar,20)
    issuer = np.broadcast_to(np.eye(ar.shape[1],dtype=np.float32),(*ar.shape,ar.shape[1]))
    price = np.concatenate([h, issuer, p, np.stack([reaction,m5,m20,vol],axis=-1)],axis=-1)
    counts = np.stack([count>0,np.log1p(count),np.log1p(moving(count,5)),np.log1p(moving(count,20))],axis=-1)
    coverage = np.concatenate([price,counts],axis=-1)
    polarity = data["sentiment"][:,:,0] - data["sentiment"][:,:,1]
    def summarize(values):
        result = []
        for length in (1,5):
            denominator = moving(count,length)
            for v in values:
                numerator = moving(count*v,length)
                vmean = np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>0)
                result.extend([vmean,vmean*reaction])
        return np.stack(result,axis=-1)
    tone = summarize([polarity])
    dense = summarize([pc[:,:,j] for j in range(pc.shape[-1])])
    return {"price":price, "coverage":coverage, "polarity":np.concatenate([coverage,tone],axis=-1),
            "dense":np.concatenate([coverage,dense],axis=-1),
            "both":np.concatenate([coverage,tone,dense],axis=-1)}, vol, frozen_price, frozen_text


def split(data, x, start, end):
    date, label = data["date"], data["label_date"]
    ok = np.isfinite(x).all(axis=2) & np.isfinite(data["target"])
    train = ok & ((date<start) & (label<start) & (label!=""))[:,None]
    test = ok & ((date>=start) & (date<end) & (label!=""))[:,None]
    return train,test


def estimates(x, target, volatility, train, test, penalties):
    training = np.array(x[train],dtype=np.float64)
    mean, std = training.mean(axis=0), training.std(axis=0)
    std[std<1e-8] = 1
    training = np.clip((training-mean)/std,-8,8)
    evaluation = np.clip((x[test]-mean)/std,-8,8)
    w = 1 / np.square(volatility[train])
    w /= w.mean()
    for penalty in penalties:
        model = Ridge(alpha=penalty*len(w),solver="cholesky").fit(training,target[train],sample_weight=w)
        yield penalty, model.predict(evaluation)


def run(panel, checkpoints, output):
    output.mkdir(parents=True,exist_ok=True)
    with np.load(panel,allow_pickle=False) as src:
        data = {k:src[k] for k in src.files}
    with threadpool_limits(limits=2):
        x,vol,fp,ft = blocks(data,checkpoints)
        y = data["target"]
        records = []
        for year in (2022,2023):
            for arm in ARMS:
                train,test = split(data,x[arm],str(year),str(year+1))
                # Year-end labels are excluded if they mature beyond the validation window.
                test &= (data["label_date"]<str(year+1))[:,None]
                row, _ = np.where(test)
                for penalty,pred in estimates(x[arm],y,vol,train,test,PENALTIES):
                    daily = pd.Series((pred-y[test])**2,index=row).groupby(level=0).mean()
                    records.append(dict(year=year,arm=arm,penalty=penalty,dates=len(daily),sse=daily.sum()))
        validation = pd.DataFrame(records)
        validation.to_csv(output/"validation.csv",index=False)
        scores = validation.groupby(["arm","penalty"])[["sse","dates"]].sum()
        scores["mse"] = scores.sse/scores.dates
        choices = {}
        for label, candidates in (("price",["price"]),("coverage",["coverage"]),("text",["polarity","dense","both"])):
            options = scores.reset_index().query("arm in @candidates").sort_values(["mse","arm","penalty"])
            best = options.iloc[0]
            choices[label] = (best.arm,float(best.penalty))
        lock = {"selection":choices, "last_development_year":2023,
                "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        (output/"selection.json").write_text(json.dumps(lock,indent=2),encoding="utf8")
        predictions = []
        for year in (2024,2025,2026):
            common = None
            for label,(arm,penalty) in choices.items():
                train,test = split(data,x[arm],str(year),str(year+1))
                if common is None:
                    common = test
                    row,col = np.where(test)
                    frame = pd.DataFrame(dict(date=data["date"][row],ticker=data["ticker"][col],
                        target=y[test],count=data["count"][test],frozen_price=fp[test],frozen_dense=ft[test]))
                np.testing.assert_array_equal(common,test)
                _, frame[label] = next(estimates(x[arm],y,vol,train,test,[penalty]))
            predictions.append(frame)
        pd.concat(predictions,ignore_index=True).to_csv(output/"predictions.csv.gz",index=False)
        print("Locked validation choices", choices, flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel",type=Path,default=ROOT/"data/panel.npz")
    parser.add_argument("--checkpoints",type=Path,default=ROOT/"checkpoints")
    parser.add_argument("--output",type=Path,default=ROOT/"frozen_results")
    args=parser.parse_args()
    torch.set_num_threads(2)
    run(args.panel,args.checkpoints,args.output)
