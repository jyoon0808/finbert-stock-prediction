"""Transfer a locked LSTM and its original residual heads to an external price/news panel."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import mean_model as m


ROOT = Path(__file__).resolve().parent
NAMES = ("calibrated_price", "coverage", "sentiment")


def fitted_heads(panel, train, selection):
    models = {}
    for name in NAMES:
        features = m.design(panel["bank"],name,train)
        target = (panel["target"][train]-panel["baseline"][train]).ravel()
        if not (np.isfinite(features).all() and np.isfinite(target).all()):
            raise ValueError("Incomplete original training panel")
        center, scale = features.mean(axis=0), features.std(axis=0)
        scale[scale<1e-8] = 1
        z = m.normalize(features,center,scale,name,6 if name=="sentiment" else 0)
        coef = np.linalg.solve(z.T@z/len(z)+selection["alpha"][name]*np.eye(z.shape[1]), z.T@target/len(z))
        models[name] = (center,scale,coef)
    return models


def make_design(data, first):
    dates, price, count = data["date"],data["price"],data["count"].astype(np.float32)
    if first<64 or not (dates[1:]>dates[:-1]).all():
        raise ValueError("At least 64 previous market sessions needed")
    if not np.isfinite(count).all() or np.any(count<0) or not np.isfinite(data["sentiment"]).all():
        raise ValueError("Unknown news inputs cannot be interpreted as zero")
    base = m.replay(data, ROOT/"checkpoints", first)
    ar = price[:,:,1]
    shock = np.clip(np.divide(ar,price[:,:,3],out=np.zeros_like(ar),where=price[:,:,3]>0),-4,4)
    mean_ar = m.trailing(np.nan_to_num(ar,nan=0),5)/5
    price_x = np.concatenate([base[:,:,None],price[first:],mean_ar[first:,:,None],shock[first:,:,None]],axis=2)
    mask = count>0
    coverage = np.stack([mask,np.log1p(count),m.trailing(mask,5)/5,np.log1p(m.trailing(count,21)),mask*shock],axis=-1)
    tone = (data["sentiment"][:,:,0]-data["sentiment"][:,:,1])*mask
    semantic = np.stack([tone,m.article_mean(tone,count,5),m.article_mean(tone,count,21),
                         m.innovation(tone,count),tone*shock,np.abs(tone)*shock],axis=-1)
    return base,dict(price=price_x,coverage=coverage[first:],sentiment=semantic[first:])


def predict(data, first, models):
    base, bank = make_design(data,first)
    days = np.arange(len(base))
    records = {"price_lstm":base}
    for name,(center,scale,coeff) in models.items():
        x = m.design(bank,name,days)
        z = m.normalize(x,center,scale,name,6 if name=="sentiment" else 0)
        records[name] = base+(z@coeff).reshape(base.shape)
    return records


def main(external, output, check):
    selection = json.loads((ROOT/"mean_results/selection.json").read_text())
    assert selection["semantic_winner"]=="sentiment"
    refdata = m.read_panel(ROOT/"data/panel.npz","2023-12-31")
    panel = m.prepare(refdata,ROOT/"checkpoints")
    heads = fitted_heads(panel,m.training_days(panel,"2024-01-01"),selection)
    if check:
        original = m.read_panel(ROOT/"data/panel.npz","2026-11-30")
        first = np.searchsorted(original["date"],"2024-01-01")
        results = predict(original,first,heads)
        archived = pd.read_csv(ROOT/"mean_results/predictions.csv.gz")
        for name in results:
            pivot=archived.pivot(index="date",columns="ticker",values=name)
            np.testing.assert_allclose(pivot.to_numpy(),results[name][:-1],atol=8e-10,rtol=1e-6)
        print("All four frozen forecasts matched the primary study on 21,170 stock-days.")
        if external is None:
            return
    if external is None:
        raise ValueError("Supply --external with the independently prepared 12-issuer NPZ")
    with np.load(external, allow_pickle=False) as src:
        ext = {k:src[k] for k in src.files}
    expected_roster = sorted("ADBE AMGN AXP DE IBM MCD MRK NKE QCOM SBUX V VZ".split())
    assert ext["ticker"].tolist()==expected_roster
    first = np.searchsorted(ext["date"],"2024-01-01")
    use = np.flatnonzero((ext["date"][first:]<"2026") & (ext["label_date"][first:]!="") &
                         (ext["label_date"][first:]<"2026"))
    assert len(use)==501 and ext["date"][first]=="2024-01-02" and ext["label_date"][first+use[-1]]=="2025-12-31"
    available = ext["source_available"]
    if not available[first+use[0]-63:first+use[-1]+1].all():
        raise ValueError("Incomplete original lookback or test coverage; report the acquisition gap")
    forecasts = predict(ext,first,heads)
    y = ext["target"][first+use]
    if not np.isfinite(y).all():
        raise ValueError("Missing external market labels")
    table = pd.DataFrame(dict(date=np.repeat(ext["date"][first+use],len(expected_roster)),
                         ticker=np.tile(expected_roster,len(use)),target=y.ravel()))
    daily = {}
    for name, values in forecasts.items():
        table[name] = values[use].ravel()
        daily[name] = ((values[use]-y)**2).mean(axis=1)
    from evaluate_study import bootstrap_dates
    metrics, pairs = {}, []
    for name, losses in daily.items():
        metrics[name]=float(np.sqrt(losses.mean())*10000)
        if name=="sentiment":
            continue
        x=np.column_stack([losses,daily["sentiment"]])
        b=bootstrap_dates(x)
        gain=10000*(np.sqrt(b[:,0])-np.sqrt(b[:,1]))
        lo,hi=np.quantile(gain,[.025,.975])
        pairs.append(dict(reference=name,gain_bp=float(10000*(np.sqrt(losses.mean())-np.sqrt(daily["sentiment"].mean()))),
                          ci_low_bp=float(lo),ci_high_bp=float(hi)))
    output.mkdir(parents=True,exist_ok=True)
    table.to_csv(output/"predictions.csv.gz",index=False)
    (output/"metrics.json").write_text(json.dumps(dict(stock_days=len(table),sessions=len(use),
            rmse_bp=metrics,paired=pairs),indent=2)+"\n",encoding="utf8")
    print(metrics, pairs, flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--external",type=Path)
    ap.add_argument("--output",type=Path,default=ROOT/"external/results")
    ap.add_argument("--check",action="store_true")
    a=ap.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main(a.external,a.output,a.check)
