"""Replay the unchanged price and dense LSTM checkpoints on the external issuers."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from frozen_head import backbone
from evaluate_study import bootstrap_dates


HERE = Path(__file__).resolve().parent


def predict(external, vectors, checkpoints):
    p, count = external["price"], external["count"]
    idx, jdx = vectors["news_day"], vectors["news_stock"]
    np.testing.assert_array_equal(idx*count.shape[1]+jdx, np.flatnonzero(count>0))
    with np.load(checkpoints/"transforms.npz",allow_pickle=False) as t:
        price = np.clip((p-t["price_mean"])/t["price_sd"],-6,6)
        news = np.zeros((*count.shape,10),dtype=np.float32)
        news[idx,jdx,0] = 1.
        news[idx,jdx,1] = np.clip((np.log1p(count[idx,jdx].astype(np.float32))-t["count_mean"])/t["count_sd"],-6,6)
        pcs = (vectors["embedding"]-t["pc_center"])@t["pc_axes"].T
        news[idx,jdx,2:] = np.clip((pcs-t["pc_mean"])/t["pc_sd"],-6,6)
    _, base = backbone(price,"price",checkpoints)
    _, full = backbone(np.concatenate([price,news],axis=2),"dense",checkpoints)
    return base,full


def main():
    directory=HERE/"external"
    with np.load(directory/"data.npz",allow_pickle=False) as ext, np.load(directory/"dense.npz",allow_pickle=False) as vec:
        base,full=predict(ext,vec,HERE/"checkpoints")
        use = ((ext["date"]>="2024-01-02") & (ext["label_date"]!="") & (ext["label_date"]<"2026-01-01"))
        y = ext["target"][use]
        assert y.shape==(501,12) and np.isfinite(full[use]).all() and np.isfinite(base[use]).all()
        dates, names = ext["date"][use], ext["ticker"]
    b, f = base[use],full[use]
    losses=np.column_stack([((b-y)**2).mean(1),((f-y)**2).mean(1)])
    resampled=np.sqrt(bootstrap_dates(losses))*10000
    point=np.sqrt(losses.mean(0))*10000
    ci=np.quantile(resampled[:,0]-resampled[:,1],[.025,.975])
    result=dict(interpretation="Descriptive transfer of original price and dense sequence LSTMs.",
                dates=len(y),stock_days=int(y.size),price_rmse_bp=point[0],dense_rmse_bp=point[1],
                gain_bp=point[0]-point[1],ci_low_bp=ci[0],ci_high_bp=ci[1],
                price_direction_accuracy=float(((b>0)==(y>0)).mean()),
                dense_direction_accuracy=float(((f>0)==(y>0)).mean()))
    out=directory/"results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(dict(date=np.repeat(dates,len(names)),ticker=np.tile(names,len(dates)),
                      target=y.ravel(),price=b.ravel(),dense=f.ravel())).to_csv(out/"dense_predictions.csv.gz",index=False)
    (out/"dense_metrics.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
