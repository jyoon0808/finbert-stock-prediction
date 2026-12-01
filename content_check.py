"""Diagnose the semantic channel of the locked conditional-return model."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import mean_model as model


HERE = Path(__file__).resolve().parent


def fit_weights(panel, train, penalty):
    x = model.design(panel["bank"], "sentiment", train)
    y = (panel["target"][train] - panel["baseline"][train]).ravel()
    assert np.isfinite(x).all() and np.isfinite(y).all()
    mean, scale = x.mean(0), x.std(0)
    scale[scale<1e-8] = 1
    z = model.normalize(x, mean, scale, "sentiment", 6)
    coeff = np.linalg.solve(z.T@z/len(z)+penalty*np.eye(z.shape[1]), z.T@y/len(z))
    return mean, scale, coeff


def sentiment_features(valence, count, shock):
    return np.stack([valence,model.article_mean(valence,count,5),model.article_mean(valence,count,21),
        model.innovation(valence,count),valence*shock,np.abs(valence)*shock],axis=-1)


def main():
    out = HERE/"attribution"
    out.mkdir(exist_ok=True)
    lock = json.loads((HERE/"mean_results/selection.json").read_text())
    if lock["semantic_winner"] != "sentiment":
        raise ValueError("This diagnostic expects the recorded winning sentiment model")
    data = model.read_panel(HERE/"data/panel.npz","2026-11-30")
    panel = model.prepare(data,HERE/"checkpoints")
    train = model.training_days(panel,"2024-01-01")
    test = model.evaluation_days(panel,"2024-01-01","2026-12-01")
    mean, scale, coef = fit_weights(panel,train,lock["alpha"]["sentiment"])
    design = model.normalize(model.design(panel["bank"],"sentiment",test),mean,scale,"sentiment",6)
    shape = panel["baseline"][test].shape
    neutral = panel["baseline"][test] + (design[:,:-6]@coef[:-6]).reshape(shape)
    original = neutral + (design[:,-6:]@coef[-6:]).reshape(shape)
    archive = pd.read_csv(HERE/"mean_results/predictions.csv.gz").pivot(index="date",columns="ticker",values="sentiment")
    np.testing.assert_allclose(original,archive.loc[panel["date"][test],panel["ticker"]],atol=1e-11,rtol=1e-9)
    first = np.searchsorted(data["date"],panel["date"][test][0])
    start = first - 63
    stop = first + len(test)
    count = data["count"][start:stop].astype(np.float32)
    sentiment = data["sentiment"][start:stop]
    valence = (sentiment[:,:,0]-sentiment[:,:,1])*(count>0)
    p = data["price"][start:stop]
    shock = np.clip(np.divide(p[:,:,1],p[:,:,3],out=np.zeros_like(p[:,:,1]),where=p[:,:,3]>0),-4,4)
    def predict(values):
        f = sentiment_features(values,count,shock)[63:]
        z = np.clip((f-mean[-6:])/scale[-6:],-5,5)
        return neutral + z@coef[-6:]
    np.testing.assert_allclose(predict(valence),original,atol=3e-10,rtol=1e-7)
    target = panel["target"][test]
    def score(pred):
        return float(np.sqrt(((pred-target)**2).mean(axis=1).mean())*10_000)
    draws = []
    rng = np.random.default_rng(20261202)
    current_counts = count[63:]
    slots = np.argsort(np.argsort(current_counts,axis=1,kind="stable"),axis=1,kind="stable")
    for _ in range(999):
        order = np.lexsort((rng.random(current_counts.shape),current_counts),axis=1)
        donor = np.take_along_axis(order,slots,axis=1)
        np.testing.assert_array_equal(np.take_along_axis(current_counts,donor,axis=1),current_counts)
        permuted = valence.copy()
        permuted[63:] = np.take_along_axis(valence[63:],donor,axis=1)
        draws.append(score(predict(permuted)))
    actual = score(original)
    result = dict(stock_days=int(target.size),sessions=len(target),actual_rmse_bp=actual,
                  neutral_rmse_bp=score(neutral),lower_or_equal=int(np.sum(np.array(draws)<=actual+1e-12)),
                  shuffles=len(draws),shuffle_median_bp=float(np.median(draws)),
                  shuffle_95_range_bp=np.quantile(draws,[.025,.975]).tolist())
    pd.DataFrame({"draw":np.arange(1,1000),"rmse_bp":draws}).to_csv(out/"draws.csv",index=False)
    (out/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(result)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main()
