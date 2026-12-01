"""Pair the two independently transferred forecast families on external issuer-days."""
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_study import bootstrap_dates, holm

HERE = Path(__file__).resolve().parent


def main():
    folder=HERE/"external/results"
    first=pd.read_csv(folder/"predictions.csv.gz",float_precision="round_trip").set_index(["date","ticker"]).sort_index()
    gated=pd.read_csv(HERE/"gated_results/external_predictions.csv.gz",float_precision="round_trip").set_index(["date","ticker"]).sort_index()
    seq=pd.read_csv(HERE/"sequence_results/external/predictions.csv.gz",float_precision="round_trip").set_index(["date","ticker"]).sort_index()
    assert first.index.equals(gated.index) and first.index.equals(seq.index) and first.index.is_unique and len(first)==6012
    np.testing.assert_allclose(first.target,gated.target,rtol=1e-9,atol=1e-12)
    np.testing.assert_allclose(first.target,seq.target,rtol=1e-9,atol=1e-12)
    np.testing.assert_allclose(first.price_lstm,gated.raw_price,rtol=1e-5,atol=2e-9)
    np.testing.assert_allclose(first.price_lstm,seq.raw_price,rtol=1e-5,atol=2e-9)
    scores, pairs = [], []
    jobs = [("locked_correction",first,"sentiment",{"price_control":"price_lstm","content_control":"coverage",
                                                     "calibrated_price":"calibrated_price"}),
            ("gated_correction",gated,"signed_tone",{"price_control":"raw_price","content_control":"matched_gate",
                                                      "coverage":"coverage"}),
            ("sequence_transfer",seq,"dense",{"price_control":"price","content_control":"coverage",
                                                "raw_price":"raw_price","neutral":"neutral"})]
    for family,frame,semantic,controls in jobs:
        losses = frame[[semantic,*controls.values()]].sub(frame.target,axis=0).pow(2).groupby(level="date").mean()
        assert len(losses)==501 and np.isfinite(losses.to_numpy()).all()
        for name in losses:
            scores.append(dict(family=family,arm=name,rmse_bp=10000*np.sqrt(losses[name].mean())))
        for label,name in controls.items():
            x=losses[[name,semantic]].to_numpy()
            b=bootstrap_dates(x)
            observed=x[:,0].mean()-x[:,1].mean()
            gains=b[:,0]-b[:,1]
            p=(1+np.count_nonzero(gains-observed >= observed))/(1+len(gains))
            lo,hi=np.quantile((np.sqrt(b[:,0])-np.sqrt(b[:,1]))*10000,[.025,.975])
            pairs.append(dict(family=family,contrast=label,comparator=name,
                gain_rmse_bp=10000*(np.sqrt(x[:,0].mean())-np.sqrt(x[:,1].mean())),
                ci_low_bp=lo,ci_high_bp=hi,one_sided_p=p))
    diff=pd.DataFrame(pairs)
    diff["holm_three_methods_p"]=np.nan
    for group in ("price_control","content_control"):
        mask=diff.contrast.eq(group)
        diff.loc[mask,"holm_three_methods_p"]=holm(diff.loc[mask,"one_sided_p"].to_numpy())
    pd.DataFrame(scores).to_csv(folder/"combined_scores.csv",index=False)
    diff.to_csv(folder/"combined_comparisons.csv",index=False)
    print(diff.to_string(index=False))


if __name__=="__main__":
    main()
