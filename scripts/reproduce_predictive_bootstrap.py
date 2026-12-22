"""Replay the six historical predictive bootstrap rows from frozen test scores.

The original executed notebook is unavailable. The following independently
reconstructed procedure reproduces every stored percentile to floating-point
precision: 300 n-out-of-n IID row-index bootstrap draws, NumPy default_rng,
RF seed 42 and VE seed 43, linear quantiles at .025/.5/.975, fixed threshold .5.
This is conditional on selected models and historical test cohort; it does
not quantify retraining, parameter-selection or temporal uncertainty.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

METRICS = ("roc_auc", "average_precision", "f1_churn")
MODELS = (("Random Forest","manual_probability",42),
          ("Azure AutoML Voting Ensemble","automl_probability",43))

def replay(y, p, seed, repetitions=300):
    """Use resample multiplicities and tied-score groups, equivalent to row draws."""
    n=len(y)
    order=np.argsort(-p,kind="stable")
    sorted_p=p[order]
    starts=np.r_[0,np.flatnonzero(sorted_p[:-1]!=sorted_p[1:])+1]
    hat=p>=.5
    rng=np.random.default_rng(seed)
    measures=[]
    for _ in range(repetitions):
        weights=np.bincount(rng.integers(n,size=n),minlength=n)
        v=weights[order]
        pos=np.add.reduceat(v*y[order],starts)
        neg=np.add.reduceat(v*(1-y[order]),starts)
        cp=np.cumsum(pos); cn=np.cumsum(neg)
        if cp[-1]==0 or cn[-1]==0:
            raise ValueError("Degenerate single-class resample")
        auc=np.sum(pos*(cn[-1]-cn+neg/2))/(cp[-1]*cn[-1])
        ap=np.sum(pos*np.divide(cp,cp+cn,out=np.zeros_like(cp,dtype=float),where=cp+cn>0))/cp[-1]
        tp=np.dot(weights,y*hat); fp=np.dot(weights,(1-y)*hat); fn=np.dot(weights,y*~hat)
        measures.append([auc,ap,2*tp/(2*tp+fp+fn)])
    return np.quantile(measures,[.025,.5,.975],axis=0).T

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    df=pd.read_csv(args.archive)
    y=df.actual_class.to_numpy()
    if len(y)!=94669 or not np.isin(y,[0,1]).all() or y.sum()!=8514:
        raise ValueError("Unexpected archive")
    rows=[]
    for model,column,seed in MODELS:
        p=df[column].to_numpy()
        if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
            raise ValueError("Invalid probability values")
        for metric,values in zip(METRICS,replay(y,p,seed)):
            rows.append(dict(model=model,metric=metric,lower_95=values[0],median=values[1],upper_95=values[2]))
    result=pd.DataFrame(rows)
    reference=pd.read_csv(args.reference)
    pd.testing.assert_frame_equal(result,reference,check_exact=False,rtol=1e-10,atol=1e-12)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(args.out,index=False)
    print("All six archived predictive bootstrap intervals reproduced.")

if __name__=="__main__":
    main()
