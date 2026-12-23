"""Toy visual defect benchmark over sklearn digits with synthetic defects."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.neighbors import NearestNeighbors

def split_sources(seed=42):
    images=load_digits()
    x=images.images.astype(np.float32)/16
    y=images.target
    ids=np.arange(len(x))
    train, rest=train_test_split(ids,test_size=.4,random_state=seed,stratify=y)
    valid,test=train_test_split(rest,test_size=.5,random_state=seed,stratify=y[rest])
    return x,y,train,valid,test

def corrupt(images, seed):
    """Apply one disclosed artificial pixel defect per image; no real industrial claim."""
    rng=np.random.default_rng(seed)
    out=images.copy()
    kinds=[]
    for img in out:
        r,c=rng.integers(0,7,2)
        kind=int(rng.integers(0,3)); kinds.append(kind)
        if kind==0:
            img[r:r+2,c:c+2]=0.
        elif kind==1:
            img[r:r+2,c:c+2]=1.
        else:
            img[r:r+2,c:c+2]=1-img[r:r+2,c:c+2]
    return out,np.array(kinds)

def patches(x):
    return np.lib.stride_tricks.sliding_window_view(x,(3,3),axis=(1,2)).reshape(len(x),36,9)

class Detector:
    """Train with normal glyphs only; unconditioned on digit class."""
    def fit(self, normal):
        self.global_nn=NearestNeighbors(n_neighbors=3).fit(normal.reshape(len(normal),-1))
        self.local_nn=NearestNeighbors(n_neighbors=3).fit(patches(normal).reshape(-1,9))
        return self

    def scores(self,x,mode):
        if mode=="global":
            d,_=self.global_nn.kneighbors(x.reshape(len(x),-1))
            return d.mean(axis=1)
        p=patches(x).reshape(-1,9)
        d,_=self.local_nn.kneighbors(p)
        return d.mean(axis=1).reshape(len(x),36).max(axis=1)

def evaluate(seed=42):
    x,_,tr,va,te=split_sources(seed)
    assert len(set(tr)&set(te))==0 and len(set(va)&set(te))==0 and len(set(tr)&set(va))==0
    detector=Detector().fit(x[tr])
    corrupted,kinds=corrupt(x[te],seed+1)
    # Some edits are no-ops (e.g. zeroing already blank pixels); exclude them
    # from the synthetic positive definition and account for the count.
    changed=np.any(corrupted!=x[te],axis=(1,2))
    positive=corrupted[changed]
    y_true=np.r_[np.zeros(len(te),int),np.ones(len(positive),int)]
    all_x=np.concatenate([x[te],positive])
    metrics={}
    for mode in ["global","local"]:
        threshold=float(np.quantile(detector.scores(x[va],mode),.95))
        s=detector.scores(all_x,mode)
        pred=s>threshold
        metrics[mode]={"auroc":float(roc_auc_score(y_true,s)),
                "average_precision":float(average_precision_score(y_true,s)),
                "f1_at_valid_clean_q95":float(f1_score(y_true,pred)),
                "normal_test_false_positive_rate":float(pred[:len(te)].mean()),
                "threshold":threshold}
    return {"dataset":"sklearn digits; simulated 2x2 pixel defects",
            "seed":seed, "train_normal_sources":len(tr),"valid_normal_sources":len(va),
            "test_normal_sources":len(te),"test_synthetic_defects":int(changed.sum()),
            "no_op_edits_excluded":int((~changed).sum()),
            "positive_counts_by_kind":{str(k):int(((kinds==k)&changed).sum()) for k in range(3)},
            "metrics":metrics}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    text=json.dumps(evaluate(a.seed),indent=2)
    print(text)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(text+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
