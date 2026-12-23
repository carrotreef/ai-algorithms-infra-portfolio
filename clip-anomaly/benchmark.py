"""Frozen CLIP few-shot anomaly detection on source-disjoint simulated Fashion-MNIST defects."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

VLM=Path(__file__).resolve().parents[1]/"vlm-alignment"
sys.path.insert(0,str(VLM))
from evaluate import Encoder, MODEL, REVISION, fixed_holdout, normalize
from fashion import load_data, DATA_REVISION, CLASSES, FILES

CAL_CLASSES=(0,1,2,3,4)
TEST_CLASSES=(5,6,7,8,9)
METHODS=("global_knn","prompt","tile_knn")
CANDIDATES=[
 ("global_knn",(1.,0.,0.)),("prompt",(0.,1.,0.)),("tile_knn",(0.,0.,1.)),
 ("global_prompt",(.5,.5,0.)),("global_tile",(.5,0.,.5)),("prompt_tile",(0.,.5,.5)),
 ("all_three",(1/3,1/3,1/3))]
DEFECTS=("erase","bright","invert")

def split_sources(labels,seed,ref_per_class,cal_per_class,test_per_class):
    """Independent source IDs; exclude earlier VLM classification subset."""
    _,earlier=fixed_holdout(labels,seed=42,per_class=20)
    rng=np.random.default_rng(seed)
    refs={}; cal={}; test={}
    for c in range(10):
        pool=np.setdiff1d(np.flatnonzero(labels==c),earlier)
        n=cal_per_class if c in CAL_CLASSES else test_per_class
        if ref_per_class+n>len(pool):
            raise ValueError("Requested too many sources for one class")
        ids=rng.permutation(pool)[:ref_per_class+n]
        refs[c]=np.sort(ids[:ref_per_class])
        (cal if c in CAL_CLASSES else test)[c]=np.sort(ids[ref_per_class:])
    sets=[set(np.concatenate(list(z.values())).tolist()) for z in (refs,cal,test)]
    if sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]:
        raise AssertionError("Source overlap")
    return refs,cal,test,earlier

def inject(im,source_id,seed,kind):
    """Foreground-anchored 7x7 synthetic edit; mask = pixels actually altered."""
    rng=np.random.default_rng(np.random.SeedSequence([seed,int(source_id),12345]))
    foreground=np.argwhere(im>32)
    if kind==1:
        foreground=np.argwhere((im>32)&(im<255))
        if not len(foreground):foreground=np.argwhere(im<255)
    elif kind==0 and not len(foreground):
        foreground=np.argwhere(im>0)
    if not len(foreground):
        if kind==2:foreground=np.argwhere(im==im.max())
        else:raise RuntimeError("source has no valid foreground for edit")
    row,col=foreground[int(rng.integers(len(foreground)))]
    r=int(np.clip(row-3,0,21)); c=int(np.clip(col-3,0,21))
    out=im.copy()
    block=out[r:r+7,c:c+7].copy()
    if kind==0: out[r:r+7,c:c+7]=0
    elif kind==1: out[r:r+7,c:c+7]=255
    elif kind==2: out[r:r+7,c:c+7]=255-block
    else: raise ValueError("unknown defect")
    mask=(out!=im)
    if not mask.any(): raise RuntimeError("no-op injection")
    return out,mask

def make_pairs(images, ids, seed):
    """Concatenate N clean and N defect views, maintaining pair order."""
    clean=images[ids].copy()
    kinds=np.arange(len(ids))%len(DEFECTS)
    # Deterministic balanced kind assignment not correlated with class or ID.
    np.random.default_rng(np.random.SeedSequence([seed,int(ids[0]),42])).shuffle(kinds)
    bad=[]; masks=[]
    for im,source,kind in zip(clean,ids,kinds):
        altered,mask=inject(im,source,seed,int(kind))
        bad.append(altered); masks.append(mask)
    data=np.concatenate([clean,np.stack(bad)])
    target=np.r_[np.zeros(len(ids),dtype=int),np.ones(len(ids),dtype=int)]
    pmask=np.concatenate([np.zeros_like(clean,dtype=bool),np.stack(masks)])
    return data,target,pmask,kinds

def image_embeds(enc,raw,batch):
    return enc.encode_image(raw.astype(np.float32)*(16./255.),batch)

def tile_embeds(enc,raw,batch):
    """Four nonoverlapping 14x14 tiles, upsampled to encoder input size."""
    n=len(raw)
    tiles=raw.reshape(n,2,14,2,14).transpose(0,1,3,2,4).reshape(n*4,14,14)
    return image_embeds(enc,tiles,batch).reshape(n,4,-1)

def knn_dist(q,ref,k):
    if not 1<=k<=len(ref):raise ValueError("invalid k")
    dist=np.maximum(0,1-q@ref.T)
    return np.partition(dist,k-1,axis=1)[:,:k].mean(axis=1)

def text_prototypes(enc,name):
    banks=[
      [f"a grayscale product image of an intact {name}",
       f"a photo of a clean undamaged {name}",
       f"a normal {name} without any surface defect"],
      [f"a grayscale product image of a damaged {name}",
       f"a photo of a defective {name}",
       f"a damaged {name} with an abnormal patch"]]
    proto=[normalize(enc.encode_text(bank).mean(axis=0,keepdims=True))[0] for bank in banks]
    return proto[0],proto[1]

def metric(y,s):
    return {"auroc":float(roc_auc_score(y,s)),"ap":float(average_precision_score(y,s))}

def local_map(score):
    return np.repeat(np.repeat(score.reshape(-1,2,2),14,axis=1),14,axis=2)

def get_category(enc,images,ref,query,c,seed,k,batch):
    x,y,masks,kinds=make_pairs(images,query,seed)
    r=images[ref]
    # Frozen encoder; normal references only. All score parameters set beforehand.
    e_ref=image_embeds(enc,r,batch); e=image_embeds(enc,x,batch)
    d_global=knn_dist(e,e_ref,k)
    normal,anomaly=text_prototypes(enc,CLASSES[c])
    d_prompt=e@anomaly-e@normal
    r_tile=tile_embeds(enc,r,batch); q_tile=tile_embeds(enc,x,batch)
    d_tiles=np.stack([knn_dist(q_tile[:,i],r_tile[:,i],k) for i in range(4)],axis=1)
    score=np.column_stack([d_global,d_prompt,d_tiles.max(axis=1)])
    return {"scores":score,"target":y,"masks":masks,"tile_scores":d_tiles,
            "types":kinds,"sources":query}

def calibrate(categories):
    # Use only normal rows of calibration categories for global standardization.
    normal=np.concatenate([r["scores"][r["target"]==0] for r in categories.values()])
    center=normal.mean(axis=0);scale=np.maximum(normal.std(axis=0),1e-6)
    scores={}
    for name,w in CANDIDATES:
        scores[name]=float(np.mean([metric(r["target"],((r["scores"]-center)/scale)@w)["auroc"]
                         for r in categories.values()]))
    choice=max(scores,key=scores.get) # fixed order resolves ties
    w=np.asarray(dict(CANDIDATES)[choice])
    return center,scale,choice,w,scores

def add_fusion(rows,center,scale,w):
    for r in rows.values():
        f=((r["scores"]-center)/scale)@w
        r["scores"]=np.column_stack([r["scores"],f])

def summarize(rows):
    names=(*METHODS,"calibrated_fusion")
    per={}
    joined_y=[]; joined_s=[]; ypixel=[]; localpixel=[]; flatpixel=[]
    for c,r in rows.items():
        y,s=r["target"],r["scores"]
        mp=local_map(r["tile_scores"])
        flat=np.broadcast_to(s[:,0,None,None],r["masks"].shape)
        p=r["masks"].ravel()
        pm=metric(p,mp.ravel());pf=metric(p,flat.ravel())
        per[str(c)]={"class":CLASSES[c],"pairs":len(r["sources"]),
           "defect_counts":{t:int((r["types"]==i).sum()) for i,t in enumerate(DEFECTS)},
           "pixel_positive_fraction":float(p.mean()),
           "image":{name:metric(y,s[:,i]) for i,name in enumerate(names)},
           "pixel":{"tile_knn":pm,"global_broadcast":pf}}
        joined_y.append(y);joined_s.append(s);ypixel.append(p);localpixel.append(mp.ravel());flatpixel.append(flat.ravel())
    macro_image={n:{key:float(np.mean([a["image"][n][key] for a in per.values()])) for key in ("auroc","ap")} for n in names}
    macro_pixel={n:{key:float(np.mean([a["pixel"][n][key] for a in per.values()])) for key in ("auroc","ap")} for n in ("tile_knn","global_broadcast")}
    pooled_y=np.concatenate(joined_y);pooled_s=np.concatenate(joined_s);py=np.concatenate(ypixel)
    return {"per_class":per,"macro_image":macro_image,"macro_pixel":macro_pixel,
            "pooled_image":{n:metric(pooled_y,pooled_s[:,i]) for i,n in enumerate(names)},
            "pooled_pixel":{"tile_knn":metric(py,np.concatenate(localpixel)),
                            "global_broadcast":metric(py,np.concatenate(flatpixel)),
                            "positive_fraction":float(py.mean())}}

def paired_bootstrap(rows,seed=123,reps=500):
    """Resample source pairs within held-out classes, not individual views."""
    rng=np.random.default_rng(seed)
    names=(*METHODS,"calibrated_fusion")
    # Each bootstrap class retains equal positive and negative count.
    stats=[]
    for _ in range(reps):
        class_stats=[]
        for r in rows.values():
            n=len(r["sources"]);pick=rng.integers(n,size=n)
            idx=np.r_[pick,pick+n]
            class_stats.append([roc_auc_score(r["target"][idx],r["scores"][idx,j]) for j in range(4)])
        stats.append(np.mean(class_stats,axis=0))
    stats=np.asarray(stats)
    ci=lambda x:[float(z) for z in np.quantile(x,[.025,.975])]
    return {"reps":reps,"seed":seed,"macro_auroc_95pct_percentile":{name:ci(stats[:,i]) for i,name in enumerate(names)},
            "delta_vs_global_95pct_percentile":{name:ci(stats[:,i]-stats[:,0]) for i,name in enumerate(names[1:],1)},
            "scope":"conditional on fixed 5 test classes and reference sets; not class-level uncertainty"}

def run(args):
    images,labels=load_data(args.data_dir)
    refs,cal,test,earlier=split_sources(labels,args.seed,args.refs,args.cal_pairs,args.test_pairs)
    if not 1<=args.knn<=args.refs:raise ValueError("knn must be <= refs")
    started=time.perf_counter()
    enc=Encoder(args.model_dir,args.threads)
    setup=time.perf_counter()-started
    categories={}
    times={}
    # Evaluate calibration first; freeze weights before embedding any test query.
    for c,ids in cal.items():
        t0=time.perf_counter()
        categories[c]=get_category(enc,images,refs[c],ids,c,args.seed,args.knn,args.batch)
        times[str(c)]=time.perf_counter()-t0
        print(f"cal class {c}: {times[str(c)]:.2f}s",file=sys.stderr,flush=True)
    center,scale,choice,w,grid=calibrate(categories)
    add_fusion(categories,center,scale,w)
    cal_report=summarize(categories)
    print(f"locked fusion: {choice} weights={w.tolist()}",file=sys.stderr,flush=True)
    categories={}
    for c,ids in test.items():
        t0=time.perf_counter()
        categories[c]=get_category(enc,images,refs[c],ids,c,args.seed,args.knn,args.batch)
        times[str(c)]=time.perf_counter()-t0
        print(f"test class {c}: {times[str(c)]:.2f}s",file=sys.stderr,flush=True)
    add_fusion(categories,center,scale,w)
    test_report=summarize(categories)
    boot=paired_bootstrap(categories,seed=args.seed+1000,reps=args.bootstrap)
    return {"model":MODEL,"model_revision":REVISION,"model_sha256_file":(VLM/"model.sha256").read_text().splitlines(),
      "data":"Fashion-MNIST official test split","data_revision":DATA_REVISION,"data_md5":FILES,
      "seed":args.seed,"device":"CPUExecutionProvider","threads":args.threads,"batch":args.batch,
      "protocol":{"calibration_classes":list(CAL_CLASSES),"heldout_test_classes":list(TEST_CLASSES),
           "ref_per_class":args.refs,"cal_pairs_per_class":args.cal_pairs,"test_pairs_per_class":args.test_pairs,"knn":args.knn,
           "previous_vlm_eval_ids_excluded":len(earlier),"defect_size":7,
           "tile_grid":"2x2","fewshot_reference":"same-class normal only; test classes not used in fusion calibration"},
      "split_source_ids":{split:{str(c):ids.tolist() for c,ids in d.items()} for split,d in [("normal_reference",refs),("calibration_pairs",cal),("test_pairs",test)]},
      "fusion":{"method_order":list(METHODS),"normal_calibration_mean":center.tolist(),"normal_calibration_std":scale.tolist(),
                "selected":choice,"weights":w.tolist(),"candidate_calibration_macro_auroc":grid},
      "calibration":cal_report,"test":test_report,"test_paired_bootstrap":boot,
      "timing_seconds":{"setup":setup,"per_category":times,"elapsed_total":time.perf_counter()-started}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,default=VLM/".model")
    p.add_argument("--data-dir",type=Path,default=VLM/".data")
    p.add_argument("--seed",type=int,default=91)
    p.add_argument("--refs",type=int,default=10)
    p.add_argument("--cal-pairs",type=int,default=12)
    p.add_argument("--test-pairs",type=int,default=20)
    p.add_argument("--knn",type=int,default=3)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--bootstrap",type=int,default=500)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if not (1<=args.seed<=2**32-1001 and 1<=args.refs<=100 and 1<=args.cal_pairs<=100 and
        1<=args.test_pairs<=100 and 1<=args.knn<=args.refs and 1<=args.threads<=16 and
        1<=args.batch<=32 and 10<=args.bootstrap<=2000):
        p.error("invalid size, seed, kNN, threads, batch or bootstrap")
    result=run(args)
    text=json.dumps(result,indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text+"\n",encoding="utf-8")
if __name__=="__main__":
    main()
