"""Raw-pixel comparison on exact same source manifest as frozen CLIP experiment."""
import argparse
import json
from pathlib import Path
import numpy as np
from benchmark import VLM, load_data,make_pairs,metric,CLASSES

def evaluate(manifest,data_dir):
    m=json.loads(Path(manifest).read_text())
    images,labels=load_data(data_dir)
    split=m["split_source_ids"]
    refs=split["normal_reference"];query=split["test_pairs"]
    k=m["protocol"]["knn"];seed=m["seed"]
    per={};ys=[];gs=[];pm=[];ps=[]
    for c,idlist in query.items():
        ids=np.array(idlist);rids=np.array(refs[c]);cnum=int(c)
        if np.intersect1d(ids,rids).size or not np.all(labels[ids]==cnum) or not np.all(labels[rids]==cnum):
            raise ValueError("source mismatch")
        data,y,masks,kinds=make_pairs(images,ids,seed)
        x=data.astype(np.float32)/255.; r=images[rids].astype(np.float32)/255.
        dist=np.sqrt(np.square(x[:,None,:,:]-r[None,:,:,:]).mean(axis=(2,3)))
        global_score=np.partition(dist,k-1,axis=1)[:,:k].mean(axis=1)
        # Position-aligned normal median template; no CLIP or learned pixels.
        template=np.median(r,axis=0)
        heat=np.abs(x-template)
        per[c]={"class":CLASSES[cnum],"image_pixel_knn":metric(y,global_score),
                "pixel_template_abs_residual":metric(masks.ravel(),heat.ravel())}
        ys.append(y);gs.append(global_score);pm.append(masks.ravel());ps.append(heat.ravel())
    macro={name:{key:float(np.mean([x[name][key] for x in per.values()])) for key in ("auroc","ap")}
           for name in ("image_pixel_knn","pixel_template_abs_residual")}
    return {"source_manifest":str(manifest),"seed":seed,"k":k,"per_class":per,"macro":macro,
            "pooled":{"image_pixel_knn":metric(np.concatenate(ys),np.concatenate(gs)),
                      "pixel_template_abs_residual":metric(np.concatenate(pm),np.concatenate(ps))}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=Path("results/benchmark.json"))
    p.add_argument("--data-dir",type=Path,default=VLM/".data")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    out=evaluate(a.manifest,a.data_dir)
    txt=json.dumps(out,indent=2)
    print(txt)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(txt+"\n")
if __name__=="__main__":main()
