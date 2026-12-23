"""Fixed Fashion-MNIST official-test subset, zero-shot CLIP; no training."""
import argparse
import gzip
import hashlib
import json
import struct
import time
from pathlib import Path
import numpy as np
from evaluate import Encoder, MODEL, REVISION, fixed_holdout, metrics, normalize

DATA_REVISION="b2617bb6d3ffa2e429640350f613e3291e10b141"
FILES={"t10k-images-idx3-ubyte.gz":"bef4ecab320f06d8554ea6380940ec79",
       "t10k-labels-idx1-ubyte.gz":"bb300cfdad3c16e7a12a480ee83cd310"}
CLASSES=["T-shirt","trousers","pullover","dress","coat","sandal","shirt","sneaker","bag","ankle boot"]
BANKS={
    "bare_class": CLASSES,
    "photo": [f"a photo of a {name}" for name in CLASSES],
    "ensemble": [[f"a photo of a {name}" for name in CLASSES],
                 [f"a grayscale product photograph of a {name}" for name in CLASSES],
                 [f"an image of a {name}" for name in CLASSES]],
}

def load_data(data_dir):
    for f,expected in FILES.items():
        observed=hashlib.md5((data_dir/f).read_bytes()).hexdigest()
        if observed!=expected:raise ValueError(f"Dataset checksum mismatch: {f}")
    with gzip.open(data_dir/"t10k-images-idx3-ubyte.gz","rb") as f:
        magic,n,h,w=struct.unpack(">4I",f.read(16))
        if (magic,n,h,w)!=(2051,10000,28,28):raise ValueError("Unexpected IDX image header")
        images=np.frombuffer(f.read(),dtype=np.uint8).reshape(n,h,w)
    with gzip.open(data_dir/"t10k-labels-idx1-ubyte.gz","rb") as f:
        magic,n=struct.unpack(">2I",f.read(8))
        if (magic,n)!=(2049,10000):raise ValueError("Unexpected IDX label header")
        labels=np.frombuffer(f.read(),dtype=np.uint8)
    if images.shape[0]!=len(labels) or len(set(labels))!=10:raise ValueError("Invalid dataset")
    return images,labels

def evaluate_fashion(model_dir,data_dir,threads,batch):
    images,labels=load_data(data_dir)
    _,te=fixed_holdout(labels,per_class=20)
    t0=time.perf_counter()
    enc=Encoder(model_dir,threads)
    setup=time.perf_counter()-t0
    t0=time.perf_counter()
    # Encoder preprocess accepts [0,16], preserving original [0,255] intensity.
    image=enc.encode_image(images[te].astype(np.float32)*(16./255.),batch)
    elapsed=time.perf_counter()-t0
    out={"model":MODEL,"revision":REVISION,"device":"CPUExecutionProvider","quantized":True,
         "dataset":"Fashion-MNIST official test subset","data_revision":DATA_REVISION,
         "data_md5":FILES,"seed":42,"holdout_indices":te.tolist(),"holdout_images":len(te),
         "class_names":CLASSES,"class_counts":np.bincount(labels[te],minlength=10).tolist(),
         "training_images_used":0,"chance_accuracy":.1,
         "batch":batch,"threads":threads,"setup_seconds":setup,"image_inference_seconds":elapsed,
         "prompt_results":{}}
    for name,prompts in BANKS.items():
        txt=(normalize(np.mean(np.stack([enc.encode_text(bank) for bank in prompts]),axis=0))
             if name=="ensemble" else enc.encode_text(prompts))
        out["prompt_results"][name]=metrics(image@txt.T,labels[te])
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,default=Path(__file__).parent/".model")
    p.add_argument("--data-dir",type=Path,default=Path(__file__).parent/".data")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if not 1<=a.threads<=16 or not 1<=a.batch<=32:p.error("threads 1..16 and batch 1..32 required")
    out=evaluate_fashion(a.model_dir,a.data_dir,a.threads,a.batch)
    print(json.dumps(out,indent=2))
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":
    main()
