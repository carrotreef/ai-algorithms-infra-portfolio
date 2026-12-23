"""Pinned CLIP ONNX research demo: held-out sklearn digits and prompt sensitivity."""
import argparse
import json
import hashlib
import time
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, balanced_accuracy_score, average_precision_score, confusion_matrix

REVISION="6b7c523703ae26e39be4b03774966f8571c7f523"
MODEL="Xenova/clip-vit-base-patch32"
WORDS="zero one two three four five six seven eight nine".split()
PROMPTS={
    "bare_numeric": [str(i) for i in range(10)],
    "handwritten_word": [f"an image of the handwritten digit {w}" for w in WORDS],
    "ensemble": [
        [f"an image of the handwritten digit {w}" for w in WORDS],
        [f"a grayscale picture of the number {i}" for i in range(10)],
        [f"a handwritten numeral {i}" for i in range(10)],
    ],
}

def fixed_holdout(labels,seed=42,per_class=12):
    """Seeded balanced holdout by original index; no image-copy leakage."""
    rng=np.random.default_rng(seed)
    held=np.sort(np.concatenate([rng.choice(np.flatnonzero(labels==c),size=per_class,replace=False) for c in range(10)]))
    tr=np.setdiff1d(np.arange(len(labels)),held)
    return tr,held

def normalize(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or np.any(norm<1e-10):
        raise ValueError("invalid embedding")
    return x/norm

def metrics(logits,labels):
    pred=np.argmax(logits,axis=1)
    return {"accuracy":float(accuracy_score(labels,pred)),
            "balanced_accuracy":float(balanced_accuracy_score(labels,pred)),
            "macro_text_to_image_AP":float(np.mean([average_precision_score(labels==c,logits[:,c]) for c in range(10)])),
            "confusion_matrix":confusion_matrix(labels,pred,labels=np.arange(10)).tolist()}

def centroid_baseline(data, labels, train, test):
    # Nearest centroid trained only on train images. For context, unlike CLIP,
    # this supervised baseline uses dataset labels, so comparison is not equal-resource.
    means=np.stack([data[train][labels[train]==c].mean(0) for c in range(10)])
    logits=-np.square(data[test,None,:]-means[None,:,:]).sum(-1)
    return metrics(logits,labels[test])

def preprocess(images, config):
    size=config["crop_size"]
    size=(size,size) if isinstance(size,int) else (size["width"],size["height"])
    mean=np.array(config["image_mean"],dtype=np.float32)[None,None,:]
    std=np.array(config["image_std"],dtype=np.float32)[None,None,:]
    result=[]
    for im in images:
        img=Image.fromarray(np.rint(im*255/16).astype(np.uint8)).convert("RGB")
        rgb=np.asarray(img.resize(size,Image.Resampling.BICUBIC),dtype=np.float32)/255.
        result.append(((rgb-mean)/std).transpose(2,0,1))
    return np.stack(result).astype(np.float32)

class Encoder:
    def __init__(self, model_dir, threads):
        for line in (Path(__file__).parent/"model.sha256").read_text().splitlines():
            expected, filename=line.split(maxsplit=1)
            if digest(model_dir/filename.strip())!=expected:
                raise ValueError(f"Model checksum mismatch: {filename}")
        import onnxruntime as ort
        from tokenizers import Tokenizer
        ort.disable_telemetry_events()
        options=ort.SessionOptions()
        options.intra_op_num_threads=threads
        options.inter_op_num_threads=1
        # Both artifacts are quantized public ONNX graphs, not trained here.
        self.vision=ort.InferenceSession(str(model_dir/"onnx/vision_model_quantized.onnx"),options,providers=["CPUExecutionProvider"])
        self.text=ort.InferenceSession(str(model_dir/"onnx/text_model_quantized.onnx"),options,providers=["CPUExecutionProvider"])
        self.tokenizer=Tokenizer.from_file(str(model_dir/"tokenizer.json"))
        pad_token="<|endoftext|>"
        self.tokenizer.enable_truncation(max_length=77)
        self.tokenizer.enable_padding(length=77,pad_id=self.tokenizer.token_to_id(pad_token),pad_token=pad_token)
        self.config=json.loads((model_dir/"preprocessor_config.json").read_text())
    @staticmethod
    def output(session,name,feed):
        names=[o.name for o in session.get_outputs()]
        if name not in names:
            raise RuntimeError(f"Missing expected {name}; outputs={names}")
        return normalize(session.run([name],feed)[0])
    def encode_text(self, prompts):
        enc=self.tokenizer.encode_batch(prompts)
        vals={"input_ids":np.array([e.ids for e in enc],dtype=np.int64),
              "attention_mask":np.array([e.attention_mask for e in enc],dtype=np.int64)}
        feed={i.name:vals[i.name] for i in self.text.get_inputs()}
        return self.output(self.text,"text_embeds",feed)
    def encode_image(self,images,batch):
        result=[]
        for i in range(0,len(images),batch):
            x=preprocess(images[i:i+batch],self.config)
            result.append(self.output(self.vision,"image_embeds",{"pixel_values":x}))
        return np.concatenate(result)

def digest(path):
    sha=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):sha.update(b)
    return sha.hexdigest()

def evaluate(model_dir, threads=4,batch=4):
    d=load_digits()
    tr,te=fixed_holdout(d.target)
    t0=time.perf_counter()
    enc=Encoder(model_dir,threads)
    setup=time.perf_counter()-t0
    t0=time.perf_counter()
    image=enc.encode_image(d.images[te],batch)
    image_seconds=time.perf_counter()-t0
    out={"model":MODEL,"revision":REVISION,"device":"CPUExecutionProvider",
         "quantized":True,"dataset":"sklearn load_digits","seed":42,
         "holdout_indices":te.tolist(),"train_images":len(tr),"holdout_images":len(te),
         "class_counts":np.bincount(d.target[te]).tolist(),
         "batch":batch,"threads":threads,"setup_seconds":setup,
         "image_inference_seconds":image_seconds,
         "supervised_pixel_centroids":centroid_baseline(d.data,d.target,tr,te),
         "prompt_results":{}}
    out["model_sha256"]={str(p.relative_to(model_dir)):digest(p) for p in
                         [model_dir/"onnx/vision_model_quantized.onnx",
                          model_dir/"onnx/text_model_quantized.onnx",
                          model_dir/"tokenizer.json",model_dir/"preprocessor_config.json"]}
    for name, prompts in PROMPTS.items():
        if name=="ensemble":
            txt=normalize(np.mean(np.stack([enc.encode_text(bank) for bank in prompts]),axis=0))
        else:
            txt=enc.encode_text(prompts)
        out["prompt_results"][name]=metrics(image@txt.T,d.target[te])
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,default=Path(__file__).parent/".model")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if not 1<=a.threads<=16 or not 1<=a.batch<=32:
        p.error("threads 1..16 and batch 1..32 required")
    result=evaluate(a.model_dir,a.threads,a.batch)
    print(json.dumps(result,indent=2))
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":
    main()
