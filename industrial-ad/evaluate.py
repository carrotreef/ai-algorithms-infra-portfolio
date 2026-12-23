"""Frozen backbones, train-only normal banks, per-category evaluation."""
import argparse
import hashlib
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(".local")
SIZE = (224, 224)
RESIZE = Image.Resampling


def partition(root, smoke):
    train = sorted((root / "train/good").glob("*.png"))
    order = np.random.default_rng(91).permutation(len(train))
    train = [train[i] for i in order]
    tests = sorted((root / "test").glob("*/*.png"))
    if smoke:
        tests = [next(p for p in tests if (p.parent.name == "good") == good)
                 for good in (True, False)]
    if len(train) < 30 or not tests:
        raise ValueError("incomplete category")
    return train[:10], train[10:30], tests


def load(paths):
    images = []
    hashes = set()
    for path in paths:
        with Image.open(path) as im:
            rgb = im.convert("RGB").resize(SIZE, RESIZE.BICUBIC)
        digest = hashlib.sha256(rgb.tobytes()).digest()
        if digest in hashes:
            raise ValueError("duplicate model input")
        hashes.add(digest)
        images.append(rgb)
    return images


def mask(p):
    if p.parent.name == "good":
        return np.zeros(SIZE, bool)
    path = p.parents[2] / "ground_truth" / p.parent.name / (p.stem + "_mask.png")
    with Image.open(path) as im:
        m = np.asarray(im.convert("L").resize(SIZE, RESIZE.NEAREST)) > 0
    if not m.any():
        raise ValueError("empty positive mask")
    return m


def features(session, images, clip):
    mean, std = (([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])
                 if clip else ([.485,.456,.406],[.229,.224,.225]))
    out = []
    for im in images:
        views = [im]
        if clip:
            views = [im.crop((x,y,x+112,y+112)).resize(SIZE, RESIZE.BICUBIC)
                     for y in (0,112) for x in (0,112)]
        x = (np.stack(views)/255. - mean) / std
        z = session.run(None, {"pixel_values": x.transpose(0,3,1,2).astype("f")})[0]
        out.append(z if clip else z[0,1:])
    a = np.stack(out)
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def distances(refs, queries, any_position=False):
    if any_position:
        bank = refs.reshape(-1, refs.shape[-1])
        scores = []
        for q in queries:
            d = 1 - q @ bank.T
            scores.append(np.partition(d, 2, axis=1)[:,:3].mean(axis=1))
        return np.stack(scores)
    d = 1 - np.einsum("qpd,rpd->qpr", queries, refs)
    return np.partition(d, 2, axis=2)[:,:,:3].mean(axis=2)


def metrics(y, s):
    return dict(auroc=float(roc_auc_score(y,s)), ap=float(average_precision_score(y,s)))


def evaluate(d, truth, kinds):
    scores = d.max(axis=1)
    cutoff = np.sort(scores[:20])[18]
    s = scores[20:]
    y = truth.any(axis=(1,2))
    alarm = s > cutoff
    side = int(np.sqrt(d.shape[1]))
    maps = np.stack([np.asarray(Image.fromarray(row.reshape(side,side)).resize(
        SIZE, RESIZE.NEAREST)) for row in d[20:]])
    errors = {}
    for kind in np.unique(kinds):
        idx = kinds == kind
        errors[str(kind)] = dict(count=int(idx.sum()), errors=int((alarm[idx]!=y[idx]).sum()))
    return dict(image=metrics(y,s), pixel=metrics(truth.ravel(),maps.ravel()),
                cutoff=float(cutoff), by_type=errors)


def run(smoke):
    start = perf_counter()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    sessions = {k:ort.InferenceSession(str(ROOT/(k+".onnx")), opts,
                providers=["CPUExecutionProvider"]) for k in ("clip","dino")}
    results = {}
    for name in (["toothbrush"] if smoke else ["bottle","grid"]):
        refs, cal, tests = partition(ROOT/name, smoke)
        paths = refs + cal + tests
        images = load(paths)
        truth = np.stack([mask(p) for p in tests])
        kinds = np.array([p.parent.name for p in tests])
        ids = "\n".join(str(p.relative_to(ROOT)) for p in paths)
        row = dict(split_sha256=hashlib.sha256(ids.encode()).hexdigest(),
                   tests=len(tests), positive_pixel_fraction=float(truth.mean()))
        for key, session in sessions.items():
            t = perf_counter()
            z = features(session, images, key=="clip")
            row[key+"_feature_seconds"] = round(perf_counter()-t,3)
            for pooled in ([False] if key=="clip" else [False,True]):
                method = key + ("_any" if pooled else "_aligned")
                t = perf_counter()
                d = distances(z[:10],z[10:],pooled)
                elapsed = perf_counter()-t
                row[method] = evaluate(d,truth,kinds)
                row[method]["distance_seconds"] = round(elapsed,3)
                print(name,method,row[method],flush=True)
        results[name] = row
    results.update(seconds=round(perf_counter()-start,3),
                   linux_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = ROOT/"smoke.json" if args.smoke else Path("results.json")
    output.write_text(json.dumps(run(args.smoke),indent=2,allow_nan=False)+"\n")
