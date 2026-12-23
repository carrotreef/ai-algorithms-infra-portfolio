import argparse
import json
import platform
import time
from pathlib import Path
from importlib.metadata import version

import torch
from torch.nn import functional as F
from transformers import CLIPModel
from backbone import guard, fit, encode
from fetch import verify
from protocol import plan, raw, GRID, scores, choose


@torch.no_grad()
def classify(x, head, text, seen, alpha, penalty):
    if alpha:
        x = F.normalize(x + alpha * head(x))
    logits = x @ text.T
    if penalty:
        logits[:, :seen] -= penalty
    return logits.argmax(1)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dev", "final"])
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    dev = args.stage == "dev"
    seen = 4 if dev else 6
    torch.set_num_threads(2)
    device = "cpu" if args.cpu else "cuda"
    verify()
    split = plan()
    assert split == json.loads(Path("split.json").read_text())
    options = GRID
    if not dev:
        lock = json.loads(Path("dev.json").read_text())
        best = choose(lock["rows"])
        assert best["params"] == lock["selected"]
        options = [*GRID[:2], best["params"]]
    model, info = CLIPModel.from_pretrained("assets", local_files_only=True, output_loading_info=True)
    assert not info["missing_keys"] and not info["mismatched_keys"]
    model.eval().requires_grad_(False)
    images, labels = raw("train")
    ids = split["dev_train" if dev else "final_train"]
    report = dict(device=device, python=platform.python_version(),
                  versions={p: version(p) for p in ["torch", "transformers", "numpy", "tokenizers", "safetensors"]})
    if not args.cpu:
        free, report["driver"] = guard()
        time.sleep(2)
        if abs(guard()[0] - free) > 64:
            raise SystemExit("Unstable memory")
        torch.cuda.set_per_process_memory_fraction(.22)
        torch.cuda.reset_peak_memory_stats()
        report["gpu"] = torch.cuda.get_device_name()
    start = time.perf_counter()
    model.to(device)
    x, text = encode(model, torch.tensor(images[ids]), device)
    text = text[:6 if dev else 10]
    y = torch.tensor(labels[ids], device=device, dtype=torch.long)

    def sync():
        if not args.cpu:
            torch.cuda.synchronize()

    sync()
    tic = time.perf_counter()
    head, report["loss"] = fit(x, y, text, seen)
    sync()
    report["fit_seconds"] = time.perf_counter() - tic
    if not args.cpu:
        time.sleep(1.2)
        guard()
    if not dev:
        images, labels = raw("t10k")
    ids = split["dev_eval" if dev else "test"]
    z, _ = encode(model, torch.tensor(images[ids]), device)
    sync()
    report["rows"] = []
    for params in options:
        tic = time.perf_counter()
        pred = classify(z, head, text, seen, *params).tolist()
        elapsed = time.perf_counter() - tic
        report["rows"].append(dict(params=params, predictions=pred, head_ms=elapsed*1000,
                                   **scores(pred, seen)))
    if dev:
        report["selected"] = choose(report["rows"])["params"]
    report["seconds"] = time.perf_counter() - start
    if not args.cpu:
        report["peak_bytes"] = torch.cuda.max_memory_allocated()
    Path(args.stage + ".json").write_text(json.dumps(report))
    print(args.stage, report.get("selected"), report["seconds"])


if __name__ == "__main__":
    run()
