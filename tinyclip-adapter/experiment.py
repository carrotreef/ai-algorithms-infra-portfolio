"""Fixed six-class adaptation and four-class transfer audit."""
import argparse
import gzip
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import CLIPModel
from fetch import verify

LABELS = ["t-shirt", "pair of trousers", "pullover", "dress", "coat", "sandal",
          "shirt", "sneaker", "bag", "ankle boot"]
PROMPTS = ["a black and white photo of a " + name for name in LABELS]
SEED = 5060


def guard():
    def query(*args):
        return subprocess.check_output(["nvidia-smi", *args], timeout=5).decode(errors="replace")

    state = query("--query-gpu=utilization.gpu,memory.free,driver_version",
                  "--format=csv,noheader,nounits")
    util, free, driver = state.strip().split(", ")
    print("GPU % / free MiB", util, free, flush=True)
    table = query()
    clients = re.findall(r"^\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(\S+)\s+", table, re.M)
    reported = set(query("--query-compute-apps=pid", "--format=csv,noheader").split())
    missing = reported - {p for p, _ in clients}
    if missing and platform.system() == "Windows" and all(p.isdigit() for p in missing):
        names = subprocess.check_output([
            "powershell.exe", "-NoProfile", "-Command",
            "Get-Process -Id " + ",".join(sorted(missing)) +
            " -ErrorAction Stop | Select-Object -ExpandProperty ProcessName"
        ], timeout=5).decode().split()
        if len(names) == len(missing) and set(names) <= {"dwm", "TabTip"}:
            missing.clear()
    if (int(util) > 15 or int(free) < 4608 or missing
            or any(t != "C+G" and int(p) != os.getpid() for p, t in clients)):
        raise SystemExit("Busy or uncertain GPU state")
    return int(free), driver


def select():
    rng = np.random.default_rng(SEED)
    used = set()
    batches, split = [], {}
    for part, classes, count in [("train", 6, 16), ("t10k", 10, 64)]:
        def read(kind, offset):
            path = Path("assets", part + "-" + kind + ".gz")
            return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=offset)
        images = read("images-idx3-ubyte", 16).reshape(-1, 28, 28)
        labels = read("labels-idx1-ubyte", 8)
        assert len(images) == len(labels) == (60000 if part == "train" else 10000)
        ids = []
        for c in range(classes):
            chosen = []
            for i in rng.permutation(np.flatnonzero(labels == c)):
                key = images[i].tobytes()
                if key not in used:
                    used.add(key)
                    chosen.append(int(i))
                if len(chosen) == count:
                    break
            assert len(chosen) == count
            ids.extend(chosen)
        split[part] = ids
        batches.append((torch.tensor(images[ids]), torch.tensor(labels[ids], dtype=torch.long)))
    path = Path("split.json")
    if path.exists():
        assert json.loads(path.read_text()) == split
    else:
        path.write_text(json.dumps(split))
    return batches


def encode(model, images, device):
    tokenizer = Tokenizer.from_file("assets/tokenizer.json")
    tokenizer.enable_padding(pad_id=49407)
    tokens = tokenizer.encode_batch(PROMPTS)
    ids = torch.tensor([t.ids for t in tokens], device=device)
    mask = torch.tensor([t.attention_mask for t in tokens], device=device)
    assert (ids[:, 0] == 49406).all() and (ids == 49407).any(1).all()
    cfg = json.loads(Path("assets/preprocessor_config.json").read_text())
    mean, std = [torch.tensor(cfg[k], device=device).view(1, 3, 1, 1)
                 for k in ("image_mean", "image_std")]
    vectors = []
    with torch.no_grad():
        for i, block in enumerate(images.split(32)):
            if device == "cuda" and i and i % 4 == 0:
                torch.cuda.synchronize()
                time.sleep(1.2)
                guard()
            x = block[:, None].to(device).float() / 255
            x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
            result = model(input_ids=ids, attention_mask=mask, pixel_values=(x - mean) / std)
            vectors.append(result.image_embeds)
    return torch.cat(vectors), result.text_embeds


def fit(x, y, text):
    torch.manual_seed(SEED)
    adapter = nn.Sequential(nn.Linear(x.shape[1], 32, bias=False), nn.GELU(),
                            nn.Linear(32, x.shape[1], bias=False)).to(x.device)
    nn.init.zeros_(adapter[-1].weight)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=.003, weight_decay=.01)
    losses = []
    for _ in range(40):
        z = F.normalize(x + adapter(x))
        loss = F.cross_entropy(50 * z @ text[:6].T, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    history = torch.stack(losses).tolist()
    assert np.isfinite(history).all()
    return adapter, history


def evaluate(y, scores):
    p = scores.argmax(1)
    return dict(predictions=p.tolist(), accuracy=(p == y).double().mean().item(),
                seen=(p[:384] == y[:384]).double().mean().item(),
                unseen=(p[384:] == y[384:]).double().mean().item(),
                unseen_four_way=(scores[384:, 6:].argmax(1) + 6 == y[384:]).double().mean().item(),
                confusion=torch.bincount(y * 10 + p, minlength=100).reshape(10, 10).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["cpu", "gpu"])
    device = "cuda" if parser.parse_args().mode == "gpu" else "cpu"
    torch.set_num_threads(2)
    verify()
    (train, target), (test, truth) = select()
    model, info = CLIPModel.from_pretrained("assets", local_files_only=True, output_loading_info=True)
    assert not info["missing_keys"] and not info["mismatched_keys"], info
    model.eval().requires_grad_(False)
    if device == "cpu":
        x, t = encode(model, train[::16], device)
        assert x.shape == (6, 512) and t.shape == (10, 512)
        torch.testing.assert_close(x.norm(dim=1), torch.ones(6))
        _, h = fit(x, target[::16], t)
        assert h[-1] < h[0]
        assert evaluate(truth, F.one_hot(truth, 10).float())["unseen_four_way"] == 1
        print("CPU smoke passed", h[0], h[-1])
        return
    free, driver = guard()
    time.sleep(2)
    if abs(guard()[0] - free) > 64:
        raise SystemExit("Unstable memory")
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model.to(device)
    x, t = encode(model, train, device)
    y = target.to(device)
    torch.cuda.synchronize()
    before = time.perf_counter()
    adapter, loss = fit(x, y, t)
    torch.cuda.synchronize()
    after = time.perf_counter()
    time.sleep(1.2)
    guard()
    features, _ = encode(model, test, device)
    with torch.no_grad():
        frozen = evaluate(truth, (features @ t.T).cpu())
        adapted = evaluate(truth, (F.normalize(features + adapter(features)) @ t.T).cpu())
    report = dict(frozen=frozen, adapted=adapted, loss=loss, prompts=PROMPTS,
                  train_seconds=after-before, pipeline_seconds=time.perf_counter()-started,
                  peak_bytes=torch.cuda.max_memory_allocated(), driver=driver,
                  gpu=torch.cuda.get_device_name(), python=platform.python_version(),
                  versions={p: importlib.metadata.version(p) for p in
                            ["torch", "transformers", "numpy", "tokenizers", "safetensors"]})
    Path("results.json").write_text(json.dumps(report, indent=2))
    print("GPU completed")


if __name__ == "__main__":
    main()
