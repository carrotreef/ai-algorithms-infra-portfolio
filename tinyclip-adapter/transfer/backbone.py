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


def fit(x, y, text, seen):
    torch.manual_seed(SEED)
    adapter = nn.Sequential(nn.Linear(x.shape[1], 32, bias=False), nn.GELU(),
                            nn.Linear(32, x.shape[1], bias=False)).to(x.device)
    nn.init.zeros_(adapter[-1].weight)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=.003, weight_decay=.01)
    losses = []
    for _ in range(40):
        z = F.normalize(x + adapter(x))
        loss = F.cross_entropy(50 * z @ text[:seen].T, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    history = torch.stack(losses).tolist()
    assert np.isfinite(history).all()
    return adapter, history



