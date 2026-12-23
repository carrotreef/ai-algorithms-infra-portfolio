"""Single-GPU forward attention microbenchmark."""
import argparse
import csv
import json
import os
import platform
import re
import statistics
import subprocess
import time
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def naive(q, k, v):
    logits = (q @ k.transpose(-2, -1)) * (q.size(-1) ** -0.5)
    return logits.softmax(-1) @ v


def inputs(batch, length, dtype, device):
    rng = torch.Generator().manual_seed(5060)
    return tuple(torch.randn(batch, 8, length, 64, generator=rng).to(device, dtype)
                 for _ in range(3))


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


def measure(fn, args, repeats):
    for _ in range(10):
        fn(*args)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(repeats):
        start.record()
        fn(*args)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return dict(p50_ms=statistics.median(samples),
                p95_ms=statistics.quantiles(samples, n=100, method="inclusive")[94],
                extra_peak_bytes=torch.cuda.max_memory_allocated() - baseline,
                samples_ms=samples)


def case(batch, length, dtype, repeats, reverse):
    args = inputs(batch, length, dtype, "cuda")
    ref = naive(*(x.float() for x in args))
    tol = {torch.float32: 2e-5, torch.float16: .002, torch.bfloat16: .016}[dtype]
    methods = [naive, sdpa]
    errors = []
    for fn in methods:
        out = fn(*args).float()
        torch.testing.assert_close(out, ref, atol=tol, rtol=tol)
        errors.append((out - ref).abs().max().item())
    del ref, out
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        sdpa(*args)
    ops = sorted({e.key for e in trace.events() if e.key.startswith("aten::_scaled_dot_product")})
    guard()
    rows = []
    for i in ([1, 0] if reverse else [0, 1]):
        stats = measure(methods[i], args, repeats)
        rows.append(dict(batch=batch, length=length, dtype=str(dtype).split(".")[-1],
                         method=["naive", "sdpa"][i], operator=",".join(ops) if i else "explicit",
                         max_abs=errors[i], tokens_s=batch * length * 1000 / stats["p50_ms"],
                         **stats))
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["cpu", "smoke", "suite"])
    mode = parser.parse_args().mode
    if mode == "cpu":
        args = inputs(2, 17, torch.float32, "cpu")
        torch.testing.assert_close(naive(*args), sdpa(*args))
        q, k, v = args
        for fn in (naive, sdpa):
            torch.testing.assert_close(fn(q.zero_(), k, v), v.mean(-2, True).expand_as(v))
        print("CPU random and uniform tests passed")
        return
    free, driver = guard()
    time.sleep(2)
    if abs(guard()[0] - free) > 64:
        raise SystemExit("Memory unstable")
    torch.cuda.set_per_process_memory_fraction(.125)
    torch.set_float32_matmul_precision("highest")
    smoke = mode == "smoke"
    shapes = [(1, 128)] if smoke else [(1, 64), (1, 512), (2, 512), (2, 1024)]
    types = [torch.float16] if smoke else [torch.float32, torch.float16]
    if not smoke and torch.cuda.is_bf16_supported(including_emulation=False):
        types.append(torch.bfloat16)
    rows = []
    for dtype in types:
        for i, (b, n) in enumerate(shapes):
            guard()
            rows.extend(case(b, n, dtype, 20 if smoke else 60, i % 2))
            time.sleep(1.2)
    guard()
    report = dict(gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                  total_bytes=torch.cuda.get_device_properties(0).total_memory, driver=driver,
                  os=platform.system(), python=platform.python_version(), torch=torch.__version__,
                  cuda_build=torch.version.cuda, seed=5060, warmup=10, heads=8, dim=64, rows=rows)
    Path(mode + ".json").write_text(json.dumps(report, indent=2), encoding="utf8")
    with open(mode + ".csv", "w", newline="") as f:
        writer = csv.DictWriter(f, [k for k in rows[0] if k != "samples_ms"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
