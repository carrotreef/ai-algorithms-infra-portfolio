# When does SDPA win on a desktop RTX 5060?

Forward inference on dense, non-causal self-attention with no mask or dropout.
One Windows run, PyTorch 2.16.0+cu132, driver 610.88. Full environment and
raw milliseconds are in suite.json. The 24 summary rows are in suite.csv.

| Batch | Length | Type | Explicit p50 ms | SDPA p50 ms | Explicit / SDPA |
|---:|---:|:---|---:|---:|---:|
| 1 | 512 | FP32 | 0.1356 | 0.2145 | 0.63x |
| 2 | 512 | FP32 | 0.2552 | 0.2740 | 0.93x |
| 2 | 1024 | FP32 | 1.3116 | 0.8434 | 1.56x |
| 2 | 1024 | FP16 | 0.6255 | 0.1614 | 3.88x |
| 2 | 1024 | BF16 | 1.0257 | 0.1596 | 6.43x |

The separate CPU-side ATen trace observed efficient attention for FP32 and
flash attention for FP16/BF16. This identifies the dispatched PyTorch op only.
FP32 SDPA saved allocator memory even where it lost on latency. At B=2,
L=1024 a single explicit FP16 score tensor occupies 32 MiB. Observed incremental
peaks were 98.0 vs 2.06 MiB. Allocations can include workspaces and outputs.
The baseline includes resident inputs and excludes cached unused blocks.
These figures cannot predict total device usage.

## Reproduce

Use an existing CUDA PyTorch environment with a single idle NVIDIA GPU and
nvidia-smi on PATH. Run from a writable copy. Each GPU mode replaces its
own JSON and CSV after success.

```sh
python attention.py cpu
python attention.py smoke
python attention.py suite
```

CPU tests cover random inputs and the zero-query mean identity. Smoke uses
one FP16 shape and 20 samples. The suite uses CPU Gaussian Q/K/V seeded
5060 per shape, eight heads of width 64. Both methods reuse identical tensors.
Before timing, each output is compared to explicit FP32 attention on the
rounded inputs at highest FP32 matmul precision. Absolute and relative
tolerances both equal 2e-5, 0.002 and 0.016 for FP32, FP16 and BF16.
FP32 explicit is the reference itself.

Ten warmups precede 60 individually synchronized CUDA event intervals per
method. Order flips across shapes. Median and inclusive linear p95 use all
samples. Tokens/s = batch times length divided by median seconds.
Launch gaps and desktop scheduling can affect tiny operations. Explicit
FP16 at B=2, L=1024 had a 4.214 ms p95. Repeat runs before extrapolating.
No backward pass, KV cache, transfers or end-to-end serving are measured.

Inspect desktop activity first. The guard samples twice two seconds apart,
requires at least 4608 MiB free, utilization at most 15% and drift at most
64 MiB. It rechecks between stages and limits the PyTorch allocator to
12.5% of VRAM. Windows C+G clients can also compute. Sampling cannot rule
out concurrent activity between checks. An earlier attempt stopped at 95%
utilization of unknown origin. The completed run pauses 1.2 s between cases.
