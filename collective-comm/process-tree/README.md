# How much of a CPU SGD step goes to gradient synchronization?

This [P2](../../ROADMAP.md) experiment compares **one fused gradient vs eight sequential buckets** on the same binary tree. Each rank is a separate Linux process with private model and data buffers. Only the barrier and timings use shared memory. The [threaded ring](../README.md) uses different workloads and timers, so its numbers are unsuitable as a speed baseline.

## Reproduce from repository root

Linux, g++ with C++17, pthreads, GNU timeout and Python 3.10+ standard library. Choose a fresh output path per invocation.

```sh
python3 collective-comm/process-tree/run.py /tmp/tree-smoke --smoke
python3 collective-comm/process-tree/run.py /tmp/tree-full
```

Smoke runs one full sweep. Default runs three fresh sweeps in fixed order. Each sweep forks 2, 3 and 4 ranks in turn. For each rank count, run FP64 length 1 as a scalar control, then FP32 lengths 17 and 65537 × local batches 1 and 32 × 1 and 8 buckets. Every case starts with one discarded correctness pass and 10 warmups before 100 observations. Every rank checks every element each time. A nonzero exit invalidates that run. For a timeout (124), inspect rank ordering and blocked reads, then rerun smoke in a fresh directory. For a numerical failure, reproduce by temporarily changing the reduction addition to subtraction in a scratch copy. Disable core dumps with `ulimit -c 0` before this fault test.

Recorded on a shared x86_64 Linux 6.18.64 cloud CPU, Xeon Platinum 8573C, nproc 9, unpinned, g++ 14.2.0 -O2, Python 3.12.16. No PyTorch available. This covers blocking CPU IPC only. Async overlap, Gloo, GPU device memory, NCCL and network scaling remain unmeasured.

## Workload and metrics

Each step restarts from zero weights. For flattened local index i on rank r, x = ((17i + 13r) mod 101 − 50)/51. Target is 1. Compute the mean gradient of half squared error, sum it over ranks, then apply SGD with learning rate 0.01 divided by world size. The serial FP64 reference evaluates the zero-weight gradient directly from the formula. Check gradient and rescaled update against it with absolute and relative tolerances both 2e−6 (FP32) or 1e−12 (FP64). Different summation orders can round differently. This isolates repeated identical steps without measuring convergence.

[Raw samples](results/samples.csv.gz) contain run, ranks, floating-point bits, elements, local batch, buckets, zero-based iteration and two steady-clock durations in µs. After a start barrier, step covers forward, backward, blocking sum and update. Communication includes waiting for later ranks, socket copies and reduction. Reset, barrier and validation are excluded. Take the maximum local duration across ranks separately for each metric per iteration. The maxima can come from different ranks. Their percentile ratio is only a proxy for communication share.

[Summary](results/summary.csv) uses nearest ranks 50 and 95 within each run. For P ranks and S = elements × bits/8 bytes, total application bytes sent = 2(P−1)S, counting each direction once and excluding protocol overhead. Effective MB/s = S / communication p50 in µs. Estimated samples/s = P × local batch × 10⁶ / step p50 in µs. These describe median-step performance, excluding harness overhead.

## Results

Four ranks, FP32, 65,537 parameters, 262,148 payload bytes and 1,572,888 aggregate bytes sent. Each cell below is the median of three per-run statistics. Bars approximate 200 µs per block.

```text
batch  buckets  comm p50 (µs)      comm p95 (µs)  step p50 (µs)  samples/s
    1        1   693 ███                1396           1023         3909
    1        8  1216 ██████             3368           1469         2723
   32        1  2833 ██████████████     7660           7340        17438
   32        8  3392 █████████████████ 11254           7449        17183
```

With fusion the communication/step proxy falls from 68% to 39% as batch increases. More local work amortizes a fixed byte count, yet absolute communication time rises. Arrival skew can enter the timer. At 68 bytes and batch 1, splitting raises median communication from 80 to 848 µs. Extra rounds are costly without overlap. At batch 32 and 65,537 parameters the step result is noisy. Run 3 favors eight buckets (7449 vs 8619 µs) despite slower communication. Fixed order and shared CPU scheduling limit causal claims.

## Interview notes

- Startup latency dominates tiny transfers. A simple message model is α + bytes/B. A ring partitions S into P chunks, reduces each at one owner then circulates completed chunks. For equal chunks each rank sends 2(P−1)S/P across 2(P−1) rounds.
- This heap tree reduces upward then broadcasts downward over logarithmic depth. Each edge carries the entire vector in each direction. Internal nodes serialize children, so depth alone cannot predict throughput. Both algorithms move the same aggregate payload with different load distribution.
- Each child sends before waiting for its parent. The root receives before broadcasting. All ranks use identical bucket order and lengths, including remainders. A missing bucket can block a peer indefinitely. Real backward passes could launch ready buckets early, provided buffers remain valid until completion. Here all gradients are ready before the first send.
