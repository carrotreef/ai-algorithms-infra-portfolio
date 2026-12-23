# Ring AllReduce over UNIX stream sockets (C++17)

A single-host **CPU-only, educational collective communication implementation**. Each rank is an independent worker thread, with real kernel AF_UNIX stream sockets carrying its messages to the next rank. It is not a real GPU collective library, MPI, HCCL/NCCL, InfiniBand or RDMA benchmark; it demonstrates the algorithm, communication progress and correctness testing.

## Build and run

Linux (or WSL), C++17 compiler and POSIX sockets. No third-party libraries.

```bash
g++ -std=c++17 -O2 -pthread -Wall -Wextra -Wpedantic ring_allreduce.cpp -o ring_allreduce
./ring_allreduce --self-test
./ring_allreduce --ranks 4 --elements 65537 --iterations 30 --warmup 5
bash benchmark.sh
```

Alternative CMake workflow (CMake >= 3.16; CMake configuration supplied but not exercised on this host because CMake is not installed):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/ring_allreduce --help
```

## Algorithm and correctness

- Split the vector into P contiguous chunks, distributing the remainder across the earliest chunks. Handles zero-sized chunks when elements < ranks.
- Reduce-scatter: send chunk (r−s) mod P and receive chunk (r−s−1) mod P for each step s=0…P−2. Reduce received chunk into local storage. Rank r owns reduced chunk (r+1) mod P at the end.
- Allgather: forward the owned reduced chunk and each subsequent received chunk until all ranks have all chunks. There are 2(P−1) communication steps.
- For each direction, progress partial send/recv using nonblocking sockets and poll. A blocking send-first implementation could deadlock when socket buffers fill. This implementation interleaves progress, and fails on socket error or poll timeout.
- Precompute a serial sum and assert exact equality for every rank after **every** iteration. Inputs use bounded integers stored in doubles, so the oracle is exact for this demo. Covers 25 cases (1/2/4 ranks, 1/3/16/1025 elements, fixed and seeded random inputs, plus a large uneven vector of 262147 elements). Tests also cover invalid rank, negative element count, memory bound, zero iterations, and missing options.

## Measurements

Single Linux x86_64 host, g++ 14.2.0, 30 measured iterations after 5 warmups, seed 42. Median elapsed time measured by coordinator from launch barrier to completion barrier; buffer reset and oracle checks are outside the timer. Includes socket I/O, reduction computation, barrier and scheduling overhead.

| Ranks | Elements per rank | Median latency (µs) | Algorithm GB/s | Ring-normalized GB/s |
|---:|---:|---:|---:|---:|
| 2 | 1024 | 122.708 | 0.067 | 0.067 |
| 2 | 65537 | 261.542 | 2.005 | 2.005 |
| 2 | 262147 | 1462.294 | 1.434 | 1.434 |
| 4 | 1024 | 303.639 | 0.027 | 0.040 |
| 4 | 65537 | 1051.068 | 0.499 | 0.748 |
| 4 | 262147 | 3391.509 | 0.618 | 0.928 |

Exact captured readings are in `results/benchmark.jsonl`. Algorithm GB/s = logical payload bytes per rank / elapsed seconds / 1e9. Ring-normalized GB/s = algorithm GB/s × 2(P−1)/P, which reflects average per-rank one-direction logical transmitted bytes under the ring schedule. It does **not** measure physical-link bandwidth. For one rank there is no network transfer: the JSON includes the overhead control, but logical payload/time is not communication throughput. The host is shared and unpinned; numbers vary with CPU scheduling, cache behavior, and kernel socket buffers. The 4-rank latency is higher in this snapshot, so there is no scaling-improvement claim.

## Limits and next steps

This is an educational single-host model. It has no GPU memory, RDMA verb, topology-aware routing, remote flow-control, MPI or multi-node fault recovery. Real AI cluster validation would require an appropriately authorized multi-GPU/multi-node machine, an actual HCCL/NCCL implementation, traffic measurement, and controlled hardware/topology/network conditions. CPU improvements worth testing next: chunk segmentation, reusable staging storage, affinity and size sweep; compare under the same payload, rank count, and timing definition.

## Follow-up: process-tree AllReduce

[Independent process-tree SGD benchmark](process-tree/README.md) evaluates CPU multi-process reduction and gradient buckets as a new experiment. It does not replace or benchmark directly against the original threaded ring.
