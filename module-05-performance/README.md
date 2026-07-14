# Module 5 — Making It Fast: Profiling, Occupancy, Streams

> **Goal:** stop guessing. Learn to *diagnose* why a kernel is slow (roofline thinking +
> profilers), and learn the two levers you haven't pulled yet: **occupancy** and **streams**.

---

## 5.1 The one question to ask first: memory-bound or compute-bound?

Compute a kernel's **arithmetic intensity** = FLOPs performed ÷ bytes moved:

| Kernel | FLOPs/element | Bytes/element | Intensity (FLOP/B) |
|--------|--------------|---------------|--------------------|
| vector add | 1 | 12 | 0.08 |
| ReLU | 1 | 8 | 0.125 |
| softmax | ~5 | 8 | ~0.6 |
| matmul 1024³ | 2048 | ~12 | ~170 |

Your GPU has a **ridge point** ≈ peak FLOPS ÷ peak bandwidth. T4: 8,000 GFLOPS ÷ 300 GB/s
≈ **27 FLOP/byte**. Below the ridge → memory-bound (optimize *data movement*); above →
compute-bound (optimize *math throughput*). This single division tells you which
optimizations can possibly help. Notice: **everything in DL except matmul is memory-bound**
— which is exactly why kernel fusion (Module 6) is the big win.

For memory-bound kernels the score that matters is
`% of peak bandwidth = (bytes_moved / time) / 300 GB/s`. You computed this in Module 2 —
keep doing it for every kernel you write.

## 5.2 Occupancy: keeping the latency-hiding machine fed

Recall Module 1: SMs hide memory latency by switching among resident warps. **Occupancy** =
resident warps ÷ maximum possible. What limits it — each SM has fixed budgets that resident
blocks must share:

- **Registers:** 65,536/SM. Kernel uses 64 regs/thread × 256 threads = 16,384 → only 4
  blocks fit. Heavy kernels (like your tiled matmul) often trade occupancy for per-thread
  work — that can be a *good* trade.
- **Shared memory:** 64 KB/SM. A block using 48 KB → 1 block/SM. Your 2×32×32×4B matmul
  tiles = 8 KB → 8 blocks. Fine.
- **Block size:** SM cap of 1024–2048 threads and ~16–32 blocks. Tiny 32-thread blocks
  hit the block-count cap before the thread cap → low occupancy. This is why "block size
  32" lost in your Module 2 experiment, and why **128–512 is the sweet spot**.

Rules of thumb: aim ≥ 50% occupancy for memory-bound kernels; don't chase 100% —
past "enough warps to hide latency," more occupancy does nothing.
See how to *measure* it: `nvcc --ptxas-options=-v file.cu` prints registers/shared per kernel.

## 5.3 Profilers: let the GPU tell you

- **Nsight Systems (`nsys`)** — the timeline. *Where does wall-clock time go?* (kernels?
  memcpys? gaps where the GPU idles?)
  ```
  !nsys profile --stats=true ./mm        # works on Colab
  ```
  Read: `cuda_gpu_kern_sum` (time per kernel) and `cuda_gpu_mem_time_sum` (copy overhead).
- **Nsight Compute (`ncu`)** — the microscope. *Why is THIS kernel slow?* Reports achieved
  bandwidth, occupancy, and a "Speed of Light" % for memory and compute.
  ```
  !ncu --set basic ./mm                  # may need a paid Colab tier / local GPU for counters
  ```
  Read the two SOL numbers first: high memory %, low compute % → memory-bound → your job
  is coalescing/fusion, not math tricks.

**Habit for life:** never optimize without a measurement, never claim victory without a
second measurement.

## 5.4 Streams: overlap copies with compute

By default everything runs in stream 0, one operation at a time. But the GPU has
**separate engines** for copy-in, compute, and copy-out — they can run *simultaneously* on
different data chunks:

```
Serial:    [copy A][kernel A][copy B][kernel B][copy C][kernel C]
Streamed:  [copy A][copy B ][copy C]
                   [kernel A][kernel B][kernel C]        ← ~2-3x wall-clock win
```

Requirements: chunk your data, use `cudaMemcpyAsync`, put each chunk in its own
`cudaStream_t`, and use **pinned host memory** (`cudaMallocHost`) — async copies from
regular pageable memory silently fall back to synchronous.

DL relevance: this is exactly how PyTorch's `DataLoader(pin_memory=True)` +
`tensor.to('cuda', non_blocking=True)` overlap batch loading with training. Now you know
what those flags actually do.

**Run [`code/01_streams_overlap.cu`](code/01_streams_overlap.cu)** — serial vs 4-stream
pipeline, timed. Also shows pinned vs pageable copy speed.

## 5.5 A checklist to optimize any kernel (use for the rest of the course)

1. **Verify correctness first.** A fast wrong kernel is worthless.
2. Compute arithmetic intensity → memory- or compute-bound?
3. Memory-bound: check coalescing → check for reuse you could tile → check fusion opportunities.
4. Compute-bound: increase work per thread (register blocking), use tensor cores / fp16.
5. Check occupancy only if the above don't explain the gap.
6. Overlap transfers with streams if H2D/D2H shows up in `nsys`.
7. Measure again. Keep a log.

## Exercises

1. Compute arithmetic intensity for LayerNorm (per element: ~8 FLOPs, 8 bytes). Bound by what?
   What optimization family applies? *(Memory-bound → fusion + single-pass algorithms.)*
2. Run `nvcc --ptxas-options=-v` on your Module 4 tiled matmul. How many registers/thread?
   How many blocks fit per SM by the register budget?
3. In the streams demo, vary chunk count: 1, 2, 4, 8, 16. Where does the benefit saturate,
   and what's the intuition? *(Once copy time ≈ hidden, more chunks only add launch overhead.)*
4. Profile the Module 4 matmul with `nsys`. What fraction of total time is the two H2D
   copies? Would streams help a *single* matmul? *(Mostly no — one big dependent op;
   streams shine on repeated/batched independent work.)*

## You're ready to move on when…

- [ ] Given any kernel, you can classify memory- vs compute-bound with one division
- [ ] You can name the three occupancy limiters and the block-size sweet spot
- [ ] You can sketch the streamed-pipeline diagram and say why pinned memory is required

**Next → [Module 6: CUDA for Deep Learning](../module-06-deep-learning-kernels/README.md)**
