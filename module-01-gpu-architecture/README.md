# Module 1 — How GPUs Think

> **Goal:** build the mental model that makes everything else in this course obvious.
> No heavy code this module — this is the "physics" your kernels will live under.

---

## 1.1 The one-sentence summary

A GPU gets its speed from running **tens of thousands of threads** and from **hiding memory
latency by always having other threads ready to run** — not from any single thread being fast.

## 1.2 The hardware, bottom-up

```
GPU (e.g. Tesla T4)
├── 40 × SM (Streaming Multiprocessor)   ← the real "cores"
│   ├── 64 CUDA cores (fp32 ALUs)
│   ├── Registers (65,536 per SM, split among resident threads)
│   ├── Shared memory / L1 (~96 KB)      ← fast, on-chip, per-block scratchpad
│   └── Warp schedulers (4)              ← pick which warp runs each cycle
├── L2 cache (4 MB, shared by all SMs)
└── Global memory (16 GB GDDR6, ~300 GB/s)   ← big, far away, slow
```

Compare: a T4 has 40 × 64 = **2,560 fp32 cores** at ~1.6 GHz. A CPU core is far smarter
(branch prediction, big caches, out-of-order execution) — a GPU "core" is just an ALU.
Quantity over sophistication.

## 1.3 The software, top-down — and how it maps to hardware

When you launch a kernel:

```cpp
myKernel<<<numBlocks, threadsPerBlock>>>(args);
```

you create a **grid** of **blocks** of **threads**:

```
Grid  (your whole launch, e.g. 4096 blocks)
└── Block (e.g. 256 threads)   → scheduled onto ONE SM, stays there until done
    └── Warp (32 threads)      → executes ONE instruction across 32 lanes, in lockstep
        └── Thread             → "one worker, usually handles one array element"
```

The mapping rules that explain *everything*:

1. **A block runs entirely on one SM.** That's why threads in a block can share fast
   memory and synchronize — they're physically together.
2. **Blocks are independent.** The GPU may run them in any order, on any SM. You cannot
   synchronize between blocks inside a kernel. This independence is what makes your code
   scale from a T4 (40 SMs) to an H100 (132 SMs) *unchanged*.
3. **The hardware executes warps, not threads.** 32 consecutive threads (0–31, 32–63, …)
   form a warp and execute the same instruction simultaneously.

## 1.4 SIMT and warp divergence

Because a warp shares one instruction stream, this code:

```cpp
if (threadIdx.x % 2 == 0)  doA();   // even lanes
else                       doB();   // odd lanes
```

runs `doA` with odd lanes *switched off*, **then** `doB` with even lanes switched off —
2× the time. That's **warp divergence**. Branching is fine when *whole warps* take the
same path (e.g. `if (blockIdx.x == 0)`), expensive when lanes within a warp split.

## 1.5 Latency hiding — the GPU's superpower

A read from global memory takes **~400–600 cycles**. A CPU fights this with huge caches.
A GPU instead keeps **dozens of warps resident on each SM**; the moment warp A stalls on
memory, the scheduler switches to warp B **next cycle** (zero-cost context switch, because
every warp's registers stay allocated on-chip).

> **Consequence you'll use constantly:** you must give the GPU *far more threads than it
> has cores*. 2,560 cores wants 50,000+ threads in flight. Launching "one thread per array
> element" for a million-element array is normal and correct.

## 1.6 The memory hierarchy (speed vs size)

| Memory | Scope | Size | Latency | Use for |
|--------|-------|------|---------|---------|
| Registers | per-thread | ~255 × 4B per thread | 1 cycle | local variables |
| Shared memory | per-block | 48–96 KB | ~20–30 cycles | data reused by a block (tiling!) |
| L2 cache | all SMs | ~4 MB | ~200 cycles | automatic |
| Global memory | everyone | GBs | ~400–600 cycles | your arrays/tensors |

Deep-learning relevance: most DL ops (ReLU, softmax, layernorm) do so little math per byte
that they're **memory-bound** — their speed is set entirely by how fast you move data
through this hierarchy. Modules 3–6 are largely about exploiting this table.

## 1.7 Run the code

1. [`code/01_device_query.cu`](code/01_device_query.cu) — reprints your GPU's specs and
   *derives* headline numbers (total cores, max resident threads, why you need ~40k threads).
2. [`code/02_warp_demo.cu`](code/02_warp_demo.cu) — makes warps visible: prints which warp
   each thread belongs to, and times a divergent vs non-divergent branch.

```
!nvcc -arch=sm_75 01_device_query.cu -o q && ./q
!nvcc -arch=sm_75 02_warp_demo.cu -o w && ./w
```

## Exercises

1. Your T4 has 40 SMs × 1024 max resident threads. You launch 100,000 threads in blocks
   of 256. (a) How many blocks? (b) Can all of them be resident at once? *(a: 391 blocks;
   b: no — max 40×1024 = 40,960 resident; the rest queue up as blocks finish.)*
2. Predict which is slower and why: `if (threadIdx.x < 16) A(); else B();` vs
   `if (blockIdx.x < 16) A(); else B();` — then verify your reasoning against §1.4.
3. A kernel reads 4 bytes and does 1 multiply per element. T4: ~300 GB/s memory, ~8 TFLOPS.
   Is it memory-bound or compute-bound? *(300e9/4 = 75 G elements/s from memory vs 8000 G
   multiplies/s available → hugely memory-bound. Most of AI is this.)*

## You're ready to move on when…

- [ ] You can draw grid → block → warp → thread and say which piece of hardware runs each
- [ ] You can explain why a block can't span two SMs, and why blocks must be independent
- [ ] You can explain latency hiding to a friend using the "switch warps while waiting" idea

**Next → [Module 2: Your First Kernels](../module-02-first-kernels/README.md)**
