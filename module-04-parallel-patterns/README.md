# Module 4 — Parallel Patterns: Reduction & Matrix Multiply

> **Goal:** learn the two patterns that 90% of AI kernels are built from:
> **reduction** (sum/max across many values — inside softmax, layernorm, loss, attention)
> and **tiled matrix multiply** (the op that *is* deep learning).

---

## 4.1 Reduction: when threads must cooperate

Vector add was "embarrassingly parallel" — no thread cared about any other. Summing an
array is different: everyone's results must merge. Three approaches, in increasing
sophistication (all in code, all verified, all timed):

### v1 — Atomic add (correct, simple, slow-ish)

```cpp
if (i < n) atomicAdd(sum, a[i]);   // hardware serializes concurrent writes
```

`atomicAdd` makes read-modify-write safe when thousands of threads hit one address — but
"safe" means "queued," so a million threads funneling into one float is a traffic jam.
Fine for *few* collisions; wrong tool for full reductions.

### v2 — Shared-memory tree (the classic)

Each block sums its slice cooperatively in shared memory, halving the active threads
each step — 256 values collapse in 8 steps:

```
step 1:  t0..t127 each do  s[t] += s[t+128]
step 2:  t0..t63  each do  s[t] += s[t+64]
...
step 8:  t0       does     s[0] += s[1]      → block's partial sum
```

Then one `atomicAdd(sum, s[0])` **per block** (4096 atomics, not 67 million).
Note the pattern `s[t] += s[t + offset]` with *offset halving* — active threads stay
contiguous (warps retire cleanly). The naive alternative (`t % (2*offset) == 0`) leaves
every warp half-active — a divergence lesson from Module 1 paying rent.

### v3 — Warp shuffle (the modern way)

Threads in a warp can read each other's registers directly — no shared memory, no sync:

```cpp
for (int offset = 16; offset > 0; offset /= 2)
    val += __shfl_down_sync(0xffffffff, val, offset);   // lane i gets lane i+offset's val
```

This is how high-performance libraries reduce. We use v3 again inside softmax/layernorm
in Module 6, so make friends with it now.

**Run [`code/01_reduction.cu`](code/01_reduction.cu)** — all three, timed against each other.

---

## 4.2 Matrix multiply — *the* AI kernel

Why the fuss? A transformer is ~90% matmuls by FLOPs (attention scores, attention output,
every linear layer, the LM head). `C = A @ B` for n×n matrices does **2n³ FLOPs** on
**3n² data** — n/1.5 FLOPs per element. This *arithmetic intensity* is why matmul is the
one op that can actually saturate the GPU's compute units — *if* you feed it right.

### v1 — Naive: one thread per output element

```cpp
float acc = 0;
for (int k = 0; k < K; k++)
    acc += A[row * K + k] * B[k * N + col];
C[row * N + col] = acc;
```

Correct, and parallel. But count the traffic: each thread reads a full row of A and a full
column of B from **global memory** — every element of A gets re-read N times across
threads. The kernel is memory-bound on an op that should be compute-bound.

### v2 — Tiled: the shared-memory masterstroke

The fix is Module 3's tiling idea at full power. Each 32×32 block computes a 32×32 patch
of C by marching along K in tiles:

```
for each 32-wide step k along the K dimension:
    load tile of A (32x32)  → shared     (each thread loads 1 element, coalesced)
    load tile of B (32x32)  → shared
    __syncthreads()
    each thread: acc += Σ_j  As[ty][j] * Bs[j][tx]     ← 32 mults from FAST memory
    __syncthreads()                                     (don't overwrite tiles early!)
```

Every float loaded from global memory is now reused **32 times** from shared memory →
global traffic drops 32×. Expect **~5–10× speedup** over naive on a T4.

**Run [`code/02_matmul.cu`](code/02_matmul.cu)** — naive vs tiled vs (for humility) cuBLAS,
with GFLOPS printed for each.

### The humility line: cuBLAS

Your tiled kernel will hit ~1–2 TFLOPS. cuBLAS hits ~4+ TFLOPS fp32 (and 60+ TFLOPS fp16
on tensor cores). The remaining gap is register blocking, double-buffering, vectorized
loads, tensor-core instructions — Module 5 points at these. The lesson is *not* "you can't
beat the pros"; it's "you now understand what the pros are doing, and when a **custom fused
kernel** (Module 6) beats even cuBLAS by skipping memory round-trips."

## 4.3 Run the code

```
!nvcc -arch=sm_75 01_reduction.cu -o red && ./red
!nvcc -arch=sm_75 02_matmul.cu -o mm -lcublas && ./mm
```

## Exercises

1. Modify reduction v2 into a **max**-reduction (needed for softmax in Module 6!).
   Careful: what's the identity value, and what replaces `+=`?
   *(Init with `-INFINITY`, use `fmaxf`; atomic path needs a CAS trick or per-block partials —
   partials are easier.)*
2. In the tiled matmul, change `TILE` to 8 and 16. Time each. Why does bigger help (to a
   point)? *(More reuse per global load; the ceiling is shared-memory size and occupancy.)*
3. Remove the **second** `__syncthreads()` (after the inner loop) and run several times.
   Explain the intermittent wrong answers. *(Fast threads overwrite tiles that slow threads
   are still reading.)*
4. **Stretch:** make each thread compute a 2×2 patch of C instead of one element
   (register blocking). Measure. You just took the first step toward cuBLAS.

## You're ready to move on when…

- [ ] You can sketch the tree reduction and say why the offset-halving indexing matters
- [ ] You can write tiled matmul's load→sync→multiply→sync rhythm from memory
- [ ] You can explain why matmul can be compute-bound but ReLU never can

**Next → [Module 5: Making It Fast](../module-05-performance/README.md)**
