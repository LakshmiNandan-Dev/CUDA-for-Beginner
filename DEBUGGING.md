# The CUDA Debugging Survival Guide

> Read this once after Module 2, then return whenever something breaks — it's organized
> by *symptom*. Practice everything here in the [debugging lab](debugging-lab/README.md).

CUDA's cruelty for beginners: **errors are silent by default.** A crashed kernel doesn't
stop your program — it just leaves garbage in memory and lets you print it proudly. This
guide is the antidote, in four layers from cheapest to heaviest.

---

## Layer 1 — Error checking (catches ~50% of bugs, costs nothing)

### The two kinds of errors

```cpp
kernel<<<blocks, threads>>>(args);
CUDA_CHECK(cudaGetLastError());        // (a) LAUNCH errors: bad config, e.g. 2048 threads/block
CUDA_CHECK(cudaDeviceSynchronize());   // (b) RUNTIME errors: crashes INSIDE the kernel
```

- **(a)** is caught immediately at launch. Without this line, an invalid launch means your
  kernel *simply never runs* and you debug a phantom.
- **(b)** kernels run async — an illegal memory access inside one surfaces at the *next*
  sync point (often a `cudaMemcpy` three calls later, blaming the wrong line). During
  debugging, add a `cudaDeviceSynchronize()` check right after the suspect kernel to
  pin down which kernel actually failed. Remove it after (it kills async performance).

### Decoding the classic messages

| Error string | Usual meaning |
|---|---|
| `invalid configuration argument` | blockDim > 1024, or grid dim 0/too large |
| `an illegal memory access was encountered` | out-of-bounds index or host pointer passed to kernel |
| `misaligned address` | casting pointers to wrong-size types (e.g. `float4` tricks) |
| `unspecified launch failure` | the "check engine" light — run compute-sanitizer (Layer 3) |
| `out of memory` | cudaMalloc too big — print your sizes; check for missing cudaFree in loops |

## Layer 2 — printf from the kernel (yes, really)

`printf` works inside `__global__` code and is the fastest way to inspect a value:

```cpp
if (blockIdx.x == 0 && threadIdx.x == 0)         // ALWAYS filter to few threads!
    printf("k=%d acc=%f x=%f\n", k, acc, x[i]);
```

Rules of thumb:
- **Filter hard.** A million threads printing = truncated buffer and useless soup.
- Print from *one representative thread* and *one boundary thread* (e.g. the last one).
- Output appears only at the next sync — if you see nothing, your kernel may not be
  launching at all (see Layer 1a).
- For NaN hunts: `if (isnan(acc)) printf("NaN at row %d col %d\n", row, col);` —
  localizes the poison to an exact element.

## Layer 3 — compute-sanitizer (the big gun; finds what you can't see)

Ships with the CUDA toolkit. Four tools, one habit: **run memcheck on every new kernel.**

```bash
compute-sanitizer ./prog                      # default = memcheck: out-of-bounds, bad frees
compute-sanitizer --tool racecheck ./prog     # shared-memory races (missing __syncthreads!)
compute-sanitizer --tool initcheck ./prog     # reads of uninitialized device memory
compute-sanitizer --tool synccheck ./prog     # invalid __syncthreads usage (divergent barriers)
```

Compile with `-lineinfo` and reports include **exact source lines**:

```
========= Invalid __global__ write of size 4 bytes
=========     at vector_add(float*,float*,float*,int)+0x70 in 02_vector_add.cu:23
=========     by thread (232,0,0) in block (4095,0,0)
```

Read it as: *which kernel, which line, which thread* — thread (232) in the **last block**
is the classic signature of a missing `if (i < n)` guard.

The two sanitizer workflows that matter for this course:
- **Wrong results, sometimes?** → racecheck. A result that changes run-to-run is a race
  until proven otherwise — almost always a missing `__syncthreads()` between writing and
  reading shared memory (Modules 3–4) .
- **Garbage results, always?** → memcheck first (OOB), then initcheck (did you forget a
  `cudaMemcpy` or `cudaMemset`?).

Works on Colab: `!compute-sanitizer ./prog`.

## Layer 4 — cuda-gdb (when you must single-step)

```bash
nvcc -g -G prog.cu -o prog     # -G = device debug info (disables optimization!)
cuda-gdb ./prog
(cuda-gdb) break mykernel      # breakpoint inside a kernel
(cuda-gdb) run
(cuda-gdb) cuda thread (5)     # switch focus to thread 5
(cuda-gdb) print acc           # inspect a register variable
```

Honestly: in DL-kernel practice you'll use Layers 1–3 for 95% of bugs. Know cuda-gdb
exists; reach for it for gnarly control-flow bugs. (On Colab it needs a terminal, so it's
easier on a local/cloud Linux box.)

---

## The catalog: 10 classic CUDA bugs, symptom → cause → fix

| # | Symptom | Cause | Fix / tool |
|---|---------|-------|------------|
| 1 | Corruption or `illegal memory access`, often "off by one block" | missing `if (i < n)` guard | guard every global index; memcheck |
| 2 | Results *sometimes* wrong, change between runs | missing `__syncthreads()` between shared-mem write & read | racecheck; add barrier after every load phase |
| 3 | Program hangs forever | `__syncthreads()` inside a branch only some threads of the block take | barriers must be reached by ALL threads of a block; synccheck |
| 4 | Last few elements unprocessed | `blocks = n / threads` (floor) | ceiling division `(n + threads - 1) / threads` |
| 5 | Kernel "runs" but nothing happens, no error printed | launch config invalid and `cudaGetLastError` never called | Layer 1a — always check after launch |
| 6 | Segfault on the CPU side | dereferencing a device pointer on the host (or vice versa) | h_/d_ naming discipline; memcheck flags host ptr in kernel |
| 7 | Copied data is garbage / partial | `cudaMemcpy(dst, src, n, ...)` — count given in *elements*, not **bytes** | `n * sizeof(float)`; initcheck |
| 8 | Results wrong only for big inputs | `int` overflow in index math: `row * n + col` exceeds 2³¹ | use `long`/`size_t` for large index arithmetic |
| 9 | NaNs in softmax/exp-style kernels | `expf(large)` overflow — no max subtraction | Module 6 §6.3; isnan printf hunt |
| 10 | First timing measurement 10× slower / timings nonsensical | timing without warm-up, or CPU timers on async launches | warm-up launch + cudaEvent timing (Module 2 §2.5) |

## Debugging from PyTorch land (Module 7+)

When a *custom op inside a model* misbehaves, the async problem returns wearing a trench
coat — the Python stack trace points at some later, innocent op. Tools:

```bash
CUDA_LAUNCH_BLOCKING=1 python train.py     # forces sync after every kernel:
                                           # the traceback now points at the REAL culprit
```

```python
torch.autograd.set_detect_anomaly(True)    # finds which backward op produced NaN/inf
torch.cuda.synchronize()                   # manual sync point for print-style debugging
compute-sanitizer python my_script.py      # yes, sanitizer works through Python too
```

And the golden rule you've seen all course: **every kernel gets a reference
implementation** (CPU loop, NumPy, or torch) **and a tolerance-based comparison** before
you trust it, let alone optimize it. A kernel without a checker isn't done — it's untested.

---

**Practice all of this now → [debugging-lab/](debugging-lab/README.md): one program,
five planted bugs, your job to find them with these exact tools.**
