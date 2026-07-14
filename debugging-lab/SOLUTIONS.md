# Bug Hunt — Solutions

**Don't read until you have five entries in your log.** Suggested discovery order below —
notice how bugs mask each other, and fixing one *exposes* the next. That cascade is
normal; expect it in real work.

---

## Bug 1 — `cudaMemcpy` size in elements, not bytes

```cpp
CUDA_CHECK(cudaMemcpy(d_a, h_a, n, cudaMemcpyHostToDevice));   // WRONG: n
CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice)); // FIX
```

- **Symptom:** GPU mean wildly wrong — only the first n/4 floats ever arrived; the rest
  of `d_a` is uninitialized garbage.
- **Tool:** `initcheck` reports reads of uninitialized global memory in `sumKernel`;
  or simply printing GPU vs CPU mean shows nonsense.
- **Catalog entry #7** in [DEBUGGING.md](../DEBUGGING.md).

## Bug 2 — `d_sum` never zeroed

```cpp
CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));   // FIX: add this line
```

- **Symptom:** even after Bug 1 is fixed, the mean is offset by a random constant —
  `atomicAdd` accumulates onto whatever garbage was in that allocation.
- **Tool:** `initcheck` (read of uninitialized memory by `atomicAdd`). Also caught by
  reasoning: "what's the starting value of *sum?"

## Bug 3 — missing `__syncthreads()` after the shared-memory load

```cpp
    s[tid] = (i < n) ? a[i] : 0.0f;
    __syncthreads();                    // FIX: add — ALL loads must finish before the tree reads
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
```

- **Symptom:** mean is *close but changes slightly between runs* — threads race: the tree
  reads `s[tid + offset]` before the owning thread wrote it.
- **Tool:** `racecheck` names this exact line pair (write at load, read in loop).
- **Catalog entry #2.** The most classic CUDA bug in existence.

## Bug 4 — floor instead of ceiling division for the grid

```cpp
int blocks = n / THREADS;                       // WRONG: drops the 37-element tail
int blocks = (n + THREADS - 1) / THREADS;       // FIX
```

- **Symptom:** verification fails with `first mismatch at index 1048576` — exactly
  `blocks * threads`. The tail elements were never summed *or* centered.
- **Tool:** the program's own verification output (this is why every kernel gets a
  checker!). n was chosen as `(1<<20) + 37` precisely to bite you.
- **Catalog entry #4.**

## Bug 5 — missing bounds guard in `centerKernel` (exposed by fixing Bug 4!)

```cpp
__global__ void centerKernel(float* a, float mean, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)                                   // FIX: guard — the last block overhangs
        a[i] -= mean;
}
```

- **Symptom:** none at first! With the floor-division bug, fewer threads than elements
  existed, so nothing went out of bounds. The moment you fix Bug 4, the last block has
  219 threads past the end of the array writing into memory that isn't theirs.
- **Tool:** `memcheck` — `Invalid __global__ write of size 4` by high-numbered threads in
  the **last block** (the signature of a missing guard).
- **Catalog entry #1.** Note `sumKernel` had its guard (`(i < n) ? ... : 0`) — always
  audit *every* kernel, not just the first one you fix.

---

## The takeaway sequence

```
garbage results  → initcheck  → found Bugs 1 & 2
flaky results    → racecheck  → found Bug 3
tail mismatch    → your own verifier → found Bug 4
new OOB after fix → memcheck  → found Bug 5
```

Four tools, five bugs, zero staring-at-code-hoping. That's the workflow to keep.
