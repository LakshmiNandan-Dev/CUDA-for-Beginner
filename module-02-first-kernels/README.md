# Module 2 — Your First Kernels

> **Goal:** write, launch, debug, and time real CUDA kernels. By the end you'll own the
> 5-step pattern that underlies *every* CUDA program ever written.

---

## 2.1 Anatomy of a CUDA program — the 5-step dance

Every CUDA program, from vector-add to GPT training, does this:

```
1. Allocate GPU memory                 cudaMalloc
2. Copy inputs   CPU → GPU             cudaMemcpy(..., cudaMemcpyHostToDevice)
3. Launch kernel                       myKernel<<<blocks, threads>>>(...)
4. Copy results  GPU → CPU             cudaMemcpy(..., cudaMemcpyDeviceToHost)
5. Free GPU memory                     cudaFree
```

(Advanced code keeps data on the GPU between kernels — that's PyTorch's whole strategy —
but the dance is the same.)

## 2.2 Your first kernel, line by line

```cpp
__global__ void add(float* a, float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // "who am I?"
    if (i < n) {                                     // guard!
        c[i] = a[i] + b[i];                          // my one element
    }
}
```

- `__global__` — "this function runs on the GPU, called from the CPU." A kernel returns
  `void` always; results come back through pointer arguments.
- **There is no loop.** On a CPU you'd loop over `i`. On the GPU you launch *n threads*
  and each computes its own `i`. The loop became parallel hardware.
- **The global index formula** (memorize it):

  ```
  i = blockIdx.x * blockDim.x + threadIdx.x
      └ which block ┘ └ block size ┘ └ position in block ┘
  ```
  Block 2 of size 256, thread 5 → i = 2·256+5 = 517. Every thread computes a different `i`.

- **The guard `if (i < n)`** — you launch threads in whole blocks, so for n = 1000 with
  256-thread blocks you launch 4 blocks = 1024 threads. Threads 1000–1023 must do
  nothing, or they'd write past the end of the array (a classic crash/corruption bug).

## 2.3 Launching: the `<<< >>>` syntax

```cpp
int threads = 256;                          // block size (multiple of 32 — warps!)
int blocks  = (n + threads - 1) / threads;  // ceiling division — memorize this idiom
add<<<blocks, threads>>>(d_a, d_b, d_c, n);
```

- Block size: **128–512 is the sweet spot; 256 is a fine default.** Must be ≤ 1024, should
  be a multiple of 32 (whole warps).
- `(n + threads - 1) / threads` is integer ceiling division: enough blocks to cover all n.
- Kernel launches are **asynchronous** — the CPU continues immediately. `cudaMemcpy` back
  to host implicitly waits; otherwise use `cudaDeviceSynchronize()`.

## 2.4 Error checking — do this from day one

CUDA errors are *silent by default*. A kernel that crashes just… produces garbage. Wrap
every call:

```cpp
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err), __FILE__, __LINE__);          \
            exit(1);                                                       \
        }                                                                  \
    } while (0)
```

And after a kernel launch: `CUDA_CHECK(cudaGetLastError());`
All course code from here on uses this macro. Copy it into everything you write.

> This is layer 1 of a real debugging toolkit. The full guide — kernel `printf`,
> `compute-sanitizer` (finds out-of-bounds accesses and race conditions with exact line
> numbers), `cuda-gdb`, and the 10 classic CUDA bugs — is in
> [DEBUGGING.md](../DEBUGGING.md). Read it after this module, then test yourself on the
> [bug-hunt lab](../debugging-lab/README.md).

## 2.5 Timing with CUDA events

CPU timers lie about async GPU work. Use events (GPU-side timestamps):

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start); cudaEventCreate(&stop);
cudaEventRecord(start);
add<<<blocks, threads>>>(d_a, d_b, d_c, n);
cudaEventRecord(stop);
cudaEventSynchronize(stop);
float ms; cudaEventElapsedTime(&ms, start, stop);
```

Always do one **warm-up launch** before timing (first launch pays one-time setup costs).

## 2.6 Grid-stride loops — the professional pattern

What if n = 1 billion but you want a fixed, modest grid? Each thread handles *several*
elements, striding by the total thread count:

```cpp
__global__ void add(float* a, float* b, float* c, int n) {
    int stride = gridDim.x * blockDim.x;               // total threads in the grid
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        c[i] = a[i] + b[i];
    }
}
```

Benefits: works for any n with any launch size, amortizes thread-start cost, and neighboring
threads still touch neighboring memory (coalescing-friendly — Module 3). PyTorch's
elementwise kernels use exactly this.

## 2.7 Run the code

| File | What it teaches |
|------|-----------------|
| [`code/01_hello_kernel.cu`](code/01_hello_kernel.cu) | Launch syntax, threadIdx/blockIdx, async nature |
| [`code/02_vector_add.cu`](code/02_vector_add.cu) | The full 5-step dance + error checking + CPU-vs-GPU verification |
| [`code/03_grid_stride.cu`](code/03_grid_stride.cu) | Grid-stride loop + event timing + effective bandwidth math |
| [`code/04_saxpy_exercise.cu`](code/04_saxpy_exercise.cu) | **You fill in the TODOs** (solution in `code/solutions/`) |

```
!nvcc -arch=sm_75 02_vector_add.cu -o va && ./va
```

## Exercises

1. **SAXPY** (`y = a*x + y`, the "hello world" of HPC): complete
   [`code/04_saxpy_exercise.cu`](code/04_saxpy_exercise.cu). Verify max error is 0.
2. In `02_vector_add.cu`, delete the `if (i < n)` guard and set n = 1000. Run it.
   Then run with `compute-sanitizer ./va` and read the out-of-bounds report. Put the guard back.
3. Change block size in `03_grid_stride.cu` to 32, 128, 256, 1024 and record the timing.
   Which wins on your GPU? (Keep your notes — Module 5 explains the pattern you see.)
4. Write a kernel that computes `c[i] = a[i] * b[i]` for a 10M-element array without
   looking at the module. If you can, the indexing formula is yours forever.

## You're ready to move on when…

- [ ] You can write vector-add from a blank file: 5 steps, guard, ceiling division, error macro
- [ ] You can explain why threads 1000–1023 exist at all when n = 1000
- [ ] You can time a kernel with events and state its effective GB/s

**Next → [Module 3: GPU Memory — Where Speed Lives](../module-03-memory/README.md)**
