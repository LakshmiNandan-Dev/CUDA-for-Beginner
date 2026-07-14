# Module 7 — Numba: CUDA concepts with zero C++. Everything from Modules 1-4 transfers.
# Colab: numba is preinstalled. Just run this file/cell (with a GPU runtime).
import numpy as np
from numba import cuda
import math, time

# ---- The same vector-add kernel you wrote in Module 2, in Python syntax ----
@cuda.jit
def vector_add(a, b, c):
    i = cuda.grid(1)                # blockIdx.x * blockDim.x + threadIdx.x
    if i < c.size:                  # the guard, as always
        c[i] = a[i] + b[i]

# ---- Shared-memory tree reduction — Module 4 v2, recognizably identical ----
THREADS = 256

@cuda.jit
def block_sum(a, partials):
    s = cuda.shared.array(THREADS, dtype=np.float32)   # __shared__ float s[256]
    tid = cuda.threadIdx.x
    i = cuda.grid(1)

    s[tid] = a[i] if i < a.size else 0.0
    cuda.syncthreads()                                  # __syncthreads()

    offset = THREADS // 2
    while offset > 0:
        if tid < offset:
            s[tid] += s[tid + offset]
        cuda.syncthreads()
        offset //= 2

    if tid == 0:
        partials[cuda.blockIdx.x] = s[0]                # one partial per block

def main():
    n = 1 << 24
    a = np.random.rand(n).astype(np.float32)
    b = np.random.rand(n).astype(np.float32)

    # Explicit transfers, same 5-step dance as Module 2 (Numba can also auto-copy,
    # but being explicit shows you where the PCIe traffic is).
    d_a = cuda.to_device(a)
    d_b = cuda.to_device(b)
    d_c = cuda.device_array_like(a)

    threads = 256
    blocks = (n + threads - 1) // threads

    vector_add[blocks, threads](d_a, d_b, d_c)          # <<<blocks, threads>>>
    cuda.synchronize()

    c = d_c.copy_to_host()
    assert np.allclose(c, a + b), "vector add FAILED"
    print(f"vector add PASS on {n:,} elements")

    # Reduction: kernel produces per-block partials; finish tiny remainder on CPU.
    d_part = cuda.device_array(blocks, dtype=np.float32)
    block_sum[blocks, threads](d_a, d_part)
    total = d_part.copy_to_host().sum()
    print(f"reduction: GPU {total:.1f} vs NumPy {a.sum():.1f} "
          f"({'PASS' if abs(total - a.sum()) / a.sum() < 1e-4 else 'FAIL'})")

    # Timing note: first call includes JIT compilation — always warm up first.
    start = time.perf_counter()
    for _ in range(20):
        vector_add[blocks, threads](d_a, d_b, d_c)
    cuda.synchronize()
    ms = (time.perf_counter() - start) / 20 * 1000
    print(f"vector add: {ms:.3f} ms  (~{3 * a.nbytes / (ms/1000) / 1e9:.0f} GB/s)")

if __name__ == "__main__":
    main()
