# Module 7 — CuPy: NumPy on the GPU, plus RawKernel = run REAL CUDA C++ from Python.
# The fastest iteration loop for kernel development. Colab: cupy is preinstalled.
import cupy as cp
import numpy as np

# ---- Part 1: CuPy as drop-in NumPy (every op below runs on the GPU) ----
x = cp.random.randn(4096, 4096, dtype=cp.float32)
y = cp.maximum(x @ x.T, 0)              # matmul (cuBLAS!) + ReLU, on device
print("CuPy as NumPy:", y.shape, "mean =", float(y.mean()))

# ---- Part 2: RawKernel — your Module 6 fused bias+ReLU, verbatim CUDA C++ ----
fused_src = r"""
extern "C" __global__
void fused_bias_relu(const float* x, const float* bias, float* y,
                     int rows, int cols) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long n = (long)rows * cols;
    if (i < n) {
        y[i] = fmaxf(x[i] + bias[i % cols], 0.0f);
    }
}
"""
fused_bias_relu = cp.RawKernel(fused_src, "fused_bias_relu")

rows, cols = 8192, 4096
x = cp.random.randn(rows, cols, dtype=cp.float32)
bias = cp.random.randn(cols, dtype=cp.float32)
out = cp.empty_like(x)

threads = 256
blocks = (rows * cols + threads - 1) // threads
fused_bias_relu((blocks,), (threads,), (x, bias, out, rows, cols))

# Verify against CuPy's own (unfused) ops.
ref = cp.maximum(x + bias, 0)
assert cp.allclose(out, ref), "FAIL"
print("raw fused kernel matches CuPy reference: PASS")

# ---- Part 3: benchmark fused kernel vs unfused CuPy ops ----
from cupyx.profiler import benchmark
print(benchmark(lambda: fused_bias_relu((blocks,), (threads,), (x, bias, out, rows, cols)),
                n_repeat=50))
print(benchmark(lambda: cp.maximum(x + bias, 0), n_repeat=50))
print("The fused kernel should win — same reason as Module 6: less DRAM traffic.")
