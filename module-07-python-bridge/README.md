# Module 7 — The Python Bridge: Numba, CuPy, PyTorch Extensions, Triton

> **Goal:** AI lives in Python. Learn the four ways to get GPU kernels into Python code,
> when to use each, and — the career skill — how to put **your own CUDA kernel inside a
> PyTorch model** with autograd support.

All files in this module are Python. On Colab, just paste each into a cell and run
(the needed libraries are preinstalled or one `pip install` away).

---

## 7.1 The landscape

| Tool | You write | Best for | Ceiling |
|------|-----------|----------|---------|
| **Numba** | Python functions with `@cuda.jit` | learning, quick experiments, custom sim loops | medium perf; no tensor cores |
| **CuPy** | NumPy-style code + optional raw CUDA strings | drop-in NumPy replacement; testing real CUDA snippets fast | high (raw kernels are real CUDA) |
| **PyTorch C++/CUDA extension** | real CUDA C++ compiled & bound | production custom ops in models | full CUDA power |
| **Triton** | Python DSL, tile-based | fused DL kernels; what `torch.compile` emits | ~cuBLAS-level for many ops |

Strategy most pros use: **prototype the idea in Numba/CuPy → productionize as a PyTorch
extension or Triton kernel.**

## 7.2 Numba — CUDA concepts, zero C++

```python
from numba import cuda

@cuda.jit
def add(a, b, c):
    i = cuda.grid(1)            # = blockIdx.x * blockDim.x + threadIdx.x
    if i < c.size:
        c[i] = a[i] + b[i]

add[blocks, threads](d_a, d_b, d_c)   # same launch semantics as <<< >>>
```

Everything you learned transfers 1:1 — grids, blocks, shared memory
(`cuda.shared.array`), `cuda.syncthreads()`. Run
[`code/01_numba_vector_add.py`](code/01_numba_vector_add.py).

## 7.3 CuPy — NumPy on the GPU + raw kernels

`import cupy as cp` and your NumPy code runs on the GPU. The killer feature for *this
course*: `cp.RawKernel` compiles a **string of genuine CUDA C++** at runtime — the fastest
way to iterate on real kernels without nvcc ceremony. Run
[`code/02_cupy_raw_kernel.py`](code/02_cupy_raw_kernel.py) — it runs your Module 6 fused
bias+ReLU kernel from Python and benchmarks it against CuPy's own ops.

## 7.4 PyTorch C++/CUDA extensions — the production path

`torch.utils.cpp_extension.load_inline` compiles CUDA source at runtime and binds it as a
Python module. The three layers:

```
CUDA kernel (__global__)  →  C++ wrapper taking torch::Tensor  →  Python binding
```

Key facts you must know (all demonstrated in
[`code/03_torch_extension.py`](code/03_torch_extension.py)):

- `tensor.data_ptr<float>()` gives your kernel the raw device pointer — a `torch.Tensor`
  is exactly the `d_` pointer you've been `cudaMalloc`ing, plus metadata.
- Check `tensor.is_contiguous()` — strided views would break your indexing.
- Launch on PyTorch's current stream; don't `cudaDeviceSynchronize` (kills async perf).
- To join **autograd**, wrap forward+backward in a `torch.autograd.Function` — the demo
  does this for ReLU and verifies with `torch.autograd.gradcheck`.

This file is the bridge to the capstone: after it, "custom op in a real model" is a
pattern you own.

## 7.5 Triton — kernels without C++

Triton programs one **block of data** at a time (not one thread): you load a tile, compute
on it as a vector, store it. The compiler handles coalescing, shared memory, and
scheduling. [`code/04_triton_softmax.py`](code/04_triton_softmax.py) implements row-wise
softmax in ~20 lines that competes with `torch.softmax`, and it maps each Triton concept
back to the CUDA concept you already know:

| Triton | Your CUDA equivalent |
|--------|---------------------|
| `tl.program_id(0)` | `blockIdx.x` |
| `tl.arange(0, BLOCK)` | `threadIdx.x` across the block |
| `tl.load(ptr + offs, mask=...)` | coalesced load + boundary guard |
| `tl.max(x) / tl.sum(x)` | your block reduction — done for you |

Why learn CUDA first, then? Because when Triton is slow or can't express something,
only the CUDA mental model tells you why and what to do.

## 7.6 Which tool when (decision rule)

- Exploring an algorithm? **Numba/CuPy.**
- Fusing memory-bound DL ops? **Triton** (or let `torch.compile` try first!).
- Need warp-level control, tensor-core intrinsics, cutting-edge perf? **CUDA C++ extension.**
- An op PyTorch already has? **Use PyTorch's.** Custom kernels are for gaps, not pride.

## Exercises

1. Port your Module 6 GELU kernel to Numba. Compare its time to `torch.nn.functional.gelu`.
2. In the CuPy file, swap in your softmax kernel from Module 6 (as a raw kernel string) and
   validate against `cp.softmax`... which doesn't exist — write the reference with CuPy ops.
3. Extend the PyTorch extension demo to fused bias+ReLU with a correct backward
   (grad flows only where the pre-activation was > 0; the bias grad is a column sum).
   Verify with `gradcheck` in float64.
4. Modify the Triton softmax into **log-softmax** and verify against
   `torch.log_softmax`. What changed numerically?

## You're ready to move on when…

- [ ] You can explain what a `torch.Tensor` is at the pointer level
- [ ] You can wire forward+backward into `torch.autograd.Function`
- [ ] You can choose Numba vs Triton vs CUDA extension for a given task and defend it

**Next → [Module 8: Capstone Projects](../module-08-capstone/README.md)**
