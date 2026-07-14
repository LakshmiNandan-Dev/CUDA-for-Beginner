# CUDA Programming for AI — From Zero to GPU Kernels

A hands-on course that takes you from **"What is a GPU?"** to **writing the actual CUDA kernels
that power deep learning** (ReLU, softmax, LayerNorm, matrix multiply, attention) — and plugging
them into PyTorch.

**No GPU required.** Every lesson runs on a free Google Colab GPU.
**No C++ experience required.** Module 0 teaches you the small slice of C++ that CUDA needs.

---

## Who is this for?

- Freshers / students who know *any* programming language (Python is enough)
- ML engineers who use PyTorch but want to understand what happens under `.cuda()`
- Anyone who saw "FlashAttention" or "custom fused kernel" in a paper and wants to build one

## What you'll be able to do by the end

1. Explain how a GPU executes thousands of threads (warps, blocks, SMs, memory hierarchy)
2. Write, compile, debug, and **time** CUDA C++ kernels
3. Optimize kernels: memory coalescing, shared-memory tiling, reductions, streams
4. Implement the core deep-learning ops from scratch: **ReLU, softmax, LayerNorm, matmul, fused ops**
5. Call your kernels from Python via **Numba, CuPy, PyTorch C++ extensions, and Triton**
6. Build a capstone: a mini neural-network layer with forward **and backward** passes,
   validated against PyTorch — plus a simplified FlashAttention kernel

---

## Course map (≈ 8 weeks at 4–6 hrs/week, or 2 intense weeks)

| # | Module | You learn | You build |
|---|--------|-----------|-----------|
| 0 | [Setup & Just-Enough C++](module-00-setup/README.md) | Get a free GPU, compile CUDA on Colab, C++ pointers/arrays crash course | Your first compiled GPU program |
| 1 | [How GPUs Think](module-01-gpu-architecture/README.md) | SIMT, warps, SMs, memory hierarchy, why GPUs beat CPUs at AI | A device-inspector + warp lockstep demo |
| 2 | [Your First Kernels](module-02-first-kernels/README.md) | Threads/blocks/grids, kernel launches, indexing, error checking, timing | Vector add, SAXPY, grid-stride loops |
| 3 | [GPU Memory — Where Speed Lives](module-03-memory/README.md) | Global vs shared vs registers, coalescing, unified memory | Coalescing benchmark, tiled matrix transpose |
| 4 | [Parallel Patterns](module-04-parallel-patterns/README.md) | Reductions, tiled matrix multiply — *the* AI kernel | Sum reduction (3 ways), matmul naive → tiled (~10× speedup) |
| 5 | [Making It Fast](module-05-performance/README.md) | Memory-bound vs compute-bound, occupancy, profiling, streams | Overlapped copy/compute pipeline |
| 6 | [CUDA for Deep Learning](module-06-deep-learning-kernels/README.md) | How PyTorch dispatches to kernels; kernel fusion; attention | ReLU, softmax, LayerNorm, fused bias+ReLU |
| 7 | [The Python Bridge](module-07-python-bridge/README.md) | Numba, CuPy, PyTorch extensions, Triton | Custom CUDA op inside a PyTorch model |
| 8 | [Capstone Projects](module-08-capstone/README.md) | Put it all together | MNIST model on your kernels; Linear layer fwd+bwd vs PyTorch; FlashAttention-lite; a character-level GPT (NLP); a Llama-style mini-LLM with RMSNorm/RoPE/SwiGLU + fused AdamW |

Plus:
- [GLOSSARY.md](GLOSSARY.md) — every scary word defined in one line
- [DEBUGGING.md](DEBUGGING.md) — the debugging survival guide: error checking, kernel
  `printf`, compute-sanitizer, cuda-gdb, and a catalog of the 10 classic CUDA bugs
  (symptom → cause → fix). Read it after Module 2.
- [debugging-lab/](debugging-lab/README.md) — a bug-hunt exercise: one program, five
  planted bugs, find them with the tools (solutions included)

---

## How to run the code (pick one)

### Option A — Google Colab (recommended, free, works from any laptop incl. Mac)
1. Go to <https://colab.research.google.com> → New Notebook
2. `Runtime → Change runtime type → T4 GPU` → Save
3. Verify: run `!nvidia-smi` in a cell — you should see a Tesla T4
4. Compile & run any `.cu` file from this course in two cells:

```python
%%writefile vector_add.cu
// paste the .cu file contents here
```

```python
!nvcc -arch=sm_75 vector_add.cu -o vector_add && ./vector_add
```

> `sm_75` is the T4's architecture. If Colab gives you an L4 use `sm_89`, for an A100 use `sm_80`.
> Or just use `-arch=native` and nvcc will detect it.

### Option B — Kaggle Notebooks
Free T4/P100 GPUs, same `%%writefile` + `!nvcc` workflow. 30 hrs/week quota.

### Option C — Your own NVIDIA GPU (Linux/Windows)
Install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads), then:
```bash
nvcc -arch=native path/to/file.cu -o prog && ./prog
```

> **Mac users:** Apple Silicon has no NVIDIA GPU, so CUDA cannot run locally — use Colab.
> (Apple's equivalent is Metal; the *concepts* in this course transfer.)

---

## How to study each module

1. **Read** the module `README.md` top to bottom (~30–45 min)
2. **Run** every file in `code/` — don't just read code, execute it
3. **Break** something on purpose (wrong index, too few threads) and observe the failure
4. **Do the exercises** before peeking at `code/solutions/`
5. Check yourself against the **"You're ready to move on when…"** list at the end

## Prerequisites

- Comfortable with variables, loops, functions, arrays in any language
- High-school math (the capstone uses matrix multiplication — reviewed when needed)
- That's it. Pointers, memory, and C++ syntax are taught in Module 0.

---

*Course generated as a self-study curriculum. Start here → [Module 0](module-00-setup/README.md)*
