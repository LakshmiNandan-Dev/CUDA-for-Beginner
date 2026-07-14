# Module 6 — CUDA for Deep Learning: The Real Kernels

> **Goal:** implement the actual operations inside a transformer — ReLU, softmax,
> LayerNorm, and a fused op — and understand *kernel fusion*, the idea behind
> FlashAttention and most modern DL speedups. Everything here reuses Modules 2–4.

---

## 6.1 Where kernels live in the AI stack

```
your model.py
  └── PyTorch (Python)          torch.softmax(x, dim=-1)
      └── ATen dispatcher (C++)  picks the CUDA implementation
          └── CUDA kernel        softmax_warp_forward<<<...>>>  ← WHAT YOU WRITE TODAY
              └── GPU hardware
```

When people say "I wrote a custom op," they mean they replaced the bottom layer and taught
PyTorch to call it (that's Module 7).

## 6.2 ReLU — elementwise ops are Module 2 with a new name

`y = max(x, 0)` — one thread per element, grid-stride, done. See
[`code/01_relu.cu`](code/01_relu.cu). Every elementwise op (add, GELU, sigmoid, dropout,
scale) is this same kernel with a different line 3. Note its arithmetic intensity: 1 FLOP
per 8 bytes → deeply memory-bound → its cost is *entirely* the memory traffic. Hold that
thought until §6.5.

## 6.3 Softmax — a row-wise reduction (Module 4 pays off)

For each row of a (rows × cols) matrix:

```
softmax(x)_i = exp(x_i - max(x)) / Σ_j exp(x_j - max(x))
```

Subtracting the max first is **not optional**: `exp(80.0f)` overflows fp32 to `inf` and
one `inf` poisons the whole row into NaNs. (Congratulations: you now understand a real
class of "my loss went NaN" bugs.)

Kernel design — **one block per row** is natural for AI shapes (attention rows are
seq_len ≤ a few thousand):

```
1. block-reduce MAX over the row      (Module 4's tree/shuffle, with fmaxf)
2. each thread: e_i = exp(x_i - max), block-reduce SUM of e_i
3. each thread: y_i = e_i / sum
```

Three sweeps over the row, all in one kernel, row data ideally visiting global memory
once. See [`code/02_softmax.cu`](code/02_softmax.cu) — it verifies against a CPU
reference and benchmarks GB/s.

## 6.4 LayerNorm — the same song, different statistics

For each row: `y = (x - mean) / sqrt(var + ε) * γ + β`. Same structure as softmax:
block-per-row, two reductions (mean, then variance), then an elementwise transform.
One subtlety in the code: we compute variance as `E[x²] − E[x]²` in a single pass —
faster but numerically dicier; the comments show the two-pass alternative real libraries
choose. See [`code/03_layernorm.cu`](code/03_layernorm.cu), verified against CPU.

## 6.5 Kernel fusion — the most important idea in this module

Consider `y = relu(x + b)` done naively as PyTorch would with two ops:

```
kernel 1 (add):   read x (4B) + read b → write tmp (4B)     8+ bytes traffic/elem
kernel 2 (relu):  read tmp (4B)        → write y  (4B)      8  bytes traffic/elem
```

The intermediate `tmp` makes a **round trip to global memory for no reason**. Fused:

```cpp
y[i] = fmaxf(x[i] + b[col], 0.0f);    // one kernel: read x once, write y once
```

Traffic drops ~2×, and since these ops are memory-bound, **speed rises ~2×**. That's the
whole trick — and it scales: FlashAttention is "fuse the entire attention computation
(two matmuls + softmax) so the seq_len × seq_len score matrix **never touches global
memory at all**." Same idea you just applied, executed brilliantly with tiling (Module 3)
and online softmax (a running max/sum that lets you softmax data you see tile-by-tile).

[`code/04_fused_bias_relu.cu`](code/04_fused_bias_relu.cu) benchmarks unfused vs fused so
you can watch the ~2× appear. In the capstone you'll build a mini FlashAttention.

**Why doesn't PyTorch fuse everything automatically?** Increasingly it does —
`torch.compile` generates fused Triton kernels. But novel ops, exotic patterns, and
maximum performance still need humans. Those humans get paid well.

## 6.6 What we're *not* hand-writing (and why)

Matmul-heavy layers (Linear, attention QKᵀ) → cuBLAS/cuDNN/CUTLASS already win there.
The custom-kernel sweet spot is **memory-bound sequences of ops around the matmuls** —
exactly what you practiced. Rule: *fuse the cheap ops, delegate the matmuls.*

## 6.7 Run the code

```
!nvcc -arch=sm_75 01_relu.cu -o relu && ./relu
!nvcc -arch=sm_75 02_softmax.cu -o sm && ./sm
!nvcc -arch=sm_75 03_layernorm.cu -o ln && ./ln
!nvcc -arch=sm_75 04_fused_bias_relu.cu -o fbr && ./fbr
```

## Exercises

1. Write a **GELU** kernel (tanh approximation:
   `0.5x(1 + tanh(0.797885(x + 0.044715x³)))`). Verify against a CPU loop. It's `01_relu.cu`
   with a fancier line.
2. Extend the fused kernel to `y = relu(x + b) * scale` — three ops fused. Measure traffic
   saved vs three separate kernels.
3. In softmax, remove the max-subtraction and feed inputs drawn from `N(0, 30)`. Watch the
   NaNs. Reinstate it. *(This is the bug you'll now recognize in the wild.)*
4. **Softmax backward** (prep for capstone): given upstream grad `g` and output `y`,
   the input grad is `y * (g - Σ_j g_j y_j)` — one dot-product reduction per row plus an
   elementwise op. Implement and verify against finite differences.
5. **Stretch — online softmax** (the FlashAttention ingredient): compute softmax in ONE
   pass using a running max `m` and running sum `s`, where seeing a new element `x` does:
   `m' = max(m, x); s' = s * exp(m - m') + exp(x - m')`. Verify it matches 3-pass softmax.

## You're ready to move on when…

- [ ] You can write an elementwise kernel for any formula in under 5 minutes
- [ ] You can explain why softmax subtracts the max, to a fresher, in 2 sentences
- [ ] You can compute the bytes saved by fusing k memory-bound ops and predict the speedup
- [ ] "FlashAttention avoids materializing the attention matrix" is a sentence you can unpack

**Next → [Module 7: The Python Bridge](../module-07-python-bridge/README.md)**
