# Module 8 — Capstone Projects

> **Goal:** prove to yourself (and to interviewers) that you can build real GPU code for
> AI. Five projects, each validated against PyTorch. **Start by running Project C** (it's
> complete — it shows you the destination), then build Project A yourself; Project B is
> the flagship; Project D brings NLP (a GPT trained on your kernels); Project E scales the
> ideas to modern **LLM training** — Llama-style architecture plus a fused optimizer.
> Ship them to a GitHub repo — this *is* a portfolio.

---

## Project C — Train a real AI model where every layer op is your kernel (complete, run it first)

[`code/mnist_from_scratch.py`](code/mnist_from_scratch.py) is a **fully working** example:
a 784→256→10 MLP that classifies MNIST digits to ~97% accuracy, where **all** the layer
math — Linear forward *and* backward, ReLU, fused softmax + cross-entropy loss — runs
through custom CUDA kernels. PyTorch contributes only autograd bookkeeping, Adam, and
data loading.

Why it exists, and why it's given to you complete:

- It's the **assembled puzzle**: Module 4's matmuls and reductions, Module 6's fusion and
  max-subtraction trick, Module 7's `autograd.Function` pattern — all in one file, in
  their natural habitat, training a real model on real data.
- It demonstrates the professional workflow in miniature: **verify every kernel against
  PyTorch before training** (the `verify()` function runs first, always).
- Its kernels are deliberately the *naive* versions. That's your opening: the challenges
  at the bottom of the file have you swap in your tiled Project A kernels, fuse ReLU into
  the Linear epilogue, and rewrite the bias-gradient reduction — each with a measurable
  speedup on a real training loop.

```
python mnist_from_scratch.py     # compiles kernels (~1 min), verifies, trains 3 epochs
```

Read it top to bottom before starting Project A — every TODO in the starter has a naive
working counterpart here to reason from (resist copy-paste; the tiled version is the point).

---

## Project A — A Linear layer, forward AND backward, from scratch

Build `y = x @ W^T + b` (PyTorch's `nn.Linear`) entirely with your own CUDA kernels and
wire it into autograd. You have every piece already:

| Piece | Where you built it |
|-------|--------------------|
| Tiled matmul | Module 4 |
| Bias add (fused into the matmul epilogue!) | Module 6 |
| Reductions (for the bias gradient) | Module 4 |
| PyTorch extension + `autograd.Function` | Module 7 |

### The math you need (derived in comments in the starter)

Given upstream gradient `dY` (shape M×N), for `Y = X Wᵀ + b`:

```
dX = dY @ W          (M×N @ N×K → M×K)     another matmul!
dW = dYᵀ @ X         (N×M @ M×K → N×K)     another matmul!
db = column-sum(dY)  (N)                    a reduction!
```

**The entire backward pass of deep learning is matmuls and reductions.** That's why
Modules 4 and 6 were the curriculum.

### Steps

1. Start from [`code/linear_layer_starter.py`](code/linear_layer_starter.py) — the
   extension scaffolding and `autograd.Function` are wired; the three kernels have TODOs.
2. Validate with [`code/check_linear.py`](code/check_linear.py): forward/backward match
   `nn.Linear` within tolerance, plus timing vs PyTorch.
3. Don't chase cuBLAS speed — target correctness, then ~30–50% of `nn.Linear` throughput
   with your tiled matmul. Write down *why* the gap exists (you know: Module 4/5).

### Acceptance criteria
- [ ] `check_linear.py` prints PASS for forward, dX, dW, db
- [ ] Trains a 2-layer MLP on random data with loss decreasing (script included)
- [ ] A README paragraph: your GFLOPS vs cuBLAS, and the three reasons for the gap

---

## Project B — FlashAttention-lite

Implement attention `O = softmax(QKᵀ/√d) V` for one head **in a single CUDA kernel**,
never materializing the full seq_len × seq_len score matrix in global memory.

### Why this is the flagship
Naive attention writes S = QKᵀ (seq² floats) to DRAM, reads it for softmax, writes P,
reads P for PV. For seq = 4096 that's 67 MB *per head* round-tripping. Your kernel keeps
each tile of S in shared memory/registers, uses **online softmax** (Module 6 exercise 5)
to normalize incrementally, and only ever writes the final O (seq × d). This is exactly
FlashAttention's insight, minus fp16/tensor-cores/pipelining.

### The algorithm per block (one block = one tile of Q rows)

```
load Q_tile (Br x d) into shared/registers
init: O_acc = 0, running max m = -inf, running sum s = 0
for each K/V tile (Bc x d) along seq:
    S_tile = Q_tile @ K_tileᵀ / sqrt(d)          (Br x Bc, in shared memory)
    m_new = max(m, rowmax(S_tile))
    P = exp(S_tile - m_new)
    correction = exp(m - m_new)                   ← rescales past work; online softmax
    s = s * correction + rowsum(P)
    O_acc = O_acc * correction + P @ V_tile
    m = m_new
O = O_acc / s
```

Keep it manageable: d = 64, Br = Bc = 32, fp32, one head. Starter with the loop skeleton:
[`code/flash_attention_lite.cu`](code/flash_attention_lite.cu) (TODOs mark the 4 core steps).
Validate with [`code/check_attention.py`](code/check_attention.py) against
`torch.nn.functional.scaled_dot_product_attention`.

### Acceptance criteria
- [ ] Max abs error < 1e-3 vs PyTorch SDPA for seq ∈ {128, 512, 2048}, d = 64
- [ ] Global memory traffic argument written out: bytes naive vs bytes yours (show the ratio grows with seq)
- [ ] Benchmark table: your kernel vs naive 3-kernel attention (write it too — it's easy) vs SDPA

### Stretch goals (in rough order of learning value)
1. Causal masking (skip tiles entirely above the diagonal — free speedup)
2. Multiple heads via `blockIdx.y` (embarrassingly parallel across heads)
3. fp16 inputs with fp32 accumulation (`__half2`, watch precision)
4. Rewrite in Triton and compare effort-to-performance ratio

---

## Project D — NLP: a character-level GPT trained on your kernels (complete, run after B)

[`code/char_gpt.py`](code/char_gpt.py) trains a **2-layer decoder-only transformer**
(GPT architecture: token+position embeddings → pre-norm blocks with causal self-attention
and GELU MLPs → LM head) on tiny Shakespeare, character by character, then generates text.
Loss drops from ln(65) ≈ 4.17 toward ~1.6 in about five Colab minutes, and the sample
output visibly acquires words, line breaks, and stage-direction structure.

The division of labor is the course's golden rule applied to a full model — *your* kernels
handle every memory-bound op, forward **and** backward; cuBLAS (via `torch.matmul` /
`nn.Linear`) handles the matmuls:

| Your CUDA kernels (fwd + bwd) | New idea it teaches |
|---|---|
| Embedding lookup | backward is a **scatter-add**: repeated tokens collide → `atomicAdd` (Module 4 atomics, now load-bearing) |
| LayerNorm | the full **backward derivation** (two row-mean correction terms — worked in comments) |
| **Causal** softmax | masking by *loop bound* instead of writing −inf: masked work is never done at all |
| GELU (exact erf form) | elementwise bwd from the derivative formula |
| Cross-entropy | reused from Project C — now over a 65-char vocabulary |

Like Project C it's complete and verification-first: `verify()` checks all five ops
(including every gradient) against PyTorch before a single training step. Its challenge
list is where Projects B and D meet: swap the attention core for your
`flash_attention_lite` kernel (with causal masking) and measure tokens/sec, profile the
scaled-up model with `nsys`, and race your kernels against `torch.compile`.

```
python char_gpt.py     # compiles kernels, verifies all 5 ops, trains, generates text
```

## Project E — LLM training: a modern Llama-style mini-LLM (complete, the finale)

Project D's GPT used 2017-era parts. [`code/mini_llm.py`](code/mini_llm.py) is what LLMs
look like **now** — and, just as importantly, what LLM *training* looks like now. An ~8M
parameter, 4-layer model with byte-level tokenization (vocab 256, the substrate real BPE
tokenizers build on), trained on tiny Shakespeare with a genuine pretraining loop in
miniature.

**New architecture kernels** (fwd + bwd, each verified against a PyTorch reference):

| Kernel | What it teaches |
|---|---|
| **RMSNorm** | Llama's LayerNorm replacement — one statistic instead of two; backward has a single correction term (derive it after Project D's LayerNorm and feel the difference) |
| **RoPE** (rotary positions) | pair-rotation indexing; the beautiful part: rotations are orthogonal, so **backward = the same kernel with a negated angle** |
| **Fused SwiGLU** | `silu(gate) * up` in one pass — Module 6 fusion applied to the op inside every modern LLM's MLP |
| **Fused AdamW** | the *optimizer itself* as one kernel: ~10 elementwise ops (moments, bias correction, decoupled weight decay, update) in a single DRAM pass — this is literally what `torch.optim.AdamW(fused=True)` does, and it must match torch's updates to 1e-5, verified over 3 steps |

**Training-systems features** the loop demonstrates: cosine LR schedule with linear
warmup, gradient accumulation (micro-batches summing grads before one optimizer step),
gradient clipping, checkpoint saving, and **tokens/sec + MFU reporting** — the Module 5
roofline mindset applied the way LLM teams actually apply it (`6·N` FLOPs per token vs
hardware peak).

```
python mini_llm.py     # verifies all kernels (incl. AdamW vs torch), trains, generates
```

The challenge list is the bridge from this course to real LLM-infra work: batch the
optimizer into one launch (multi-tensor apply), write the global grad-norm reduction,
upgrade the row kernels to block-per-row + warp shuffle, swap in the Project B flash
kernel at T=1024, and take the first step into bf16 — the door to tensor cores.

## Where to go next

- **CUTLASS** — NVIDIA's template library; study how pros structure matmuls (register
  blocking, double buffering you saw hinted in Module 5)
- **Tensor cores** — `wmma`/`mma` intrinsics; 8–16× matmul throughput on fp16/bf16
- **The FlashAttention paper** (Dao et al., 2022) — you can now read it as a colleague,
  not a spectator
- **Nsight Compute deep dives** — profile your capstone kernels and chase the SOL numbers
- **Programming Massively Parallel Processors** (Kirk & Hwu) — *the* textbook; after this
  course it reads fast
- Contribute a kernel to an OSS project (llama.cpp, vLLM, bitsandbytes have good first issues)

You started this course not knowing what a pointer was. You're finishing it implementing
the algorithm behind the fastest attention implementations in the world. Go put it on
your resume — and mean it.
