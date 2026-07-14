# Capstone D — NLP: train a character-level GPT with YOUR CUDA kernels.
#
# A 2-layer decoder-only transformer that learns to write Shakespeare-ish text,
# character by character. The division of labor follows the course's golden rule
# ("fuse the cheap ops, delegate the matmuls" — Module 6 §6.6):
#
#   YOUR CUDA kernels (fwd AND bwd)      | delegated to cuBLAS via torch.matmul
#   -------------------------------------+------------------------------------
#   embedding lookup (+ atomic scatter   | QKV / output projections
#     -add gradient — Module 4 atomics!) | attention score & value matmuls
#   LayerNorm (backward derived below)   | MLP linear layers
#   CAUSAL softmax (masked, stable)      |
#   GELU                                 |
#   cross-entropy loss                   |
#
# Complete and runnable on Colab (GPU runtime). ~5 min of training gives
# recognizably Shakespeare-shaped text. Challenges at the bottom.
import math
import os
import urllib.request
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# ============================================================================
# 1. CUDA kernels — the NLP-specific ops the course built toward.
# ============================================================================
cuda_src = r"""
#include <torch/extension.h>
#include <cstdint>

// ---------------- Embedding: out[r] = W[ids[r]] ----------------
// A gather. Coalesced: consecutive threads copy consecutive floats of a row.
__global__ void embedding_fwd(const int64_t* ids, const float* W, float* out,
                              long rows, int C) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * C) {
        long r = i / C;
        int c = i % C;
        out[i] = W[ids[r] * C + c];
    }
}

// Backward is a SCATTER-add: many rows may share one token id ('e' appears
// thousands of times), so plain writes would race — atomicAdd (Module 4) is
// exactly the tool for scattered collisions like this.
__global__ void embedding_bwd(const int64_t* ids, const float* dOut, float* dW,
                              long rows, int C) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * C) {
        long r = i / C;
        int c = i % C;
        atomicAdd(&dW[ids[r] * C + c], dOut[i]);
    }
}

// ---------------- LayerNorm ----------------
// Rows are plentiful here (batch*seq = thousands) and C is small (128), so
// one THREAD per row is simple and fast enough. Compare with Module 6's
// block-per-row version, which wins when C is large (e.g. 4096).
__global__ void layernorm_fwd(const float* x, const float* gamma, const float* beta,
                              float* y, float* meanOut, float* invStdOut,
                              long rows, int C, float eps) {
    long r = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* xr = x + r * C;
        float mean = 0.0f;
        for (int c = 0; c < C; c++) mean += xr[c];
        mean /= C;
        float var = 0.0f;
        for (int c = 0; c < C; c++) { float d = xr[c] - mean; var += d * d; }
        float invStd = rsqrtf(var / C + eps);
        meanOut[r] = mean; invStdOut[r] = invStd;        // saved for backward
        for (int c = 0; c < C; c++)
            y[r * C + c] = (xr[c] - mean) * invStd * gamma[c] + beta[c];
    }
}

// Backward, with xhat = (x - mean) * invStd and g = dY * gamma:
//   dx = invStd * (g - mean_c(g) - xhat * mean_c(g * xhat))
// (Derivation: mean/var both depend on every x in the row, hence the two
// row-mean correction terms. Work it out once on paper — it's a rite of passage.)
__global__ void layernorm_bwd_dx(const float* dY, const float* x, const float* gamma,
                                 const float* mean, const float* invStd,
                                 float* dx, long rows, int C) {
    long r = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* xr = x + r * C;
        const float* dyr = dY + r * C;
        float gMean = 0.0f, gxMean = 0.0f;
        for (int c = 0; c < C; c++) {
            float xhat = (xr[c] - mean[r]) * invStd[r];
            float g = dyr[c] * gamma[c];
            gMean += g;
            gxMean += g * xhat;
        }
        gMean /= C; gxMean /= C;
        for (int c = 0; c < C; c++) {
            float xhat = (xr[c] - mean[r]) * invStd[r];
            float g = dyr[c] * gamma[c];
            dx[r * C + c] = (g - gMean - xhat * gxMean) * invStd[r];
        }
    }
}

// dgamma[c] = sum_r dY[r][c] * xhat[r][c],  dbeta[c] = sum_r dY[r][c]
// One thread per column, looping rows — no atomics needed (same trick as
// linear_bwd_db in Project C). Challenge #2 below: make it a tree reduction.
__global__ void layernorm_bwd_dgb(const float* dY, const float* x,
                                  const float* mean, const float* invStd,
                                  float* dgamma, float* dbeta, long rows, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < C) {
        float dg = 0.0f, db = 0.0f;
        for (long r = 0; r < rows; r++) {
            float xhat = (x[r * C + c] - mean[r]) * invStd[r];
            dg += dY[r * C + c] * xhat;
            db += dY[r * C + c];
        }
        dgamma[c] = dg; dbeta[c] = db;
    }
}

// ---------------- CAUSAL softmax (the attention op) ----------------
// scores: (B*H*T, T) rows; row r is query position q = r % T and may only
// attend to keys 0..q. Instead of writing -inf into a mask (extra traffic),
// the mask IS the loop bound — masked work is simply never done. Max-
// subtraction for stability, as always (Module 6 §6.3).
__global__ void causal_softmax_fwd(const float* s, float* p, long rows, int T) {
    long r = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        int q = r % T;
        const float* sr = s + r * T;
        float* pr = p + r * T;
        float m = sr[0];
        for (int c = 1; c <= q; c++) m = fmaxf(m, sr[c]);
        float sum = 0.0f;
        for (int c = 0; c <= q; c++) sum += expf(sr[c] - m);
        for (int c = 0; c <= q; c++) pr[c] = expf(sr[c] - m) / sum;
        for (int c = q + 1; c < T; c++) pr[c] = 0.0f;    // future = zero attention
    }
}

// Softmax backward (Module 6, ex. 4): ds = p * (g - sum_c g_c * p_c).
// Masked columns have p = 0, so their gradient is automatically 0.
__global__ void causal_softmax_bwd(const float* g, const float* p, float* ds,
                                   long rows, int T) {
    long r = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* gr = g + r * T;
        const float* pr = p + r * T;
        float dot = 0.0f;
        for (int c = 0; c < T; c++) dot += gr[c] * pr[c];
        for (int c = 0; c < T; c++) ds[r * T + c] = pr[c] * (gr[c] - dot);
    }
}

// ---------------- GELU (exact erf form, matching torch's default) ----------------
__global__ void gelu_fwd(const float* x, float* y, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678f));
}
__global__ void gelu_bwd(const float* g, const float* x, float* dx, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float cdf = 0.5f * (1.0f + erff(x[i] * 0.70710678f));
        float pdf = 0.39894228f * expf(-0.5f * x[i] * x[i]);   // 1/sqrt(2*pi)
        dx[i] = g[i] * (cdf + x[i] * pdf);
    }
}

// ---------------- Cross-entropy (same as Project C; vocab is small) ----------------
__global__ void ce_fwd(const float* logits, const int64_t* target,
                       float* loss, long rows, int V) {
    long r = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* x = logits + r * V;
        float m = x[0];
        for (int c = 1; c < V; c++) m = fmaxf(m, x[c]);
        float s = 0.0f;
        for (int c = 0; c < V; c++) s += expf(x[c] - m);
        loss[r] = -(x[target[r]] - m - logf(s));
    }
}
__global__ void ce_bwd(const float* logits, const int64_t* target, const float* g,
                       float* dx, long rows, int V) {
    long r = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* x = logits + r * V;
        float m = x[0];
        for (int c = 1; c < V; c++) m = fmaxf(m, x[c]);
        float s = 0.0f;
        for (int c = 0; c < V; c++) s += expf(x[c] - m);
        for (int c = 0; c < V; c++) {
            float p = expf(x[c] - m) / s;
            dx[r * V + c] = g[r] * (p - (c == target[r] ? 1.0f : 0.0f));
        }
    }
}

// ---------------- C++ wrappers ----------------
static long grid1d(long n) { return (n + 255) / 256; }

torch::Tensor emb_forward(torch::Tensor ids, torch::Tensor W) {
    long rows = ids.numel(); int C = W.size(1);
    auto out = torch::empty({rows, (long)C}, W.options());
    embedding_fwd<<<grid1d(rows * C), 256>>>(ids.data_ptr<int64_t>(),
        W.data_ptr<float>(), out.data_ptr<float>(), rows, C);
    return out;
}
torch::Tensor emb_backward(torch::Tensor ids, torch::Tensor dOut, long V) {
    long rows = ids.numel(); int C = dOut.size(-1);
    auto dW = torch::zeros({V, (long)C}, dOut.options());
    embedding_bwd<<<grid1d(rows * C), 256>>>(ids.data_ptr<int64_t>(),
        dOut.contiguous().data_ptr<float>(), dW.data_ptr<float>(), rows, C);
    return dW;
}

std::vector<torch::Tensor> ln_forward(torch::Tensor x, torch::Tensor gamma,
                                      torch::Tensor beta, double eps) {
    long rows = x.numel() / x.size(-1); int C = x.size(-1);
    auto y = torch::empty_like(x);
    auto mean = torch::empty({rows}, x.options());
    auto invStd = torch::empty({rows}, x.options());
    layernorm_fwd<<<grid1d(rows), 256>>>(x.data_ptr<float>(), gamma.data_ptr<float>(),
        beta.data_ptr<float>(), y.data_ptr<float>(), mean.data_ptr<float>(),
        invStd.data_ptr<float>(), rows, C, (float)eps);
    return {y, mean, invStd};
}
std::vector<torch::Tensor> ln_backward(torch::Tensor dY, torch::Tensor x,
                                       torch::Tensor gamma, torch::Tensor mean,
                                       torch::Tensor invStd) {
    long rows = x.numel() / x.size(-1); int C = x.size(-1);
    auto dx = torch::empty_like(x);
    auto dgamma = torch::empty({(long)C}, x.options());
    auto dbeta = torch::empty({(long)C}, x.options());
    dY = dY.contiguous();
    layernorm_bwd_dx<<<grid1d(rows), 256>>>(dY.data_ptr<float>(), x.data_ptr<float>(),
        gamma.data_ptr<float>(), mean.data_ptr<float>(), invStd.data_ptr<float>(),
        dx.data_ptr<float>(), rows, C);
    layernorm_bwd_dgb<<<grid1d(C), 256>>>(dY.data_ptr<float>(), x.data_ptr<float>(),
        mean.data_ptr<float>(), invStd.data_ptr<float>(),
        dgamma.data_ptr<float>(), dbeta.data_ptr<float>(), rows, C);
    return {dx, dgamma, dbeta};
}

torch::Tensor csm_forward(torch::Tensor s, int T) {
    long rows = s.numel() / T;
    auto p = torch::empty_like(s);
    causal_softmax_fwd<<<grid1d(rows), 256>>>(s.contiguous().data_ptr<float>(),
        p.data_ptr<float>(), rows, T);
    return p;
}
torch::Tensor csm_backward(torch::Tensor g, torch::Tensor p, int T) {
    long rows = p.numel() / T;
    auto ds = torch::empty_like(p);
    causal_softmax_bwd<<<grid1d(rows), 256>>>(g.contiguous().data_ptr<float>(),
        p.data_ptr<float>(), ds.data_ptr<float>(), rows, T);
    return ds;
}

torch::Tensor gelu_forward(torch::Tensor x) {
    auto y = torch::empty_like(x);
    long n = x.numel();
    gelu_fwd<<<grid1d(n), 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    return y;
}
torch::Tensor gelu_backward(torch::Tensor g, torch::Tensor x) {
    auto dx = torch::empty_like(x);
    long n = x.numel();
    gelu_bwd<<<grid1d(n), 256>>>(g.contiguous().data_ptr<float>(),
        x.data_ptr<float>(), dx.data_ptr<float>(), n);
    return dx;
}

torch::Tensor ce_forward(torch::Tensor logits, torch::Tensor target) {
    long rows = logits.size(0); int V = logits.size(1);
    auto loss = torch::empty({rows}, logits.options());
    ce_fwd<<<grid1d(rows), 256>>>(logits.data_ptr<float>(),
        target.data_ptr<int64_t>(), loss.data_ptr<float>(), rows, V);
    return loss;
}
torch::Tensor ce_backward(torch::Tensor logits, torch::Tensor target, torch::Tensor g) {
    long rows = logits.size(0); int V = logits.size(1);
    auto dx = torch::empty_like(logits);
    ce_bwd<<<grid1d(rows), 256>>>(logits.data_ptr<float>(),
        target.data_ptr<int64_t>(), g.contiguous().data_ptr<float>(),
        dx.data_ptr<float>(), rows, V);
    return dx;
}
"""

cpp_src = """
torch::Tensor emb_forward(torch::Tensor ids, torch::Tensor W);
torch::Tensor emb_backward(torch::Tensor ids, torch::Tensor dOut, long V);
std::vector<torch::Tensor> ln_forward(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, double eps);
std::vector<torch::Tensor> ln_backward(torch::Tensor dY, torch::Tensor x, torch::Tensor gamma, torch::Tensor mean, torch::Tensor invStd);
torch::Tensor csm_forward(torch::Tensor s, int T);
torch::Tensor csm_backward(torch::Tensor g, torch::Tensor p, int T);
torch::Tensor gelu_forward(torch::Tensor x);
torch::Tensor gelu_backward(torch::Tensor g, torch::Tensor x);
torch::Tensor ce_forward(torch::Tensor logits, torch::Tensor target);
torch::Tensor ce_backward(torch::Tensor logits, torch::Tensor target, torch::Tensor g);
"""

print("Compiling NLP kernels (first run ~1-2 min, cached after)...")
ext = load_inline(name="char_gpt_kernels", cpp_sources=cpp_src, cuda_sources=cuda_src,
                  functions=["emb_forward", "emb_backward", "ln_forward", "ln_backward",
                             "csm_forward", "csm_backward", "gelu_forward",
                             "gelu_backward", "ce_forward", "ce_backward"],
                  verbose=False)

# ============================================================================
# 2. Autograd wiring (the Module 7 pattern, five times over).
# ============================================================================
class EmbeddingFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, W):
        ctx.save_for_backward(ids)
        ctx.V = W.size(0)
        return ext.emb_forward(ids.reshape(-1), W).view(*ids.shape, -1)

    @staticmethod
    def backward(ctx, dOut):
        (ids,) = ctx.saved_tensors
        return None, ext.emb_backward(ids.reshape(-1), dOut.reshape(ids.numel(), -1), ctx.V)

class LayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta, eps=1e-5):
        x = x.contiguous()
        y, mean, invStd = ext.ln_forward(x, gamma, beta, eps)
        ctx.save_for_backward(x, gamma, mean, invStd)
        return y

    @staticmethod
    def backward(ctx, dY):
        x, gamma, mean, invStd = ctx.saved_tensors
        dx, dgamma, dbeta = ext.ln_backward(dY, x, gamma, mean, invStd)
        return dx, dgamma, dbeta, None

class CausalSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores):
        T = scores.size(-1)
        p = ext.csm_forward(scores, T)
        ctx.save_for_backward(p)
        ctx.T = T
        return p

    @staticmethod
    def backward(ctx, g):
        (p,) = ctx.saved_tensors
        return ext.csm_backward(g, p, ctx.T)

class GELUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        ctx.save_for_backward(x)
        return ext.gelu_forward(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return ext.gelu_backward(g, x)

class CrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, target):
        logits = logits.contiguous()
        ctx.save_for_backward(logits, target)
        return ext.ce_forward(logits, target)

    @staticmethod
    def backward(ctx, g):
        logits, target = ctx.saved_tensors
        return ext.ce_backward(logits, target, g), None

# ============================================================================
# 3. The model: a decoder-only transformer (GPT), 2 layers, 4 heads, d=128.
# ============================================================================
class MyLayerNorm(torch.nn.Module):
    def __init__(self, C):
        super().__init__()
        self.gamma = torch.nn.Parameter(torch.ones(C))
        self.beta = torch.nn.Parameter(torch.zeros(C))

    def forward(self, x):
        return LayerNormFn.apply(x, self.gamma, self.beta)

class CausalSelfAttention(torch.nn.Module):
    def __init__(self, C, nHeads):
        super().__init__()
        self.nH, self.hd = nHeads, C // nHeads
        self.qkv = torch.nn.Linear(C, 3 * C)     # matmul -> cuBLAS (delegate!)
        self.proj = torch.nn.Linear(C, C)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, nH, T, hd)
        shape = (B, T, self.nH, self.hd)
        q, k, v = (t.view(shape).transpose(1, 2) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.hd)   # cuBLAS
        p = CausalSoftmaxFn.apply(scores.contiguous())          # YOUR kernel
        out = (p @ v).transpose(1, 2).reshape(B, T, C)          # cuBLAS
        return self.proj(out)

class Block(torch.nn.Module):
    def __init__(self, C, nHeads):
        super().__init__()
        self.ln1, self.attn = MyLayerNorm(C), CausalSelfAttention(C, nHeads)
        self.ln2 = MyLayerNorm(C)
        self.fc1, self.fc2 = torch.nn.Linear(C, 4 * C), torch.nn.Linear(4 * C, C)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))                      # pre-norm residual
        x = x + self.fc2(GELUFn.apply(self.fc1(self.ln2(x))))
        return x

class CharGPT(torch.nn.Module):
    def __init__(self, vocab, T, C=128, nHeads=4, nLayers=2):
        super().__init__()
        self.T = T
        self.tok_emb = torch.nn.Parameter(torch.randn(vocab, C) * 0.02)
        self.pos_emb = torch.nn.Parameter(torch.zeros(T, C))
        self.blocks = torch.nn.ModuleList(Block(C, nHeads) for _ in range(nLayers))
        self.ln_f = MyLayerNorm(C)
        self.head = torch.nn.Linear(C, vocab, bias=False)

    def forward(self, ids):                                  # ids: (B, T)
        x = EmbeddingFn.apply(ids, self.tok_emb)             # YOUR kernel
        x = x + self.pos_emb[: ids.size(1)]
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))                       # (B, T, vocab)

    @torch.no_grad()
    def generate(self, prompt_ids, steps, temperature=0.8):
        ids = prompt_ids
        for _ in range(steps):
            logits = self(ids[:, -self.T:])[:, -1] / temperature
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            ids = torch.cat([ids, nxt], dim=1)
        return ids

# ============================================================================
# 4. Verify every kernel against PyTorch BEFORE training. Always.
# ============================================================================
def verify():
    torch.manual_seed(0)
    B, T, C, V = 4, 32, 64, 65

    # LayerNorm fwd + all three grads
    x = torch.randn(B * T, C, device="cuda", requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    g1 = torch.randn(C, device="cuda", requires_grad=True)
    b1 = torch.randn(C, device="cuda", requires_grad=True)
    g2 = g1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)
    y1 = LayerNormFn.apply(x, g1, b1)
    y2 = F.layer_norm(x2, (C,), g2, b2)
    assert torch.allclose(y1, y2, atol=1e-4), "LN fwd"
    up = torch.randn_like(y1)
    y1.backward(up); y2.backward(up)
    for a, b, name in ((x.grad, x2.grad, "LN dx"), (g1.grad, g2.grad, "LN dgamma"),
                       (b1.grad, b2.grad, "LN dbeta")):
        assert torch.allclose(a, b, atol=1e-3), name

    # Causal softmax fwd + bwd vs masked torch softmax
    s = torch.randn(B, 4, T, T, device="cuda", requires_grad=True)
    s2 = s.detach().clone().requires_grad_(True)
    mask = torch.tril(torch.ones(T, T, device="cuda", dtype=torch.bool))
    p1 = CausalSoftmaxFn.apply(s)
    p2 = torch.softmax(s2.masked_fill(~mask, float("-inf")), dim=-1)
    assert torch.allclose(p1, p2, atol=1e-5), "causal softmax fwd"
    up = torch.randn_like(p1)
    p1.backward(up); p2.backward(up)
    assert torch.allclose(s.grad, s2.grad, atol=1e-4), "causal softmax bwd"

    # Embedding fwd + grad (the atomic scatter-add)
    W = torch.randn(V, C, device="cuda", requires_grad=True)
    W2 = W.detach().clone().requires_grad_(True)
    ids = torch.randint(0, V, (B, T), device="cuda")
    e1 = EmbeddingFn.apply(ids, W)
    e2 = F.embedding(ids, W2)
    assert torch.allclose(e1, e2), "emb fwd"
    up = torch.randn_like(e1)
    e1.backward(up); e2.backward(up)
    assert torch.allclose(W.grad, W2.grad, atol=1e-4), "emb bwd (atomics)"

    # GELU + cross-entropy
    x = torch.randn(1000, device="cuda", requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    a1, a2 = GELUFn.apply(x), F.gelu(x2)
    assert torch.allclose(a1, a2, atol=1e-5), "gelu fwd"
    a1.sum().backward(); a2.sum().backward()
    assert torch.allclose(x.grad, x2.grad, atol=1e-4), "gelu bwd"

    lo = torch.randn(64, V, device="cuda", requires_grad=True)
    lo2 = lo.detach().clone().requires_grad_(True)
    t = torch.randint(0, V, (64,), device="cuda")
    l1 = CrossEntropyFn.apply(lo, t).mean()
    l2 = F.cross_entropy(lo2, t)
    assert torch.allclose(l1, l2, atol=1e-5), "CE fwd"
    l1.backward(); l2.backward()
    assert torch.allclose(lo.grad, lo2.grad, atol=1e-5), "CE bwd"

    print("all 5 NLP kernels (fwd + bwd) verified against PyTorch: PASS\n")

# ============================================================================
# 5. Data: tiny Shakespeare, character-level.
# ============================================================================
FALLBACK = ("To be, or not to be, that is the question:\n"
            "Whether 'tis nobler in the mind to suffer\n"
            "The slings and arrows of outrageous fortune,\n"
            "Or to take arms against a sea of troubles\n") * 500

def load_text():
    path = "tinyshakespeare.txt"
    if not os.path.exists(path):
        try:
            url = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
                   "master/data/tinyshakespeare/input.txt")
            urllib.request.urlretrieve(url, path)
        except Exception:
            print("(download failed — using a small built-in corpus)")
            return FALLBACK
    return open(path, encoding="utf-8").read()

def train(steps=1500):
    text = load_text()
    chars = sorted(set(text))
    vocab = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long, device="cuda")
    print(f"corpus: {len(text):,} chars, vocab {vocab}")

    T, B = 128, 32
    model = CharGPT(vocab, T).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    print(f"model: {sum(p.numel() for p in model.parameters()):,} params — "
          f"embedding/LN/softmax/GELU/loss on YOUR kernels, matmuls on cuBLAS\n")

    for step in range(steps + 1):
        ix = torch.randint(0, len(data) - T - 1, (B,), device="cuda")
        xb = torch.stack([data[i:i + T] for i in ix])          # inputs
        yb = torch.stack([data[i + 1:i + T + 1] for i in ix])  # next-char targets
        logits = model(xb)
        loss = CrossEntropyFn.apply(logits.view(-1, vocab), yb.reshape(-1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 250 == 0:
            print(f"step {step:5d}  loss {loss.item():.3f}"
                  f"{'   (uniform-random would be ' + format(math.log(vocab), '.3f') + ')' if step == 0 else ''}")

    print("\n--- generated sample ---")
    prompt = torch.tensor([[stoi.get("T", 0)]], device="cuda")
    out = model.generate(prompt, steps=400)
    print("".join(itos[int(i)] for i in out[0]))
    print("\nNot Hamlet — but real language structure, learned by gradients that")
    print("flowed through five kernels you wrote. This is NLP training on CUDA.")

if __name__ == "__main__":
    verify()
    train()

# ============================================================================
# CHALLENGES
# 1. Replace the scores->CausalSoftmax->PV three-step with your Project B
#    flash_attention_lite kernel (add its causal-mask stretch goal). Verify
#    losses match for the first 10 steps, then compare tokens/sec.
# 2. layernorm_bwd_dgb is one thread per column looping over ALL rows — make
#    it a proper two-stage reduction (Module 4) and measure at C=1024.
# 3. Fuse the residual add into layernorm_fwd (read x once, not twice).
# 4. Scale up: 4 layers, C=256, T=256. What breaks first — memory or speed?
#    Use nsys (Module 5) to find where the time goes; report the top-3 kernels.
# 5. torch.compile(model) the pure-PyTorch twin of this model and benchmark
#    against yours. Where does Inductor's generated Triton beat your kernels,
#    and can you close the gap?
# ============================================================================
