# Capstone E — LLM TRAINING: a modern (Llama-style) mini-LLM trained with your kernels.
#
# Project D built a GPT out of 2017-era parts. This is what LLMs look like NOW,
# and — just as important — what LLM TRAINING looks like now:
#
#   Architecture (Llama-style)          Training systems
#   --------------------------          -------------------------------------
#   RMSNorm (not LayerNorm)             fused AdamW optimizer step (YOUR kernel)
#   RoPE rotary positions               cosine LR schedule + warmup
#   SwiGLU MLP (fused kernel)           gradient accumulation + clipping
#   no biases, weight-tied head         tokens/sec + MFU reporting (Module 5!)
#   byte-level tokenizer (vocab 256)    checkpoint save at the end
#
# YOUR CUDA kernels (fwd + bwd): RMSNorm, RoPE, fused SwiGLU, causal softmax,
# cross-entropy, and the fused AdamW step. Matmuls delegate to cuBLAS, as always.
# Complete and runnable on Colab (GPU runtime). Challenges at the bottom.
import math
import os
import time
import urllib.request
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# ============================================================================
# 1. CUDA kernels. New here: RMSNorm, RoPE, SwiGLU, fused AdamW.
#    (causal softmax + cross-entropy repeat Project D — commentary lives there.)
# ============================================================================
cuda_src = r"""
#include <torch/extension.h>
#include <cstdint>

// ---------------- RMSNorm:  y = x / rms(x) * w,   rms = sqrt(mean(x^2) + eps) ----
// Llama dropped LayerNorm's mean-subtraction and beta — half the statistics,
// same quality. One thread per row (C is small); invRms saved for backward.
__global__ void rmsnorm_fwd(const float* x, const float* w, float* y,
                            float* invRmsOut, long rows, int C, float eps) {
    long r = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* xr = x + r * C;
        float ss = 0.0f;
        for (int c = 0; c < C; c++) ss += xr[c] * xr[c];
        float invRms = rsqrtf(ss / C + eps);
        invRmsOut[r] = invRms;
        for (int c = 0; c < C; c++) y[r * C + c] = xr[c] * invRms * w[c];
    }
}

// With xhat = x * invRms and g = dY * w:
//   dx = invRms * (g - xhat * mean_c(g * xhat))        (one correction term,
// vs LayerNorm's two — the derivation is Project D's minus the mean path.)
__global__ void rmsnorm_bwd_dx(const float* dY, const float* x, const float* w,
                               const float* invRms, float* dx, long rows, int C) {
    long r = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* xr = x + r * C;
        const float* dyr = dY + r * C;
        float s = 0.0f;
        for (int c = 0; c < C; c++)
            s += dyr[c] * w[c] * (xr[c] * invRms[r]);
        s /= C;
        for (int c = 0; c < C; c++) {
            float xhat = xr[c] * invRms[r];
            dx[r * C + c] = (dyr[c] * w[c] - xhat * s) * invRms[r];
        }
    }
}

__global__ void rmsnorm_bwd_dw(const float* dY, const float* x, const float* invRms,
                               float* dw, long rows, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < C) {
        float acc = 0.0f;
        for (long r = 0; r < rows; r++)
            acc += dY[r * C + c] * x[r * C + c] * invRms[r];
        dw[c] = acc;
    }
}

// ---------------- RoPE: rotate each (even, odd) pair of q/k by a position angle ---
// Pair d of a head at position t rotates by  theta = t * base^(-2d/hd).
// Relative positions fall out of the math — this replaced learned pos-embeddings
// everywhere. THE ELEGANT PART: backward = the same rotation with -theta
// (rotations are orthogonal), so ONE kernel serves both directions via `sign`.
__global__ void rope_apply(const float* x, float* y, int H, int T, int hd,
                           float base, float sign, long nPairs) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nPairs) {
        int halfHd = hd / 2;
        int d = i % halfHd;                    // which pair within the head dim
        long rest = i / halfHd;                // (b, h, t) flattened
        int t = rest % T;                      // position in the sequence
        float theta = t * powf(base, -2.0f * d / hd) * sign;
        float c = cosf(theta), s = sinf(theta);
        long off = rest * hd + 2 * d;
        float x0 = x[off], x1 = x[off + 1];
        y[off]     = x0 * c - x1 * s;
        y[off + 1] = x0 * s + x1 * c;
    }
}

// ---------------- Fused SwiGLU:  out = silu(a) * b,  silu(a) = a * sigmoid(a) ----
// The MLP is  down( silu(gate(x)) * up(x) ). Unfused, silu(a) round-trips DRAM
// (Module 6 fusion lesson, applied to the op inside every modern LLM).
__global__ void swiglu_fwd(const float* a, const float* b, float* out, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float sig = 1.0f / (1.0f + expf(-a[i]));
        out[i] = a[i] * sig * b[i];
    }
}
// d silu(a)/da = sig * (1 + a * (1 - sig))
__global__ void swiglu_bwd(const float* g, const float* a, const float* b,
                           float* da, float* db, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float sig = 1.0f / (1.0f + expf(-a[i]));
        float silu = a[i] * sig;
        da[i] = g[i] * b[i] * sig * (1.0f + a[i] * (1.0f - sig));
        db[i] = g[i] * silu;
    }
}

// ---------------- Fused AdamW: the ENTIRE optimizer update in one kernel ----------
// A naive AdamW is ~10 separate elementwise ops per tensor = ~10 DRAM round trips
// of every buffer. Fusing them is a pure Module 6 win, applied to training itself
// — this is literally what torch.optim.AdamW(fused=True) does.
//   m = b1*m + (1-b1)*g;  v = b2*v + (1-b2)*g^2
//   p -= lr * ( (m/bc1) / (sqrt(v/bc2) + eps) + wd*p )      (decoupled weight decay)
__global__ void adamw_step(float* p, const float* g, float* m, float* v,
                           float lr, float b1, float b2, float eps, float wd,
                           float bc1, float bc2, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gi = g[i];
        m[i] = b1 * m[i] + (1.0f - b1) * gi;
        v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
        float mhat = m[i] / bc1;
        float vhat = v[i] / bc2;
        p[i] -= lr * (mhat / (sqrtf(vhat) + eps) + wd * p[i]);
    }
}

// ---------------- Causal softmax + cross-entropy (see char_gpt.py for commentary) --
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
        for (int c = q + 1; c < T; c++) pr[c] = 0.0f;
    }
}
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

std::vector<torch::Tensor> rms_forward(torch::Tensor x, torch::Tensor w, double eps) {
    long rows = x.numel() / x.size(-1); int C = x.size(-1);
    auto y = torch::empty_like(x);
    auto invRms = torch::empty({rows}, x.options());
    rmsnorm_fwd<<<grid1d(rows), 256>>>(x.data_ptr<float>(), w.data_ptr<float>(),
        y.data_ptr<float>(), invRms.data_ptr<float>(), rows, C, (float)eps);
    return {y, invRms};
}
std::vector<torch::Tensor> rms_backward(torch::Tensor dY, torch::Tensor x,
                                        torch::Tensor w, torch::Tensor invRms) {
    long rows = x.numel() / x.size(-1); int C = x.size(-1);
    auto dx = torch::empty_like(x);
    auto dw = torch::empty({(long)C}, x.options());
    dY = dY.contiguous();
    rmsnorm_bwd_dx<<<grid1d(rows), 256>>>(dY.data_ptr<float>(), x.data_ptr<float>(),
        w.data_ptr<float>(), invRms.data_ptr<float>(), dx.data_ptr<float>(), rows, C);
    rmsnorm_bwd_dw<<<grid1d(C), 256>>>(dY.data_ptr<float>(), x.data_ptr<float>(),
        invRms.data_ptr<float>(), dw.data_ptr<float>(), rows, C);
    return {dx, dw};
}

torch::Tensor rope(torch::Tensor x, double base, double sign) {
    // x: (B, H, T, hd) contiguous
    int H = x.size(1), T = x.size(2), hd = x.size(3);
    auto y = torch::empty_like(x);
    long nPairs = x.numel() / 2;
    rope_apply<<<grid1d(nPairs), 256>>>(x.data_ptr<float>(), y.data_ptr<float>(),
        H, T, hd, (float)base, (float)sign, nPairs);
    return y;
}

torch::Tensor swiglu_forward(torch::Tensor a, torch::Tensor b) {
    auto out = torch::empty_like(a);
    long n = a.numel();
    swiglu_fwd<<<grid1d(n), 256>>>(a.data_ptr<float>(), b.data_ptr<float>(),
                                   out.data_ptr<float>(), n);
    return out;
}
std::vector<torch::Tensor> swiglu_backward(torch::Tensor g, torch::Tensor a,
                                           torch::Tensor b) {
    auto da = torch::empty_like(a);
    auto db = torch::empty_like(b);
    long n = a.numel();
    swiglu_bwd<<<grid1d(n), 256>>>(g.contiguous().data_ptr<float>(),
        a.data_ptr<float>(), b.data_ptr<float>(),
        da.data_ptr<float>(), db.data_ptr<float>(), n);
    return {da, db};
}

void adamw(torch::Tensor p, torch::Tensor g, torch::Tensor m, torch::Tensor v,
           double lr, double b1, double b2, double eps, double wd, long step) {
    long n = p.numel();
    float bc1 = 1.0f - powf((float)b1, (float)step);
    float bc2 = 1.0f - powf((float)b2, (float)step);
    adamw_step<<<grid1d(n), 256>>>(p.data_ptr<float>(), g.data_ptr<float>(),
        m.data_ptr<float>(), v.data_ptr<float>(),
        (float)lr, (float)b1, (float)b2, (float)eps, (float)wd, bc1, bc2, n);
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
std::vector<torch::Tensor> rms_forward(torch::Tensor x, torch::Tensor w, double eps);
std::vector<torch::Tensor> rms_backward(torch::Tensor dY, torch::Tensor x, torch::Tensor w, torch::Tensor invRms);
torch::Tensor rope(torch::Tensor x, double base, double sign);
torch::Tensor swiglu_forward(torch::Tensor a, torch::Tensor b);
std::vector<torch::Tensor> swiglu_backward(torch::Tensor g, torch::Tensor a, torch::Tensor b);
void adamw(torch::Tensor p, torch::Tensor g, torch::Tensor m, torch::Tensor v, double lr, double b1, double b2, double eps, double wd, long step);
torch::Tensor csm_forward(torch::Tensor s, int T);
torch::Tensor csm_backward(torch::Tensor g, torch::Tensor p, int T);
torch::Tensor ce_forward(torch::Tensor logits, torch::Tensor target);
torch::Tensor ce_backward(torch::Tensor logits, torch::Tensor target, torch::Tensor g);
"""

print("Compiling LLM kernels (first run ~1-2 min, cached after)...")
ext = load_inline(name="mini_llm_kernels", cpp_sources=cpp_src, cuda_sources=cuda_src,
                  functions=["rms_forward", "rms_backward", "rope", "swiglu_forward",
                             "swiglu_backward", "adamw", "csm_forward", "csm_backward",
                             "ce_forward", "ce_backward"],
                  verbose=False)

# ============================================================================
# 2. Autograd wiring.
# ============================================================================
class RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps=1e-5):
        x = x.contiguous()
        y, invRms = ext.rms_forward(x, w, eps)
        ctx.save_for_backward(x, w, invRms)
        return y

    @staticmethod
    def backward(ctx, dY):
        x, w, invRms = ctx.saved_tensors
        dx, dw = ext.rms_backward(dY, x, w, invRms)
        return dx, dw, None

class RoPEFn(torch.autograd.Function):
    BASE = 10000.0

    @staticmethod
    def forward(ctx, x):
        return ext.rope(x.contiguous(), RoPEFn.BASE, +1.0)

    @staticmethod
    def backward(ctx, g):
        # Rotations are orthogonal: the gradient just rotates back. Same kernel!
        return ext.rope(g.contiguous(), RoPEFn.BASE, -1.0)

class SwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        a, b = a.contiguous(), b.contiguous()
        ctx.save_for_backward(a, b)
        return ext.swiglu_forward(a, b)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        da, db = ext.swiglu_backward(g, a, b)
        return da, db

class CausalSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores):
        T = scores.size(-1)
        p = ext.csm_forward(scores, T)
        ctx.save_for_backward(p); ctx.T = T
        return p

    @staticmethod
    def backward(ctx, g):
        (p,) = ctx.saved_tensors
        return ext.csm_backward(g, p, ctx.T)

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

# ---- Your fused optimizer, wearing torch's optimizer interface ----
class MyFusedAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, wd=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:                      # lazy-init moment buffers
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                st["step"] += 1
                b1, b2 = group["betas"]
                ext.adamw(p, p.grad.contiguous(), st["m"], st["v"], group["lr"],
                          b1, b2, group["eps"], group["wd"], st["step"])
        # Real fused optimizers go further: multi_tensor_apply batches ALL params
        # into a handful of launches instead of one per tensor. Challenge #3.

# ============================================================================
# 3. The model — a faithful miniature of Llama's block diagram.
# ============================================================================
class MiniLLM(torch.nn.Module):
    def __init__(self, vocab=256, T=256, C=256, nHeads=8, nLayers=4):
        super().__init__()
        self.T, self.nH, self.hd = T, nHeads, C // nHeads
        H = 2 * C                                   # SwiGLU hidden size
        self.tok_emb = torch.nn.Embedding(vocab, C)
        mk = lambda *s: torch.nn.Parameter(torch.randn(*s) * 0.02)
        self.layers = torch.nn.ModuleList()
        for _ in range(nLayers):
            self.layers.append(torch.nn.ParameterDict(dict(
                rms1=torch.nn.Parameter(torch.ones(C)),
                wq=mk(C, C), wk=mk(C, C), wv=mk(C, C), wo=mk(C, C),
                rms2=torch.nn.Parameter(torch.ones(C)),
                wGate=mk(C, H), wUp=mk(C, H), wDown=mk(H, C),
            )))
        self.rms_f = torch.nn.Parameter(torch.ones(C))
        # Weight tying: the LM head IS the embedding matrix (standard in LLMs).

    def attn(self, x, L):
        B, T, C = x.shape
        heads = lambda t: t.view(B, T, self.nH, self.hd).transpose(1, 2)
        q = RoPEFn.apply(heads(x @ L["wq"]))        # rotary positions: YOUR kernel
        k = RoPEFn.apply(heads(x @ L["wk"]))
        v = heads(x @ L["wv"])
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.hd)   # cuBLAS
        p = CausalSoftmaxFn.apply(scores.contiguous())          # YOUR kernel
        out = (p @ v).transpose(1, 2).reshape(B, T, C)          # cuBLAS
        return out @ L["wo"]

    def forward(self, ids):
        x = self.tok_emb(ids)
        for L in self.layers:
            x = x + self.attn(RMSNormFn.apply(x, L["rms1"]), L)
            h = RMSNormFn.apply(x, L["rms2"])
            x = x + SwiGLUFn.apply(h @ L["wGate"], h @ L["wUp"]) @ L["wDown"]
        x = RMSNormFn.apply(x, self.rms_f)
        return x @ self.tok_emb.weight.T            # tied head

    @torch.no_grad()
    def generate(self, ids, steps, temperature=0.8):
        for _ in range(steps):
            logits = self(ids[:, -self.T:])[:, -1] / temperature
            ids = torch.cat([ids, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
        return ids

# ============================================================================
# 4. Verify every new kernel against a PyTorch reference. Non-negotiable.
# ============================================================================
def rope_ref(x, base=10000.0):
    B, H, T, hd = x.shape
    d = torch.arange(hd // 2, device=x.device, dtype=torch.float32)
    th = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * base ** (-2 * d / hd)
    c, s = th.cos(), th.sin()
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out

def verify():
    torch.manual_seed(0)

    # RMSNorm (fwd + dx + dw) vs a hand-built torch reference
    x = torch.randn(512, 256, device="cuda", requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    w = torch.randn(256, device="cuda", requires_grad=True)
    w2 = w.detach().clone().requires_grad_(True)
    y1 = RMSNormFn.apply(x, w)
    y2 = x2 * torch.rsqrt(x2.pow(2).mean(-1, keepdim=True) + 1e-5) * w2
    assert torch.allclose(y1, y2, atol=1e-4), "rmsnorm fwd"
    up = torch.randn_like(y1)
    y1.backward(up); y2.backward(up)
    assert torch.allclose(x.grad, x2.grad, atol=1e-3), "rmsnorm dx"
    assert torch.allclose(w.grad, w2.grad, atol=1e-2), "rmsnorm dw"

    # RoPE (fwd + the rotate-back backward) vs reference
    q = torch.randn(2, 8, 64, 32, device="cuda", requires_grad=True)
    q2 = q.detach().clone().requires_grad_(True)
    r1, r2 = RoPEFn.apply(q), rope_ref(q2)
    assert torch.allclose(r1, r2, atol=1e-4), "rope fwd"
    up = torch.randn_like(r1)
    r1.backward(up); r2.backward(up)
    assert torch.allclose(q.grad, q2.grad, atol=1e-4), "rope bwd"

    # SwiGLU (fwd + both grads) vs torch silu
    a = torch.randn(10000, device="cuda", requires_grad=True)
    b = torch.randn(10000, device="cuda", requires_grad=True)
    a2 = a.detach().clone().requires_grad_(True)
    b2 = b.detach().clone().requires_grad_(True)
    s1, s2 = SwiGLUFn.apply(a, b), F.silu(a2) * b2
    assert torch.allclose(s1, s2, atol=1e-5), "swiglu fwd"
    up = torch.randn_like(s1)
    s1.backward(up); s2.backward(up)
    assert torch.allclose(a.grad, a2.grad, atol=1e-4), "swiglu da"
    assert torch.allclose(b.grad, b2.grad, atol=1e-4), "swiglu db"

    # Fused AdamW: one step must match torch.optim.AdamW exactly
    p1 = torch.randn(1000, device="cuda", requires_grad=True)
    p2 = p1.detach().clone().requires_grad_(True)
    grad = torch.randn(1000, device="cuda")
    p1.grad, p2.grad = grad.clone(), grad.clone()
    mine = MyFusedAdamW([p1], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
    ref = torch.optim.AdamW([p2], lr=1e-3, betas=(0.9, 0.95), weight_decay=0.1)
    for _ in range(3):
        mine.step(); ref.step()
        p1.grad, p2.grad = grad.clone(), grad.clone()
    assert torch.allclose(p1, p2, atol=1e-5), "fused AdamW != torch AdamW"

    print("RMSNorm, RoPE, SwiGLU, fused AdamW (+ grads) verified vs PyTorch: PASS\n")

# ============================================================================
# 5. LLM-style training loop: byte tokenizer, warmup+cosine, grad accum,
#    clipping, tokens/sec, MFU. This is a real pretraining loop in miniature.
# ============================================================================
def load_bytes():
    path = "tinyshakespeare.txt"
    if not os.path.exists(path):
        try:
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/karpathy/char-rnn/"
                "master/data/tinyshakespeare/input.txt", path)
        except Exception:
            return torch.frombuffer(
                (b"To be, or not to be, that is the question:\n" * 20000),
                dtype=torch.uint8).long().cuda()
    raw = open(path, "rb").read()
    # Byte-level "tokenizer": vocab = 256, works on ANY text/file, no vocab to
    # build. Real LLMs use BPE (byte-pair merges on top of exactly this).
    return torch.frombuffer(raw, dtype=torch.uint8).long().cuda()

def lr_at(step, maxSteps, peak=3e-4, warmup=100):
    if step < warmup:
        return peak * (step + 1) / warmup                       # linear warmup
    t = (step - warmup) / max(1, maxSteps - warmup)
    return 0.1 * peak + 0.45 * peak * (1 + math.cos(math.pi * t))  # cosine to 10%

def train(steps=1500, microB=16, accum=2):
    data = load_bytes()
    T = 256
    model = MiniLLM(vocab=256, T=T).cuda()
    opt = MyFusedAdamW(model.parameters())
    nParams = sum(p.numel() for p in model.parameters())
    tokensPerStep = microB * T * accum
    print(f"MiniLLM: {nParams/1e6:.1f}M params | ctx {T} | byte vocab 256 | "
          f"{tokensPerStep} tokens/step (micro-batch {microB} x accum {accum})\n")

    t0, tokens = time.perf_counter(), 0
    for step in range(steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps)

        opt.zero_grad(set_to_none=False)
        for _ in range(accum):                      # gradient accumulation:
            ix = torch.randint(0, len(data) - T - 1, (microB,), device="cuda")
            xb = torch.stack([data[i:i + T] for i in ix])
            yb = torch.stack([data[i + 1:i + T + 1] for i in ix])
            logits = model(xb)
            loss = CrossEntropyFn.apply(logits.view(-1, 256), yb.reshape(-1)).mean()
            (loss / accum).backward()               # grads ADD across micro-batches
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()                                  # YOUR fused kernel updates 8M params

        tokens += tokensPerStep
        if step % 250 == 0:
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tps = tokens / dt if dt > 0 else 0
            # MFU (Module 5 roofline thinking, LLM edition): a transformer costs
            # ~6*N FLOPs per token (fwd+bwd). Compare achieved vs T4 peak fp32.
            mfu = 6 * nParams * tps / 8.1e12 * 100
            print(f"step {step:5d}  loss {loss.item():.3f}  lr {lr_at(step, steps):.2e}  "
                  f"{tps/1e3:.1f}k tok/s  MFU {mfu:.1f}%")

    torch.save(model.state_dict(), "mini_llm.pt")
    print("\ncheckpoint saved to mini_llm.pt\n--- generated sample ---")
    prompt = torch.tensor([[byte for byte in b"KING"]], device="cuda")
    out = model.generate(prompt, steps=400)
    print(bytes(out[0].tolist()).decode("utf-8", errors="replace"))
    print("\nRMSNorm, RoPE, SwiGLU, causal attention softmax, the loss, AND the")
    print("optimizer step all ran on your kernels. That's LLM pretraining, in the small.")

if __name__ == "__main__":
    verify()
    train()

# ============================================================================
# CHALLENGES
# 1. MFU on a T4 will be low single digits — profile with nsys (Module 5) and
#    write down the top-3 time sinks. Which are YOUR kernels vs cuBLAS?
# 2. The one-thread-per-row kernels (RMSNorm, causal softmax) leave bandwidth
#    on the table at C=256+. Port them to Module 6's block-per-row + warp
#    shuffle pattern and re-measure tokens/sec.
# 3. MyFusedAdamW launches one kernel PER PARAMETER TENSOR. Flatten all params
#    into one buffer (or batch pointers) so the whole update is ONE launch.
#    Compare optimizer-step time vs torch.optim.AdamW(fused=True).
# 4. Grad clipping is still torch's — write the global-grad-norm reduction
#    (Module 4: sum of squares across ALL grads, then a scale kernel).
# 5. Swap the attention core for your Project B flash kernel (causal variant)
#    and raise T to 1024. Naive attention's seq^2 memory is now the wall —
#    measure how far flash pushes it.
# 6. bf16/fp16: store activations in half precision with fp32 accumulation in
#    your kernels (start with RMSNorm). This is the door to tensor cores.
# ============================================================================
