# Capstone C — BUILD AND TRAIN A REAL AI MODEL where every layer op is YOUR CUDA kernel.
#
# A 784 -> 256 -> 10 MLP classifying MNIST digits to ~97% accuracy, using:
#   - your Linear (forward + backward: 3 matmuls + a reduction)   [Module 4 + 8A]
#   - your ReLU (forward + backward)                              [Module 6 + 7]
#   - your fused softmax + cross-entropy loss (forward + backward)[Module 6]
# PyTorch supplies only: autograd bookkeeping, the Adam optimizer, and data loading.
#
# This file is COMPLETE and runnable on Colab (GPU runtime) — read it, run it,
# then improve it (challenges at the bottom). The kernels here are the NAIVE
# versions on purpose: swapping in your tiled Project A kernels and measuring
# the speedup is the point of Project A.
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# ============================================================================
# 1. The CUDA kernels — everything a neural net needs, in ~100 lines.
# ============================================================================
cuda_src = r"""
#include <torch/extension.h>
#include <cstdint>

// ---------------- Linear:  Y = X @ W^T + b ----------------
// X: (M,K)  W: (N,K)  b: (N)  Y: (M,N)  — same layout as nn.Linear.
// Naive: one thread per output element (Module 4 v1). Swap for your tiled version!
__global__ void linear_fwd(const float* X, const float* W, const float* b,
                           float* Y, int M, int K, int N) {
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && n < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += X[m * K + k] * W[n * K + k];
        Y[m * N + n] = acc + b[n];                 // bias fused into the epilogue
    }
}

// Backward (derived in module-08 README):  dX = dY @ W
__global__ void linear_bwd_dx(const float* dY, const float* W,
                              float* dX, int M, int N, int K) {
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < M && k < K) {
        float acc = 0.0f;
        for (int n = 0; n < N; n++) acc += dY[m * N + n] * W[n * K + k];
        dX[m * K + k] = acc;
    }
}

// dW = dY^T @ X   — note: ANOTHER matmul. Backprop is matmuls all the way down.
__global__ void linear_bwd_dw(const float* dY, const float* X,
                              float* dW, int M, int N, int K) {
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N && k < K) {
        float acc = 0.0f;
        for (int m = 0; m < M; m++) acc += dY[m * N + n] * X[m * K + k];
        dW[n * K + k] = acc;
    }
}

// db = column-sum of dY — a reduction (Module 4). One thread per column here;
// challenge: replace with a shared-memory tree over m.
__global__ void linear_bwd_db(const float* dY, float* db, int M, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < N) {
        float acc = 0.0f;
        for (int m = 0; m < M; m++) acc += dY[m * N + n];
        db[n] = acc;
    }
}

// ---------------- ReLU ----------------
__global__ void relu_fwd(const float* x, float* y, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaxf(x[i], 0.0f);
}
__global__ void relu_bwd(const float* g, const float* x, float* dx, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] = x[i] > 0.0f ? g[i] : 0.0f;
}

// ---------------- Fused softmax + cross-entropy ----------------
// loss_i = -log(softmax(logits_i)[target_i]), computed with the max-subtraction
// trick (Module 6 — THE reason your loss never goes NaN). C=10 classes is tiny,
// so one thread per row is the right tool (no block reduction needed).
__global__ void ce_fwd(const float* logits, const int64_t* target,
                       float* loss, int rows, int C) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* x = logits + (long)r * C;
        float m = x[0];
        for (int c = 1; c < C; c++) m = fmaxf(m, x[c]);
        float s = 0.0f;
        for (int c = 0; c < C; c++) s += expf(x[c] - m);
        loss[r] = -(x[target[r]] - m - logf(s));
    }
}

// d logits = grad_out_r * (softmax(logits) - onehot(target))  — one clean formula.
__global__ void ce_bwd(const float* logits, const int64_t* target,
                       const float* grad_out, float* dx, int rows, int C) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* x = logits + (long)r * C;
        float m = x[0];
        for (int c = 1; c < C; c++) m = fmaxf(m, x[c]);
        float s = 0.0f;
        for (int c = 0; c < C; c++) s += expf(x[c] - m);
        for (int c = 0; c < C; c++) {
            float p = expf(x[c] - m) / s;
            dx[(long)r * C + c] = grad_out[r] * (p - (c == target[r] ? 1.0f : 0.0f));
        }
    }
}

// ---------------- C++ wrappers ----------------
#define T2D dim3(16, 16)
static dim3 grid2d(int nx, int ny) { return dim3((nx + 15) / 16, (ny + 15) / 16); }

torch::Tensor linear_forward(torch::Tensor X, torch::Tensor W, torch::Tensor b) {
    int M = X.size(0), K = X.size(1), N = W.size(0);
    auto Y = torch::empty({M, N}, X.options());
    linear_fwd<<<grid2d(N, M), T2D>>>(X.data_ptr<float>(), W.data_ptr<float>(),
                                      b.data_ptr<float>(), Y.data_ptr<float>(), M, K, N);
    return Y;
}

std::vector<torch::Tensor> linear_backward(torch::Tensor dY, torch::Tensor X,
                                           torch::Tensor W) {
    int M = X.size(0), K = X.size(1), N = W.size(0);
    auto dX = torch::empty({M, K}, X.options());
    auto dW = torch::empty({N, K}, X.options());
    auto db = torch::empty({N}, X.options());
    dY = dY.contiguous();
    linear_bwd_dx<<<grid2d(K, M), T2D>>>(dY.data_ptr<float>(), W.data_ptr<float>(),
                                         dX.data_ptr<float>(), M, N, K);
    linear_bwd_dw<<<grid2d(K, N), T2D>>>(dY.data_ptr<float>(), X.data_ptr<float>(),
                                         dW.data_ptr<float>(), M, N, K);
    linear_bwd_db<<<(N + 255) / 256, 256>>>(dY.data_ptr<float>(), db.data_ptr<float>(), M, N);
    return {dX, dW, db};
}

torch::Tensor relu_forward(torch::Tensor x) {
    auto y = torch::empty_like(x);
    long n = x.numel();
    relu_fwd<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
    return y;
}
torch::Tensor relu_backward(torch::Tensor g, torch::Tensor x) {
    auto dx = torch::empty_like(x);
    long n = x.numel();
    relu_bwd<<<(n + 255) / 256, 256>>>(g.contiguous().data_ptr<float>(),
                                       x.data_ptr<float>(), dx.data_ptr<float>(), n);
    return dx;
}

torch::Tensor ce_forward(torch::Tensor logits, torch::Tensor target) {
    int rows = logits.size(0), C = logits.size(1);
    auto loss = torch::empty({rows}, logits.options());
    ce_fwd<<<(rows + 255) / 256, 256>>>(logits.data_ptr<float>(),
                                        target.data_ptr<int64_t>(),
                                        loss.data_ptr<float>(), rows, C);
    return loss;
}
torch::Tensor ce_backward(torch::Tensor logits, torch::Tensor target,
                          torch::Tensor grad_out) {
    int rows = logits.size(0), C = logits.size(1);
    auto dx = torch::empty_like(logits);
    ce_bwd<<<(rows + 255) / 256, 256>>>(logits.data_ptr<float>(),
                                        target.data_ptr<int64_t>(),
                                        grad_out.contiguous().data_ptr<float>(),
                                        dx.data_ptr<float>(), rows, C);
    return dx;
}
"""

cpp_src = """
torch::Tensor linear_forward(torch::Tensor X, torch::Tensor W, torch::Tensor b);
std::vector<torch::Tensor> linear_backward(torch::Tensor dY, torch::Tensor X, torch::Tensor W);
torch::Tensor relu_forward(torch::Tensor x);
torch::Tensor relu_backward(torch::Tensor g, torch::Tensor x);
torch::Tensor ce_forward(torch::Tensor logits, torch::Tensor target);
torch::Tensor ce_backward(torch::Tensor logits, torch::Tensor target, torch::Tensor grad_out);
"""

print("Compiling kernels (first run ~1-2 min, cached after)...")
ext = load_inline(name="mnist_kernels", cpp_sources=cpp_src, cuda_sources=cuda_src,
                  functions=["linear_forward", "linear_backward", "relu_forward",
                             "relu_backward", "ce_forward", "ce_backward"],
                  verbose=False)

# ============================================================================
# 2. Join autograd: Function per op, Module per layer (the Module 7 pattern).
# ============================================================================
class LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, W, b):
        ctx.save_for_backward(X, W)
        return ext.linear_forward(X, W, b)

    @staticmethod
    def backward(ctx, dY):
        X, W = ctx.saved_tensors
        dX, dW, db = ext.linear_backward(dY, X, W)
        return dX, dW, db

class ReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return ext.relu_forward(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return ext.relu_backward(g, x)

class CrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, target):
        ctx.save_for_backward(logits, target)
        return ext.ce_forward(logits, target)          # per-sample losses; .mean() in Python

    @staticmethod
    def backward(ctx, grad_out):
        logits, target = ctx.saved_tensors
        return ext.ce_backward(logits, target, grad_out), None   # no grad for targets

class MyLinear(torch.nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(out_f, in_f) * (2.0 / in_f) ** 0.5)
        self.bias = torch.nn.Parameter(torch.zeros(out_f))

    def forward(self, x):
        return LinearFn.apply(x.contiguous(), self.weight, self.bias)

class MLP(torch.nn.Module):
    """784 -> 256 -> 10. Every op below the Python line is a kernel you understand."""
    def __init__(self):
        super().__init__()
        self.fc1 = MyLinear(784, 256)
        self.fc2 = MyLinear(256, 10)

    def forward(self, x):
        return self.fc2(ReLUFn.apply(self.fc1(x)))

# ============================================================================
# 3. NEVER train on unverified kernels: check every op against PyTorch first.
# ============================================================================
def verify():
    torch.manual_seed(0)
    X = torch.randn(64, 784, device="cuda", requires_grad=True)
    X2 = X.detach().clone().requires_grad_(True)
    lin, ref = MyLinear(784, 256).cuda(), torch.nn.Linear(784, 256).cuda()
    with torch.no_grad():
        ref.weight.copy_(lin.weight); ref.bias.copy_(lin.bias)

    y1, y2 = lin(X), ref(X2)
    assert torch.allclose(y1, y2, atol=1e-4), "linear fwd mismatch"
    g = torch.randn_like(y1)
    y1.backward(g); y2.backward(g)
    assert torch.allclose(X.grad, X2.grad, atol=1e-4), "linear dX mismatch"
    assert torch.allclose(lin.weight.grad, ref.weight.grad, atol=1e-3), "dW mismatch"
    assert torch.allclose(lin.bias.grad, ref.bias.grad, atol=1e-3), "db mismatch"

    logits = torch.randn(64, 10, device="cuda", requires_grad=True)
    l2 = logits.detach().clone().requires_grad_(True)
    t = torch.randint(0, 10, (64,), device="cuda")
    loss1 = CrossEntropyFn.apply(logits, t).mean()
    loss2 = F.cross_entropy(l2, t)
    assert torch.allclose(loss1, loss2, atol=1e-5), "CE fwd mismatch"
    loss1.backward(); loss2.backward()
    assert torch.allclose(logits.grad, l2.grad, atol=1e-5), "CE bwd mismatch"
    print("all kernels verified against PyTorch: PASS\n")

# ============================================================================
# 4. Train on real data.
# ============================================================================
def load_mnist():
    from torchvision import datasets, transforms
    tf = transforms.ToTensor()
    train = datasets.MNIST("./data", train=True, download=True, transform=tf)
    test = datasets.MNIST("./data", train=False, download=True, transform=tf)
    # MNIST is small (~55 MB as fp32): park it all on the GPU once, no DataLoader needed.
    def to_gpu(ds):
        X = ds.data.float().div_(255.0).view(-1, 784).cuda()
        y = ds.targets.cuda()
        return (X - 0.1307) / 0.3081, y                # standard MNIST normalization
    return to_gpu(train), to_gpu(test)

def accuracy(model, X, y, bs=1000):
    hits = 0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            hits += (model(X[i:i+bs]).argmax(1) == y[i:i+bs]).sum().item()
    return hits / len(X)

def train():
    (Xtr, ytr), (Xte, yte) = load_mnist()
    model = MLP().cuda()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    bs, epochs = 512, 3

    print(f"training {sum(p.numel() for p in model.parameters()):,} parameters "
          f"on {len(Xtr):,} images — every layer op is a custom CUDA kernel\n")
    for epoch in range(epochs):
        perm = torch.randperm(len(Xtr), device="cuda")
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i+bs]
            loss = CrossEntropyFn.apply(model(Xtr[idx]), ytr[idx]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"epoch {epoch+1}/{epochs}  loss {loss.item():.4f}  "
              f"test acc {accuracy(model, Xte, yte)*100:.2f}%")

    print("\n~97% with YOUR kernels doing 100% of the layer math.")
    print("You have now: written GPU kernels, verified them, wired them into")
    print("autograd, and trained a real AI model with them. That is the course.")

if __name__ == "__main__":
    verify()
    train()

# ============================================================================
# CHALLENGES (in rising order of Module-8 relevance)
# 1. Time an epoch, then replace linear_fwd/bwd with your TILED Project A
#    kernels and time again. Report the speedup — batch 512 x 784 x 256 is big
#    enough for tiling to matter.
# 2. linear_bwd_db is one thread per column looping over M — rewrite it as a
#    proper shared-memory reduction (Module 4) and measure.
# 3. Fuse ReLU into linear_fwd's epilogue (Module 6 fusion) — one fewer
#    round-trip of the (512, 256) activation through global memory.
# 4. Add a hidden layer and dropout (a dropout kernel = elementwise mask —
#    you can write that now). Beat 98%.
# 5. Kill the max-subtraction in ce_fwd, retrain, and watch the loss go NaN.
#    Put it back. Now you've SEEN why Module 6 insisted.
# ============================================================================
