# Capstone A STARTER — nn.Linear from scratch: your kernels + autograd.
# Fill the three TODO kernels. Validate with check_linear.py.
# All shapes row-major: X (M,K), W (N,K), b (N), Y (M,N) — matching nn.Linear.
import torch
from torch.utils.cpp_extension import load_inline

cuda_src = r"""
#include <torch/extension.h>

#define TILE 32

// ---------------------------------------------------------------------------
// Kernel 1 (TODO): fused  Y = X @ W^T + b
// X: (M,K), W: (N,K)  =>  Y[m][n] = sum_k X[m][k] * W[n][k]  + b[n]
// NOTE W is NOT transposed in memory: both X rows and W rows are contiguous,
// so BOTH loads can be coalesced. Adapt your Module 4 tiled matmul:
//   - tile X as before
//   - tile W by ROWS of W (since we need W[n][k])
//   - add b[n] once at the end (fusion! no separate bias kernel)
// ---------------------------------------------------------------------------
__global__ void linear_fwd(const float* X, const float* W, const float* b,
                           float* Y, int M, int K, int N) {
    __shared__ float Xs[TILE][TILE];
    __shared__ float Ws[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;   // m
    int col = blockIdx.x * TILE + threadIdx.x;   // n
    float acc = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; t++) {
        // TODO: load Xs[ty][tx] = X[row][t*TILE + tx]   (guard bounds, else 0)
        //       load Ws[ty][tx] = W[blockIdx.x*TILE + ty][t*TILE + tx]  (guard, else 0)
        //       __syncthreads();
        //       acc += sum over j of Xs[ty][j] * Ws[tx][j];
        //       __syncthreads();
    }
    if (row < M && col < N) {
        Y[row * N + col] = acc + b[col];         // fused bias add
    }
}

// ---------------------------------------------------------------------------
// Kernel 2 (TODO):  dX = dY @ W        dY: (M,N), W: (N,K) => dX: (M,K)
// dX[m][k] = sum_n dY[m][n] * W[n][k]  — a straight tiled matmul, no transpose.
// ---------------------------------------------------------------------------
__global__ void linear_bwd_dx(const float* dY, const float* W,
                              float* dX, int M, int N, int K) {
    // TODO: your Module 4 tiled matmul with A=dY (M,N), B=W (N,K), C=dX (M,K)
}

// ---------------------------------------------------------------------------
// Kernel 3 (TODO):  dW = dY^T @ X      => dW[n][k] = sum_m dY[m][n] * X[m][k]
//                   db = column-sum of dY  => db[n] = sum_m dY[m][n]
// Simplest correct approach: one thread per (n,k) for dW looping over m
// (slow but fine), and a separate reduction kernel for db.
// Better: tiled, and fold db into the dW kernel when k==0. Start simple!
// ---------------------------------------------------------------------------
__global__ void linear_bwd_dw_db(const float* dY, const float* X,
                                 float* dW, float* db, int M, int N, int K) {
    // TODO
}

torch::Tensor linear_forward(torch::Tensor X, torch::Tensor W, torch::Tensor b) {
    TORCH_CHECK(X.is_cuda() && X.is_contiguous());
    TORCH_CHECK(W.is_cuda() && W.is_contiguous());
    int M = X.size(0), K = X.size(1), N = W.size(0);
    auto Y = torch::empty({M, N}, X.options());
    dim3 threads(TILE, TILE);
    dim3 blocks((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    linear_fwd<<<blocks, threads>>>(X.data_ptr<float>(), W.data_ptr<float>(),
                                    b.data_ptr<float>(), Y.data_ptr<float>(), M, K, N);
    return Y;
}

std::vector<torch::Tensor> linear_backward(torch::Tensor dY, torch::Tensor X,
                                           torch::Tensor W) {
    int M = X.size(0), K = X.size(1), N = W.size(0);
    auto dX = torch::zeros({M, K}, X.options());
    auto dW = torch::zeros({N, K}, X.options());
    auto db = torch::zeros({N}, X.options());
    dY = dY.contiguous();

    dim3 threads(TILE, TILE);
    dim3 blocksDx((K + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    linear_bwd_dx<<<blocksDx, threads>>>(dY.data_ptr<float>(), W.data_ptr<float>(),
                                         dX.data_ptr<float>(), M, N, K);
    dim3 blocksDw((K + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    linear_bwd_dw_db<<<blocksDw, threads>>>(dY.data_ptr<float>(), X.data_ptr<float>(),
                                            dW.data_ptr<float>(), db.data_ptr<float>(),
                                            M, N, K);
    return {dX, dW, db};
}
"""

cpp_src = """
torch::Tensor linear_forward(torch::Tensor X, torch::Tensor W, torch::Tensor b);
std::vector<torch::Tensor> linear_backward(torch::Tensor dY, torch::Tensor X, torch::Tensor W);
"""

print("Compiling (first run ~1 min)...")
ext = load_inline(name="my_linear_ext", cpp_sources=cpp_src, cuda_sources=cuda_src,
                  functions=["linear_forward", "linear_backward"], verbose=False)

class MyLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, W, b):
        ctx.save_for_backward(X, W)
        return ext.linear_forward(X, W, b)

    @staticmethod
    def backward(ctx, dY):
        X, W = ctx.saved_tensors
        dX, dW, db = ext.linear_backward(dY, X, W)
        return dX, dW, db

class MyLinear(torch.nn.Module):
    """Drop-in nn.Linear replacement running YOUR kernels."""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.bias = torch.nn.Parameter(torch.zeros(out_features))

    def forward(self, x):
        return MyLinearFn.apply(x.contiguous(), self.weight, self.bias)

if __name__ == "__main__":
    print("Starter loaded. Now run check_linear.py to validate your TODOs.")
