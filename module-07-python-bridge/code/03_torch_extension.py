# Module 7 — PyTorch CUDA extension: your own kernel inside a real model, WITH autograd.
# This is the production pattern for custom ops. Colab: works out of the box (needs GPU).
# First run compiles the CUDA code (~1 min); it's cached afterwards.
import torch
from torch.utils.cpp_extension import load_inline

# ---------------------------------------------------------------
# Layer 1: the CUDA kernels (forward AND backward) — pure Module 6 material.
# ---------------------------------------------------------------
cuda_src = r"""
#include <torch/extension.h>

__global__ void relu_fwd_kernel(const float* x, float* y, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaxf(x[i], 0.0f);
}

// dL/dx = dL/dy where x > 0, else 0.
__global__ void relu_bwd_kernel(const float* grad_out, const float* x,
                                float* grad_in, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) grad_in[i] = x[i] > 0.0f ? grad_out[i] : 0.0f;
}

// ---------------------------------------------------------------
// Layer 2: C++ wrappers — torch::Tensor in, torch::Tensor out.
// A Tensor is your d_ pointer plus shape/stride/dtype metadata.
// ---------------------------------------------------------------
torch::Tensor relu_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "float32 only in this demo");

    auto y = torch::empty_like(x);
    long n = x.numel();
    int threads = 256;
    long blocks = (n + threads - 1) / threads;
    // data_ptr<float>() = the raw device pointer you've been cudaMalloc'ing all course.
    relu_fwd_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), n);
    return y;   // no cudaDeviceSynchronize: stay async, like all torch ops
}

torch::Tensor relu_backward(torch::Tensor grad_out, torch::Tensor x) {
    auto grad_in = torch::empty_like(x);
    long n = x.numel();
    int threads = 256;
    long blocks = (n + threads - 1) / threads;
    relu_bwd_kernel<<<blocks, threads>>>(
        grad_out.contiguous().data_ptr<float>(), x.data_ptr<float>(),
        grad_in.data_ptr<float>(), n);
    return grad_in;
}
"""

cpp_src = """
torch::Tensor relu_forward(torch::Tensor x);
torch::Tensor relu_backward(torch::Tensor grad_out, torch::Tensor x);
"""

print("Compiling CUDA extension (first run takes ~1 min)...")
ext = load_inline(
    name="my_relu_ext",
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=["relu_forward", "relu_backward"],
    verbose=False,
)

# ---------------------------------------------------------------
# Layer 3: join autograd, so .backward() Just Works through your kernel.
# ---------------------------------------------------------------
class MyReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)          # backward needs x to know where x > 0
        return ext.relu_forward(x)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        return ext.relu_backward(grad_out, x)

my_relu = MyReLU.apply

# ---------------------------------------------------------------
# Prove it: correctness, gradients, and use inside a real model.
# ---------------------------------------------------------------
x = torch.randn(4096, 4096, device="cuda", requires_grad=True)

# Forward matches PyTorch
assert torch.equal(my_relu(x), torch.relu(x)), "forward mismatch"
print("forward matches torch.relu: PASS")

# Backward matches PyTorch
y1 = my_relu(x).sum();      y1.backward()
g_custom = x.grad.clone();  x.grad = None
y2 = torch.relu(x).sum();   y2.backward()
assert torch.equal(g_custom, x.grad), "backward mismatch"
print("backward matches autograd:  PASS")

# Drop it into an actual model
model = torch.nn.Sequential(
    torch.nn.Linear(784, 256),
).cuda()
h = my_relu(model(torch.randn(32, 784, device="cuda")))   # custom op in the graph
h.sum().backward()                                         # grads flow through it
print("custom CUDA op inside a live model with backprop:  PASS")
print("\nThis 3-layer pattern (kernel -> C++ wrapper -> autograd.Function)")
print("is exactly how FlashAttention and friends ship. You now know it.")
