// Module 6 — ReLU: every elementwise DL op is this kernel with a different formula.
// nvcc -arch=sm_75 01_relu.cu -o relu && ./relu
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err), __FILE__, __LINE__);          \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

// Grid-stride elementwise kernel — the exact shape PyTorch uses for these ops.
// Swap the formula on the marked line for: GELU, sigmoid, tanh, scale, dropout...
__global__ void relu(const float* x, float* y, int n) {
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        y[i] = fmaxf(x[i], 0.0f);              // <-- the op. Everything else is plumbing.
    }
}

int main() {
    const int n = 1 << 26;                     // 67M elements
    const size_t bytes = n * sizeof(float);

    float* h_x = (float*)malloc(bytes);
    float* h_y = (float*)malloc(bytes);
    for (int i = 0; i < n; i++) h_x[i] = sinf(i * 0.001f);   // mix of + and -

    float *d_x, *d_y;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));

    int smCount; cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, 0);
    int blocks = smCount * 32, threads = 256;

    relu<<<blocks, threads>>>(d_x, d_y, n);    // warm-up
    CUDA_CHECK(cudaGetLastError());

    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(s));
    for (int r = 0; r < 20; r++) relu<<<blocks, threads>>>(d_x, d_y, n);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, s, e)); ms /= 20;

    CUDA_CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int i = 0; i < n; i += 9973)          // spot check
        if (h_y[i] != fmaxf(h_x[i], 0.0f)) { ok = false; break; }

    // 8 bytes/element (read x, write y). ReLU's speed IS its memory traffic.
    printf("ReLU on %d elements: %.3f ms, %.0f GB/s  [%s]\n",
           n, ms, 2.0 * bytes / (ms / 1000.0) / 1e9, ok ? "PASS" : "FAIL");
    printf("1 FLOP per 8 bytes -> hopelessly memory-bound. Remember this for fusion.\n");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y)); free(h_x); free(h_y);
    return 0;
}
