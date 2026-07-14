// Module 6 — Kernel fusion: y = relu(x + bias) as TWO kernels vs ONE.
// Memory-bound ops speed up ~proportionally to the traffic you delete.
// This tiny example is the same principle as FlashAttention.
// nvcc -arch=sm_75 04_fused_bias_relu.cu -o fbr && ./fbr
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

// x is (rows x cols), bias is (cols) added to every row — a Linear layer's epilogue.

// ---- Unfused, as a framework without a fuser would run it ----
__global__ void addBias(const float* x, const float* bias, float* tmp,
                        int rows, int cols) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long n = (long)rows * cols;
    if (i < n) tmp[i] = x[i] + bias[i % cols];
}
__global__ void reluKernel(const float* tmp, float* y, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaxf(tmp[i], 0.0f);
}

// ---- Fused: the intermediate never exists in global memory ----
__global__ void fusedBiasRelu(const float* x, const float* bias, float* y,
                              int rows, int cols) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long n = (long)rows * cols;
    if (i < n) y[i] = fmaxf(x[i] + bias[i % cols], 0.0f);
}

int main() {
    const int rows = 8192, cols = 4096;         // 33.5M elements, 134 MB
    const long n = (long)rows * cols;
    const size_t bytes = n * sizeof(float);

    float *d_x, *d_bias, *d_tmp, *d_y;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_bias, cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tmp, bytes));      // the wasteful intermediate
    CUDA_CHECK(cudaMalloc(&d_y, bytes));

    // Fill on-device with a quick init kernel-substitute (memset-ish is fine here;
    // values don't matter for timing, correctness is checked separately below).
    CUDA_CHECK(cudaMemset(d_x, 0x3f, bytes));           // ~0.75 pattern floats
    CUDA_CHECK(cudaMemset(d_bias, 0x3d, cols * sizeof(float)));

    int threads = 256;
    long blocks = (n + threads - 1) / threads;

    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));

    // Warm-ups
    addBias<<<blocks, threads>>>(d_x, d_bias, d_tmp, rows, cols);
    reluKernel<<<blocks, threads>>>(d_tmp, d_y, n);
    fusedBiasRelu<<<blocks, threads>>>(d_x, d_bias, d_y, rows, cols);
    CUDA_CHECK(cudaGetLastError());

    // ---- Time unfused (2 kernels, tmp round-trips through global memory) ----
    CUDA_CHECK(cudaEventRecord(s));
    for (int r = 0; r < 20; r++) {
        addBias<<<blocks, threads>>>(d_x, d_bias, d_tmp, rows, cols);
        reluKernel<<<blocks, threads>>>(d_tmp, d_y, n);
    }
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float msUnfused; CUDA_CHECK(cudaEventElapsedTime(&msUnfused, s, e));
    msUnfused /= 20;

    // ---- Time fused (1 kernel) ----
    CUDA_CHECK(cudaEventRecord(s));
    for (int r = 0; r < 20; r++)
        fusedBiasRelu<<<blocks, threads>>>(d_x, d_bias, d_y, rows, cols);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float msFused; CUDA_CHECK(cudaEventElapsedTime(&msFused, s, e));
    msFused /= 20;

    // Correctness: compare fused vs unfused outputs.
    float* h1 = (float*)malloc(bytes);
    float* h2 = (float*)malloc(bytes);
    addBias<<<blocks, threads>>>(d_x, d_bias, d_tmp, rows, cols);
    reluKernel<<<blocks, threads>>>(d_tmp, d_y, n);
    CUDA_CHECK(cudaMemcpy(h1, d_y, bytes, cudaMemcpyDeviceToHost));
    fusedBiasRelu<<<blocks, threads>>>(d_x, d_bias, d_y, rows, cols);
    CUDA_CHECK(cudaMemcpy(h2, d_y, bytes, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (long i = 0; i < n; i += 10007) if (h1[i] != h2[i]) { ok = false; break; }

    printf("y = relu(x + bias),  %dx%d fp32   [%s]\n\n", rows, cols, ok ? "PASS" : "FAIL");
    printf("unfused (2 kernels): %.3f ms   traffic: ~16 B/elem (x,tmp write, tmp read, y)\n", msUnfused);
    printf("fused   (1 kernel):  %.3f ms   traffic:  ~8 B/elem (x read, y write)\n", msFused);
    printf("speedup: %.2fx  — roughly the traffic ratio, because the op is memory-bound.\n",
           msUnfused / msFused);
    printf("\nScale this idea up (fuse matmul+softmax+matmul, tile so the big\n");
    printf("intermediate never hits DRAM) and you have FlashAttention.\n");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_tmp)); CUDA_CHECK(cudaFree(d_y));
    free(h1); free(h2);
    return 0;
}
