// Module 2 — Vector addition: the complete 5-step CUDA pattern, done properly.
// nvcc -arch=sm_75 02_vector_add.cu -o va && ./va
#include <cstdio>
#include <cstdlib>
#include <cmath>

// Error-checking macro — use it on EVERY cuda call, always. (See README 2.4)
#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err), __FILE__, __LINE__);          \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // my global index
    if (i < n) {                                    // guard: last block may overhang
        c[i] = a[i] + b[i];
    }
}

int main() {
    const int n = 1 << 20;                 // 1,048,576 elements
    const size_t bytes = n * sizeof(float);

    // ---- Step 0: prepare input data on the CPU (host) ----
    float* h_a = (float*)malloc(bytes);
    float* h_b = (float*)malloc(bytes);
    float* h_c = (float*)malloc(bytes);
    for (int i = 0; i < n; i++) { h_a[i] = i * 0.5f; h_b[i] = i * 2.0f; }

    // ---- Step 1: allocate GPU (device) memory ----
    // Convention: h_ prefix = host pointer, d_ prefix = device pointer.
    // NEVER dereference a d_ pointer on the CPU — it's an address in GPU memory!
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));

    // ---- Step 2: copy inputs host -> device ----
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    // ---- Step 3: launch the kernel ----
    int threads = 256;
    int blocks = (n + threads - 1) / threads;       // ceiling division: covers all n
    vectorAdd<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());                 // catch bad launch configs

    // ---- Step 4: copy result device -> host (this also waits for the kernel) ----
    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    // ---- Verify against the CPU (ALWAYS verify your kernels) ----
    float maxErr = 0.0f;
    for (int i = 0; i < n; i++) {
        maxErr = fmaxf(maxErr, fabsf(h_c[i] - (h_a[i] + h_b[i])));
    }
    printf("n = %d, launched %d blocks x %d threads = %d threads\n",
           n, blocks, threads, blocks * threads);
    printf("max error vs CPU: %f  %s\n", maxErr, maxErr == 0.0f ? "PASS" : "FAIL");

    // ---- Step 5: free everything ----
    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_c));
    free(h_a); free(h_b); free(h_c);
    return 0;
}
