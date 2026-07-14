// Module 2 SOLUTION — SAXPY: y = a*x + y
// nvcc -arch=sm_75 04_saxpy_solution.cu -o saxpy && ./saxpy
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

__global__ void saxpy(float a, const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;      // TODO 1
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

int main() {
    const int n = 1 << 22;
    const size_t bytes = n * sizeof(float);
    const float a = 2.0f;

    float* h_x = (float*)malloc(bytes);
    float* h_y = (float*)malloc(bytes);
    float* h_ref = (float*)malloc(bytes);
    for (int i = 0; i < n; i++) {
        h_x[i] = sinf(i);
        h_y[i] = cosf(i);
        h_ref[i] = a * h_x[i] + h_y[i];
    }

    float *d_x, *d_y;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));                // TODO 2
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y, bytes, cudaMemcpyHostToDevice));

    int threads = 256;                                  // TODO 3
    int blocks = (n + threads - 1) / threads;
    saxpy<<<blocks, threads>>>(a, d_x, d_y, n);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));  // TODO 4

    float maxErr = 0.0f;
    for (int i = 0; i < n; i++) maxErr = fmaxf(maxErr, fabsf(h_y[i] - h_ref[i]));
    printf("max error: %f %s\n", maxErr, maxErr == 0.0f ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y));
    free(h_x); free(h_y); free(h_ref);
    return 0;
}
