// Module 2 EXERCISE — SAXPY: y = a*x + y  (Single-precision A·X Plus Y)
// Fill in the four TODOs, then:  nvcc -arch=sm_75 04_saxpy_exercise.cu -o saxpy && ./saxpy
// Success = "max error: 0.000000 PASS". Solution: solutions/04_saxpy_solution.cu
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
    // TODO 1: compute this thread's global index i
    //         and, guarded by i < n, do:  y[i] = a * x[i] + y[i];
}

int main() {
    const int n = 1 << 22;
    const size_t bytes = n * sizeof(float);
    const float a = 2.0f;

    float* h_x = (float*)malloc(bytes);
    float* h_y = (float*)malloc(bytes);
    float* h_ref = (float*)malloc(bytes);
    for (int i = 0; i < n; i++) {
        h_x[i] = sinf(i) ;
        h_y[i] = cosf(i);
        h_ref[i] = a * h_x[i] + h_y[i];    // CPU reference answer
    }

    float *d_x, *d_y;
    // TODO 2: cudaMalloc d_x and d_y, then cudaMemcpy h_x -> d_x and h_y -> d_y

    // TODO 3: launch saxpy with 256-thread blocks and enough blocks to cover n
    //         (remember ceiling division), then CUDA_CHECK(cudaGetLastError());

    // TODO 4: copy d_y back into h_y

    float maxErr = 0.0f;
    for (int i = 0; i < n; i++) maxErr = fmaxf(maxErr, fabsf(h_y[i] - h_ref[i]));
    printf("max error: %f %s\n", maxErr, maxErr == 0.0f ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y));
    free(h_x); free(h_y); free(h_ref);
    return 0;
}
