// DEBUGGING LAB — BUG HUNT
// This program centers an array: a[i] -= mean(a). It should print PASS.
// It contains EXACTLY 5 planted bugs. Find them with the tools in DEBUGGING.md.
// nvcc -lineinfo -arch=sm_75 bug_hunt.cu -o hunt && ./hunt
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

const int THREADS = 256;

// Sums the array into *sum: shared-memory tree per block + one atomic per block.
__global__ void sumKernel(const float* a, float* sum, int n) {
    __shared__ float s[THREADS];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    s[tid] = (i < n) ? a[i] : 0.0f;

    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (tid < offset) s[tid] += s[tid + offset];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(sum, s[0]);
}

// Subtracts the mean from every element.
__global__ void centerKernel(float* a, float mean, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    a[i] -= mean;
}

int main() {
    const int n = (1 << 20) + 37;             // 1,048,613 — note: NOT a multiple of 256
    const size_t bytes = n * sizeof(float);

    // Host data + CPU reference answer.
    float* h_a = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);
    double cpuSum = 0.0;
    for (int i = 0; i < n; i++) {
        h_a[i] = sinf(i * 0.001f) * 10.0f + 5.0f;
        cpuSum += h_a[i];
    }
    float cpuMean = (float)(cpuSum / n);

    // Device setup.
    float *d_a, *d_sum;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, n, cudaMemcpyHostToDevice));

    // Compute the mean on the GPU.
    int blocks = n / THREADS;
    sumKernel<<<blocks, THREADS>>>(d_a, d_sum, n);
    CUDA_CHECK(cudaGetLastError());

    float gpuSum;
    CUDA_CHECK(cudaMemcpy(&gpuSum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
    float gpuMean = gpuSum / n;
    printf("mean:  GPU %.6f   CPU %.6f\n", gpuMean, cpuMean);

    // Center the array.
    centerKernel<<<blocks, THREADS>>>(d_a, gpuMean, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_out, d_a, bytes, cudaMemcpyDeviceToHost));

    // Verify against the CPU.
    int firstBad = -1;
    float maxErr = 0.0f;
    for (int i = 0; i < n; i++) {
        float err = fabsf(h_out[i] - (h_a[i] - cpuMean));
        if (err > 1e-3f && firstBad < 0) firstBad = i;
        maxErr = fmaxf(maxErr, err);
    }
    if (firstBad < 0) {
        printf("max error %.6f — PASS. All 5 bugs fixed!\n", maxErr);
    } else {
        printf("FAIL: max error %.4f, first mismatch at index %d (of %d)\n",
               maxErr, firstBad, n);
        printf("(blocks x threads launched = %d — compare that to the index above)\n",
               blocks * THREADS);
    }

    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_sum));
    free(h_a); free(h_out);
    return firstBad < 0 ? 0 : 1;
}
