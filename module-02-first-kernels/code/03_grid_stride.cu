// Module 2 — Grid-stride loops + proper timing + effective bandwidth.
// nvcc -arch=sm_75 03_grid_stride.cu -o gs && ./gs
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err), __FILE__, __LINE__);          \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

// Grid-stride: a FIXED number of threads handles ANY size n.
// Each thread processes elements i, i+stride, i+2*stride, ...
// Neighboring threads still touch neighboring addresses -> coalesced (Module 3).
__global__ void addGridStride(const float* a, const float* b, float* c, int n) {
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        c[i] = a[i] + b[i];
    }
}

int main() {
    const int n = 1 << 26;                  // 67M elements, 268 MB per array
    const size_t bytes = n * sizeof(float);

    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    // (Skipping host copies: we only care about kernel timing here.)

    // A good grid-stride launch: enough blocks to fill every SM several times over.
    int threads = 256;
    int devSMs; cudaDeviceGetAttribute(&devSMs, cudaDevAttrMultiProcessorCount, 0);
    int blocks = devSMs * 32;
    printf("GPU has %d SMs -> launching %d blocks x %d threads\n", devSMs, blocks, threads);

    // Warm-up launch (first launch pays one-time init costs — never time it).
    addGridStride<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());

    // Time with CUDA events (GPU-side clocks — CPU timers mislead on async work).
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    const int reps = 20;
    CUDA_CHECK(cudaEventRecord(start));
    for (int r = 0; r < reps; r++) {
        addGridStride<<<blocks, threads>>>(d_a, d_b, d_c, n);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= reps;

    // Effective bandwidth: each element moves 12 bytes (read a, read b, write c).
    double gbPerS = 3.0 * bytes / (ms / 1000.0) / 1e9;
    printf("kernel time:          %.3f ms\n", ms);
    printf("effective bandwidth:  %.0f GB/s (T4 peak is ~300 GB/s)\n", gbPerS);
    printf("Vector add is MEMORY-BOUND: it should reach 70-90%% of peak bandwidth.\n");

    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_c));
    return 0;
}
