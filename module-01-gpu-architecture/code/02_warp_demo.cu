// Module 1 — Make warps visible, and measure the cost of warp divergence.
// nvcc -arch=sm_75 02_warp_demo.cu -o w && ./w
#include <cstdio>

// Part 1: which warp does each thread belong to?
__global__ void whoAmI() {
    int warpId = threadIdx.x / 32;   // threads 0-31 = warp 0, 32-63 = warp 1, ...
    int lane   = threadIdx.x % 32;   // position within the warp
    // Print only lanes 0 and 31 of each warp to keep output readable.
    if (lane == 0 || lane == 31) {
        printf("thread %3d -> warp %d, lane %2d\n", threadIdx.x, warpId, lane);
    }
}

// Part 2: divergence WITHIN a warp — even/odd lanes take different paths,
// so the hardware runs both paths one after the other.
__global__ void divergent(float* out, int iters) {
    float x = threadIdx.x;
    if (threadIdx.x % 2 == 0) {                       // splits every warp in half
        for (int i = 0; i < iters; i++) x = x * 1.0000001f + 0.5f;
    } else {
        for (int i = 0; i < iters; i++) x = x * 0.9999999f - 0.5f;
    }
    out[threadIdx.x + blockIdx.x * blockDim.x] = x;
}

// Same total work, but the branch is uniform PER WARP (all 32 lanes agree),
// so no serialization happens.
__global__ void uniform(float* out, int iters) {
    float x = threadIdx.x;
    if ((threadIdx.x / 32) % 2 == 0) {                // whole warps take one path
        for (int i = 0; i < iters; i++) x = x * 1.0000001f + 0.5f;
    } else {
        for (int i = 0; i < iters; i++) x = x * 0.9999999f - 0.5f;
    }
    out[threadIdx.x + blockIdx.x * blockDim.x] = x;
}

float timeKernel(void (*kernel)(float*, int), float* out, int iters, int blocks, int threads) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    kernel<<<blocks, threads>>>(out, iters);          // warm-up
    cudaEventRecord(start);
    for (int r = 0; r < 10; r++) kernel<<<blocks, threads>>>(out, iters);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms; cudaEventElapsedTime(&ms, start, stop);
    return ms / 10.0f;
}

int main() {
    printf("=== Part 1: threads are grouped into warps of 32 ===\n");
    whoAmI<<<1, 128>>>();
    cudaDeviceSynchronize();

    printf("\n=== Part 2: warp divergence cost ===\n");
    int blocks = 1024, threads = 256, iters = 10000;
    float* out; cudaMalloc(&out, blocks * threads * sizeof(float));

    float tDiv = timeKernel(divergent, out, iters, blocks, threads);
    float tUni = timeKernel(uniform,   out, iters, blocks, threads);
    printf("divergent branch (splits warps): %.3f ms\n", tDiv);
    printf("uniform branch  (whole warps):   %.3f ms\n", tUni);
    printf("slowdown from divergence:        %.2fx\n", tDiv / tUni);

    cudaFree(out);
    return 0;
}
