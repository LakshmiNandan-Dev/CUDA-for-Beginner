// Module 3 — Unified memory: one pointer for CPU and GPU. Great for prototyping.
// nvcc -arch=sm_75 03_unified_memory.cu -o um && ./um
#include <cstdio>

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err), __FILE__, __LINE__);          \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

__global__ void increment(float* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += 1.0f;
}

int main() {
    const int n = 1 << 20;

    // ONE allocation, visible from both CPU and GPU. No cudaMemcpy anywhere.
    // The driver migrates pages between host RAM and GPU VRAM on demand.
    float* a;
    CUDA_CHECK(cudaMallocManaged(&a, n * sizeof(float)));

    for (int i = 0; i < n; i++) a[i] = (float)i;        // CPU writes it

    increment<<<(n + 255) / 256, 256>>>(a, n);          // GPU updates it
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());                // REQUIRED before CPU reads again

    bool ok = true;
    for (int i = 0; i < n; i++) if (a[i] != i + 1.0f) { ok = false; break; }
    printf("unified memory round-trip: %s\n", ok ? "PASS" : "FAIL");

    printf("\nTrade-off: no explicit copies (simple!), but page migration happens\n");
    printf("on demand and can be slower than a planned cudaMemcpy. Fine for learning\n");
    printf("and prototypes; production DL frameworks manage device memory explicitly.\n");

    CUDA_CHECK(cudaFree(a));
    return 0;
}
