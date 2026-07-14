// Module 4 — Sum reduction three ways: atomic, shared-memory tree, warp shuffle.
// nvcc -arch=sm_75 01_reduction.cu -o red && ./red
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

// ---- v1: every thread atomicAdds into one float. Correct but serializes. ----
__global__ void reduceAtomic(const float* a, float* sum, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(sum, a[i]);
}

// ---- v2: shared-memory tree. Each block produces ONE partial, then one atomic. ----
__global__ void reduceShared(const float* a, float* sum, int n) {
    __shared__ float s[THREADS];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    s[tid] = (i < n) ? a[i] : 0.0f;          // load my element (0 pads the tail)
    __syncthreads();

    // Tree: halve active threads each step. Offset-halving keeps active
    // threads CONTIGUOUS, so whole warps retire early (no divergence waste).
    for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (tid < offset) s[tid] += s[tid + offset];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(sum, s[0]);      // one atomic per BLOCK, not per thread
}

// ---- v3: warp shuffle. Lanes exchange registers directly; no shared mem for
//          the last 32, no __syncthreads inside a warp. The modern idiom. ----
__device__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;                               // lane 0 holds the warp's sum
}

__global__ void reduceShuffle(const float* a, float* sum, int n) {
    // Grid-stride so each thread accumulates several elements in a REGISTER first
    // (cheapest reduction of all: no communication at all).
    float val = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        val += a[i];

    val = warpReduceSum(val);                 // reduce within each warp

    // First lane of each warp parks its result in shared memory...
    __shared__ float warpSums[THREADS / 32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) warpSums[warp] = val;
    __syncthreads();

    // ...then warp 0 reduces the per-warp partials.
    if (warp == 0) {
        val = (lane < blockDim.x / 32) ? warpSums[lane] : 0.0f;
        val = warpReduceSum(val);
        if (lane == 0) atomicAdd(sum, val);
    }
}

float run(const char* name, void (*k)(const float*, float*, int),
          const float* d_a, float* d_sum, int n, int blocks, double expected) {
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));

    CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(float)));
    k<<<blocks, THREADS>>>(d_a, d_sum, n);    // warm-up + correctness run
    CUDA_CHECK(cudaGetLastError());
    float result;
    CUDA_CHECK(cudaMemcpy(&result, d_sum, sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(s));
    for (int r = 0; r < 10; r++) {
        cudaMemset(d_sum, 0, sizeof(float));
        k<<<blocks, THREADS>>>(d_a, d_sum, n);
    }
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    ms /= 10.0f;

    // fp32 accumulation order differs from CPU; allow small relative error.
    double relErr = fabs(result - expected) / expected;
    printf("%-22s %8.3f ms   sum=%.1f  (%s)\n", name, ms, result,
           relErr < 1e-3 ? "PASS" : "FAIL");
    return ms;
}

int main() {
    const int n = 1 << 24;                    // 16.7M elements
    float* h = (float*)malloc(n * sizeof(float));
    double expected = 0.0;
    for (int i = 0; i < n; i++) { h[i] = 1.0f; expected += 1.0; }  // sum = n, exact in fp32? n<2^24 ok

    float *d_a, *d_sum;
    CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h, n * sizeof(float), cudaMemcpyHostToDevice));

    int blocksFull = (n + THREADS - 1) / THREADS;
    int smCount; cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, 0);

    printf("Summing %d ones (expected %.0f):\n\n", n, expected);
    float t1 = run("v1 atomic-per-thread", reduceAtomic,  d_a, d_sum, n, blocksFull, expected);
    float t2 = run("v2 shared-mem tree",   reduceShared,  d_a, d_sum, n, blocksFull, expected);
    float t3 = run("v3 warp shuffle",      reduceShuffle, d_a, d_sum, n, smCount * 32, expected);

    printf("\nspeedup v1->v2: %.1fx,  v2->v3: %.1fx\n", t1 / t2, t2 / t3);
    printf("This v3 pattern reappears inside softmax & layernorm in Module 6.\n");

    CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_sum)); free(h);
    return 0;
}
