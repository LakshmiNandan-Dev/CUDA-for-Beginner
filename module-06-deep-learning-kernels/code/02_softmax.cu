// Module 6 — Row-wise softmax: one block per row, two block reductions (max, sum).
// This is (a simplified version of) the kernel behind torch.softmax(x, dim=-1).
// nvcc -arch=sm_75 02_softmax.cu -o sm && ./sm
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

// Block-wide reductions built from warp shuffles (Module 4 v3 pattern).
__device__ float warpReduceMax(float v) {
    for (int o = 16; o > 0; o /= 2)
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    return v;
}
__device__ float warpReduceSum(float v) {
    for (int o = 16; o > 0; o /= 2)
        v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// Generic block reduce: warp-reduce, park per-warp results, warp-reduce those.
// The result is left in shared memory slot 0 and broadcast via __syncthreads.
__device__ float blockReduce(float v, bool isMax) {
    __shared__ float shared[THREADS / 32];
    __shared__ float result;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;

    v = isMax ? warpReduceMax(v) : warpReduceSum(v);
    if (lane == 0) shared[warp] = v;
    __syncthreads();

    if (warp == 0) {
        v = (lane < blockDim.x / 32) ? shared[lane]
                                     : (isMax ? -INFINITY : 0.0f);
        v = isMax ? warpReduceMax(v) : warpReduceSum(v);
        if (lane == 0) result = v;
    }
    __syncthreads();
    return result;                        // every thread gets the block-wide answer
}

// One BLOCK handles one ROW (rows are independent -> blocks are independent: perfect fit).
// Threads grid-stride across columns when cols > blockDim.
__global__ void softmax(const float* x, float* y, int rows, int cols) {
    int row = blockIdx.x;
    const float* xr = x + (long)row * cols;
    float* yr = y + (long)row * cols;

    // Pass 1: row max (for numerical stability — exp(large) overflows to inf!)
    float m = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        m = fmaxf(m, xr[c]);
    m = blockReduce(m, true);

    // Pass 2: sum of exp(x - max)
    float s = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        s += expf(xr[c] - m);
    s = blockReduce(s, false);

    // Pass 3: normalize
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        yr[c] = expf(xr[c] - m) / s;
}

int main() {
    // Attention-like shape: batch*heads*seq rows of seq columns.
    const int rows = 4096, cols = 1024;
    const size_t bytes = (size_t)rows * cols * sizeof(float);

    float* h_x = (float*)malloc(bytes);
    float* h_y = (float*)malloc(bytes);
    srand(7);
    for (long i = 0; i < (long)rows * cols; i++)
        h_x[i] = 20.0f * (rand() / (float)RAND_MAX - 0.5f);   // range ±10: unstable without max-trick

    float *d_x, *d_y;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));

    softmax<<<rows, THREADS>>>(d_x, d_y, rows, cols);         // one block per row
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));

    // CPU reference on a few rows.
    bool ok = true;
    for (int r = 0; r < rows && ok; r += 1111) {
        float m = -INFINITY, s = 0.0f;
        for (int c = 0; c < cols; c++) m = fmaxf(m, h_x[(long)r * cols + c]);
        for (int c = 0; c < cols; c++) s += expf(h_x[(long)r * cols + c] - m);
        float rowSum = 0.0f;
        for (int c = 0; c < cols; c++) {
            float ref = expf(h_x[(long)r * cols + c] - m) / s;
            if (fabsf(ref - h_y[(long)r * cols + c]) > 1e-5f) { ok = false; break; }
            rowSum += h_y[(long)r * cols + c];
        }
        if (ok && fabsf(rowSum - 1.0f) > 1e-4f) ok = false;   // rows must sum to 1
    }

    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(s));
    for (int r = 0; r < 20; r++) softmax<<<rows, THREADS>>>(d_x, d_y, rows, cols);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, s, e)); ms /= 20;

    printf("softmax %dx%d: %.3f ms, ~%.0f GB/s  [%s]\n",
           rows, cols, ms, 2.0 * bytes / (ms / 1000.0) / 1e9, ok ? "PASS" : "FAIL");
    printf("Structure: block-per-row, reduce-max, reduce-sum, normalize.\n");
    printf("LayerNorm (next file) is the SAME structure with mean/var instead.\n");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y)); free(h_x); free(h_y);
    return 0;
}
