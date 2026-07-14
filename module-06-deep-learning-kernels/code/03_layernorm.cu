// Module 6 — LayerNorm: y = (x - mean)/sqrt(var + eps) * gamma + beta, per row.
// Same block-per-row structure as softmax; the reductions compute mean & variance.
// nvcc -arch=sm_75 03_layernorm.cu -o ln && ./ln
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

__device__ float warpReduceSum(float v) {
    for (int o = 16; o > 0; o /= 2)
        v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

__device__ float blockReduceSum(float v) {
    __shared__ float shared[THREADS / 32];
    __shared__ float result;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warpReduceSum(v);
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < blockDim.x / 32) ? shared[lane] : 0.0f;
        v = warpReduceSum(v);
        if (lane == 0) result = v;
    }
    __syncthreads();
    return result;
}

__global__ void layernorm(const float* x, const float* gamma, const float* beta,
                          float* y, int rows, int cols, float eps) {
    int row = blockIdx.x;
    const float* xr = x + (long)row * cols;
    float* yr = y + (long)row * cols;

    // Single pass for sum and sum-of-squares -> mean and E[x^2].
    // (Real libraries often use Welford's algorithm or two passes: E[x^2]-E[x]^2
    // suffers "catastrophic cancellation" when mean >> std. Fine for learning.)
    float sum = 0.0f, sumSq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = xr[c];
        sum += v;
        sumSq += v * v;
    }
    sum = blockReduceSum(sum);
    sumSq = blockReduceSum(sumSq);

    float mean = sum / cols;
    float var = sumSq / cols - mean * mean;
    float invStd = rsqrtf(var + eps);              // rsqrt: fast hardware 1/sqrt

    // Normalize + affine transform (gamma/beta are learned, one per column).
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        yr[c] = (xr[c] - mean) * invStd * gamma[c] + beta[c];
    }
}

int main() {
    const int rows = 4096, cols = 1024;            // e.g. (batch*seq) x hidden
    const float eps = 1e-5f;
    const size_t bytes = (size_t)rows * cols * sizeof(float);

    float* h_x = (float*)malloc(bytes);
    float* h_y = (float*)malloc(bytes);
    float* h_g = (float*)malloc(cols * sizeof(float));
    float* h_b = (float*)malloc(cols * sizeof(float));
    srand(3);
    for (long i = 0; i < (long)rows * cols; i++)
        h_x[i] = 2.0f * (rand() / (float)RAND_MAX) + 1.0f;
    for (int c = 0; c < cols; c++) { h_g[c] = 1.5f; h_b[c] = 0.1f; }

    float *d_x, *d_y, *d_g, *d_b;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_g, cols * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, cols * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g, cols * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, cols * sizeof(float), cudaMemcpyHostToDevice));

    layernorm<<<rows, THREADS>>>(d_x, d_g, d_b, d_y, rows, cols, eps);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));

    // CPU reference on sample rows.
    bool ok = true;
    for (int r = 0; r < rows && ok; r += 777) {
        double mean = 0, var = 0;
        for (int c = 0; c < cols; c++) mean += h_x[(long)r * cols + c];
        mean /= cols;
        for (int c = 0; c < cols; c++) {
            double d = h_x[(long)r * cols + c] - mean;
            var += d * d;
        }
        var /= cols;
        for (int c = 0; c < cols; c++) {
            float ref = (float)((h_x[(long)r * cols + c] - mean) / sqrt(var + eps)
                                * h_g[c] + h_b[c]);
            if (fabsf(ref - h_y[(long)r * cols + c]) > 1e-3f) { ok = false; break; }
        }
    }

    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    CUDA_CHECK(cudaEventRecord(s));
    for (int r = 0; r < 20; r++)
        layernorm<<<rows, THREADS>>>(d_x, d_g, d_b, d_y, rows, cols, eps);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, s, e)); ms /= 20;

    printf("layernorm %dx%d: %.3f ms, ~%.0f GB/s  [%s]\n",
           rows, cols, ms, 2.0 * bytes / (ms / 1000.0) / 1e9, ok ? "PASS" : "FAIL");
    printf("Softmax + LayerNorm + ReLU = you've now written most of a transformer\n");
    printf("block except the matmuls (which cuBLAS handles — Module 4).\n");

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_g)); CUDA_CHECK(cudaFree(d_b));
    free(h_x); free(h_y); free(h_g); free(h_b);
    return 0;
}
