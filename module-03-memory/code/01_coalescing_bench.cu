// Module 3 — Measure the coalescing cliff: same work, different access patterns.
// nvcc -arch=sm_75 01_coalescing_bench.cu -o cb && ./cb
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

// Each thread copies one float, but consecutive threads touch addresses
// `stride` apart. stride=1 -> perfectly coalesced. stride=32 -> worst case.
// (n is the total float count; each variant touches n/stride elements, and we
// normalize bandwidth by bytes actually moved.)
__global__ void strideCopy(const float* in, float* out, int n, int stride) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    long i = (long)t * stride;
    if (i < n) {
        out[i] = in[i];
    }
}

int main() {
    const int n = 1 << 26;                       // 67M floats = 268 MB
    const size_t bytes = (size_t)n * sizeof(float);
    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    printf("stride | elements touched | time (ms) | effective GB/s\n");
    printf("-------+------------------+-----------+---------------\n");

    for (int stride = 1; stride <= 32; stride *= 2) {
        int elems = n / stride;                  // threads needed
        int threads = 256;
        int blocks = (elems + threads - 1) / threads;

        strideCopy<<<blocks, threads>>>(d_in, d_out, n, stride);  // warm-up
        CUDA_CHECK(cudaGetLastError());

        const int reps = 10;
        CUDA_CHECK(cudaEventRecord(start));
        for (int r = 0; r < reps; r++)
            strideCopy<<<blocks, threads>>>(d_in, d_out, n, stride);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        ms /= reps;

        // Useful bytes moved: read + write of the touched elements.
        double gb = 2.0 * elems * sizeof(float) / 1e9;
        printf("%6d | %16d | %9.3f | %8.0f\n", stride, elems, ms, gb / (ms / 1000.0));
    }

    printf("\nstride 1 saturates DRAM; each doubling of stride wastes more of every\n");
    printf("128-byte transaction, so effective bandwidth collapses. THIS is why\n");
    printf("'neighboring threads read neighboring addresses' is CUDA rule #1.\n");

    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out));
    return 0;
}
