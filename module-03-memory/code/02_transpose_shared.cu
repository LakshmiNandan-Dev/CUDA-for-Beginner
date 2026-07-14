// Module 3 — Matrix transpose: naive (strided writes) vs shared-memory tiled.
// The classic demonstration that shared memory lets you "turn the corner" on-chip.
// nvcc -arch=sm_75 02_transpose_shared.cu -o tr && ./tr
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

const int TILE = 32;
const int N = 4096;                       // N x N matrix (64 MB)

// Naive: reads are coalesced (consecutive threads -> consecutive x), but writes
// land a full COLUMN apart in memory -> 32 separate transactions per warp.
__global__ void transposeNaive(const float* in, float* out, int n) {
    int x = blockIdx.x * TILE + threadIdx.x;   // column in `in`
    int y = blockIdx.y * TILE + threadIdx.y;   // row in `in`
    if (x < n && y < n) {
        out[x * n + y] = in[y * n + x];        // strided write!
    }
}

// Tiled: read a 32x32 tile coalesced, transpose it INSIDE shared memory,
// write it out coalesced to the transposed tile position.
__global__ void transposeTiled(const float* in, float* out, int n) {
    // [TILE][TILE+1]: the +1 padding staggers columns across shared-memory banks.
    // Without it, reading a column below hits the same bank 32 times (serialized).
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < n && y < n) {
        tile[threadIdx.y][threadIdx.x] = in[y * n + x];   // coalesced read
    }
    __syncthreads();                                      // whole tile loaded

    // Write to the TRANSPOSED tile position; swap thread roles so that
    // consecutive threadIdx.x again writes consecutive addresses -> coalesced.
    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;
    if (x < n && y < n) {
        out[y * n + x] = tile[threadIdx.x][threadIdx.y];  // strided read, but in FAST memory
    }
}

float timeIt(void (*k)(const float*, float*, int), const float* in, float* out) {
    dim3 threads(TILE, TILE);
    dim3 blocks((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    k<<<blocks, threads>>>(in, out, N);                   // warm-up
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(s));
    for (int r = 0; r < 10; r++) k<<<blocks, threads>>>(in, out, N);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    return ms / 10.0f;
}

int main() {
    size_t bytes = (size_t)N * N * sizeof(float);
    float* h = (float*)malloc(bytes);
    for (long i = 0; i < (long)N * N; i++) h[i] = (float)i;

    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h, bytes, cudaMemcpyHostToDevice));

    float tNaive = timeIt(transposeNaive, d_in, d_out);

    // Verify tiled version, then time it.
    transposeTiled<<<dim3(N / TILE, N / TILE), dim3(TILE, TILE)>>>(d_in, d_out, N);
    CUDA_CHECK(cudaMemcpy(h, d_out, bytes, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int y = 0; y < 64 && ok; y++)
        for (int x = 0; x < 64; x++)
            if (h[y * N + x] != (float)((long)x * N + y)) { ok = false; break; }
    float tTiled = timeIt(transposeTiled, d_in, d_out);

    double gb = 2.0 * bytes / 1e9;   // read once + write once
    printf("matrix: %dx%d floats\n", N, N);
    printf("naive:  %.3f ms  (%.0f GB/s)\n", tNaive, gb / (tNaive / 1000.0));
    printf("tiled:  %.3f ms  (%.0f GB/s)   correctness: %s\n",
           tTiled, gb / (tTiled / 1000.0), ok ? "PASS" : "FAIL");
    printf("speedup: %.2fx from shared-memory tiling\n", tNaive / tTiled);

    CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out)); free(h);
    return 0;
}
