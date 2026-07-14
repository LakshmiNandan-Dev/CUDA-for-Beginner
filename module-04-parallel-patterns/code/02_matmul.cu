// Module 4 — Matrix multiply: naive vs shared-memory tiled vs cuBLAS.
// nvcc -arch=sm_75 02_matmul.cu -o mm -lcublas && ./mm
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cublas_v2.h>

#define CUDA_CHECK(call)                                                   \
    do {                                                                   \
        cudaError_t err = (call);                                          \
        if (err != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err), __FILE__, __LINE__);          \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

const int N = 1024;        // C = A @ B, all N x N (row-major)
const int TILE = 32;

// ---- v1 naive: one thread per C element, all reads from global memory. ----
// Each A element ends up read N times across threads -> memory-bound.
__global__ void matmulNaive(const float* A, const float* B, float* C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        float acc = 0.0f;
        for (int k = 0; k < n; k++)
            acc += A[row * n + k] * B[k * n + col];
        C[row * n + col] = acc;
    }
}

// ---- v2 tiled: block stages 32x32 tiles of A and B in shared memory. ----
// Every global load is reused TILE (=32) times from fast memory.
__global__ void matmulTiled(const float* A, const float* B, float* C, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < n / TILE; t++) {          // march along K in tile steps
        // Cooperative load: each thread brings one element of each tile.
        As[threadIdx.y][threadIdx.x] = A[row * n + (t * TILE + threadIdx.x)];
        Bs[threadIdx.y][threadIdx.x] = B[(t * TILE + threadIdx.y) * n + col];
        __syncthreads();                          // tiles fully loaded

        for (int k = 0; k < TILE; k++)            // 32 multiply-adds from SHARED mem
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();                          // don't overwrite tiles early
    }
    C[row * n + col] = acc;
}

typedef void (*Kernel)(const float*, const float*, float*, int);

float timeKernel(Kernel k, const float* A, const float* B, float* C) {
    dim3 threads(TILE, TILE);
    dim3 blocks(N / TILE, N / TILE);
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    k<<<blocks, threads>>>(A, B, C, N);           // warm-up
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(s));
    for (int r = 0; r < 5; r++) k<<<blocks, threads>>>(A, B, C, N);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    return ms / 5.0f;
}

int main() {
    size_t bytes = (size_t)N * N * sizeof(float);
    float *h_A = (float*)malloc(bytes), *h_B = (float*)malloc(bytes);
    float *h_C = (float*)malloc(bytes), *h_ref = (float*)malloc(bytes);
    srand(42);
    for (long i = 0; i < (long)N * N; i++) {
        h_A[i] = (rand() / (float)RAND_MAX - 0.5f);
        h_B[i] = (rand() / (float)RAND_MAX - 0.5f);
    }

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    double flops = 2.0 * N * N * (double)N;       // n^2 outputs x 2n ops each

    // Correctness reference: spot-check 4 elements on the CPU (full CPU matmul is slow).
    matmulTiled<<<dim3(N / TILE, N / TILE), dim3(TILE, TILE)>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    bool ok = true;
    int checks[4][2] = {{0, 0}, {17, 923}, {511, 511}, {1023, 1}};
    for (int c = 0; c < 4; c++) {
        int r = checks[c][0], cl = checks[c][1];
        float ref = 0.0f;
        for (int k = 0; k < N; k++) ref += h_A[r * N + k] * h_B[k * N + cl];
        if (fabsf(ref - h_C[r * N + cl]) > 1e-2f) ok = false;
    }

    float tNaive = timeKernel(matmulNaive, d_A, d_B, d_C);
    float tTiled = timeKernel(matmulTiled, d_A, d_B, d_C);

    // cuBLAS for perspective. (Note: cuBLAS is column-major; computing B^T A^T = (AB)^T
    // trick omitted — for square random matrices we only time it, not verify layout.)
    cublasHandle_t handle; cublasCreate(&handle);
    float alpha = 1.0f, beta = 0.0f;
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
                &alpha, d_B, N, d_A, N, &beta, d_C, N);   // warm-up
    cudaEvent_t s, e; cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int r = 0; r < 5; r++)
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
                    &alpha, d_B, N, d_A, N, &beta, d_C, N);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float tBlas; cudaEventElapsedTime(&tBlas, s, e); tBlas /= 5.0f;

    printf("C = A @ B,  %dx%d fp32   (correctness: %s)\n\n", N, N, ok ? "PASS" : "FAIL");
    printf("v1 naive:   %8.3f ms   %7.1f GFLOPS\n", tNaive, flops / (tNaive / 1000.0) / 1e9);
    printf("v2 tiled:   %8.3f ms   %7.1f GFLOPS   (%.1fx over naive)\n",
           tTiled, flops / (tTiled / 1000.0) / 1e9, tNaive / tTiled);
    printf("cuBLAS:     %8.3f ms   %7.1f GFLOPS   (%.1fx over tiled)\n",
           tBlas, flops / (tBlas / 1000.0) / 1e9, tTiled / tBlas);
    printf("\nThe naive->tiled jump is YOUR optimization. The tiled->cuBLAS gap is\n");
    printf("register blocking, double buffering, tensor cores (see Module 5).\n");

    cublasDestroy(handle);
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B)); CUDA_CHECK(cudaFree(d_C));
    free(h_A); free(h_B); free(h_C); free(h_ref);
    return 0;
}
