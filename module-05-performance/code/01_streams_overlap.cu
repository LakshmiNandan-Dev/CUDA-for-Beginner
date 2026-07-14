// Module 5 — Streams: overlap host<->device copies with kernel execution.
// Also demonstrates why pinned memory matters for async copies.
// nvcc -arch=sm_75 01_streams_overlap.cu -o st && ./st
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

// A deliberately compute-heavy elementwise kernel so compute time ~ copy time
// (overlap shows best when the two are comparable).
__global__ void heavyKernel(float* data, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = data[i];
        for (int k = 0; k < 200; k++) x = x * 1.0000001f + 0.0000001f;
        data[i] = x;
    }
}

int main() {
    const int n = 1 << 24;                    // 16.7M floats = 67 MB total
    const size_t bytes = n * sizeof(float);
    const int nStreams = 4;
    const int chunk = n / nStreams;
    const size_t chunkBytes = chunk * sizeof(float);

    // PINNED host memory: page-locked, so the GPU's DMA engine can read it
    // directly. cudaMemcpyAsync from ordinary malloc'd memory silently runs
    // synchronously — the #1 reason people see "streams don't help".
    float* h_pinned;
    CUDA_CHECK(cudaMallocHost(&h_pinned, bytes));
    for (int i = 0; i < n; i++) h_pinned[i] = 1.0f;

    float* d_data;
    CUDA_CHECK(cudaMalloc(&d_data, bytes));

    int threads = 256;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // ---------- Version 1: serial (default stream) ----------
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_data, h_pinned, bytes, cudaMemcpyHostToDevice));
    heavyKernel<<<(n + threads - 1) / threads, threads>>>(d_data, n);
    CUDA_CHECK(cudaMemcpy(h_pinned, d_data, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float msSerial; CUDA_CHECK(cudaEventElapsedTime(&msSerial, start, stop));

    // ---------- Version 2: pipelined across 4 streams ----------
    cudaStream_t streams[nStreams];
    for (int s = 0; s < nStreams; s++) CUDA_CHECK(cudaStreamCreate(&streams[s]));

    CUDA_CHECK(cudaEventRecord(start));
    for (int s = 0; s < nStreams; s++) {
        int offset = s * chunk;
        // Within one stream these three run in order; ACROSS streams they overlap:
        // while stream 0 computes, stream 1's H2D copy is in flight.
        CUDA_CHECK(cudaMemcpyAsync(d_data + offset, h_pinned + offset,
                                   chunkBytes, cudaMemcpyHostToDevice, streams[s]));
        heavyKernel<<<(chunk + threads - 1) / threads, threads, 0, streams[s]>>>(
            d_data + offset, chunk);
        CUDA_CHECK(cudaMemcpyAsync(h_pinned + offset, d_data + offset,
                                   chunkBytes, cudaMemcpyDeviceToHost, streams[s]));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float msStreamed; CUDA_CHECK(cudaEventElapsedTime(&msStreamed, start, stop));

    printf("serial   (1 stream):  %.2f ms\n", msSerial);
    printf("pipelined (%d streams): %.2f ms\n", nStreams, msStreamed);
    printf("speedup: %.2fx from overlapping copy and compute\n\n", msSerial / msStreamed);

    // ---------- Bonus: pinned vs pageable transfer speed ----------
    float* h_pageable = (float*)malloc(bytes);
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_data, h_pageable, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float msPageable; CUDA_CHECK(cudaEventElapsedTime(&msPageable, start, stop));

    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_data, h_pinned, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float msPinned; CUDA_CHECK(cudaEventElapsedTime(&msPinned, start, stop));

    printf("H2D 67MB pageable: %.2f ms (%.1f GB/s)\n", msPageable, bytes / msPageable / 1e6);
    printf("H2D 67MB pinned:   %.2f ms (%.1f GB/s)\n", msPinned, bytes / msPinned / 1e6);
    printf("This is what DataLoader(pin_memory=True) buys PyTorch users.\n");

    for (int s = 0; s < nStreams; s++) CUDA_CHECK(cudaStreamDestroy(streams[s]));
    CUDA_CHECK(cudaFreeHost(h_pinned)); CUDA_CHECK(cudaFree(d_data)); free(h_pageable);
    return 0;
}
