// Module 1 — Device query with DERIVED numbers: not just specs, but what they imply.
// nvcc -arch=sm_75 01_device_query.cu -o q && ./q
#include <cstdio>

// Rough fp32 CUDA cores per SM for common architectures (enough for teaching purposes).
int coresPerSM(int major, int minor) {
    if (major == 7 && minor == 5) return 64;   // Turing (T4)
    if (major == 7) return 64;                 // Volta
    if (major == 8 && minor == 0) return 64;   // A100
    if (major == 8) return 128;                // Ampere consumer / Ada (L4, RTX 30/40)
    if (major == 9) return 128;                // Hopper (H100)
    return 64;                                 // safe default
}

int main() {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);

    int cores = coresPerSM(p.major, p.minor) * p.multiProcessorCount;
    int maxResident = p.maxThreadsPerMultiProcessor * p.multiProcessorCount;
    double bandwidthGBs = 2.0 * p.memoryClockRate * (p.memoryBusWidth / 8) / 1e6;

    printf("GPU: %s (compute %d.%d)\n\n", p.name, p.major, p.minor);

    printf("-- Raw specs --\n");
    printf("SMs:                       %d\n", p.multiProcessorCount);
    printf("CUDA cores (approx):       %d  (%d per SM)\n", cores, coresPerSM(p.major, p.minor));
    printf("Max threads per block:     %d\n", p.maxThreadsPerBlock);
    printf("Max resident threads/SM:   %d\n", p.maxThreadsPerMultiProcessor);
    printf("Warp size:                 %d\n", p.warpSize);
    printf("Global memory:             %.1f GB\n", p.totalGlobalMem / 1e9);
    printf("Peak memory bandwidth:     %.0f GB/s\n\n", bandwidthGBs);

    printf("-- What this MEANS (Module 1 ideas) --\n");
    printf("Max threads resident at once: %d SMs x %d = %d threads\n",
           p.multiProcessorCount, p.maxThreadsPerMultiProcessor, maxResident);
    printf("That's %.0fx more threads than cores -- the surplus is what HIDES memory latency.\n",
           (double)maxResident / cores);
    printf("Rule of thumb: launch at least ~%d threads to keep this GPU busy.\n", maxResident);
    printf("A block never spans SMs, so blockSize <= %d, and you want gridSize >> %d blocks.\n",
           p.maxThreadsPerBlock, p.multiProcessorCount);
    return 0;
}
