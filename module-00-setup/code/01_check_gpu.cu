// Module 0 — Ask the GPU to describe itself.
// Compile & run (Colab T4):  nvcc -arch=sm_75 01_check_gpu.cu -o check_gpu && ./check_gpu
// Every number printed here is explained in Module 1.
#include <cstdio>

int main() {
    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);
    if (deviceCount == 0) {
        printf("No CUDA GPU found. On Colab: Runtime -> Change runtime type -> T4 GPU\n");
        return 1;
    }

    for (int d = 0; d < deviceCount; d++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, d);

        printf("=========== GPU %d ===========\n", d);
        printf("Name:                    %s\n", prop.name);
        printf("Compute capability:      %d.%d  (compile with -arch=sm_%d%d)\n",
               prop.major, prop.minor, prop.major, prop.minor);
        printf("Global memory:           %.1f GB\n", prop.totalGlobalMem / 1e9);
        printf("SMs (multiprocessors):   %d\n", prop.multiProcessorCount);
        printf("Max threads per block:   %d\n", prop.maxThreadsPerBlock);
        printf("Max threads per SM:      %d\n", prop.maxThreadsPerMultiProcessor);
        printf("Warp size:               %d threads\n", prop.warpSize);
        printf("Shared memory per block: %zu KB\n", prop.sharedMemPerBlock / 1024);
        printf("Registers per block:     %d\n", prop.regsPerBlock);
        printf("Memory bus width:        %d-bit\n", prop.memoryBusWidth);
        printf("Peak memory bandwidth:   %.0f GB/s\n",
               2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1e6);
    }
    return 0;
}
