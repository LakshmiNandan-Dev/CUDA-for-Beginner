// Module 2 — Hello kernel: launch config and thread identity.
// nvcc -arch=sm_75 01_hello_kernel.cu -o hello && ./hello
#include <cstdio>

__global__ void hello() {
    // Every one of the launched threads runs this SAME function.
    // They differ only in these built-in "who am I" variables:
    int globalId = blockIdx.x * blockDim.x + threadIdx.x;
    printf("block %d, thread %d  ->  global id %d\n",
           blockIdx.x, threadIdx.x, globalId);
}

int main() {
    printf("Launching <<<2 blocks, 4 threads each>>> = 8 threads total\n\n");
    hello<<<2, 4>>>();

    // Kernel launches are ASYNC: without this line, main() could exit
    // before the GPU prints anything. Try commenting it out!
    cudaDeviceSynchronize();

    printf("\nNote: blocks may print in any order (they're independent),\n");
    printf("but threads within a block print in warp order.\n");
    return 0;
}
