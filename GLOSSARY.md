# Glossary — every scary word in one line

| Term | Plain-English meaning |
|------|----------------------|
| **Host** | The CPU and its RAM. Your `main()` runs here. |
| **Device** | The GPU and its own memory (VRAM). Kernels run here. |
| **Kernel** | A function that runs on the GPU, executed by thousands of threads at once. Marked `__global__`. |
| **Thread** | One worker executing the kernel. Each thread usually handles one data element. |
| **Block (thread block)** | A group of up to 1024 threads that can cooperate via shared memory and `__syncthreads()`. |
| **Grid** | All the blocks launched for one kernel call. |
| **Warp** | 32 threads that execute the *same instruction at the same time*. The hardware's true unit of execution. |
| **SM (Streaming Multiprocessor)** | One "core cluster" of the GPU. Blocks are assigned to SMs. A T4 has 40 SMs. |
| **SIMT** | Single Instruction, Multiple Threads — the GPU execution model (one instruction, a warp of 32 data lanes). |
| **Global memory** | The GPU's main memory (GBs). Big but slow (~400 cycles latency). |
| **Shared memory** | Small (~48–100 KB per SM), fast, on-chip memory shared by threads *in one block*. You manage it manually. |
| **Registers** | Fastest storage, private to each thread. Local variables live here. |
| **Coalescing** | When the 32 threads of a warp read neighboring addresses, the hardware merges them into one memory transaction. The #1 performance rule. |
| **Bank conflict** | Two threads in a warp hitting the same shared-memory bank → serialized access. |
| **Occupancy** | How full each SM is with warps. More resident warps = more ability to hide memory latency. |
| **Latency hiding** | While one warp waits for memory, the SM instantly switches to another warp. GPUs don't avoid latency — they hide it. |
| **`__global__`** | Qualifier: function callable from CPU, runs on GPU (a kernel). |
| **`__device__`** | Qualifier: function callable only from GPU code. |
| **`__syncthreads()`** | Barrier: every thread in the block waits here until all arrive. |
| **`threadIdx / blockIdx / blockDim / gridDim`** | Built-in variables telling each thread *who it is* and *how big the launch is*. |
| **Grid-stride loop** | Pattern letting a fixed number of threads process any-sized array by looping with stride = total threads. |
| **`cudaMemcpy`** | Copy data between host and device memory. |
| **Unified memory (`cudaMallocManaged`)** | Memory automatically migrated between CPU and GPU. Convenient, sometimes slower. |
| **Pinned (page-locked) memory** | Host memory that can't be swapped out; enables fast async transfers. |
| **Stream** | A queue of GPU operations. Different streams can overlap (copy while computing). |
| **Atomic operation** | Read-modify-write that's safe when many threads hit the same address (e.g. `atomicAdd`). |
| **Reduction** | Combining many values into one (sum, max…). Needs care because threads must cooperate. |
| **Tiling** | Loading a small square of a matrix into shared memory so a block can reuse it many times. |
| **Kernel fusion** | Merging several ops (e.g. bias-add + ReLU) into one kernel to avoid extra global-memory round trips. |
| **Memory-bound** | Kernel speed limited by memory bandwidth, not math. Most DL ops except matmul are memory-bound. |
| **Compute-bound** | Kernel speed limited by arithmetic throughput. Big matmuls are compute-bound. |
| **FLOPS** | Floating-point operations per second. A T4 does ~8 TFLOPS fp32. |
| **`nvcc`** | NVIDIA's CUDA compiler. |
| **`nvidia-smi`** | Command-line tool showing GPU model, memory use, utilization. |
| **Compute capability (sm_XX)** | GPU generation/architecture version, e.g. T4 = 7.5 (`sm_75`), A100 = 8.0 (`sm_80`). |
| **cuBLAS / cuDNN** | NVIDIA's hand-tuned libraries for linear algebra / DL primitives. What PyTorch calls for matmul & conv. |
| **Triton** | Python DSL from OpenAI for writing GPU kernels without C++. |
