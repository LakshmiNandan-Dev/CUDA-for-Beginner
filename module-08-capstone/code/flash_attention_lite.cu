// Capstone B STARTER — FlashAttention-lite: O = softmax(Q K^T / sqrt(d)) V
// in ONE kernel, never writing the seq x seq score matrix to global memory.
//
// Fixed: head dim D=64, tiles Br=Bc=32, fp32, one head, seq % 32 == 0.
// The naive 3-kernel baseline below is COMPLETE (it's all Module 4+6 material);
// your job is the four TODOs inside flash_attention_lite().
//
// nvcc -arch=sm_75 flash_attention_lite.cu -o fal && ./fal
// Then validate against PyTorch:  python check_attention.py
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

// ==== KERNELS BEGIN ====  (check_attention.py extracts this section)
#define D  64
#define BR 32
#define BC 32

// ---------------------------------------------------------------------------
// NAIVE BASELINE (complete): materializes S and P in global memory.
// ---------------------------------------------------------------------------
extern "C" __global__ void scores_qkt(const float* Q, const float* K, float* S,
                                      int seq, float scale) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;   // query index
    int col = blockIdx.x * blockDim.x + threadIdx.x;   // key index
    if (row < seq && col < seq) {
        float acc = 0.0f;
        for (int k = 0; k < D; k++) acc += Q[row * D + k] * K[col * D + k];
        S[(long)row * seq + col] = acc * scale;        // seq^2 floats -> DRAM. Ouch.
    }
}

extern "C" __global__ void softmax_rows(float* S, int seq) {
    // One block per row; simple shared-memory reductions (Module 6).
    __shared__ float red[256];
    int row = blockIdx.x, tid = threadIdx.x;
    float* Sr = S + (long)row * seq;

    float m = -INFINITY;
    for (int c = tid; c < seq; c += blockDim.x) m = fmaxf(m, Sr[c]);
    red[tid] = m; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o /= 2) {
        if (tid < o) red[tid] = fmaxf(red[tid], red[tid + o]);
        __syncthreads();
    }
    m = red[0]; __syncthreads();

    float s = 0.0f;
    for (int c = tid; c < seq; c += blockDim.x) s += expf(Sr[c] - m);
    red[tid] = s; __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o /= 2) {
        if (tid < o) red[tid] += red[tid + o];
        __syncthreads();
    }
    s = red[0]; __syncthreads();

    for (int c = tid; c < seq; c += blockDim.x) Sr[c] = expf(Sr[c] - m) / s;
}

extern "C" __global__ void weighted_v(const float* P, const float* V, float* O,
                                      int seq) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;   // output feature (0..D-1)
    if (row < seq && col < D) {
        float acc = 0.0f;
        for (int c = 0; c < seq; c++) acc += P[(long)row * seq + c] * V[c * D + col];
        O[row * D + col] = acc;
    }
}

// ---------------------------------------------------------------------------
// YOUR KERNEL: the whole computation, tiled, with ONLINE SOFTMAX.
//
// Launch: grid = seq/BR blocks, block = dim3(BC, BR) = (32, 32).
//   threadIdx.y (ty) = which query row of the tile I work on
//   threadIdx.x (tx) = which key column of the tile / which output feature
// KEY FACT: threads with the same ty are exactly one WARP (x is fastest-moving),
// so row-wise max/sum can use warp shuffles with no shared memory.
//
// Online softmax recap (Module 6, exercise 5): with running max m and sum l,
// when a new tile gives rowMax:  mNew = max(m, rowMax); corr = exp(m - mNew);
// every previously accumulated exp() and O value gets multiplied by corr.
// ---------------------------------------------------------------------------
extern "C" __global__ void flash_attention_lite(const float* Q, const float* K,
                                                const float* V, float* O,
                                                int seq, float scale) {
    __shared__ float Qs[BR][D];     // 8 KB — this block's 32 query rows
    __shared__ float Ks[BC][D];     // 8 KB — current tile of keys
    __shared__ float Vs[BC][D];     // 8 KB — current tile of values
    __shared__ float S[BR][BC];     // 4 KB — score tile (NEVER goes to DRAM!)

    int tx = threadIdx.x, ty = threadIdx.y;
    int qRow = blockIdx.x * BR + ty;               // my global query row

    // Each thread loads 2 of its row's 64 Q values (tx and tx+32).
    Qs[ty][tx]      = Q[qRow * D + tx];
    Qs[ty][tx + 32] = Q[qRow * D + tx + 32];

    float m  = -INFINITY;                          // running row max
    float l  = 0.0f;                               // running row sum of exp
    float o0 = 0.0f, o1 = 0.0f;                    // my two output accumulators:
                                                   // O[qRow][tx] and O[qRow][tx+32]
    for (int t = 0; t < seq / BC; t++) {
        int kRow = t * BC + ty;                    // cooperative K/V tile load
        Ks[ty][tx]      = K[kRow * D + tx];
        Ks[ty][tx + 32] = K[kRow * D + tx + 32];
        Vs[ty][tx]      = V[kRow * D + tx];
        Vs[ty][tx + 32] = V[kRow * D + tx + 32];
        __syncthreads();

        // TODO 1 — score: sVal = scale * dot(Qs[ty][:], Ks[tx][:])
        //   float sVal = 0.0f;
        //   for (int k = 0; k < D; k++) sVal += Qs[ty][k] * Ks[tx][k];
        //   sVal *= scale;
        float sVal = 0.0f;   // <-- replace

        // TODO 2 — row max via warp butterfly (all 32 lanes end up with the max):
        //   float rowMax = sVal;
        //   for (int o = 16; o > 0; o /= 2)
        //       rowMax = fmaxf(rowMax, __shfl_xor_sync(0xffffffff, rowMax, o));
        //   float mNew = fmaxf(m, rowMax);
        //   float corr = expf(m - mNew);          // rescales all past work
        float mNew = m, corr = 1.0f;   // <-- replace

        // TODO 3 — exponentiate + running sum; park P in shared for the PV product:
        //   float p = expf(sVal - mNew);
        //   float rowSum = p;
        //   for (int o = 16; o > 0; o /= 2)
        //       rowSum += __shfl_xor_sync(0xffffffff, rowSum, o);
        //   l = l * corr + rowSum;
        //   S[ty][tx] = p;
        //   __syncwarp();                          // row = one warp; make p visible
        // <-- replace

        // TODO 4 — accumulate output with the correction factor:
        //   float acc0 = 0.0f, acc1 = 0.0f;
        //   for (int c = 0; c < BC; c++) {
        //       acc0 += S[ty][c] * Vs[c][tx];
        //       acc1 += S[ty][c] * Vs[c][tx + 32];
        //   }
        //   o0 = o0 * corr + acc0;
        //   o1 = o1 * corr + acc1;
        //   m = mNew;
        // <-- replace

        __syncthreads();                           // done with Ks/Vs/S for this tile
    }

    O[qRow * D + tx]      = o0 / l;                // final normalization
    O[qRow * D + tx + 32] = o1 / l;
}
// ==== KERNELS END ====

// ---------------------------------------------------------------------------
// Host: run naive, run flash, compare, benchmark, and show the traffic math.
// ---------------------------------------------------------------------------
float timeMs(void (*run)(int), int seq) {
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    run(seq);                                       // warm-up
    CUDA_CHECK(cudaEventRecord(s));
    for (int r = 0; r < 10; r++) run(seq);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, s, e));
    return ms / 10.0f;
}

float *d_Q, *d_K, *d_V, *d_S, *d_On, *d_Of;

void runNaive(int seq) {
    float scale = 1.0f / sqrtf((float)D);
    dim3 t16(16, 16);
    scores_qkt<<<dim3((seq + 15) / 16, (seq + 15) / 16), t16>>>(d_Q, d_K, d_S, seq, scale);
    softmax_rows<<<seq, 256>>>(d_S, seq);
    weighted_v<<<dim3((D + 15) / 16, (seq + 15) / 16), t16>>>(d_S, d_V, d_On, seq);
}

void runFlash(int seq) {
    float scale = 1.0f / sqrtf((float)D);
    flash_attention_lite<<<seq / BR, dim3(BC, BR)>>>(d_Q, d_K, d_V, d_Of, seq, scale);
}

int main() {
    const int seq = 2048;
    const size_t qkvBytes = (size_t)seq * D * sizeof(float);
    const size_t sBytes = (size_t)seq * seq * sizeof(float);

    float* h = (float*)malloc(qkvBytes);
    CUDA_CHECK(cudaMalloc(&d_Q, qkvBytes)); CUDA_CHECK(cudaMalloc(&d_K, qkvBytes));
    CUDA_CHECK(cudaMalloc(&d_V, qkvBytes)); CUDA_CHECK(cudaMalloc(&d_S, sBytes));
    CUDA_CHECK(cudaMalloc(&d_On, qkvBytes)); CUDA_CHECK(cudaMalloc(&d_Of, qkvBytes));

    srand(11);
    for (int rep = 0; rep < 3; rep++) {
        float* dst = rep == 0 ? d_Q : rep == 1 ? d_K : d_V;
        for (int i = 0; i < seq * D; i++) h[i] = rand() / (float)RAND_MAX - 0.5f;
        CUDA_CHECK(cudaMemcpy(dst, h, qkvBytes, cudaMemcpyHostToDevice));
    }

    runNaive(seq); runFlash(seq);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Compare flash vs naive.
    float* hN = (float*)malloc(qkvBytes);
    float* hF = (float*)malloc(qkvBytes);
    CUDA_CHECK(cudaMemcpy(hN, d_On, qkvBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hF, d_Of, qkvBytes, cudaMemcpyDeviceToHost));
    float maxErr = 0.0f;
    for (int i = 0; i < seq * D; i++) maxErr = fmaxf(maxErr, fabsf(hN[i] - hF[i]));
    printf("seq=%d d=%d   max|flash - naive| = %f  [%s]\n\n", seq, D, maxErr,
           maxErr < 1e-3f ? "PASS" : "FAIL (finish the TODOs!)");

    float tN = timeMs(runNaive, seq);
    float tF = timeMs(runFlash, seq);
    printf("naive (3 kernels, S in DRAM): %8.3f ms\n", tN);
    printf("flash-lite (1 kernel):        %8.3f ms   (%.2fx)\n\n", tF, tN / tF);

    // Naive: read Q,K,V once; S written+read twice (scores->softmax->PV); write O.
    double naiveTraffic = (3.0 * qkvBytes + 4.0 * sBytes + qkvBytes) / 1e6;
    // Flash: read Q once; every Q-block re-reads all of K and V; write O.
    double flashTraffic = (qkvBytes + 2.0 * qkvBytes * (seq / BR) + qkvBytes) / 1e6;
    printf("Global traffic (approx): naive %.0f MB vs flash %.0f MB\n",
           naiveTraffic, flashTraffic);
    printf("The seq^2 score matrix (%.0f MB here) never exists in DRAM for flash —\n",
           sBytes / 1e6);
    printf("and that gap GROWS quadratically with sequence length.\n");

    free(h); free(hN); free(hF);
    return 0;
}
