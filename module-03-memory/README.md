# Module 3 — GPU Memory: Where Speed Lives

> **Goal:** learn the two ideas that account for most GPU performance wins in AI:
> **coalesced global-memory access** and **shared-memory tiling.**
> Master these and Modules 4–8 will feel like applying the same trick repeatedly.

---

## 3.1 Why memory dominates

A T4 can do ~8 trillion multiplies/second but read only ~75 billion floats/second from
global memory. **Math is ~100× cheaper than data movement.** Most AI kernels (everything
except big matmuls) are *memory-bound*: their run time is literally
`bytes_moved / bandwidth`. So optimizing them = moving fewer bytes, more efficiently.

## 3.2 Rule #1: Coalescing — neighboring threads must read neighboring addresses

When a warp (32 threads) executes a load, the hardware looks at the 32 addresses.

- **Coalesced:** thread *i* reads `a[i]` → 32 consecutive floats = 128 consecutive bytes
  → served by **one or two** memory transactions. Full bandwidth.
- **Strided:** thread *i* reads `a[i * 32]` → addresses spread over 4 KB
  → **32 separate transactions**, 31 of which mostly carry bytes nobody asked for.
  You can lose 10–30× bandwidth.

```
COALESCED (fast)                       STRIDED (slow)
t0 t1 t2 t3 ... t31                    t0        t1        t2
↓  ↓  ↓  ↓      ↓                      ↓         ↓         ↓
[a0|a1|a2|a3|...|a31]  1 transaction   [a0|......|a32|.....|a64|...]  32 transactions
```

**AI consequence:** this is why memory *layout* of tensors matters, and why "just transpose
it" can wreck a kernel. Run [`code/01_coalescing_bench.cu`](code/01_coalescing_bench.cu)
to measure the cliff yourself.

## 3.3 Rule #2: If a block reuses data, stage it in shared memory

Shared memory is a ~48–96 KB scratchpad **on the SM itself** (~10–20× faster than global
memory), visible to all threads of a block. You use it in a 3-beat rhythm:

```cpp
__shared__ float tile[32][32];            // 1. declare (per-block allocation)

tile[threadIdx.y][threadIdx.x] = in[...]; // 2. each thread loads one element
__syncthreads();                          //    wait for ALL threads to finish loading

out[...] = tile[threadIdx.x][threadIdx.y];// 3. compute, reading neighbors' data freely
```

`__syncthreads()` is a barrier for the whole block. Forgetting it = reading garbage that
*sometimes* looks right — the classic CUDA heisenbug. (It must also never sit inside a
branch that only some threads of the block take — that deadlocks.)

### Case study: matrix transpose

`out[col][row] = in[row][col]` — naively, either your reads or your writes must be strided.
Coalescing seems impossible… unless a block:

1. **reads** a 32×32 tile from `in` row-wise (coalesced),
2. parks it in shared memory,
3. **writes** it out row-wise into the transposed position (also coalesced!).

The "corner is turned" *inside* shared memory, where strided access is nearly free.
[`code/02_transpose_shared.cu`](code/02_transpose_shared.cu) implements naive vs tiled —
expect roughly **2–4×** on a T4. One detail worth knowing: the tile is declared
`[32][33]` — the extra column staggers threads across shared-memory *banks* so a column
read doesn't serialize (a **bank conflict**; see the code comments).

## 3.4 The rest of the memory zoo (know they exist)

| Kind | What / when |
|------|-------------|
| **Registers** | Thread-local variables. Fastest. Compiler-managed. Using too many per thread reduces how many warps fit on an SM. |
| **Constant memory** | 64 KB read-only, broadcast-cached — great when all threads read the *same* value (e.g. scalar hyperparameters). |
| **Unified memory** | `cudaMallocManaged` — one pointer usable from CPU *and* GPU; the driver migrates pages on demand. Great for learning/prototyping, often slower than explicit copies in production. See [`code/03_unified_memory.cu`](code/03_unified_memory.cu). |
| **Pinned host memory** | `cudaMallocHost` — non-pageable host RAM; ~2× faster transfers and required for async copies (Module 5). |

## 3.5 Run the code

```
!nvcc -arch=sm_75 01_coalescing_bench.cu -o cb && ./cb
!nvcc -arch=sm_75 02_transpose_shared.cu -o tr && ./tr
!nvcc -arch=sm_75 03_unified_memory.cu  -o um && ./um
```

## Exercises

1. In the coalescing benchmark, try strides 1, 2, 4, 8, 16, 32. Plot (or tabulate)
   bandwidth vs stride. Where does the cliff flatten out, and why 32?
2. In the transpose, change `tile[32][33]` to `tile[32][32]` and re-time. The slowdown
   you observe *is* bank conflicts. Explain it in one sentence in your notes.
3. Predict: is `c[i] = a[i] + b[i]` helped by shared memory? Try it. *(No — each value is
   used once; there's no reuse to exploit. Shared memory earns its keep only on reuse.)*
4. **Stretch:** write a kernel where each thread reads `a[threadIdx.x]` vs one where all
   threads read `a[0]`. Time both. Why is the broadcast case fast despite "conflicting"?
   *(All lanes reading the same address is a broadcast — served in one go.)*

## You're ready to move on when…

- [ ] You can explain coalescing with the warp/transaction picture from memory
- [ ] You can write the load → `__syncthreads()` → use rhythm without a reference
- [ ] You know *when* shared memory helps (reuse) and when it can't (streaming ops)

**Next → [Module 4: Parallel Patterns](../module-04-parallel-patterns/README.md)**
