# Module 7 — Triton: your Module 6 softmax in ~20 lines, no C++.
# Triton programs a BLOCK of data (not a thread); the compiler handles
# coalescing, shared memory, and scheduling. Colab: triton ships with torch.
import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(x_ptr, y_ptr, cols, stride, BLOCK: tl.constexpr):
    # One "program" = one row.  (CUDA translation: program_id == blockIdx.x)
    row = tl.program_id(0)

    # Column offsets for this row. (CUDA: like threadIdx.x spanning the block,
    # except Triton treats the whole tile as one vector.)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols                       # your "if (i < n)" guard

    # Load the row. (CUDA: a coalesced global load — Triton guarantees it.)
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=float("-inf"))

    # The whole Module 6 kernel in three lines — reductions included.
    # (CUDA: your warp-shuffle blockReduce, generated for you.)
    x = x - tl.max(x, axis=0)                # numerical stability
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)

    tl.store(y_ptr + row * stride + offs, y, mask=mask)

def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    y = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(cols)     # one block covers a full row
    softmax_kernel[(rows,)](x, y, cols, x.stride(0), BLOCK=BLOCK)
    return y

if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4096, 1024, device="cuda") * 10

    y = triton_softmax(x)
    ref = torch.softmax(x, dim=-1)
    assert torch.allclose(y, ref, atol=1e-6), "FAIL"
    print("triton softmax matches torch.softmax: PASS")

    # Benchmark both.
    ms_triton = triton.testing.do_bench(lambda: triton_softmax(x))
    ms_torch = triton.testing.do_bench(lambda: torch.softmax(x, dim=-1))
    gb = 2 * x.numel() * 4 / 1e9
    print(f"triton: {ms_triton:.3f} ms ({gb / (ms_triton / 1000):.0f} GB/s)")
    print(f"torch:  {ms_torch:.3f} ms ({gb / (ms_torch / 1000):.0f} GB/s)")
    print("\n~20 lines, competitive with PyTorch's hand-tuned kernel — because you")
    print("already knew WHAT to compute (Module 6); Triton handled the HOW.")
