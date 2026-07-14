# Capstone B VALIDATOR — runs YOUR flash_attention_lite.cu kernel from Python
# (via CuPy RawModule) and checks it against PyTorch's official attention.
# Run in the same directory as flash_attention_lite.cu, on a GPU runtime.
import math
import cupy as cp
import torch

D, BR, BC = 64, 32, 32

def load_kernel():
    src = open("flash_attention_lite.cu").read()
    begin = src.index("// ==== KERNELS BEGIN ====")
    end = src.index("// ==== KERNELS END ====")
    module = cp.RawModule(code=src[begin:end], options=("-std=c++14",))
    return module.get_function("flash_attention_lite")

def main():
    flash = load_kernel()
    torch.manual_seed(0)
    all_ok = True

    for seq in (128, 512, 2048):
        q = torch.randn(seq, D, device="cuda")
        k = torch.randn(seq, D, device="cuda")
        v = torch.randn(seq, D, device="cuda")

        # PyTorch ground truth (batch/head dims added then squeezed).
        ref = torch.nn.functional.scaled_dot_product_attention(
            q[None, None], k[None, None], v[None, None]
        )[0, 0]

        # Run your kernel on the SAME memory (CuPy sees torch's device tensors).
        o = torch.empty_like(q)
        scale = 1.0 / math.sqrt(D)
        flash(
            (seq // BR,), (BC, BR),
            (cp.asarray(q), cp.asarray(k), cp.asarray(v), cp.asarray(o),
             cp.int32(seq), cp.float32(scale)),
        )
        torch.cuda.synchronize()

        err = (o - ref).abs().max().item()
        ok = err < 1e-3
        all_ok &= ok
        print(f"seq={seq:5d}  max|err| vs torch SDPA = {err:.2e}  [{'PASS' if ok else 'FAIL'}]")

    if all_ok:
        print("\nYour single-kernel attention matches PyTorch. You have implemented")
        print("the core of FlashAttention. Put this repo on your resume.")
    else:
        print("\nDebug order: TODO 1 alone (set corr=1, l=rowSum, one tile: seq=32),")
        print("then two tiles (seq=64) to exercise the online-softmax correction.")

if __name__ == "__main__":
    main()
