# Capstone A VALIDATOR — checks your kernels against nn.Linear, then trains an MLP.
# Run after completing the TODOs in linear_layer_starter.py.
import torch
from linear_layer_starter import MyLinear, MyLinearFn

def check(name, a, b, tol=2e-3):
    err = (a - b).abs().max().item()
    status = "PASS" if err < tol else "FAIL"
    print(f"{name:12s} max|err| = {err:.2e}  [{status}]")
    return err < tol

def main():
    torch.manual_seed(0)
    M, K, N = 512, 256, 384
    X = torch.randn(M, K, device="cuda", requires_grad=True)
    ref_layer = torch.nn.Linear(K, N).cuda()

    mine = MyLinear(K, N).cuda()
    with torch.no_grad():
        mine.weight.copy_(ref_layer.weight)
        mine.bias.copy_(ref_layer.bias)

    # ---- forward ----
    X2 = X.detach().clone().requires_grad_(True)
    Y_mine = mine(X)
    Y_ref = ref_layer(X2)
    ok = check("forward", Y_mine, Y_ref)

    # ---- backward ----
    dY = torch.randn_like(Y_ref)
    Y_mine.backward(dY)
    Y_ref.backward(dY)
    ok &= check("dX", X.grad, X2.grad)
    ok &= check("dW", mine.weight.grad, ref_layer.weight.grad)
    ok &= check("db", mine.bias.grad, ref_layer.bias.grad)

    if not ok:
        print("\nFix the failing kernel before proceeding. Debug tips:")
        print("- Test with M=K=N=TILE first (one block, no boundary cases)")
        print("- Then non-multiples of TILE (boundary guards)")
        print("- compute-sanitizer catches out-of-bounds reads/writes")
        return

    # ---- timing vs cuBLAS-backed nn.Linear ----
    import time
    Xb = torch.randn(4096, 1024, device="cuda")
    big_mine = MyLinear(1024, 1024).cuda()
    big_ref = torch.nn.Linear(1024, 1024).cuda()
    for f, label in [(lambda: big_mine(Xb), "yours"), (lambda: big_ref(Xb), "nn.Linear")]:
        f(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50): f()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 50 * 1000
        gflops = 2 * 4096 * 1024 * 1024 / (ms / 1000) / 1e9
        print(f"{label:10s} {ms:7.3f} ms  {gflops:8.1f} GFLOPS")

    # ---- the real test: does a model TRAIN with your kernels? ----
    print("\nTraining a 2-layer MLP with YOUR Linear on synthetic data:")
    model = torch.nn.Sequential(MyLinear(64, 128), torch.nn.ReLU(), MyLinear(128, 1)).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xd = torch.randn(2048, 64, device="cuda")
    yd = (Xd[:, :5].sum(dim=1, keepdim=True) > 0).float()
    for step in range(201):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(Xd), yd)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            print(f"  step {step:3d}  loss {loss.item():.4f}")
    print("Loss decreasing = your forward AND backward kernels are correct enough")
    print("to train a neural network. That is the whole point of this course.")

if __name__ == "__main__":
    main()
