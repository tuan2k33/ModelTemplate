"""Paired test on the same 10k CIFAR-100 test images: FP16 engine head vs mixed INT8 engine head (same seed/split). McNemar exact (binomial) p."""
import sys, math
sys.path.insert(0, ".")
import numpy as np, torch
from dataset import load
from train import train_head

tr, y, te, yt, classes = load("cifar100")
yg, ytg = torch.as_tensor(y, device="cuda"), torch.as_tensor(yt, device="cuda")
E = {n: np.load(f) for n, f in [("fp16", "cache/cifar100-convnext-None-None.npz"), ("int8", "cache/cifar100-convnext-int8cl.npz")]}
for seed in (1, 2, 3):
    perm = torch.randperm(len(yg), device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
    nv = len(yg) // 10; v, t = perm[:nv], perm[nv:]
    ok = {}
    for n, d in E.items():
        X, Xt = torch.as_tensor(d["X"], device="cuda"), torch.as_tensor(d["Xt"], device="cuda")
        _, head = train_head(X[t], yg[t], X[v], yg[v], len(classes), None, [(1e-3, 10), (5e-4, 10), (1e-4, 10)], X.shape[1] // 2, seed=seed, scale=255.0)
        with torch.no_grad():
            ok[n] = (head(Xt.float() / 255).argmax(1) == ytg).cpu().numpy()
    b, c = int((ok["int8"] & ~ok["fp16"]).sum()), int((~ok["int8"] & ok["fp16"]).sum())
    n = b + c; k = min(b, c)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    print(f"seed {seed}: int8 right / fp16 wrong {b}, fp16 right / int8 wrong {c}, net {b - c} images, McNemar p = {p:.3g}", flush=True)
