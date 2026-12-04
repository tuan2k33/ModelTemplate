"""Convex linear probe (multinomial logistic regression, L-BFGS to convergence, L2 picked on val) on cached CIFAR-100 embeddings:
no seed / early-stop luck in the optimizer, so a gap left here is the representation."""
import sys
sys.path.insert(0, ".")
import numpy as np, torch
import torch.nn.functional as F
from dataset import load

tr, y, te, yt, classes = load("cifar100")
yg, ytg = torch.as_tensor(y, device="cuda"), torch.as_tensor(yt, device="cuda")
perm = torch.randperm(len(yg), device="cuda", generator=torch.Generator("cuda").manual_seed(1))
v, t = perm[:len(yg) // 10], perm[len(yg) // 10:]
for name, f in [("FP16 engine", "cifar100-convnext-None-None"), ("FP16 + Clip 99.99 engine", "cifar100-convnext-fp16clip"), ("mixed INT8 engine", "cifar100-convnext-int8cl")]:
    d = np.load(f"cache/{f}.npz")
    X, Xt = torch.as_tensor(d["X"], device="cuda").float() / 127, torch.as_tensor(d["Xt"], device="cuda").float() / 127
    mu, sd = X[t].mean(0), X[t].std(0) + 1e-6
    X, Xt = (X - mu) / sd, (Xt - mu) / sd
    res = []
    for l2 in (1e-5, 1e-4, 3e-4, 1e-3, 3e-3):
        W = torch.zeros(X.shape[1], len(classes), device="cuda", requires_grad=True); b = torch.zeros(len(classes), device="cuda", requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-10, history_size=20, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); loss = F.cross_entropy(X[t] @ W + b, yg[t]) + l2 * (W * W).sum(); loss.backward(); return loss
        for _ in range(4): opt.step(closure)
        with torch.no_grad():
            acc = lambda A, Y: 100 * ((A @ W + b).argmax(1) == Y).float().mean().item()
            res.append((acc(X[v], yg[v]), l2, acc(X[t], yg[t]), acc(Xt, ytg)))
    for va, l2, tra, tea in res:
        print(f"{name:26s} l2 {l2:.0e}: train {tra:.2f}  val {va:.2f}  test {tea:.2f}", flush=True)
    va, l2, tra, tea = max(res)
    print(f"==> {name}: best l2 {l2:.0e} (by val)  train {tra:.2f}  val {va:.2f}  test {tea:.2f}", flush=True)
