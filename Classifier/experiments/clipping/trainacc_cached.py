"""Train / val / test accuracy of the 3-seed CIFAR-100 heads on cached engine embeddings (FP16 engine, mixed INT8 engine)."""
import sys
sys.path.insert(0, ".")
import numpy as np, torch
from dataset import load
from train import train_head

tr, y, te, yt, classes = load("cifar100")
yg, ytg = torch.as_tensor(y, device="cuda"), torch.as_tensor(yt, device="cuda")
for name, f in [("FP16 engine", "cache/cifar100-convnext-None-None.npz"), ("mixed INT8 engine", "cache/cifar100-convnext-int8cl.npz")]:
    d = np.load(f); X, Xt = torch.as_tensor(d["X"], device="cuda"), torch.as_tensor(d["Xt"], device="cuda")
    for seed in (1, 2, 3):
        perm = torch.randperm(len(yg), device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
        nv = len(yg) // 10
        v, t = perm[:nv], perm[nv:]
        info, head = train_head(X[t], yg[t], X[v], yg[v], len(classes), None, [(1e-3, 10), (5e-4, 10), (1e-4, 10)], X.shape[1] // 2, seed=seed, scale=255.0)
        with torch.no_grad():
            te_acc = 100 * (head(Xt.float() / 255).argmax(1) == ytg).float().mean().item()
        print(f"{name} seed {seed}: train {100 * info['train_acc']:.2f} (loss {info['train_loss']:.4f})  val {100 * info['val_acc']:.2f}  test {te_acc:.2f}  epochs {info['epochs_run']}", flush=True)
