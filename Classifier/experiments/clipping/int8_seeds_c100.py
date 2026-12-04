"""Same 3-seed CIFAR-100 head runs as float_vs_int8_emb.py, on the mixed INT8 channels-last backbone (weight/backbone/dinov3-convnext-tiny-qdq-int8.onnx)."""
import sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np, torch

from dataset import load
from model import Engine, compile_engine
from train import embed, train_head

C = Path("cache")
fe = C / "convnext-int8-cl.engine"
if not fe.exists():
    compile_engine(Path("weight/backbone/dinov3-convnext-tiny-qdq-int8.onnx"), fe)
tr, y, te, yt, classes = load("cifar100")
ff = C / "cifar100-convnext-int8cl.npz"
if ff.exists():
    f = np.load(ff); X, Xt = torch.as_tensor(f["X"], device="cuda"), torch.as_tensor(f["Xt"], device="cuda")
else:
    eng = Engine(fe)
    X, Xt = embed(eng, tr), embed(eng, te)
    np.savez(ff, X=X.cpu().numpy(), Xt=Xt.cpu().numpy())
    del eng
yg, ytg = torch.as_tensor(y, device="cuda"), torch.as_tensor(yt, device="cuda")
for seed in (1, 2, 3):
    perm = torch.randperm(len(yg), device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
    nv = len(yg) // 10
    v, t = perm[:nv], perm[nv:]
    _, head = train_head(X[t], yg[t], X[v], yg[v], len(classes), None, [(1e-3, 10), (5e-4, 10), (1e-4, 10)], X.shape[1] // 2, seed=seed, scale=255.0)
    with torch.no_grad():
        print(f"seed {seed}: int8-backbone {100 * (head(Xt.float() / 255).argmax(1) == ytg).float().mean().item():.2f}%", flush=True)
