"""FP16 network with Clip at the 99.99th percentile where the INT8 graph has its Q/DQ (no quantization): clipping vs int8 noise."""
import json, sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np, onnx, torch

import export
from dataset import load
from model import Engine, compile_engine
from train import embed, train_head

C = Path("cache")
P = float(sys.argv[1]) if len(sys.argv) > 1 else 99.99
tag = "fp16clip" if P == 99.99 else f"fp16clip{P:g}"
on, fe, ff = C / f"convnext-{tag}.onnx", C / f"convnext-{tag}.engine", C / f"cifar100-convnext-{tag}.npz"
if not on.exists():
    m, meta = export.convnext(int8=False, clip=True, act_pct=P)
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v if isinstance(v, str) else json.dumps(v))
    onnx.save(export.channels_last(m, C / f"convnext-{tag}.check.npz"), on)
if not fe.exists():
    compile_engine(on, fe)
eng = Engine(fe)
ck = np.load(C / f"convnext-{tag}.check.npz")
got = eng(ck["image"])
got = got[0].astype(np.float32)
ref = ck["feat_q"].astype(np.float32)
print("engine vs onnxruntime cos min", (np.sum(got * ref, 1) / np.linalg.norm(got, axis=1) / np.linalg.norm(ref, axis=1)).min(), flush=True)
tr, y, te, yt, classes = load("cifar100")
if ff.exists():
    f = np.load(ff); X, Xt = torch.as_tensor(f["X"], device="cuda"), torch.as_tensor(f["Xt"], device="cuda")
else:
    X, Xt = embed(eng, tr), embed(eng, te)
    np.savez(ff, X=X.cpu().numpy(), Xt=Xt.cpu().numpy())
del eng
ref = np.load(C / "cifar100-convnext-int8cl.npz")["Xt"].astype(np.float32); cur = Xt.float().cpu().numpy()
print("test emb cos vs int8 pct99.99 mean", (np.sum(cur * ref, 1) / np.linalg.norm(cur, axis=1) / np.linalg.norm(ref, axis=1)).mean(), flush=True)
yg, ytg = torch.as_tensor(y, device="cuda"), torch.as_tensor(yt, device="cuda")
for seed in (1, 2, 3):
    perm = torch.randperm(len(yg), device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
    nv = len(yg) // 10
    v, t = perm[:nv], perm[nv:]
    _, head = train_head(X[t], yg[t], X[v], yg[v], len(classes), None, [(1e-3, 10), (5e-4, 10), (1e-4, 10)], X.shape[1] // 2, seed=seed, scale=255.0)
    with torch.no_grad():
        print(f"seed {seed}: {tag} {100 * (head(Xt.float() / 255).argmax(1) == ytg).float().mean().item():.2f}%", flush=True)
