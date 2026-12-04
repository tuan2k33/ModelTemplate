"""Does the final int8 quantization of the embedding cost the FP16 ConvNeXt accuracy? Same FP16 channels-last backbone, the head trained on
(a) the int8 feat_q embeddings (cached by train.py) and (b) the float embeddings (the final QuantizeLinear removed), CIFAR-100, 3 seeds each,
same split; test accuracy of the float head (no head quantization, so only the embedding differs)."""
import sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np, onnx, tensorrt as trt, torch

import model
from dataset import load
from model import Engine, compile_engine
from train import embed, train_head

model.Engine.DT[trt.float16] = np.float16
model.Engine.TDT[np.float16] = torch.float16
C = Path("cache")
src = Path("weight/backbone/dinov3-convnext-tiny-fp16.onnx")
m = onnx.load(src)
q = next(n for n in m.graph.node if n.op_type == "QuantizeLinear")
m.graph.node.remove(q)
out = m.graph.output[0]
out.name = q.input[0]
out.type.tensor_type.elem_type = onnx.TensorProto.FLOAT16
fe = C / "convnext-fp16-float-out.engine"
if not fe.exists():
    onnx.save(m, C / "convnext-fp16-float-out.onnx")
    compile_engine(C / "convnext-fp16-float-out.onnx", fe)
tr, y, te, yt, classes = load("cifar100")
ff = C / "cifar100-convnext-float.npz"
if ff.exists():
    f = np.load(ff); Xf, Xtf = torch.as_tensor(f["X"], device="cuda"), torch.as_tensor(f["Xt"], device="cuda")
else:
    eng = Engine(fe)
    Xf, Xtf = embed(eng, tr).float(), embed(eng, te).float()
    np.savez(ff, X=Xf.cpu().numpy(), Xt=Xtf.cpu().numpy())
    del eng
f = np.load(C / "cifar100-convnext-None-None.npz")
Xq, Xtq = torch.as_tensor(f["X"], device="cuda"), torch.as_tensor(f["Xt"], device="cuda")
s = float({p.key: p.value for p in m.metadata_props}["feat_scale"])
print("int8 emb vs float emb cos (test):", torch.nn.functional.cosine_similarity(Xtq.float() * s, Xtf).mean().item(),
      "| levels used per dim (median):", int(np.median([len(torch.unique(Xq[:, d])) for d in range(Xq.shape[1])])), flush=True)
yg, ytg = torch.as_tensor(y, device="cuda"), torch.as_tensor(yt, device="cuda")
for seed in (1, 2, 3):
    perm = torch.randperm(len(yg), device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
    nv = len(yg) // 10
    v, t = perm[:nv], perm[nv:]
    res = []
    for name, X, Xt, sc in (("int8", Xq, Xtq, 255.0), ("float", Xf, Xtf, s * 255)):  # same input scale: int8 / 255 ~ float / (s * 255)
        _, head = train_head(X[t], yg[t], X[v], yg[v], len(classes), None, [(1e-3, 10), (5e-4, 10), (1e-4, 10)], X.shape[1] // 2, seed=seed, scale=sc)
        with torch.no_grad():
            res.append(f"{name} {100 * (head(Xt.float() / sc).argmax(1) == ytg).float().mean().item():.2f}%")
    print(f"seed {seed}:", " | ".join(res), flush=True)
