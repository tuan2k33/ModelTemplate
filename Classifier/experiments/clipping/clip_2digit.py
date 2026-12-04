"""FP16 ConvNeXt in PyTorch (no TensorRT), inputs of chosen MatMul groups clamped to +-amax (the INT8 file's 99.99th-pct amax):
which group carries the gain? Same int8 embedding scale, same 3-seed CIFAR-100 head runs as the engine experiments."""
import sys, time
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np, onnx, torch
from onnx import numpy_helper as nh
from transformers import AutoModel

import export
from dataset import load
from train import train_head

m = onnx.load("weight/backbone/dinov3-convnext-tiny-qdq-int8.onnx")
I = {i.name: nh.to_array(i) for i in m.graph.initializer}
amaxs = [127 * float(I[n.input[1]].astype(np.float32).ravel()[0]) for n in m.graph.node if n.op_type == "QuantizeLinear" and n.input[1] in I][:40]
fs = float({p.key: p.value for p in m.metadata_props}["feat_scale"])
hf = AutoModel.from_pretrained(export.CONVNEXT).eval().cuda().half()
net = export.NHWC(hf).cuda().eval()
fc1 = {id(b.pointwise_conv1) for layers in net.stages for b in layers}
fc2 = {id(b.pointwise_conv2) for layers in net.stages for b in layers}
group = lambda l: "fc1" if id(l) in fc1 else "fc2" if id(l) in fc2 else "stem/down"
print({g: sum(group(l) == g for l in net.linears) for g in ("fc1", "fc2", "stem/down")}, flush=True)
tr, y, te, yt, classes = load("cifar100")
yg, ytg = torch.as_tensor(y, device="cuda"), torch.as_tensor(yt, device="cuda")

def embed(imgs):
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), 128):
            f = net(torch.as_tensor(np.ascontiguousarray(imgs[s:s + 128])).cuda()).float()
            out.append(torch.clamp(torch.round(f / fs), -127, 127).to(torch.int8))
    return torch.cat(out)

import math
floor2 = lambda a: math.floor(a / 10 ** (math.floor(math.log10(a)) - 1)) * 10 ** (math.floor(math.log10(a)) - 1)  # 2 significant digits, rounded down
amax2 = [floor2(a) for a in amaxs]
print("amax -> 2 digits:", ", ".join(f"{a:.3g}->{b:.2g}" for a, b in zip(amaxs, amax2)), flush=True)
for name, groups, amaxs in [("all 2dig", ("fc1", "fc2", "stem/down"), amax2), ("fc1 2dig", ("fc1",), amax2)]:
    t0 = time.time()
    hs = [l.register_forward_pre_hook(lambda mod, a, c=amaxs[i]: (a[0].clamp(-c, c),)) for i, l in enumerate(net.linears) if group(l) in groups]
    X, Xt = embed(tr), embed(te)
    for h in hs: h.remove()
    accs = []
    for seed in (1, 2, 3):
        perm = torch.randperm(len(yg), device="cuda", generator=torch.Generator("cuda").manual_seed(seed))
        nv = len(yg) // 10
        v, t = perm[:nv], perm[nv:]
        _, head = train_head(X[t], yg[t], X[v], yg[v], len(classes), None, [(1e-3, 10), (5e-4, 10), (1e-4, 10)], X.shape[1] // 2, seed=seed, scale=255.0)
        with torch.no_grad():
            accs.append(100 * (head(Xt.float() / 255).argmax(1) == ytg).float().mean().item())
    print(f"clip {name:9s} ({len(hs)} MatMuls): " + " / ".join(f"{a:.2f}" for a in accs) + f"  mean {np.mean(accs):.2f}%  ({time.time() - t0:.0f} s)", flush=True)
