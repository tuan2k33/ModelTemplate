"""Inputs of the 40 INT8 MatMuls on the 256 calibration images: is the distribution centred on 0, and which channels hold the values the 99.99th
percentile clip cuts? Per layer: clipped fraction, channels holding 90% of the clipped values, channel max / median channel std, tensor centre."""
import sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np, onnx, torch
from onnx import numpy_helper as nh
from PIL import Image
from transformers import AutoModel

import export

m = onnx.load("weight/backbone/dinov3-convnext-tiny-qdq-int8.onnx")
I = {i.name: nh.to_array(i) for i in m.graph.initializer}
amaxs = [127 * float(I[n.input[1]].astype(np.float32).ravel()[0]) for n in m.graph.node if n.op_type == "QuantizeLinear" and n.input[1] in I][:40]
hf = AutoModel.from_pretrained(export.CONVNEXT).eval().cuda().half()
net = export.NHWC(hf).cuda().eval()
files = sorted(Path("data/coco/val2017").glob("*.jpg"))[:export.NCAL]
imgs = torch.stack([torch.as_tensor(np.asarray(Image.open(f).convert("RGB").resize((224, 224), Image.BILINEAR))) for f in files]).cuda()
st = [None] * 40
def hook(i):
    def f(mod, a):
        x = a[0].detach().float().reshape(-1, a[0].shape[-1])
        s = dict(n=x.shape[0], s=x.sum(0), q=(x * x).sum(0), lo=x.min(0).values, hi=x.max(0).values, cl=(x.abs() > amaxs[i]).sum(0).float())
        st[i] = s if st[i] is None else {k: (st[i][k] + v if k in ("n", "s", "q", "cl") else torch.minimum(st[i][k], v) if k == "lo" else torch.maximum(st[i][k], v)) for k, v in s.items()}
    return f
hs = [l.register_forward_pre_hook(hook(i)) for i, l in enumerate(net.linears)]
with torch.no_grad():
    for i in range(0, len(imgs), 32):
        net(imgs[i:i + 32])
for h in hs: h.remove()
print(f"{'layer':>5} {'C':>5} {'amax':>6} {'clip%':>7} {'ch90':>5} {'top ch':>14} {'chmax/medstd':>12} {'|mean|/amax':>11} {'tensor mean/std':>15} {'centre/amax':>11}")
for i, s in enumerate(st):
    n = s["n"]; mu = s["s"] / n; sd = (s["q"] / n - mu ** 2).clamp(min=0).sqrt(); a = amaxs[i]
    cl = s["cl"]; tot = cl.sum().item()
    order = cl.argsort(descending=True); cum = cl[order].cumsum(0) / max(tot, 1)
    ch90 = int((cum < 0.9).sum().item()) + 1 if tot else 0
    top = ",".join(str(int(c)) for c in order[:3].tolist()) if tot else "-"
    chmax = torch.maximum(s["hi"].abs(), s["lo"].abs())
    tm = s["s"].sum() / (n * len(mu)); tsd = (s["q"].sum() / (n * len(mu)) - tm ** 2).sqrt()
    centre = (s["hi"].max() + s["lo"].min()) / 2
    print(f"{i:5d} {len(mu):5d} {a:6.2f} {100 * tot / (n * len(mu)):7.4f} {ch90:5d} {top:>14} {(chmax.max() / sd.median()).item():12.1f} "
          f"{(mu.abs().median() / a).item():11.4f} {tm.item():7.3f}/{tsd.item():<7.3f} {(centre / a).item():11.3f}")
