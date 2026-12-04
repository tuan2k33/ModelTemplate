"""DINOv3 ConvNeXt-T backbone, FP16 vs mixed INT8 (both ChannelLastOps --flat engines, same graph and pre-processing):
- embedding cos against each other and against the HF model in FP32, on 64 COCO val2017 images outside calibration and check.npz;
- CIFAR-10 linear probe (5k train / 2k test, the same logistic-regression training on each engine's embeddings).
python experiments/clipping/compare_fp16_int8.py   (from Classifier/)"""
import os, sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np, onnx, torch, torch.nn.functional as F
from PIL import Image

from channellast import rewrite
from dataset import load
from model import MEAN, STD, Engine, compile_engine, infer

import tensorrt as trt
Engine.DT[trt.float16] = np.float16
Engine.TDT[np.float16] = torch.float16
C = Path("cache")
SRC = {"fp16": Path("../../ChannelLastOps/cache/dinov3-convnext-tiny-fp16.onnx"), "int8": Path("weight/backbone/dinov3-convnext-tiny-qdq-int8.onnx")}
scale = float({p.key: p.value for p in onnx.load(SRC["int8"], load_external_data=False).metadata_props}["feat_scale"])
eng = {}
for k, src in SRC.items():
    e = C / f"cmp-{k}.engine"
    if not e.exists():
        if k == "fp16":
            m, _ = rewrite(onnx.load(src), flat=True)
            src = C / "cmp-fp16.onnx"
            onnx.save(m, src)
        compile_engine(src, e)
    eng[k] = Engine(e)


def emb(k, imgs):
    out = []
    for i in range(0, len(imgs), 64):
        y = infer(eng[k], imgs[i:i + 64])[0].astype(np.float32)
        out.append(y * scale if k == "int8" else y)
    return np.concatenate(out)


# 1) fidelity on COCO
from transformers import AutoModel
files = sorted(Path("data/coco/val2017").glob("*.jpg"))[100:164]
imgs = [Image.open(f).convert("RGB").resize((224, 224), Image.BILINEAR) for f in files]
hf = AutoModel.from_pretrained("facebook/dinov3-convnext-tiny-pretrain-lvd1689m", token=os.environ.get("HF_TOKEN")).eval().cuda()
x = torch.tensor(np.stack([np.asarray(i) for i in imgs]), device="cuda").permute(0, 3, 1, 2).float() / 255
x = (x - torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1).float()) / torch.tensor(STD, device="cuda").view(1, 3, 1, 1).float()
with torch.no_grad():
    ref = hf(pixel_values=x).pooler_output.cpu().numpy()
del hf
torch.cuda.empty_cache()
cos = lambda a, b: (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
E = {k: emb(k, imgs) for k in eng}
for a, b in (("fp16", "hf"), ("int8", "hf"), ("fp16", "int8")):
    c = cos(E[a], ref if b == "hf" else E[b])
    print(f"cos({a}, {b}) mean {c.mean():.5f} min {c.min():.5f}", flush=True)

# 2) CIFAR-10 linear probe
tr, yr, te, yt, _ = load("cifar10", 500, 200)
for k in eng:
    a, b = torch.tensor(emb(k, tr), device="cuda"), torch.tensor(emb(k, te), device="cuda")
    mu, sd = a.mean(0), a.std(0) + 1e-6
    a, b = (a - mu) / sd, (b - mu) / sd
    ya, yb = torch.tensor(yr, device="cuda").long(), torch.tensor(yt, device="cuda").long()
    torch.manual_seed(0)
    lin = torch.nn.Linear(a.shape[1], 10).cuda()
    opt = torch.optim.Adam(lin.parameters(), 1e-3, weight_decay=1e-4)
    for _ in range(500):
        opt.zero_grad(); F.cross_entropy(lin(a), ya).backward(); opt.step()
    acc = (lin(b).argmax(1) == yb).float().mean().item()
    print(f"{k}: CIFAR-10 probe {100 * acc:.1f}%", flush=True)
