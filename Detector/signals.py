"""Collect every attention signal a frozen D-FINE computes for one image and draw them per detected object, side by side:
  layer k  : the decoder layer's deformable-attention sampling points of the query, splatted with their weights (all heads, all levels)
  aifi     : the encoder's self-attention (stride-32 tokens) from the tokens under the query's points, i.e. which tokens attend alike
  cls      : the encoder's per-cell score of the query's class (enc_outputs_class, finest level)
    python signals.py l [--image 785] [--objects 4]"""
import argparse, zipfile
from pathlib import Path

import cv2, numpy as np, torch
import torch.nn.functional as F
from transformers import DFineForObjectDetection

from model import SIZES, SIDE

ap = argparse.ArgumentParser()
ap.add_argument("size")
ap.add_argument("--image", type=int, default=785, help="COCO val2017 image id")
ap.add_argument("--objects", type=int, default=4)
a = ap.parse_args()

dev = "cuda"
net = DFineForObjectDetection.from_pretrained(SIZES[a.size], attn_implementation="eager").to(dev).half().eval()
rec = []
for layer in net.model.decoder.layers:
    att = layer.encoder_attn
    core = att.ms_deformable_attn_core
    def wrap(value, shapes, loc, w, npl, method, core=core):
        rec.append((loc.float(), w.float(), list(npl), [tuple(int(v) for v in s) for s in shapes]))
        return core(value, shapes, loc, w, npl, method)
    att.ms_deformable_attn_core = wrap
aifi = {}
net.model.encoder.aifi[0].layers[0].self_attn.register_forward_hook(lambda m, i, o: aifi.__setitem__("w", o[1]))

z = zipfile.ZipFile("data/coco/val2017.zip")
img = cv2.imdecode(np.frombuffer(z.read(f"val2017/{a.image:012d}.jpg"), np.uint8), 1)[..., ::-1]
H, W = img.shape[:2]
x = torch.from_numpy(cv2.resize(img, (SIDE, SIDE))).to(dev).permute(2, 0, 1)[None].half() / 255
with torch.no_grad():
    o = net(pixel_values=x, output_attentions=True)
score, idx = o.logits[0].float().sigmoid().flatten().topk(a.objects)
q, c = idx // 80, idx % 80
G = 160  # splat grid


def splat(loc, w):
    """sampling points [P,2] in 0..1 with weights [P] -> G x G density."""
    p = (loc.clamp(0, 0.9999) * G).long()
    d = torch.zeros(G * G, device=dev).index_add_(0, p[:, 1] * G + p[:, 0], w)
    d = d.reshape(1, 1, G, G)
    return F.avg_pool2d(F.pad(d, (2, 2, 2, 2), mode="replicate"), 5, 1)[0, 0]


rows = []
for i, (qi, ci) in enumerate(zip(q.tolist(), c.tolist())):
    maps, labels = [], []
    pts_all = []
    for k, (loc, w, npl, shapes) in enumerate(rec):
        lq, wq = loc[0, qi].reshape(-1, 2), w[0, qi].reshape(-1)  # all heads x points
        maps.append(splat(lq, wq)); labels.append(f"layer {k}")
        pts_all.append((lq, wq))
    # AIFI: stride-32 tokens; seed = the query's sampling points of all layers on that grid, then one step through the attention matrix
    A = aifi["w"][0].float().mean(0)                                   # heads averaged [T,T]
    t = int(A.shape[0] ** 0.5)
    seed = torch.zeros(t * t, device=dev)
    for lq, wq in pts_all:
        p = (lq.clamp(0, 0.9999) * t).long()
        seed.index_add_(0, p[:, 1] * t + p[:, 0], wq)
    maps.append((seed / seed.sum() @ A).reshape(t, t)); labels.append("aifi")
    hw = o.encoder_last_hidden_state[0].shape[-2:]
    maps.append(o.enc_outputs_class[0, :hw[0] * hw[1], ci].float().sigmoid().reshape(*hw)); labels.append(f"cls {net.config.id2label[ci]}")
    tiles = []
    for mp, lb in zip(maps, labels):
        mp = F.interpolate(mp[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        mp = ((mp - mp.min()) / (mp.max() - mp.min() + 1e-9) * 255).byte().cpu().numpy()
        t_ = (img[..., ::-1] * 0.4 + cv2.applyColorMap(mp, cv2.COLORMAP_JET) * 0.6).astype(np.uint8)
        b = (o.pred_boxes[0, qi].float().cpu().numpy() * [W, H, W, H])
        cv2.rectangle(t_, (int(b[0] - b[2] / 2), int(b[1] - b[3] / 2)), (int(b[0] + b[2] / 2), int(b[1] + b[3] / 2)), (255, 255, 255), 2)
        cv2.putText(t_, lb, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        tiles.append(cv2.resize(t_, (W // 2, H // 2)))
    rows.append(np.hstack(tiles))
out = Path(f"out/signals-{a.size}-{a.image}.jpg")
out.parent.mkdir(exist_ok=True)
cv2.imwrite(str(out), np.vstack(rows))
print(out, [f"{net.config.id2label[ci]} {s:.2f}" for ci, s in zip(c.tolist(), score.tolist())])
