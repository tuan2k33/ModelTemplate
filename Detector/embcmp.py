"""How far D-FINE-seg's fine-tuned detector drifted from the original D-FINE, tensor by tensor, on COCO val images:
per level (backbone stages, encoder PAN maps) and for the decoder queries (matched by box IoU >= 0.7 and class): cosine, relative L2, and the R^2 of a
linear map original -> theirs fitted on the first images and scored on the rest (high R^2 = a 1x1 adapter could bridge them).
    python embcmp.py l [--images 50]"""
import argparse, zipfile

import cv2, numpy as np, torch
import torch.nn.functional as F

from model import SIDE
from seg import Frozen, box_iou, cxcywh_xyxy

ap = argparse.ArgumentParser()
ap.add_argument("size")
ap.add_argument("--images", type=int, default=50)
ap.add_argument("--fit", type=float, default=0.6, help="share of the images used to fit the linear map")
a = ap.parse_args()

A, B = Frozen(a.size), Frozen(a.size, theirs=True)
z = zipfile.ZipFile("data/coco/val2017.zip")
names = sorted(n for n in z.namelist() if n.endswith(".jpg"))[:a.images]
feats = {}  # name -> list of ([N, C] original, [N, C] theirs) per image
for n in names:
    img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), 1)[..., ::-1]
    x = torch.from_numpy(cv2.resize(img, (SIDE, SIDE))).permute(2, 0, 1)[None].cuda().float() / 255
    qa, la, ba, ea, sa = A(x)
    qb, lb, bb, eb, sb = B(x)
    for k, (u, v) in enumerate(zip(sa, sb)):
        feats.setdefault(f"backbone stage {k + 1} (s{4 * 2 ** k})", []).append((u[0].flatten(1).T, v[0].flatten(1).T))
    for k, (u, v) in enumerate(zip(ea, eb)):
        feats.setdefault(f"encoder PAN {k} ({tuple(u.shape[-2:])})", []).append((u[0].flatten(1).T, v[0].flatten(1).T))
    # queries: the kept detections of each model, paired by box and class
    ka, kb = la[0].sigmoid().max(-1), lb[0].sigmoid().max(-1)
    ia, ib = torch.nonzero(ka.values > 0.3)[:, 0], torch.nonzero(kb.values > 0.3)[:, 0]
    if len(ia) and len(ib):
        iou = box_iou(cxcywh_xyxy(ba[0, ia]), cxcywh_xyxy(bb[0, ib]))
        iou[ka.indices[ia][:, None] != kb.indices[ib][None]] = 0
        best, j = iou.max(1)
        keep = best >= 0.7
        feats.setdefault("decoder queries (matched)", []).append((qa[0, ia[keep]], qb[0, ib[j[keep]]]))

nf = int(len(names) * a.fit)
print(f"{a.size}: {len(names)} images, linear map fitted on {nf}, scored on {len(names) - nf}")
print(f"{'tensor':34s} {'cos':>6s} {'rel L2':>7s} {'R2 lin':>7s}  (rows)")
for k, pairs in feats.items():
    u = torch.cat([p[0] for p in pairs]); v = torch.cat([p[1] for p in pairs])
    cos = F.cosine_similarity(u, v, dim=1).mean().item()
    rel = ((u - v).norm() / v.norm()).item()
    tr = sum(len(p[0]) for p in pairs[:nf]) if k.startswith("decoder") else sum(len(p[0]) for p in pairs[:nf])
    ut, vt, us, vs = u[:tr], v[:tr], u[tr:], v[tr:]
    if len(us) < 10 or len(ut) < u.shape[1]:
        print(f"{k:34s} {cos:6.3f} {rel:7.3f} {'-':>7s}  ({len(u)})")
        continue
    ones = lambda t: torch.cat([t, torch.ones(len(t), 1, device=t.device)], 1)
    Xt = ones(ut).double()
    W = torch.linalg.solve(Xt.T @ Xt + 1e-3 * torch.eye(Xt.shape[1], device=Xt.device, dtype=Xt.dtype), Xt.T @ vt.double())
    pred = ones(us).double() @ W
    r2 = 1 - ((pred - vs.double()) ** 2).sum() / ((vs.double() - vs.double().mean(0)) ** 2).sum()
    print(f"{k:34s} {cos:6.3f} {rel:7.3f} {r2.item():7.3f}  ({len(u)})")
