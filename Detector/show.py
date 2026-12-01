"""Side-by-side picture of the three outputs of one size on COCO val images: det boxes | instance masks | oriented boxes (from the masks).
    python show.py m 785 139 632 [--thr 0.5]   -> out/show-m/<id>.jpg"""
import argparse, zipfile
from pathlib import Path

import cv2, numpy as np, torch
import torch.nn.functional as F

from obb import obb
from seg import D, build, cxcywh_xyxy, load

ap = argparse.ArgumentParser()
ap.add_argument("size")
ap.add_argument("ids", nargs="+", type=int)
ap.add_argument("--thr", type=float, default=0.5)
a = ap.parse_args()
fz, head = build(a.size, trt=True)
head.load_state_dict(torch.load(f"weight/seg-{a.size}/head.pt"))
head.eval()
names = fz.net.config.id2label
z = zipfile.ZipFile(D / "val2017.zip")
out = Path(f"out/show-{a.size}")
out.mkdir(parents=True, exist_ok=True)
for i in a.ids:
    img, x = load(z, f"val2017/{i:012d}.jpg")
    H, W = img.shape[:2]
    with torch.no_grad():
        q, logits, boxes, enc, st = fz(x[None].cuda().float() / 255)
        s, c = logits[0].sigmoid().max(-1)
        k = torch.nonzero(s >= a.thr)[:, 0]
        k = k[s[k].argsort(descending=True)]
        with torch.autocast("cuda", dtype=torch.float16):
            ml = head(q, enc, st)[0, k].float()
        b = cxcywh_xyxy(boxes[0, k]) * torch.tensor([W, H, W, H], device="cuda")
        prob = F.interpolate(ml[None], size=(H, W), mode="bilinear", align_corners=False)[0].sigmoid()
        ys, xs = torch.arange(H, device="cuda")[:, None] + 0.5, torch.arange(W, device="cuda")[None] + 0.5
        prob = prob * ((xs[None] >= b[:, 0, None, None]) & (xs[None] <= b[:, 2, None, None]) & (ys[None] >= b[:, 1, None, None]) & (ys[None] <= b[:, 3, None, None]))
        ob = obb(prob).cpu().numpy() if len(k) else np.zeros((0, 5))
    bgr = np.ascontiguousarray(img[..., ::-1])
    det, seg, rot = bgr.copy(), bgr.copy(), bgr.copy()
    m = (prob > 0.5).cpu().numpy()
    for j in range(len(k)):
        col = tuple(int(v) for v in np.random.default_rng(int(c[k[j]]) * 7 + j).integers(60, 255, 3))
        x1, y1, x2, y2 = b[j].int().tolist()
        lab = f"{names[int(c[k[j]])]} {s[k[j]]:.2f}"
        cv2.rectangle(det, (x1, y1), (x2, y2), col, 2)
        cv2.putText(det, lab, (x1 + 2, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        seg[m[j]] = (seg[m[j]] * 0.45 + np.array(col) * 0.55).astype(np.uint8)
        cx, cy, w, h, ang = ob[j]
        cv2.polylines(rot, [cv2.boxPoints(((cx, cy), (w, h), np.degrees(ang))).astype(np.int32)], True, col, 2)
    for t, name in ((det, "det"), (seg, "seg"), (rot, "obb")):
        cv2.putText(t, f"{name} (D-FINE-{a.size})", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / f"{i}.jpg"), np.hstack([det, seg, rot]))
    print(out / f"{i}.jpg", len(k), "objects")
