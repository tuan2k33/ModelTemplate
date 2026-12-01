"""Oriented boxes from instance masks, no parameters (GPU, batched). The angle comes from the mask's second moments; the size either
  'moment': sqrt(12) x the standard deviation along each principal axis (the rectangle with the same second moments: smooth, smaller than the object), or
  'extent': min / max of the mask pixels projected on the principal axes (covers the mask), or
  'search' (default): the 'extent' box of least area over 45 angles (2 deg steps) plus the moment angle, i.e. cv2.minAreaRect on the GPU; needed because
  moments carry no angle for square / round / regular shapes (equal variance in every direction).
Masks [K,H,W] in 0..1 -> [K,5]: cx, cy, w, h, angle (radians, of the w side, from the x axis). Run directly: self-check on synthetic rectangles."""
import math

import torch


def obb(m, mode="search", thr=0.5, steps=45):
    K, H, W = m.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=m.device, dtype=torch.float32) + 0.5, torch.arange(W, device=m.device, dtype=torch.float32) + 0.5, indexing="ij")
    w = m.float()
    n = w.sum((1, 2)).clamp(min=1e-6)
    cx, cy = (w * xs).sum((1, 2)) / n, (w * ys).sum((1, 2)) / n
    dx, dy = xs[None] - cx[:, None, None], ys[None] - cy[:, None, None]
    mu20, mu02, mu11 = (w * dx * dx).sum((1, 2)) / n, (w * dy * dy).sum((1, 2)) / n, (w * dx * dy).sum((1, 2)) / n
    a = 0.5 * torch.atan2(2 * mu11, mu20 - mu02)                                       # major axis
    c, s = torch.cos(a)[:, None, None], torch.sin(a)[:, None, None]
    u, v = dx * c + dy * s, -dx * s + dy * c                                           # coordinates along the major / minor axis
    if mode == "moment":
        d = (mu20 - mu02) / 2
        r = torch.sqrt(d * d + mu11 * mu11)
        l1, l2 = (mu20 + mu02) / 2 + r, ((mu20 + mu02) / 2 - r).clamp(min=0)          # eigenvalues = variances along the axes
        return torch.stack([cx, cy, math.sqrt(12) * l1.sqrt(), math.sqrt(12) * l2.sqrt(), a], 1)
    inside = m > thr
    big = torch.finfo(torch.float32).max
    if mode == "search":  # least-area extent box over candidate angles: [K, A]
        cand = torch.cat([a[:, None], torch.arange(steps, device=m.device, dtype=torch.float32)[None].expand(K, -1) * (math.pi / 2 / steps)], 1)
        cs_, sn_ = torch.cos(cand)[:, :, None, None], torch.sin(cand)[:, :, None, None]
        uu, vv = dx[:, None] * cs_ + dy[:, None] * sn_, -dx[:, None] * sn_ + dy[:, None] * cs_
        ins = inside[:, None]
        ext = lambda t: torch.where(ins, t, -big).amax((2, 3)) - torch.where(ins, t, big).amin((2, 3))
        a = cand.gather(1, (ext(uu) * ext(vv)).argmin(1, keepdim=True))[:, 0]
        c, s = torch.cos(a)[:, None, None], torch.sin(a)[:, None, None]
        u, v = dx * c + dy * s, -dx * s + dy * c
    u0, u1 = torch.where(inside, u, big).amin((1, 2)), torch.where(inside, u, -big).amax((1, 2))
    v0, v1 = torch.where(inside, v, big).amin((1, 2)), torch.where(inside, v, -big).amax((1, 2))
    uc, vc = (u0 + u1) / 2, (v0 + v1) / 2                                              # extent centre, back to x / y
    cs, sn = torch.cos(a), torch.sin(a)
    out = torch.stack([cx + uc * cs - vc * sn, cy + uc * sn + vc * cs, u1 - u0 + 1, v1 - v0 + 1, a], 1)
    return torch.where(inside.flatten(1).any(1)[:, None], out, torch.zeros_like(out))  # empty mask -> zeros


def rot_iou(p, g):
    """IoU of two rotated boxes (cx, cy, w, h, angle radians) with OpenCV."""
    import cv2
    ra = ((float(p[0]), float(p[1])), (float(p[2]), float(p[3])), math.degrees(float(p[4])))
    rb = ((float(g[0]), float(g[1])), (float(g[2]), float(g[3])), math.degrees(float(g[4])))
    t, pts = cv2.rotatedRectangleIntersection(ra, rb)
    if t == cv2.INTERSECT_NONE or pts is None:
        return 0.0
    inter = cv2.contourArea(cv2.convexHull(pts))
    return inter / max(ra[1][0] * ra[1][1] + rb[1][0] * rb[1][1] - inter, 1e-6)


def min_area_rect(mask):
    """cv2.minAreaRect of a binary numpy mask as (cx, cy, w, h, angle radians), the reference for COCO (no oriented labels)."""
    import cv2, numpy as np
    pts = np.argwhere(mask)[:, ::-1].astype(np.float32) + 0.5
    if len(pts) < 3:
        return None
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    return cx, cy, w, h, math.radians(ang)


if __name__ == "__main__":  # self-check: rotated filled rectangles must come back with their own centre, size and angle
    import cv2, numpy as np
    H = W = 200
    for cx, cy, w, h, deg in [(100, 100, 120, 40, 0), (90, 110, 120, 40, 30), (100, 100, 80, 30, -60), (100, 100, 60, 60, 20)]:
        img = np.zeros((H, W), np.uint8)
        cv2.fillPoly(img, [cv2.boxPoints(((cx, cy), (w, h), deg)).astype(np.int32)], 1)
        m = torch.from_numpy(img)[None].float()
        for mode in ("search", "extent", "moment"):
            o = obb(m, mode)[0]
            print(f"{mode:6s} true {cx},{cy} {w}x{h} {deg:4d}deg -> {o[0]:.1f},{o[1]:.1f} {o[2]:.1f}x{o[3]:.1f} {math.degrees(o[4]):6.1f}deg  "
                  f"IoU vs truth {rot_iou(o, (cx, cy, w, h, math.radians(deg))):.3f}  vs minAreaRect {rot_iou(o, min_area_rect(img)):.3f}")
