"""Instance masks from a frozen D-FINE with nothing trained: the last decoder layer's cross-attention output of a query is a weighted mean of the encoder
feature vectors it sampled (D-FINE has no value projection), i.e. a prototype of the object in feature space. Mask = per-head cosine similarity between
that prototype and every pixel of the finest encoder map, kept inside the (slightly grown) box. COCO val2017 mask AP with pycocotools.
    python zs.py n [--limit 500] [--mode box|sim] [--thr 0.5] [--show 8]"""
import argparse, json, zipfile
from pathlib import Path

import cv2, numpy as np, torch
import torch.nn.functional as F
from pycocotools import mask as mu
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from transformers import DFineForObjectDetection

from model import SIZES, SIDE

ap = argparse.ArgumentParser()
ap.add_argument("size")
ap.add_argument("--limit", type=int, default=500)
ap.add_argument("--mode", default="sim", choices=["box", "sim", "ring", "pts", "cls"], help="box: the filled box (baseline); sim: query prototype similarity; ring: box centre vs a ring around the box; pts: features at the decoder's sampling points (all layers) vs the ring; cls: the encoder's per-cell score of the query's class")
ap.add_argument("--thr", type=float, default=0.5, help="sim: keep pixels above this fraction of the in-box similarity range")
ap.add_argument("--grow", type=float, default=0.1, help="box grown by this fraction per side before cutting the mask")
ap.add_argument("--top", type=int, default=100)
ap.add_argument("--feat", default="pan", choices=["pan", "s1", "s2", "mix"], help="ring / pts feature map: encoder (pan, stride 8 or 16), backbone stage 1 (s1, stride 4) or 2 (s2, stride 8), mix = s1 + pan")
ap.add_argument("--show", type=int, default=0, help="save this many images with masks to out/zs/")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
net = DFineForObjectDetection.from_pretrained(SIZES[a.size]).to(dev).half().eval()
proto, rec = {}, []
net.model.decoder.layers[-1].encoder_attn.register_forward_hook(lambda m, i, o: proto.__setitem__("p", o[0]))
stage = {}
for k_, st in enumerate(net.model.backbone.model.encoder.stages[:2]):
    st.register_forward_hook(lambda m, i, o, k_=k_: stage.__setitem__(k_, o))
for layer in net.model.decoder.layers:  # keep every layer's sampling points and weights
    def wrap(value, shapes, loc, w, npl, method, core=layer.encoder_attn.ms_deformable_attn_core):
        rec.append((loc, w))
        return core(value, shapes, loc, w, npl, method)
    layer.encoder_attn.ms_deformable_attn_core = wrap
heads = net.model.decoder.layers[-1].encoder_attn.n_heads

D = Path("data/coco")
ann, z = COCO(str(D / "instances_val2017.json")), zipfile.ZipFile(D / "val2017.zip")
cat = sorted(ann.getCatIds())
names = sorted(n for n in z.namelist() if n.endswith(".jpg"))[:a.limit]
res, out = [], Path(f"out/zs-{a.size}-{a.mode}")
if a.show:
    out.mkdir(parents=True, exist_ok=True)
for k, n in enumerate(names):
    img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), 1)[..., ::-1]
    H, W = img.shape[:2]
    x = torch.from_numpy(cv2.resize(img, (SIDE, SIDE))).to(dev).permute(2, 0, 1)[None].half() / 255
    rec.clear()
    with torch.no_grad():
        o = net(pixel_values=x, output_hidden_states=True)
    score, idx = o.logits[0].float().sigmoid().flatten().topk(a.top)
    q, c = idx // o.logits.shape[-1], idx % o.logits.shape[-1]
    b = o.pred_boxes[0, q].float()
    xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1) * torch.tensor([W, H, W, H], device=dev)
    ys, xs = torch.arange(H, device=dev)[:, None] + 0.5, torch.arange(W, device=dev)[None] + 0.5
    g = (xyxy[:, 2:] - xyxy[:, :2]) * a.grow
    inbox = ((xs[None] >= (xyxy[:, 0] - g[:, 0])[:, None, None]) & (xs[None] <= (xyxy[:, 2] + g[:, 0])[:, None, None])
             & (ys[None] >= (xyxy[:, 1] - g[:, 1])[:, None, None]) & (ys[None] <= (xyxy[:, 3] + g[:, 1])[:, None, None]))
    if a.mode == "box":
        tight = ((xs[None] >= xyxy[:, 0, None, None]) & (xs[None] <= xyxy[:, 2, None, None]) & (ys[None] >= xyxy[:, 1, None, None]) & (ys[None] <= xyxy[:, 3, None, None]))
        m = tight
    elif a.mode in ("ring", "pts"):  # foreground = the box centre's mean feature, background = a ring just outside the box; a pixel goes to the closer one
        up = lambda t: F.normalize(F.interpolate(t.float(), size=(H, W), mode="bilinear", align_corners=False)[0], dim=0)
        f = {"pan": lambda: up(o.encoder_last_hidden_state[0]), "s1": lambda: up(stage[0]), "s2": lambda: up(stage[1]),
             "mix": lambda: F.normalize(torch.cat([up(stage[0]), up(o.encoder_last_hidden_state[0])]), dim=0)}[a.feat]()
        cw, ch = (xyxy[:, 2] - xyxy[:, 0]) * 0.2, (xyxy[:, 3] - xyxy[:, 1]) * 0.2
        cx, cy = (xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2
        centre = ((xs[None] - cx[:, None, None]).abs() <= cw[:, None, None]) & ((ys[None] - cy[:, None, None]).abs() <= ch[:, None, None])
        g2 = g * 2.5
        outer = ((xs[None] >= (xyxy[:, 0] - g2[:, 0])[:, None, None]) & (xs[None] <= (xyxy[:, 2] + g2[:, 0])[:, None, None])
                 & (ys[None] >= (xyxy[:, 1] - g2[:, 1])[:, None, None]) & (ys[None] <= (xyxy[:, 3] + g2[:, 1])[:, None, None]))
        ring = outer & ~inbox
        ring |= ~ring.flatten(1).any(1)[:, None, None] & ~inbox  # box touching every border: use the whole outside
        mean = lambda m: F.normalize(torch.einsum("khw,chw->kc", m.float(), f), dim=1)
        pb = mean(ring)
        if a.mode == "pts":  # weighted mean of the features under every layer's sampling points of the query
            loc = torch.cat([l[0, q].reshape(len(q), -1, 2) for l, _ in rec], 1).float()
            wt = torch.cat([w[0, q].reshape(len(q), -1) for _, w in rec], 1).float()
            smp = F.grid_sample(f[None], (loc * 2 - 1)[None], align_corners=False)[0]          # [C, K, P]
            pf = F.normalize(torch.einsum("ckp,kp->kc", smp, wt), dim=1)
        else:
            pf = mean(centre)
        m = inbox & (torch.einsum("kc,chw->khw", pf, f) > torch.einsum("kc,chw->khw", pb, f))
    elif a.mode == "cls":  # D-FINE scores every encoder cell for every class (enc_outputs_class): the finest level, the query's class, cut by the box
        hw = [t.shape[-2:] for t in o.encoder_last_hidden_state]
        e = o.enc_outputs_class[0, :hw[0][0] * hw[0][1]].float().sigmoid().T.reshape(-1, *hw[0])[c]
        sim = F.interpolate(e[None], size=(H, W), mode="bilinear", align_corners=False)[0]
        lo = torch.where(inbox, sim, torch.full_like(sim, 9)).flatten(1).min(1).values[:, None, None]
        hi = torch.where(inbox, sim, torch.full_like(sim, -9)).flatten(1).max(1).values[:, None, None]
        m = inbox & (sim >= lo + a.thr * (hi - lo))
    else:
        f = o.encoder_last_hidden_state[0][0].float()                       # finest encoder map [C,h,w]
        C = f.shape[0]
        fh = F.normalize(f.reshape(heads, C // heads, -1), dim=1)          # per head, unit vectors
        p = F.normalize(proto["p"][0, q].float().reshape(-1, heads, C // heads), dim=2)
        sim = torch.einsum("qhc,hcn->qn", p, fh) / heads                    # mean cosine over heads [K, h*w]
        sim = F.interpolate(sim.reshape(1, -1, *f.shape[1:]), size=(H, W), mode="bilinear", align_corners=False)[0]
        lo = torch.where(inbox, sim, torch.full_like(sim, 9)).flatten(1).min(1).values[:, None, None]
        hi = torch.where(inbox, sim, torch.full_like(sim, -9)).flatten(1).max(1).values[:, None, None]
        m = inbox & (sim >= lo + a.thr * (hi - lo))
    m = m.cpu().numpy()
    for i in range(len(q)):
        rle = mu.encode(np.asfortranarray(m[i].astype(np.uint8)))
        rle["counts"] = rle["counts"].decode()
        res.append(dict(image_id=int(Path(n).stem), category_id=cat[int(c[i])], segmentation=rle, score=float(score[i])))
    if k < a.show:
        vis = img[..., ::-1].copy()
        for i in torch.nonzero(score > 0.5)[:, 0].tolist():
            col = np.array(np.random.default_rng(i).integers(60, 255, 3), np.uint8)
            vis[m[i]] = vis[m[i]] // 2 + col // 2
        cv2.imwrite(str(out / Path(n).name), vis)
e = COCOeval(ann, ann.loadRes(res), "segm")
e.params.imgIds = [int(Path(n).stem) for n in names]
e.evaluate(); e.accumulate(); e.summarize()
print(json.dumps(dict(size=a.size, mode=a.mode, feat=a.feat, thr=a.thr, images=len(names), mask_ap=round(100 * e.stats[0], 2), ap50=round(100 * e.stats[1], 2), ap75=round(100 * e.stats[2], 2))))
