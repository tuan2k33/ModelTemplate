"""Dense heads on the frozen pixel features E of the seg head: D-FINE (frozen engine) -> MaskDecoder of weight/seg-<size>/head.pt (frozen) -> E [d, H/4, W/4]
-> DenseHead(out) -> x2 -> 320x320. One head per task, nothing upstream changes, so det / seg / OBB stay exactly as they are.
  sem:   133 COCO-panoptic classes (80 things + 53 stuff), cross-entropy (255 ignored) + multi-class Dice; mIoU / pixel accuracy at full resolution
  depth: 1 channel log-depth, scale-invariant loss (labels: ~/.dev/cache/ModelTemplate/depth320_<split>.zip, to be made)
Labels come from sem_prep.py (~/.dev/cache/ModelTemplate/panoptic-sem320_<split>.zip).
    python dense.py train sem l [--images 0] [--epochs 1]     -> weight/sem-l/dense.pt
    python dense.py eval sem l [--limit 500] [--show 8]"""
import argparse, json, random, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F

from model import SIDE
from seg import D, build, load

CACHE = Path.home() / ".dev/cache/ModelTemplate"
LS = 320  # label side
OUT = {"sem": 133, "depth": 1}


class DenseHead(nn.Module):
    """Two 3x3 conv + GroupNorm + ReLU and a 1x1 classifier on E (stride 4), upsampled x2 to the 320 label grid."""

    def __init__(self, d, out, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(d, hidden, 3, padding=1, bias=False), nn.GroupNorm(32, hidden), nn.ReLU(),
                                  nn.Conv2d(hidden, hidden, 3, padding=1, bias=False), nn.GroupNorm(32, hidden), nn.ReLU(),
                                  nn.Conv2d(hidden, out, 1))

    def forward(self, e):
        return F.interpolate(self.body(e), scale_factor=2.0, mode="bilinear", align_corners=False)


def setup(a):
    fz, seg = build(a.size, trt=True)
    seg.load_state_dict(torch.load(f"weight/seg-{a.size}/head.pt"))
    seg.eval().requires_grad_(False)
    dense = DenseHead(fz.net.config.d_model, OUT[a.task]).cuda()
    return fz, seg, dense


def features(fz, seg, x):
    q, logits, boxes, enc, st = fz(x)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        return seg.pixels(enc, st), (q, logits, boxes, enc, st)


def sem_loss(p, t):
    ce = F.cross_entropy(p, t, ignore_index=255)
    valid = (t != 255)[:, None]
    prob = p.softmax(1) * valid
    oh = F.one_hot(t.clamp(max=p.shape[1] - 1), p.shape[1]).permute(0, 3, 1, 2).float() * valid
    present = oh.sum((0, 2, 3)) > 0  # Dice only over classes present in the batch
    inter, den = (prob * oh).sum((0, 2, 3)), prob.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    dice = 1 - (2 * inter[present] + 1) / (den[present] + 1)
    return ce + dice.mean()


def train(a):
    fz, seg, dense = setup(a)
    lab = CACHE / f"{'panoptic-sem320' if a.task == 'sem' else 'depth320'}_{a.split}.zip"
    zl = zipfile.ZipFile(lab)
    names = sorted(zl.namelist())
    random.Random(0).shuffle(names)
    names = names[:a.images or None]
    opt = torch.optim.AdamW(dense.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(names) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=min(0.3, a.warmup / steps))
    scaler = torch.amp.GradScaler()
    out = Path(f"weight/{a.task}-{a.size}{a.tag}")
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train.log", "a")
    local = threading.local()

    def zips():
        if not hasattr(local, "zi"):
            local.zi, local.zl = zipfile.ZipFile(D / f"{a.split}2017.zip"), zipfile.ZipFile(lab)
        return local.zi, local.zl

    def one(n):
        zi, zl_ = zips()
        _, x = load(zi, f"{a.split}2017/{Path(n).stem}.jpg")
        y = cv2.imdecode(np.frombuffer(zl_.read(n), np.uint8), cv2.IMREAD_UNCHANGED)
        return x, torch.from_numpy(y.astype(np.int64) if a.task == "sem" else y.astype(np.float32))

    pool, pool2 = ThreadPoolExecutor(1), ThreadPoolExecutor(a.workers)
    step, t0, best = 0, time.time(), -1.0
    for ep in range(a.epochs):
        random.Random(ep).shuffle(names)
        pending = pool.submit(lambda b: list(pool2.map(one, b)), names[:a.batch])
        for b0 in range(0, len(names) - a.batch + 1, a.batch):
            xs, ys = zip(*pending.result())
            nxt = names[b0 + a.batch:b0 + 2 * a.batch]
            if len(nxt) == a.batch:
                pending = pool.submit(lambda b: list(pool2.map(one, b)), nxt)
            x, y = torch.stack(xs).cuda().float() / 255, torch.stack(ys).cuda()
            e, _ = features(fz, seg, x)
            with torch.autocast("cuda", dtype=torch.float16):
                p = dense(e.float())
            loss = sem_loss(p.float(), y) if a.task == "sem" else NotImplemented
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            step += 1
            if step % 50 == 0:
                msg = f"epoch {ep} step {step}/{steps} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / step:.2f} s/step"
                print(msg, flush=True); log.write(msg + "\n"); log.flush()
            if step % a.eval_every == 0 or step == steps:
                r = score(a, fz, seg, dense, a.val)
                msg = f"step {step} val({a.val}) " + json.dumps(r)
                print(msg, flush=True); log.write(msg + "\n"); log.flush()
                torch.save(dense.state_dict(), out / "last.pt")
                if r["miou"] > best:
                    best = r["miou"]
                    torch.save(dense.state_dict(), out / "dense.pt")
    json.dump(vars(a), open(out / "args.json", "w"))


@torch.no_grad()
def score(a, fz, seg, dense, limit, show=0):
    """sem: mIoU over the 133 classes present in the ground truth and pixel accuracy, at each image's own resolution (panoptic val PNGs)."""
    dense.eval()
    pj = json.load(open(D / "annotations/panoptic_val2017.json"))
    cats = sorted(c["id"] for c in pj["categories"])
    idx = {c: i for i, c in enumerate(cats)}
    seginfo = {x["file_name"]: x["segments_info"] for x in pj["annotations"]}
    zi, zp = zipfile.ZipFile(D / "val2017.zip"), zipfile.ZipFile(D / "annotations/panoptic_val2017.zip")
    K = OUT["sem"]
    conf = torch.zeros(K, K, dtype=torch.int64, device="cuda")
    names = sorted(seginfo)[:limit]
    outdir = Path(f"out/{a.task}-{a.size}")
    if show:
        outdir.mkdir(parents=True, exist_ok=True)
    for k, n in enumerate(names):
        img, x = load(zi, f"val2017/{Path(n).stem}.jpg")
        H, W = img.shape[:2]
        e, _ = features(fz, seg, x[None].cuda().float() / 255)
        with torch.autocast("cuda", dtype=torch.float16):
            p = dense(e.float())
        pred = F.interpolate(p.float(), size=(H, W), mode="bilinear", align_corners=False)[0].argmax(0)
        rgb = cv2.imdecode(np.frombuffer(zp.read(f"panoptic_val2017/{n}"), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].astype(np.int64)
        sid = torch.from_numpy(rgb[..., 0] + 256 * rgb[..., 1] + 65536 * rgb[..., 2]).cuda()
        gt = torch.full((H, W), 255, dtype=torch.int64, device="cuda")
        for s in seginfo[n]:
            if not s.get("iscrowd"):
                gt[sid == s["id"]] = idx[s["category_id"]]
        keep = gt != 255
        conf += torch.bincount(gt[keep] * K + pred[keep], minlength=K * K).reshape(K, K)
        if k < show:
            pal = np.random.default_rng(0).integers(0, 255, (K, 3), dtype=np.uint8)
            cv2.imwrite(str(outdir / f"{Path(n).stem}.jpg"), np.hstack([img[..., ::-1], (img[..., ::-1] // 2 + pal[pred.cpu().numpy()] // 2)]))
    tp, gtn, pn = conf.diag().float(), conf.sum(1).float(), conf.sum(0).float()
    iou, present = tp / (gtn + pn - tp), gtn > 0
    thing = torch.tensor([c["isthing"] == 1 for c in sorted(pj["categories"], key=lambda c: c["id"])], device="cuda")
    dense.train()
    return dict(images=len(names), miou=round(100 * iou[present].mean().item(), 2), miou_things=round(100 * iou[present & thing].mean().item(), 2),
                miou_stuff=round(100 * iou[present & ~thing].mean().item(), 2), pixel_acc=round(100 * (tp.sum() / gtn.sum()).item(), 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("task", choices=list(OUT))
    ap.add_argument("size")
    ap.add_argument("--images", type=int, default=0, help="train: first N shuffled images, 0 = all")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--split", default="train", choices=["train", "val"], help="train: val only for a smoke test")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    else:
        fz, seg, dense = setup(a)
        dense.load_state_dict(torch.load(f"weight/{a.task}-{a.size}{a.tag}/dense.pt"))
        print(json.dumps(dict(task=a.task, size=a.size, **score(a, fz, seg, dense, a.limit, a.show))))
