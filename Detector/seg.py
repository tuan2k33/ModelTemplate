"""Instance masks on a frozen D-FINE: only the operation is learned, M = MLP(Q) . E(F), nothing of D-FINE changes (det weights stay bit-identical).
  Q: the decoder's last query vectors [300, d]       E: D-FINE-seg's MaskDecoder over the encoder PAN maps (n: + backbone stage 2), at stride 4
The head is D-FINE-seg's (github.com/ArgoHA/D-FINE-seg, Apache-2.0): MaskDecoder + 3-layer MLP, same parameter names, so `--init` loads its
`dfine_seg_<size>_coco.pt` head weights (trained there with a fine-tuned detector; here they sit on the original one).
Training: each query whose box overlaps a COCO instance (IoU >= 0.5) learns that instance's mask (BCE + Dice at stride 4). Evaluation: COCO val2017 mask AP.
    python seg.py train l [--epochs 12] [--target 50]       -> weight/seg-l/head.pt (best val mask AP), last.pt
    python seg.py eval l [--limit 500] [--show 8] [--mode head|box]
Eval also builds a things-only semantic map (each pixel takes the class of the query with the largest score x mask probability, background when that is
below --sem-thr) and reports mIoU over background + 80 classes and pixel accuracy against COCO's instance masks (crowd regions ignored)."""
import argparse, json, random, time, zipfile
from pathlib import Path

import cv2, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from pycocotools import mask as mu
from pycocotools.coco import COCO
from transformers import DFineForObjectDetection

from model import SIZES, SIDE, TorchEngine

D = Path("data/coco")
E_CH = 64


def their_detector(size, net):
    """Load D-FINE-seg's fine-tuned detector (dfine_seg_<size>_coco.pt) into the HF model: their key names are mapped to HF's through their plain
    detection checkpoint, whose tensors are bit-identical to HF's (only to measure the ceiling; the shipped detector stays the original)."""
    import hashlib
    det = torch.load(f"cache/dfine-seg/dfine_{size}_coco.pt", map_location="cpu", weights_only=True)
    seg = torch.load(f"cache/dfine-seg/dfine_seg_{size}_coco.pt", map_location="cpu", weights_only=True)
    key = lambda v: (tuple(v.shape), hashlib.md5(v.float().numpy().tobytes()).hexdigest())
    hf = {}
    for k, v in net.state_dict().items():
        hf.setdefault(key(v.cpu()), []).append(k)
    new = {}
    for k, v in det.items():
        for hk in hf.get(key(v), []):
            new[hk] = seg[k]
    sd = net.state_dict()
    print(f"their detector: {len(new)} of {len(sd)} HF tensors replaced")
    sd.update({k: v.to(sd[k].dtype) for k, v in new.items()})
    net.load_state_dict(sd)


class Frozen(nn.Module):
    """D-FINE in FP16 with hooks on the backbone stages: (Q, logits, boxes, [encoder maps], [stage 1, stage 2])."""

    def __init__(self, size, theirs=False):
        super().__init__()
        self.net = DFineForObjectDetection.from_pretrained(SIZES[size])
        if theirs:
            their_detector(size, self.net)
        self.net = self.net.cuda().half().eval().requires_grad_(False)
        self.st = {}
        for k, s in enumerate(self.net.model.backbone.model.encoder.stages[:2]):
            s.register_forward_hook(lambda m, i, o, k=k: self.st.__setitem__(k, o))

    @torch.no_grad()
    def forward(self, x):
        o = self.net(pixel_values=x.half())
        return o.last_hidden_state.float(), o.logits.float(), o.pred_boxes.float(), [f.float() for f in o.encoder_last_hidden_state], [self.st[0].float(), self.st[1].float()]


class MaskDecoder(nn.Module):
    """D-FINE-seg's pixel decoder: 1x1 + GroupNorm per level, coarser levels upsampled and summed at the finest, 3x3 conv, x2 bilinear, 3x3 conv -> stride 4."""

    def __init__(self, in_chs, out_ch):
        super().__init__()
        self.lateral = nn.ModuleList([nn.Conv2d(c, out_ch, 1, bias=False) for c in in_chs])
        self.bn = nn.ModuleList([nn.GroupNorm(32, out_ch) for _ in in_chs])
        self.fusion_conv = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.fusion_norm = nn.GroupNorm(32, out_ch)
        self.up_conv = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.GroupNorm(32, out_ch)
        nn.init.kaiming_normal_(self.up_conv.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, feats):
        x = self.bn[0](self.lateral[0](feats[0]))
        for i in range(1, len(feats)):
            x = x + F.interpolate(self.bn[i](self.lateral[i](feats[i])), size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = F.relu(self.fusion_norm(self.fusion_conv(x)))
        return F.relu(self.bn1(self.up_conv(F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False))))


class MLP(nn.Module):
    def __init__(self, d, n=3):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(d, d) for _ in range(n))

    def forward(self, x):
        for i, l in enumerate(self.layers):
            x = F.relu(l(x)) if i < len(self.layers) - 1 else l(x)
        return x


class Head(nn.Module):
    def __init__(self, d, in_chs, low, s4_ch=None):
        super().__init__()
        self.low = low  # n: the backbone's stride-8 stage is prepended (D-FINE-n has no stride-8 encoder map)
        self.mask_decoder = MaskDecoder(in_chs, d)
        self.mask_head = MLP(d)
        if s4_ch:  # shallow branch: backbone stage 1 (stride 4, edges) added to E; its last conv starts at zero, so a trained head is unchanged at step 0
            h = 64
            self.shallow = nn.Sequential(nn.Conv2d(s4_ch, h, 1, bias=False), nn.GroupNorm(16, h), nn.ReLU(), nn.Conv2d(h, d, 3, padding=1))
            nn.init.zeros_(self.shallow[-1].weight); nn.init.zeros_(self.shallow[-1].bias)

    def pixels(self, enc, st):
        x = self.mask_decoder(([st[1]] if self.low else []) + enc)                         # [B, d, H/4, W/4]
        return x + self.shallow(st[0]) if hasattr(self, "shallow") else x

    def masks(self, q, f):
        return torch.einsum("...qc,...chw->...qhw", self.mask_head(q) * q.shape[-1] ** -0.5, f)

    def forward(self, q, enc, st):
        return self.masks(q, self.pixels(enc, st))                                         # mask logits [B, 300, H/4, W/4]


class FrozenTRT:
    """The same frozen D-FINE as one TensorRT engine (weight/dfine-<size>/feat.engine from model.export_features): the HF PyTorch model is bound by
    Python kernel launches (~235 ms per batch of 8 for n and l alike), the engine is not. Takes the same float [B,3,640,640] 0..1 input."""

    def __init__(self, size):
        self.e = TorchEngine(f"weight/dfine-{size}/feat.engine")
        self.net = DFineForObjectDetection.from_pretrained(SIZES[size]).eval()  # config only

    def __call__(self, x):
        y = self.e(image=(x * 255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous())
        enc = [y[k].float() for k in sorted(y) if k.startswith("enc")]
        return y["q"].float(), y["logits"].float(), y["boxes"].float(), enc, [y["s1"].float() if "s1" in y else None, y["s2"].float()]


def build(size, init=False, theirs=False, trt=False, shallow=False):
    fz = FrozenTRT(size) if trt else Frozen(size, theirs)
    _, _, _, enc, st = fz(torch.zeros(1, 3, SIDE, SIDE, device="cuda"))
    low = len(enc) == 2
    assert not shallow or st[0] is not None, "the feature engine has no stage-1 output: rebuild it (model.export_features)"
    head = Head(fz.net.config.d_model, ([st[1].shape[1]] if low else []) + [e.shape[1] for e in enc], low, st[0].shape[1] if shallow else None).cuda()
    if init:
        ck = torch.load(f"cache/dfine-seg/dfine_seg_{size}_coco.pt", map_location="cpu", weights_only=True)
        print(head.load_state_dict({k[len("decoder."):]: v for k, v in ck.items() if k.startswith("decoder.mask_")}))
    return fz, head


def load(z, name):
    img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), 1)[..., ::-1]
    return img, torch.from_numpy(cv2.resize(img, (SIDE, SIDE))).permute(2, 0, 1)


def box_iou(a, b):
    lt, rb = torch.max(a[:, None, :2], b[None, :, :2]), torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    return inter / ((a[:, 2:] - a[:, :2]).prod(-1)[:, None] + (b[:, 2:] - b[:, :2]).prod(-1)[None] - inter + 1e-9)


def cxcywh_xyxy(b):
    return torch.cat([b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2], -1)


def train(a):
    fz, head = build(a.size, a.init, trt=a.trt, shallow=a.shallow)
    if a.from_:  # continue from one of our runs (new schedule): weights only; a new shallow branch keeps its zero init
        ck = torch.load(a.from_, map_location="cuda", weights_only=False)  # our own checkpoint
        print(head.load_state_dict(ck["head"] if "head" in ck else ck, strict=not a.shallow))
    if a.only_shallow:  # the existing head stays as it is: any change comes from the stride-4 branch alone
        for k, p_ in head.named_parameters():
            p_.requires_grad_(k.startswith("shallow."))
        print(f"head weights from {a.from_}", flush=True)
    js = D / f"annotations/instances_{a.split}2017.json"
    if not js.exists():
        zipfile.ZipFile(D / "annotations_trainval2017.zip").extract(f"annotations/instances_{a.split}2017.json", D)
    ann, z = COCO(str(js)), zipfile.ZipFile(D / f"{a.split}2017.zip")
    ids = [i for i in sorted(ann.getImgIds()) if ann.getAnnIds(imgIds=i, iscrowd=False)]
    random.Random(0).shuffle(ids)
    ids = ids[:a.images or None]
    opt = torch.optim.AdamW([p_ for p_ in head.parameters() if p_.requires_grad], lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(ids) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=min(0.3, a.warmup / steps))
    scaler = torch.amp.GradScaler()
    out = Path(f"weight/seg-{a.size}{a.tag}")
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train.log", "a")
    from concurrent.futures import ThreadPoolExecutor
    pool, pool2 = ThreadPoolExecutor(1), ThreadPoolExecutor(a.workers)  # threads: cv2 / pycocotools release the GIL, and the 450 MB annotation index is not copied

    def one(i):
        info = ann.loadImgs(i)[0]
        _, x = load(z2(), f"{a.split}2017/{info['file_name']}")
        anns = [t for t in ann.loadAnns(ann.getAnnIds(imgIds=i, iscrowd=False)) if t["area"] > 0]
        H, W = info["height"], info["width"]
        m = np.stack([cv2.resize(ann.annToMask(t), (SIDE // 4, SIDE // 4), interpolation=cv2.INTER_AREA) for t in anns]) if anns else np.zeros((0, SIDE // 4, SIDE // 4), np.uint8)
        bx = torch.tensor([[t["bbox"][0] / W, t["bbox"][1] / H, (t["bbox"][0] + t["bbox"][2]) / W, (t["bbox"][1] + t["bbox"][3]) / H] for t in anns]).reshape(-1, 4)
        return x, (torch.from_numpy(m).float(), bx)

    import threading
    local = threading.local()

    def z2():  # one zip handle per thread
        if not hasattr(local, "z"):
            local.z = zipfile.ZipFile(D / f"{a.split}2017.zip")
        return local.z

    step, t0, best, bad, start = 0, time.time(), -1.0, 0, 0
    if a.resume:
        ck = torch.load(out / "last.pt", map_location="cuda", weights_only=False)  # our own checkpoint
        if "head" in ck:  # full checkpoint: weights, optimizer, step, best
            head.load_state_dict(ck["head"]); opt.load_state_dict(ck["opt"]); start, best = ck["step"], ck["best"]
        else:  # weights only (older runs): optimizer moments restart, step given by --resume-step
            head.load_state_dict(ck); start = a.resume_step
            vals = [json.loads(l.split(") ", 1)[1])["mask_ap"] for l in open(out / "train.log") if " val(" in l]
            best = max(vals, default=-1.0)  # so head.pt is only replaced by a better result
        for _ in range(start):
            sched.step()
        step = start
        print(f"resumed at step {start}, lr {sched.get_last_lr()[0]:.2e}", flush=True)
    for ep in range(a.epochs):
        random.Random(ep).shuffle(ids)
        skip = max(0, start - ep * (len(ids) // a.batch)) * a.batch  # batches of this epoch already trained before a resume
        if skip >= len(ids) - a.batch + 1:
            continue
        pending = pool.submit(lambda b: list(pool2.map(one, b)), ids[skip:skip + a.batch])
        for b0 in range(skip, len(ids) - a.batch + 1, a.batch):
            xs, gts = zip(*pending.result())
            nxt = ids[b0 + a.batch:b0 + 2 * a.batch]
            if len(nxt) == a.batch:
                pending = pool.submit(lambda b: list(pool2.map(one, b)), nxt)   # next batch decoded while the GPU works
            x = torch.stack(xs).cuda().float() / 255
            q, logits, boxes, enc, st = fz(x)
            with torch.autocast("cuda", dtype=torch.float16):
                pix = head.pixels(enc, st)  # masks are computed only for the queries that get a loss, not all 300
            loss, n = 0.0, 0
            for k, (m, bx) in enumerate(gts):
                if not len(bx):
                    continue
                iou = box_iou(cxcywh_xyxy(boxes[k]), bx.cuda())
                hit, g = iou.max(1)  # not `best`: that name holds the best val mask AP
                sel = torch.nonzero(hit >= 0.5)[:, 0]
                if not len(sel):
                    continue
                if len(sel) > a.per_image:
                    sel = sel[torch.randperm(len(sel), device="cuda")[:a.per_image]]
                with torch.autocast("cuda", dtype=torch.float16):
                    p = head.masks(q[k, sel], pix[k]).float()
                t = m.cuda()[g[sel]]
                gb = bx.cuda()[g[sel]] * (SIDE // 4)                              # the GT box on the stride-4 grid: loss only inside it (as D-FINE-seg)
                r = torch.arange(SIDE // 4, device="cuda") + 0.5
                w = ((r[None, None] >= gb[:, 0, None, None]) & (r[None, None] <= gb[:, 2, None, None])
                     & (r[None, :, None] >= gb[:, 1, None, None]) & (r[None, :, None] <= gb[:, 3, None, None])).float()
                w = w.expand_as(p)
                bce = (F.binary_cross_entropy_with_logits(p, t, reduction="none") * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp(min=1)
                s = (p.sigmoid() * w).flatten(1)
                tt = (t * w).flatten(1)
                dice = 1 - (2 * (s * tt).sum(1) + 1) / (s.sum(1) + tt.sum(1) + 1)
                bce = bce.mean()
                loss = loss + bce + dice.mean()
                n += 1
            if not n:
                continue
            opt.zero_grad()
            scaler.scale(loss / n).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 50 == 0:
                msg = f"epoch {ep} step {step}/{steps} loss {loss.item() / n:.4f} lr {sched.get_last_lr()[0]:.2e} {(time.time() - t0) / (step - start):.2f} s/step"
                print(msg, flush=True)
                log.write(msg + "\n"); log.flush()
            if step % a.eval_every == 0:
                r = score(fz, head, a.val)
                msg = f"step {step} val({a.val}) " + json.dumps(r)
                print(msg, flush=True)
                log.write(msg + "\n"); log.flush()
                torch.save(dict(head=head.state_dict(), opt=opt.state_dict(), step=step, best=max(best, r["mask_ap"])), out / "last.pt")
                if r["mask_ap"] > best:
                    best, bad = r["mask_ap"], 0
                    torch.save(head.state_dict(), out / "head.pt")
                else:
                    bad += 1
                if r["mask_ap"] >= a.target or bad >= a.patience:
                    log.write(f"stop: {'target reached' if r['mask_ap'] >= a.target else 'no gain in ' + str(a.patience) + ' evaluations'}, best mask AP {best}\n")
                    json.dump(vars(a), open(out / "args.json", "w"))
                    return
    torch.save(dict(head=head.state_dict(), opt=opt.state_dict(), step=step, best=best), out / "last.pt")
    r = score(fz, head, a.val)  # the end of the schedule (lr at 0) is usually the best point
    msg = f"step {step} val({a.val}) " + json.dumps(r)
    print(msg, flush=True)
    log.write(msg + "\n"); log.flush()
    if r["mask_ap"] > best:
        torch.save(head.state_dict(), out / "head.pt")
    json.dump(vars(a), open(out / "args.json", "w"))


@torch.no_grad()
def evaluate(a):
    fz, head = build(a.size, a.mode in ("init", "theirs"), a.mode == "theirs", trt=a.trt and a.mode != "theirs", shallow=a.shallow)
    if a.mode == "head":
        head.load_state_dict(torch.load(f"weight/seg-{a.size}{a.tag}/head.pt"))
    r = score(fz, head, a.limit, a.mode, a.top, a.sem_thr, a.show, a.size, a.obb)
    print(json.dumps(dict(size=a.size, mode=a.mode, **r)))


@torch.no_grad()
def score(fz, head, limit, mode="head", top=100, sem_thr=0.3, show=0, size="", obb_mode=""):
    """mask AP (pycocotools) and the things-only semantic mIoU / pixel accuracy on the first `limit` COCO val2017 images.
    obb_mode (search / extent / moment): also the oriented boxes from the predicted masks, scored by rotated IoU against cv2.minAreaRect of the
    matching ground-truth mask (COCO has no oriented labels); each non-crowd object takes its best same-class prediction with score >= 0.3 and mask IoU >= 0.5."""
    from pycocotools.cocoeval import COCOeval
    from obb import min_area_rect, obb, rot_iou
    head.eval()
    obb_ious, obb_found, obb_total = [], 0, 0
    conf = torch.zeros(81, 81, dtype=torch.int64, device="cuda")  # [gt, pred], 0 = background
    ann, z = COCO(str(D / "instances_val2017.json")), zipfile.ZipFile(D / "val2017.zip")
    cat = sorted(ann.getCatIds())
    names = sorted(n for n in z.namelist() if n.endswith(".jpg"))[:limit]
    res, out = [], Path(f"out/seg-{size}")
    if show:
        out.mkdir(parents=True, exist_ok=True)
    for k, n in enumerate(names):
        img, x = load(z, n)
        H, W = img.shape[:2]
        q, logits, boxes, enc, st = fz(x[None].cuda().float() / 255)
        score, idx = logits[0].sigmoid().flatten().topk(top)
        qi, c = idx // logits.shape[-1], idx % logits.shape[-1]
        b = cxcywh_xyxy(boxes[0, qi]) * torch.tensor([W, H, W, H], device="cuda")
        ys, xs = torch.arange(H, device="cuda")[:, None] + 0.5, torch.arange(W, device="cuda")[None] + 0.5
        inbox = ((xs[None] >= b[:, 0, None, None]) & (xs[None] <= b[:, 2, None, None]) & (ys[None] >= b[:, 1, None, None]) & (ys[None] <= b[:, 3, None, None])).float()
        if mode == "box":  # filled boxes
            prob = inbox
        else:
            with torch.autocast("cuda", dtype=torch.float16):
                ml = head(q, enc, st)[0].float()
            prob = F.interpolate(ml[qi][None], size=(H, W), mode="bilinear", align_corners=False)[0].sigmoid() * inbox  # pixels outside the box cleared, as D-FINE-seg
        sv, si = (prob * score[:, None, None]).max(0)
        pred = torch.where(sv >= sem_thr, c[si] + 1, torch.zeros_like(si))
        gt = torch.zeros(H, W, dtype=torch.int64)
        for t in sorted(ann.loadAnns(ann.getAnnIds(imgIds=int(Path(n).stem))), key=lambda t: -t["area"]):  # small ones painted last
            gm = ann.annToMask(t)
            gt[torch.from_numpy(gm).bool()] = 255 if t["iscrowd"] else cat.index(t["category_id"]) + 1
            if obb_mode and not t["iscrowd"]:
                ref = min_area_rect(gm)
                if ref is None:
                    continue
                obb_total += 1
                cand = torch.nonzero((score >= 0.3) & (c == cat.index(t["category_id"])))[:, 0]
                if not len(cand):
                    continue
                g = torch.from_numpy(gm).cuda().bool()
                pm = prob[cand] > 0.5
                inter, uni = (pm & g).flatten(1).sum(1), (pm | g).flatten(1).sum(1)
                miou, j = (inter / uni.clamp(min=1)).max(0)
                if miou >= 0.5:
                    obb_found += 1
                    obb_ious.append(rot_iou(obb(prob[cand[j]][None], obb_mode)[0].cpu(), ref))
        gt = gt.cuda()
        keep = gt != 255
        conf += torch.bincount(gt[keep] * 81 + pred[keep], minlength=81 * 81).reshape(81, 81)
        m = (prob > 0.5).cpu().numpy()
        for i in range(len(qi)):
            rle = mu.encode(np.asfortranarray(m[i].astype(np.uint8)))
            rle["counts"] = rle["counts"].decode()
            res.append(dict(image_id=int(Path(n).stem), category_id=cat[int(c[i])], segmentation=rle, score=float(score[i])))
        if k < show:
            vis = img[..., ::-1].copy()
            for i in torch.nonzero(score > 0.5)[:, 0].tolist():
                col = np.array(np.random.default_rng(i).integers(60, 255, 3), np.uint8)
                vis[m[i]] = vis[m[i]] // 2 + col // 2
            cv2.imwrite(str(out / Path(n).name), vis)
    e = COCOeval(ann, ann.loadRes(res), "segm")
    e.params.imgIds = [int(Path(n).stem) for n in names]
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        e.evaluate(); e.accumulate(); e.summarize()
    tp, gtn, pn = conf.diag().float(), conf.sum(1).float(), conf.sum(0).float()
    iou = tp / (gtn + pn - tp)
    present = gtn > 0
    head.train()
    r = dict(images=len(names), mask_ap=round(100 * float(e.stats[0]), 2), ap50=round(100 * float(e.stats[1]), 2), ap75=round(100 * float(e.stats[2]), 2),
             miou=round(100 * iou[present].mean().item(), 2), miou_things=round(100 * iou[1:][present[1:]].mean().item(), 2),
             pixel_acc=round(100 * (tp.sum() / gtn.sum()).item(), 2))
    if obb_mode:
        v = np.array(obb_ious)
        r.update(obb_mode=obb_mode, obb_matched=round(100 * obb_found / max(obb_total, 1), 1), obb_iou=round(100 * float(v.mean()), 2),
                 obb_iou50=round(100 * float((v >= 0.5).mean()), 1), obb_iou75=round(100 * float((v >= 0.75).mean()), 1))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("size")
    ap.add_argument("--images", type=int, default=0, help="train: first N shuffled images, 0 = all of COCO train2017")
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--warmup", type=int, default=1000, help="train: steps of lr warm-up, then cosine decay to the end")
    ap.add_argument("--val", type=int, default=200, help="train: val images per evaluation")
    ap.add_argument("--target", type=float, default=100, help="train: stop when val mask AP reaches this")
    ap.add_argument("--patience", type=int, default=5, help="train: stop after this many evaluations without a better mask AP")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--per-image", type=int, default=64)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--mode", default="head", choices=["head", "init", "theirs", "box"], help="eval: our trained head, D-FINE-seg's head weights as they are (init), D-FINE-seg's whole fine-tuned model (theirs, the ceiling), or filled boxes (baseline)")
    ap.add_argument("--init", action="store_true", help="train: start from D-FINE-seg's head weights")
    ap.add_argument("--split", default="train", choices=["train", "val"], help="train: val only for a smoke test")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--trt", type=int, default=1, help="1: frozen D-FINE as the TensorRT feature engine (fast), 0: the PyTorch model")
    ap.add_argument("--obb", default="", choices=["", "search", "extent", "moment"], help="eval: also score oriented boxes from the masks")
    ap.add_argument("--only-shallow", action="store_true", help="train: only the stride-4 branch learns (with --shallow --from)")
    ap.add_argument("--shallow", action="store_true", help="add the stride-4 backbone branch to the pixel decoder (train and eval)")
    ap.add_argument("--from", dest="from_", default="", help="train: start the head from this checkpoint of ours (weights only, new schedule)")
    ap.add_argument("--resume", action="store_true", help="train: continue weight/seg-<size><tag>/last.pt (log appended)")
    ap.add_argument("--resume-step", type=int, default=0, help="train: the step of a weights-only last.pt")
    ap.add_argument("--tag", default="", help="suffix of weight/seg-<size><tag> (train output, eval --mode head input)")
    ap.add_argument("--sem-thr", type=float, default=0.3, help="eval: semantic map is background where score x mask probability is below this")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)
