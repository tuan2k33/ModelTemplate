"""Hand-washing steps over a whole video at once (offline): per-frame landmark features at 10 fps -> dilated temporal
convolutions (MS-TCN: one prediction stage + refinement stages) -> 7 classes per frame -> Viterbi with a cost per step change.

Unlike the 1 s window TCN (train.py) every frame sees ~25 s around it, and the training loss also punishes frame-to-frame
flicker, so the timeline goes step to step instead of 111162222034333.

Data: landmark caches only (extract.py / pskus_eval.py). Split by PSKUS DataSet, so test sites are never seen:
  train  METC (all 211 videos) + PSKUS DataSet 1 3 4 5 6 9 10 11
  val    PSKUS DataSet 8      (epochs, step-change cost, alert threshold)
  test   PSKUS DataSet 2 7    (reported once)
DataSet5 camera105 is left out (red/green swapped, hands at the frame edge: see README).

python seg.py train --name seg            # -> weight/seg/model.pt, model.onnx, metrics.json
python seg.py eval weight/seg --set val   # frames, smoothness, compliance; --penalty to fix the step-change cost
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pskus_eval import washing_time
from run import WHO_SECONDS, hand_span
from train import STEPS, fill

RATE = 10  # frames per second inside the model
MODELS = ["weight/seg-v2-s0", "weight/seg-v2-s1"]  # the ensemble run.py uses
PENALTY, ALERT = 5.0, 2.0  # cost of a step change (Viterbi); a step with fewer expected seconds is reported missing (both tuned on val)
K = len(STEPS)
SPLIT = {"train": [1, 3, 4, 5, 6, 8, 9], "val": [10, 11], "test": [2, 7]}  # val switches steps about as often as test (DataSet8 alone: half as often)


def videos(part):
    """[(name, x [n,2,21,3] with x in frame-height units, p [n,2], ref [n], fps)] of one split part."""
    out = []
    if part == "train":
        for f in sorted(glob.glob("cache/kpt-engine-0.3/*.npz")):
            d = np.load(f)
            x = d["lm"].copy()
            x[..., 0] *= 640 / 480
            lab = d["label"].astype(np.int64)
            out.append(("metc/" + Path(f).stem, x, d["present"], np.where(lab >= K, 0, lab), 16.0))
    for ds in SPLIT[part]:
        for f in sorted(glob.glob(f"cache/kpt-pskus/DataSet{ds}/*.npz")):
            if ds == 5 and f.endswith("camera105.npz"):
                continue
            d = np.load(f)
            x = d["x"].copy()
            x[..., 0] *= float(d["W"]) / float(d["H"])
            n = min(len(x), len(d["ref"]))
            out.append((f"DataSet{ds}/" + Path(f).stem, x[:n], d["p"][:n], d["ref"][:n], float(d["fps"])))
    return out


def frame_features(x, p):
    """x [B,T,2,21,3], p [B,T,2] -> [B,T,254]: the missing hand filled with a copy of the other one (as train.py), normalized
    by the wrists' centre and hand size averaged over 1 s around each frame (frames without hands borrow from neighbours),
    plus frame-to-frame differences and the presence flags."""
    x = fill(x, p, "copy")
    have = (x[..., 0, :2].abs().sum(-1) > 0).float()  # [B,T,2]
    w = have.sum(-1)  # hands per frame
    c = (x[..., 0, :2] * have[..., None]).sum(2)  # [B,T,2] sum of wrists
    s = ((x[..., 9, :2] - x[..., 0, :2]).norm(dim=-1) * have).sum(-1)  # [B,T]
    pool = lambda v: F.avg_pool1d(v.transpose(1, 2) if v.dim() == 3 else v[:, None], RATE + 1, 1, RATE // 2, count_include_pad=False)
    wn = pool(w).squeeze(1).clamp(min=1e-6)
    c = (pool(c) / wn[:, None]).transpose(1, 2)
    s = (pool(s).squeeze(1) / wn).clamp(min=1e-3)
    xy = (x[..., :2] - c[:, :, None, None]) / s[..., None, None, None]
    z = x[..., 2:] / s[..., None, None, None]
    f = (torch.cat([xy, z], -1) * have[..., None, None]).flatten(2)
    d = torch.cat([torch.zeros_like(f[:, :1]), f[:, 1:] - f[:, :-1]], 1)
    return torch.cat([f, d, p], -1)


class Stage(nn.Module):
    def __init__(self, cin, w, layers):
        super().__init__()
        self.inp = nn.Conv1d(cin, w, 1)
        self.layers = nn.ModuleList(nn.Conv1d(w, w, 3, padding=2 ** i, dilation=2 ** i) for i in range(layers))
        self.mix = nn.ModuleList(nn.Conv1d(w, w, 1) for _ in range(layers))
        self.out = nn.Conv1d(w, K, 1)
        self.drop = nn.Dropout(0.3)

    def forward(self, h, mask):
        h = self.inp(h)
        for conv, mix in zip(self.layers, self.mix):
            h = (h + self.drop(mix(F.relu(conv(h))))) * mask
        return self.out(h) * mask


class SegModel(nn.Module):
    """landmarks [B,T,2,21,3] (x in frame-height units) at 10 fps, present [B,T,2] -> logits [B,T,7] per frame (offline: sees both ways)."""

    def __init__(self, w=64, layers=10, stages=3):
        super().__init__()
        self.stages = nn.ModuleList([Stage(254, w, layers)] + [Stage(K, w, layers) for _ in range(stages - 1)])

    def forward(self, landmarks, present, mask=None, all_stages=False):
        f = frame_features(landmarks, present).transpose(1, 2)
        mask = torch.ones_like(f[:, :1]) if mask is None else mask[:, None]
        outs = [self.stages[0](f, mask)]
        for st in self.stages[1:]:
            outs.append(st(F.softmax(outs[-1], 1) * mask, mask))
        return [o.transpose(1, 2) for o in outs] if all_stages else outs[-1].transpose(1, 2)


def resample(n, fps, phase=0.0, speed=1.0):
    """Indices of the source frames for 10 fps (speed > 1 plays faster)."""
    m = max(1, int(n * RATE / (fps * speed)))
    return np.minimum(np.round((np.arange(m) + phase) * fps * speed / RATE), n - 1).astype(int)


def augment(x, p, rng, drop=0.3):
    """Rotation of the whole video (360 degrees) and mirror; spans with one hand removed."""
    a = rng.uniform(-np.pi, np.pi)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    if rng.random() < 0.5:
        r = r @ np.diag([-1, 1]).astype(np.float32)
    x = x.copy()
    have = x[..., :2].any(-1)
    x[..., :2] = (x[..., :2] @ r.T) * have[..., None]
    p = p.copy()
    for _ in range(rng.poisson(len(x) / RATE / 10 * drop * 3)):  # ~3 spans per 10 s at drop 0.3
        s, e = rng.integers(0, len(x)), rng.integers(RATE // 2, 3 * RATE)
        k = rng.integers(0, 2)
        x[s:s + e, k], p[s:s + e, k] = 0, 0
    return x, p


def viterbi(logp, penalty):
    """Best label path for log-probabilities [T,K] with `penalty` per change of label."""
    T = len(logp)
    back = np.zeros((T, K), np.int64)
    v = logp[0].copy()
    for t in range(1, T):
        stay, best = v, v.max()
        move = best - penalty
        back[t] = np.where(stay >= move, np.arange(K), v.argmax())
        v = np.maximum(stay, move) + logp[t]
    lab = np.zeros(T, np.int64)
    lab[-1] = v.argmax()
    for t in range(T - 1, 0, -1):
        lab[t - 1] = back[t, lab[t]]
    return lab


@torch.no_grad()
def predict(model, x, p, fps, tta=False):
    """Log-probabilities at 10 fps [m,7] and the source index of each 10 fps frame. tta: mean over 4 rotations x mirror."""
    i = resample(len(x), fps)
    xx, pp = torch.from_numpy(x[i]).cuda()[None], torch.from_numpy(p[i]).float().cuda()[None]
    if not tta:
        return F.log_softmax(model(xx, pp)[0], -1).cpu().numpy(), i
    have = (xx[..., :2].abs().sum(-1, keepdim=True) > 0).float()
    views = []
    for k in range(4):
        a = k * np.pi / 2
        for s in (1.0, -1.0):
            r = torch.tensor([[np.cos(a) * s, -np.sin(a)], [np.sin(a) * s, np.cos(a)]], dtype=torch.float32, device="cuda")
            views.append(torch.cat([(xx[..., :2] @ r.T) * have, xx[..., 2:]], -1))
    prob = torch.stack([F.softmax(model(v, pp)[0], -1) for v in views]).mean(0)
    return prob.log().cpu().numpy(), i


def to_frames(lab10, n, fps):
    return lab10[np.minimum(np.round(np.arange(n) * RATE / fps).astype(int), len(lab10) - 1)]


def segs(lab):
    return [int(lab[i]) for i in range(len(lab)) if i == 0 or lab[i] != lab[i - 1]]


def edit_score(a, b):
    """Segmental edit score (100 = same order of steps), as in the action-segmentation literature."""
    a, b = segs(a), segs(b)
    d = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        prev, d[0] = d.copy(), i
        for j, y in enumerate(b, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (x != y))
    return (1 - d[-1] / max(len(a), len(b), 1)) * 100


def frame_scores(rows, tol):
    """rows [(ref, lab, fps)] -> accuracy, macro: a frame is right when its label appears in the labels within tol seconds."""
    ok, ref = [], []
    for r, l, f in rows:
        w = round(tol * f)
        pad = np.concatenate([np.full(w, -1), r, np.full(w, -1)])
        win = np.lib.stride_tricks.sliding_window_view(pad, 2 * w + 1)
        ok.append((win == l[:, None]).any(1))
        ref.append(r)
    ok, ref = np.concatenate(ok), np.concatenate(ref)
    per = [ok[ref == k].mean() * 100 for k in range(K) if (ref == k).any()]
    return ok.mean() * 100, np.mean(per), per


def done(lab, fps, sec):
    return np.array([(lab == k).sum() / fps >= sec for k in range(1, K)])


def report(rows, spans, wash, need=1.0, alert=0.5, soft=None):
    """rows [(ref, lab, fps)], spans: hand span (s), wash: washing time from statistics.csv (or None) -> dict of every metric."""
    out = {}
    for tol in (0.5, 1.0):
        out[f"acc{tol}"], out[f"macro{tol}"], out[f"per{tol}"] = frame_scores(rows, tol)
    out["edit"] = np.mean([edit_score(l, r) for r, l, f in rows])
    mins = sum(len(r) / f for r, l, f in rows) / 60
    out["changes_per_min"] = sum(len(segs(l)) - 1 for r, l, f in rows) / mins
    out["changes_per_min_labels"] = sum(len(segs(r)) - 1 for r, l, f in rows) / mins
    out["short_per_min"] = sum(sum(1 for k in np.split(l, np.flatnonzero(np.diff(l)) + 1) if len(k) < f) for r, l, f in rows) / mins
    bad_s = np.array([not done(r, f, need).all() for r, l, f in rows])
    al_s = np.array([not done(l, f, alert).all() for r, l, f in rows]) if soft is None else np.array([(s < alert).any() for s in soft])
    have = np.array([w is not None for w in wash])
    bad_t = np.array([w is not None and w < WHO_SECONDS for w in wash])
    al_t = np.array([s < WHO_SECONDS for s in spans])
    for name, bad, al, keep in (("steps", bad_s, al_s, np.ones_like(have)), ("time", bad_t, al_t, have), ("either", bad_s | bad_t, al_s | al_t, have)):
        b, a = bad[keep], al[keep]
        out[f"{name}_compliant"] = int((~b).sum())
        out[f"{name}_fa"] = (a & ~b).sum() / max(1, (~b).sum()) * 100
        out[f"{name}_caught"] = (a & b).sum() / max(1, b.sum()) * 100
    return out


def line(r):
    per = " ".join(f"{v:.0f}" for v in r["per1.0"])
    return (f"frames +-0.5 s {r['acc0.5']:.1f}/{r['macro0.5']:.1f}, +-1 s {r['acc1.0']:.1f}/{r['macro1.0']:.1f} ({per}) | edit {r['edit']:.1f}, "
            f"changes/min {r['changes_per_min']:.1f} (labels {r['changes_per_min_labels']:.1f}), <1 s segments/min {r['short_per_min']:.1f} | "
            + " | ".join(f"{n}: {r[n + '_compliant']} compliant, FA {r[n + '_fa']:.1f}%, caught {r[n + '_caught']:.1f}%" for n in ("steps", "time", "either")))


def evaluate(model, vids, penalty, wash, alert=0.5, logs=None, soft=False):
    model.eval()
    rows, spans, ws = [], [], []
    for j, (name, x, p, ref, fps) in enumerate(vids):
        lp, _ = predict(model, x, p, fps) if logs is None else logs[j]
        lab = viterbi(lp, penalty) if penalty else lp.argmax(1)
        rows.append((ref, to_frames(lab, len(ref), fps), fps))
        spans.append(hand_span(p, fps))
        ws.append(wash.get(name.split("/")[-1]) if name.startswith("DataSet") else None)
    sec = [np.exp(lg[0][:, 1:]).sum(0) / RATE for lg in logs] if soft and logs is not None else None  # expected seconds of each step
    return report(rows, spans, ws, alert=alert, soft=sec)


def train(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tr, va = videos("train"), videos("val")
    wash = washing_time()
    freq = np.bincount(np.concatenate([v[3] for v in tr]), minlength=K) + 1
    weight = torch.tensor((freq.sum() / freq) ** a.wpow, dtype=torch.float32).cuda()
    weight /= weight.mean()
    model = SegModel(a.width, a.layers, a.stages).cuda()
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema)) if a.ema else None
    steps = a.epochs * (len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    print(f"train {len(tr)} videos, val {len(va)}, {sum(q.numel() for q in model.parameters())} params", flush=True)
    best, log = None, []
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(len(tr))
        for b in range(len(tr) // a.batch):
            items = []
            for j in order[b * a.batch:(b + 1) * a.batch]:
                name, x, p, ref, fps = tr[j]
                i = resample(len(x), fps, rng.random(), rng.uniform(0.8, 1.25))
                if len(i) > 300 * RATE:  # a 45 min video padded the whole batch out of the 4 GB GPU; the receptive field is ~100 s
                    i = i[(o := rng.integers(len(i) - 300 * RATE)):o + 300 * RATE]
                xx, pp = augment(x[i], p[i], rng)
                items.append((xx, pp, ref[i]))
            T = max(len(it[0]) for it in items)
            X = np.zeros((len(items), T, 2, 21, 3), np.float32)
            P = np.zeros((len(items), T, 2), np.float32)
            Y = np.full((len(items), T), -100, np.int64)
            M = np.zeros((len(items), T), np.float32)
            for k, (xx, pp, yy) in enumerate(items):
                X[k, :len(xx)], P[k, :len(xx)], Y[k, :len(xx)], M[k, :len(xx)] = xx, pp, yy, 1
            X, P, Y, M = (torch.from_numpy(v).cuda() for v in (X, P, Y, M))
            loss = 0
            for o in model(X, P, M, all_stages=True):
                loss = loss + F.cross_entropy(o.reshape(-1, K), Y.reshape(-1), weight=weight, ignore_index=-100)
                lp = F.log_softmax(o, -1)
                tm = (lp[:, 1:] - lp[:, :-1].detach()).pow(2).clamp(max=16).mean(-1)  # MS-TCN smoothing loss
                loss = loss + a.smooth * (tm * M[:, 1:]).sum() / M[:, 1:].sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema:
                ema.update_parameters(model)
        if ep % 5 == 4 or ep == a.epochs - 1:
            r = evaluate(ema.module if ema else model, va, 0, wash)
            log.append(dict(epoch=ep + 1, loss=loss.item(), **r))
            print(f"epoch {ep + 1} loss {float(loss):.3f} | val argmax: {line(r)}", flush=True)
    out = Path("weight") / a.name
    out.mkdir(parents=True, exist_ok=True)
    model = ema.module if ema else model
    torch.save(model.state_dict(), out / "model.pt")
    json.dump(dict(vars(a), log=log), open(out / "metrics.json", "w"), indent=1)
    export(model, out / "model.onnx")


def export(model, path):
    model = model.eval().cpu()
    torch.onnx.export(model, (torch.zeros(1, 100, 2, 21, 3), torch.ones(1, 100, 2)), str(path), dynamo=False, opset_version=17,
                      input_names=["landmarks", "present"], output_names=["logits"],
                      dynamic_axes={"landmarks": {0: "B", 1: "T"}, "present": {0: "B", 1: "T"}, "logits": {0: "B", 1: "T"}})
    model.cuda()


def whole_video(folders, x, p, fps, aspect, penalty=PENALTY):
    """run.py: landmarks of a video (x in 0..1 of the frame) -> log-probabilities per frame [n,7], label per frame [n], expected seconds of steps 1-6."""
    x = x.copy()
    x[..., 0] *= aspect
    outs = [predict(load(f)[0], x, p, fps, tta=True) for f in folders]
    lp = np.log(np.mean([np.exp(o[0]) for o in outs], 0))
    j = np.minimum(np.round(np.arange(len(x)) * RATE / fps).astype(int), len(lp) - 1)
    return lp[j], viterbi(lp, penalty)[j], np.exp(lp[:, 1:]).sum(0) / RATE


def load(folder):
    m = json.load(open(Path(folder) / "metrics.json"))
    model = SegModel(m["width"], m["layers"], m["stages"]).cuda()
    model.load_state_dict(torch.load(Path(folder) / "model.pt"))
    return model.eval(), m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("folder", nargs="*", help="eval: one or more runs; several = ensemble (mean of their probabilities)")
    ap.add_argument("--name", default="seg")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--stages", type=int, default=3)
    ap.add_argument("--smooth", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wpow", type=float, default=0.5, help="class weight = (1 / frequency) ** wpow")
    ap.add_argument("--ema", type=float, default=0.999, help="weights averaged with this decay (0 = off)")
    ap.add_argument("--set", default="val", choices=["val", "test"])
    ap.add_argument("--penalty", type=float, nargs="*", default=[0, 2, 4, 8, 16, 32])
    ap.add_argument("--alert", type=float, nargs="*", default=[0.5])
    ap.add_argument("--tau", type=float, default=0.0, help="subtract tau x log(class prior of the training labels) before decoding")
    ap.add_argument("--tta", action="store_true", help="mean over 4 rotations x mirror")
    ap.add_argument("--soft", action="store_true", help="a step counts as done by its summed probability (expected seconds), not by voted frames")
    a = ap.parse_args()
    torch.cuda.set_stream(torch.cuda.Stream())
    if a.cmd == "train":
        train(a)
    else:
        models = [load(f)[0] for f in a.folder]
        vids, wash = videos(a.set), washing_time()
        logs = []
        prior = np.bincount(np.concatenate([v[3] for v in videos("train")]), minlength=K) + 1.0
        prior /= prior.sum()  # logit adjustment: --tau 0 keeps the model's own prior
        for _, x, p, _, fps in vids:
            outs = [predict(m, x, p, fps, a.tta) for m in models]
            logs.append((np.log(np.mean([np.exp(o[0]) for o in outs], 0)) - a.tau * np.log(prior), outs[0][1]))
        model = models[0]
        for pen in a.penalty:
            for al in a.alert:
                print(f"{a.set} penalty {pen:g} alert < {al:g} s{' (soft)' if a.soft else ''}: {line(evaluate(model, vids, pen, wash, al, logs, a.soft))}", flush=True)
