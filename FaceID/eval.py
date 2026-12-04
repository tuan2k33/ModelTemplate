"""Face verification accuracy of the TensorRT engine (and optionally the ONNX models on the CPU, slow): 10-fold, cosine threshold picked on 9 folds, tested on the 10th.
Decoding (nvJPEG), engine, normalization, cosine and folds all run on the GPU. Embeddings are cached in cache/emb-<set>-<model>.npz.
    python eval.py [--prec int8|fp16|fp32] [--calib minmax|percentile|entropy] [--sets lfw,cfp_fp,agedb_30] [--models engine,qdq,orig] [--pairs N]
Model: AuraFace-v1 (Apache-2.0), quantized here for --prec int8."""
import argparse, functools, json, time

import numpy as np
import torch

import dataset
from model import AURA, BATCH, CACHE, Engine, aura_model, compile_engine

QDQ = ENG = None  # set by paths() for the chosen precision


def paths(a):
    global QDQ, ENG
    tag = f"aura-{a.prec}" + (f"-{a.calib}{a.ncalib}" if a.prec == "int8" else "")
    QDQ, ENG = CACHE / f"{tag}.onnx", CACHE / f"{tag}.engine"
    return tag


def build_onnx(a):
    import onnx
    CACHE.mkdir(exist_ok=True)
    calib = None
    if a.prec == "int8":  # CALFW faces spread over the whole set, normalized as the front end does
        enc, _ = dataset.load("calfw")
        pick = np.linspace(0, len(enc) - 1, a.ncalib).astype(int)
        calib = ((dataset.decode([enc[i] for i in pick]).permute(0, 3, 1, 2).float() - 127.5) / 127.5).cpu().numpy()
    m = aura_model(calib, a.calib)
    if a.prec == "fp16":
        from onnxconverter_common import float16
        m = float16.convert_float_to_float16(m, keep_io_types=True)
    onnx.save(m, QDQ)


def runner(name, a):
    """uint8 [n,112,112,3] cuda tensor -> float embeddings (cuda tensor)."""
    if name == "engine":
        if not ENG.exists():
            if not QDQ.exists():
                build_onnx(a)
            compile_engine(QDQ, ENG)
        e = Engine(ENG)
        return lambda x: torch.cat([e(x[i:i + BATCH], gpu=True)[0] for i in range(0, len(x), BATCH)])
    import onnxruntime as ort
    if name == "qdq":
        s = ort.InferenceSession(str(QDQ))
        f = lambda x: s.run(None, {"image": x.cpu().numpy()})[0]
    else:  # the original FP32 model, normalized NCHW float
        s = ort.InferenceSession(str(AURA))
        f = lambda x: s.run(None, {"data": ((x.cpu().numpy().astype(np.float32) - 127.5) / 127.5).transpose(0, 3, 1, 2)})[0]
    return lambda x: torch.as_tensor(np.concatenate([f(x[i:i + 16]) for i in range(0, len(x), 16)]), device="cuda")


def kfold_acc(sim, same, k=10):
    """Mean and std of the accuracy over k folds; the threshold is the best one on the other folds."""
    idx = torch.arange(len(sim), device="cuda").reshape(k, -1)
    ths = sim.sort().values[::20]
    accs = []
    for f in range(k):
        tr, te = idx[torch.arange(k, device="cuda") != f].ravel(), idx[f]
        best = ths[((sim[tr, None] > ths) == same[tr, None]).float().mean(0).argmax()]
        accs.append(((sim[te] > best) == same[te]).float().mean())
    accs = torch.stack(accs)
    return accs.mean().item(), accs.std(unbiased=False).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prec", default="fp16", choices=["int8", "fp16", "fp32"])
    p.add_argument("--calib", default="minmax", choices=["minmax", "percentile", "entropy"])
    p.add_argument("--ncalib", type=int, default=512, help="CALFW faces used for INT8 calibration")
    p.add_argument("--sets", default="lfw,cfp_fp,agedb_30")
    p.add_argument("--models", default="engine")
    p.add_argument("--pairs", type=int, help="use only the first N pairs (a multiple of 10)")
    a = p.parse_args()
    tag = paths(a)
    src = {"engine": ENG, "qdq": QDQ, "orig": AURA}  # an embedding cache older than its model is recomputed
    runs = {m: functools.cache(lambda m=m: runner(m, a)) for m in a.models.split(",")}  # a model is only loaded if some embeddings are missing
    out = {}
    for d in a.sets.split(","):
        enc, same = dataset.load(d)
        if a.pairs:
            enc, same = enc[:2 * a.pairs], same[:a.pairs]
        same = torch.as_tensor(same, device="cuda")
        for m, run in runs.items():
            t = time.time()
            c = CACHE / f"emb-{d}-{tag}-{m}.npz"
            if not a.pairs and c.exists() and c.stat().st_mtime > src[m].stat().st_mtime:
                e = torch.as_tensor(np.load(c)["emb"], device="cuda").double()
            else:
                e = torch.cat([run()(dataset.decode(enc[i:i + BATCH])) for i in range(0, len(enc), BATCH)])
                if not a.pairs:
                    np.savez(c, emb=e.float().cpu().numpy())
                e = e.double()
            e /= e.norm(dim=1, keepdim=True)
            acc, std = kfold_acc((e[0::2] * e[1::2]).sum(1), same)
            out[f"{d}/{m}"] = dict(acc=round(100 * acc, 2), std=round(100 * std, 2), pairs=len(same), seconds=round(time.time() - t, 1))
            print(d, m, out[f"{d}/{m}"], flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
