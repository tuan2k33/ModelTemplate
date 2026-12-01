"""COCO-panoptic -> semantic label maps for the dense heads: 133 classes (80 things + 53 stuff) as contiguous ids 0..132 in category-id order,
255 = unlabeled. Each map is stretched to 320x320 with nearest neighbour (the image is stretched to 640x640 for D-FINE, so this is stride 2) and
stored as a PNG inside ~/.dev/cache/ModelTemplate/panoptic-sem320_<split>.zip, named like the image, class names in sem_classes.json there.
    python sem_prep.py val train [--workers 3]"""
import argparse, io, json, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2, numpy as np

D, S = Path("data/coco"), 320
INFO = {}  # file name -> [(segment id, class index)]
OUT = Path.home() / ".dev/cache/ModelTemplate"  # derived data: ext4 cache, not data/ (data/ only gets downloads)


def convert(args):
    split, names, info = args  # the segment table travels with each chunk (py3.14 starts workers with forkserver, nothing is inherited)
    z = zipfile.ZipFile(D / f"annotations/panoptic_{split}2017.zip")
    out = []
    for n in names:
        rgb = cv2.imdecode(np.frombuffer(z.read(f"panoptic_{split}2017/{n}"), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].astype(np.int32)
        sid = rgb[..., 0] + 256 * rgb[..., 1] + 65536 * rgb[..., 2]
        lab = np.full(sid.shape, 255, np.uint8)
        for s, c in info[n]:
            lab[sid == s] = c
        ok, png = cv2.imencode(".png", cv2.resize(lab, (S, S), interpolation=cv2.INTER_NEAREST))
        out.append((n, png.tobytes()))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="+", choices=["train", "val"])
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    src = zipfile.ZipFile(D / "panoptic_annotations_trainval2017.zip")
    for split in a.splits:
        for f in (f"annotations/panoptic_{split}2017.json", f"annotations/panoptic_{split}2017.zip"):
            if not (D / f).exists():
                src.extract(f, D)
        js = json.load(open(D / f"annotations/panoptic_{split}2017.json"))
        cats = sorted(js["categories"], key=lambda c: c["id"])
        idx = {c["id"]: i for i, c in enumerate(cats)}
        json.dump([dict(name=c["name"], isthing=c["isthing"]) for c in cats], open(OUT / "sem_classes.json", "w"))
        INFO.clear()
        INFO.update({x["file_name"]: [(s["id"], idx[s["category_id"]]) for s in x["segments_info"] if not s.get("iscrowd")] for x in js["annotations"]})
        del js
        names = sorted(INFO)
        chunks = [(split, names[i:i + 500], {n: INFO[n] for n in names[i:i + 500]}) for i in range(0, len(names), 500)]
        OUT.mkdir(parents=True, exist_ok=True)
        dst = OUT / f"panoptic-sem320_{split}.zip"
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zo, ProcessPoolExecutor(a.workers) as ex:
            done = 0
            for res in ex.map(convert, chunks):
                for n, png in res:
                    zo.writestr(n, png)
                done += len(res)
                if done % 10000 < 500:
                    print(f"{split}: {done}/{len(names)}", flush=True)
        print(f"{split}: {len(names)} maps -> {dst}, {len(cats)} classes", flush=True)
