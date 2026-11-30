"""COCO val2017 mAP (pycocotools) of an engine made by export.py (boxes already in image pixels).
Data: data/coco/{val2017.zip,annotations_trainval2017.zip} (images.cocodataset.org). Only for COCO-trained engines.
    python eval.py weight/dfine-n/model.engine [--start N] [--limit N]"""
import argparse, json, zipfile
from pathlib import Path

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.io import ImageReadMode, decode_jpeg

from model import Engine

COCO_DIR = Path("data/coco")
ap = argparse.ArgumentParser()
ap.add_argument("engine")
ap.add_argument("--start", type=int, default=0, help="skip the first N images (val2017 sorted by name)")
ap.add_argument("--limit", type=int, help="N images only (after --start)")
a = ap.parse_args()
ann_file = COCO_DIR / "instances_val2017.json"
if not ann_file.exists():
    zipfile.ZipFile(COCO_DIR / "annotations_trainval2017.zip").extract("annotations/instances_val2017.json", COCO_DIR)
    (COCO_DIR / "annotations/instances_val2017.json").replace(ann_file)
ann, z, eng = COCO(str(ann_file)), zipfile.ZipFile(COCO_DIR / "val2017.zip"), Engine(a.engine)
cat = sorted(ann.getCatIds())  # the 80 contiguous classes -> COCO's 91 ids
names = sorted(n for n in z.namelist() if n.endswith(".jpg"))[a.start:][:a.limit]
res = []
for n in names:
    g = decode_jpeg(torch.frombuffer(bytearray(z.read(n)), dtype=torch.uint8), mode=ImageReadMode.RGB).cuda().permute(1, 2, 0)  # HWC uint8 on the GPU
    res += [dict(image_id=int(Path(n).stem), category_id=cat[int(c)], bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(s))
            for x1, y1, x2, y2, s, c in eng(g[None])[0][0] if s >= 0.001]
e = COCOeval(ann, ann.loadRes(res), "bbox")
e.params.imgIds = [int(Path(n).stem) for n in names]
e.evaluate(); e.accumulate(); e.summarize()
print(json.dumps(dict(images=len(names), map50_95=round(100 * e.stats[0], 2), map50=round(100 * e.stats[1], 2), map75=round(100 * e.stats[2], 2))))
