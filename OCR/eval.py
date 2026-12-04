"""Sanity check on synthetic pages (no dataset needed): printed English lines in several fonts, sizes and a small skew, rendered with PIL.
Reports lines found, character accuracy (1 - edit distance / length) and exact lines. Not a benchmark: real photos are harder.
    python eval.py weight/ppocr-tiny [--pages 20] [--seed 0]"""
import argparse, json, random, time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from model import OCR

FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]
WORDS = ("invoice total amount due date customer number order item price quantity tax paid cash card change thank you for shopping with us "
         "street road city phone email account balance payment reference description unit discount subtotal receipt store open daily").split()


def line(rng):
    parts = [rng.choice(WORDS) for _ in range(rng.randint(2, 6))]
    if rng.random() < 0.6:
        parts.append(rng.choice([f"{rng.randint(1, 999)}.{rng.randint(0, 99):02d}", f"#{rng.randint(1000, 99999)}", f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026"]))
    s = " ".join(parts)
    return s.capitalize() if rng.random() < 0.5 else s.upper() if rng.random() < 0.3 else s


def page(rng, w=1240, h=1754):
    img = Image.new("RGB", (w, h), (250, 250, 245))
    d, y, gt = ImageDraw.Draw(img), 80, []
    while y < h - 120:
        font = ImageFont.truetype(rng.choice(FONTS), rng.randint(22, 44))
        t = line(rng)
        x = rng.randint(60, 200)
        d.text((x, y), t, fill=(20, 20, 20), font=font)
        x0, y0, x1, y1 = d.textbbox((x, y), t, font=font)
        gt.append((t, (x0, y0, x1, y1)))
        y = y1 + rng.randint(20, 60)
    a = rng.uniform(-2, 2)  # small skew of the whole page
    M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1)
    out = cv2.warpAffine(np.asarray(img), M, (w, h), borderValue=(250, 250, 245))
    gt = [(t, M @ np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 1])) for t, b in gt]  # GT line centre after the skew
    return out, gt


def dist(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        q = [i]
        for j, cb in enumerate(b, 1):
            q.append(min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = q
    return p[-1]


ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("--pages", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng, ocr = random.Random(a.seed), OCR(a.weights)
n = found = exact = chars = errs = 0
ts = []
for _ in range(a.pages):
    img, gt = page(rng)
    t0 = time.perf_counter()
    pred = ocr(img)
    ts.append(time.perf_counter() - t0)
    for text, c in gt:
        n += 1
        chars += len(text)
        hit = [t for p, t, _ in pred if cv2.pointPolygonTest(p.astype(np.float32), (float(c[0]), float(c[1])), False) >= 0]
        if not hit:
            errs += len(text)
            continue
        found += 1
        e = min(dist(t, text) for t in hit)
        errs += min(e, len(text))
        exact += e == 0
print(json.dumps(dict(pages=a.pages, lines=n, found=round(100 * found / n, 1), char_acc=round(100 * (1 - errs / chars), 2), exact_lines=round(100 * exact / n, 1),
                      ms_per_page=round(1000 * float(np.median(ts[1:] or ts)), 1))))
