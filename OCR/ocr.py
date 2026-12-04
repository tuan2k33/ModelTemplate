"""Text lines of an image: box corners, text, score; optionally the image with the boxes drawn.
    python ocr.py weight/ppocr-tiny image.jpg [--out result.jpg] [--min-score 0.5]"""
import argparse

import cv2
import numpy as np

from model import OCR

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("image")
ap.add_argument("--out")
ap.add_argument("--min-score", type=float, default=0.5)
a = ap.parse_args()
img = cv2.imread(a.image)[..., ::-1].copy()
lines = OCR(a.weights)(img, a.min_score)
for pts, text, s in lines:
    print(f"{s:.2f}  {text}")
if a.out:
    out = img[..., ::-1].copy()
    cv2.polylines(out, [p.astype(np.int32) for p, _, _ in lines], True, (0, 0, 255), 2)
    cv2.imwrite(a.out, out)
