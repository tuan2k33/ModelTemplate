"""PP-OCRv6 ONNX from Hugging Face (PaddlePaddle/PP-OCRv6_<size>_{det,rec}_onnx) -> weight/ppocr-<size>/{det,rec}.{onnx,engine}, FP16. Sizes: tiny small medium.
    python export.py tiny [small medium]"""
import sys
from pathlib import Path

from model import SIZES, build

for s in sys.argv[1:] or ["tiny"]:
    assert s in SIZES, f"size must be one of {' '.join(SIZES)}"
    build(s, Path(f"weight/ppocr-{s}"))
    print(f"PP-OCRv6 {s} -> weight/ppocr-{s}/det.engine, rec.engine")
