"""D-FINE checkpoint -> weight/dfine-<size>/model.onnx -> model.engine (FP16, pre- and post-processing inside). Sizes: n s m l x.
    python export.py n [s m l x]"""
import sys
from pathlib import Path

from model import SIZES, compile_engine, export

for s in sys.argv[1:] or ["n"]:
    assert s in SIZES, f"size must be one of {' '.join(SIZES)}"
    d = Path(f"weight/dfine-{s}")
    export(s, d / "model.onnx")
    compile_engine(d / "model.onnx", d / "model.engine")
    print(f"{SIZES[s]} -> {d / 'model.engine'}")
