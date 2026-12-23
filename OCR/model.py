"""PaddleOCR PP-OCRv6 (Apache-2.0, sizes tiny / small / medium) as two FP16 TensorRT engines with their pre-processing inside, the engine runner and the
CPU steps between them (DBNet boxes, line crops, CTC decoding).
det: uint8 [1,H,W,3] RGB -> keep-ratio resize to fit SIDE x SIDE, BGR, ImageNet normalization, padded right / bottom -> `prob` float [1,1,SIDE,SIDE] text probability.
rec: uint8 [N,48,W,3] RGB line crops (height 48, padded right with 128) -> BGR, (x / 127.5 - 1) -> `idx` int32 [N,T] best class per step, `conf` float [N,T] its probability."""
import json, math, subprocess
from pathlib import Path

import cv2
import numpy as np
import onnx
import tensorrt as trt
import torch
from onnx import TensorProto as T, helper as h, numpy_helper as nh

CACHE = Path("cache/ppocr")
SIZES = ("tiny", "small", "medium")
SIDE, LINE_H, MAXW, MAXN, MAXIN = 960, 48, 1920, 32, 2048
THR, BOX_THR, UNCLIP = 0.2, 0.4, 1.4  # DBPostProcess of the model's inference.yml (small / medium say box_thresh 0.45)


def fetch(size, part):
    d = CACHE / f"{size}-{part}"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("inference.onnx", "inference.yml"):
        if not (d / f).exists():
            subprocess.run(["curl", "-sSfL", "-o", str(d / f), f"https://huggingface.co/PaddlePaddle/PP-OCRv6_{size}_{part}_onnx/resolve/main/{f}"], check=True)
    return d


def _consts(**kv):
    return [nh.from_array(np.array(v, np.int64 if isinstance(v, list) and all(isinstance(x, int) for x in v) else np.float32), k) for k, v in kv.items()]


def _fp16(src):
    from onnxconverter_common import float16
    return float16.convert_float_to_float16(onnx.load(src), keep_io_types=True)


def _wire(m, nodes, inits, new_input, post=(), outputs=()):
    g = m.graph
    old = list(g.node)
    del g.node[:], g.input[:]
    g.node.extend(list(nodes) + old + list(post))
    g.initializer.extend(inits)
    g.input.append(new_input)
    if outputs:
        del g.output[:]
        g.output.extend(outputs)
    return m


def det_onnx(size, dst):
    n = h.make_node
    inits = _consts(d_side=[SIDE], d_sidef=float(SIDE), d_s2=[2], d_s4=[4], d_s0=[0], d_one=[1], d_nc=[1, 3], d_bgr=[2, 1, 0], d_fixed=[1, 3, SIDE, SIDE],
                    d_mean=np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1) * 255, d_std=np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1) * 255)
    nodes = [n("Cast", ["image"], ["d_f0"], to=T.FLOAT), n("Gather", ["d_f0", "d_bgr"], ["d_f1"], axis=3), n("Transpose", ["d_f1"], ["d_f"], perm=[0, 3, 1, 2]),
             n("Shape", ["d_f"], ["d_shp"]), n("Slice", ["d_shp", "d_s2", "d_s4"], ["d_hw"]), n("Cast", ["d_hw"], ["d_hwf"], to=T.FLOAT),
             n("Div", ["d_sidef", "d_hwf"], ["d_rr"]), n("ReduceMin", ["d_rr"], ["d_r"], keepdims=1),                       # r = min(SIDE/H, SIDE/W)
             n("Mul", ["d_hwf", "d_r"], ["d_nf0"]), n("Round", ["d_nf0"], ["d_nf"]), n("Cast", ["d_nf"], ["d_ni"], to=T.INT64),  # [newH, newW]
             n("Concat", ["d_nc", "d_ni"], ["d_sizes"], axis=0),
             n("Resize", ["d_f", "", "", "d_sizes"], ["d_rs"], mode="linear", coordinate_transformation_mode="half_pixel"),
             n("Sub", ["d_rs", "d_mean"], ["d_c"]), n("Div", ["d_c", "d_std"], ["d_x0"]),                                    # normalized, so padding with 0 = mean colour
             n("Sub", ["d_side", "d_ni"], ["d_pad"]),                                                                         # [padH, padW]
             n("Slice", ["d_ni", "d_s0", "d_one"], ["d_nh"]), n("Slice", ["d_pad", "d_s0", "d_one"], ["d_ph"]), n("Slice", ["d_pad", "d_one", "d_s2"], ["d_pw"]),
             # TensorRT 11 cannot build a Pad with dynamic widths: Concat zero blocks instead
             n("Concat", ["d_nc", "d_nh", "d_pw"], ["d_sr"], axis=0), n("ConstantOfShape", ["d_sr"], ["d_br"], value=nh.from_array(np.zeros(1, np.float32))),
             n("Concat", ["d_x0", "d_br"], ["d_x1"], axis=3),
             n("Concat", ["d_nc", "d_ph", "d_side"], ["d_sb"], axis=0), n("ConstantOfShape", ["d_sb"], ["d_bb"], value=nh.from_array(np.zeros(1, np.float32))),
             n("Concat", ["d_x1", "d_bb"], ["d_x2"], axis=2), n("Reshape", ["d_x2", "d_fixed"], ["x"])]
    m = _fp16(fetch(size, "det") / "inference.onnx")
    out = m.graph.output[0].name
    post = [n("Identity", [out], ["prob"])]
    m = _wire(m, nodes, inits, h.make_tensor_value_info("image", T.UINT8, [1, "H", "W", 3]), post, [h.make_tensor_value_info("prob", T.FLOAT, [1, 1, SIDE, SIDE])])
    onnx.save(m, dst)


def rec_onnx(size, dst):
    import yaml
    n = h.make_node
    inits = _consts(r_bgr=[2, 1, 0], r_scale=1 / 127.5, r_one=1.0)
    nodes = [n("Cast", ["image"], ["r_f0"], to=T.FLOAT), n("Gather", ["r_f0", "r_bgr"], ["r_f1"], axis=3), n("Transpose", ["r_f1"], ["r_f"], perm=[0, 3, 1, 2]),
             n("Mul", ["r_f", "r_scale"], ["r_x0"]), n("Sub", ["r_x0", "r_one"], ["x"])]
    d = fetch(size, "rec")
    m = _fp16(d / "inference.onnx")
    out = m.graph.output[0].name
    post = [n("ArgMax", [out], ["r_idx"], axis=2, keepdims=0), n("Cast", ["r_idx"], ["idx"], to=T.INT32), n("ReduceMax", [out], ["conf"], axes=[2], keepdims=0)]
    m = _wire(m, nodes, inits, h.make_tensor_value_info("image", T.UINT8, ["N", LINE_H, "W", 3]), post,
              [h.make_tensor_value_info("idx", T.INT32, ["N", "T"]), h.make_tensor_value_info("conf", T.FLOAT, ["N", "T"])])
    chars = yaml.safe_load(open(d / "inference.yml"))["PostProcess"]["character_dict"]
    m.metadata_props.add(key="characters", value=json.dumps(["<blank>"] + chars + [" "], ensure_ascii=False))  # CTC: blank first, space last (use_space_char)
    onnx.save(m, dst)


def compile_engine(onnx_path, engine_path, shapes):
    r = subprocess.run(["trtexec", f"--onnx={onnx_path}", f"--saveEngine={engine_path}"] + [f"--{k}Shapes=image:{v}" for k, v in shapes.items()],
                       capture_output=True, text=True)
    assert r.returncode == 0, "\n".join(l for l in r.stdout.splitlines() if "[E]" in l)


def build(size, out):
    out.mkdir(parents=True, exist_ok=True)
    det_onnx(size, out / "det.onnx")
    compile_engine(out / "det.onnx", out / "det.engine", dict(min="1x8x8x3", opt=f"1x{SIDE}x{SIDE}x3", max=f"1x{MAXIN}x{MAXIN}x3"))
    rec_onnx(size, out / "rec.onnx")
    compile_engine(out / "rec.onnx", out / "rec.engine", dict(min=f"1x{LINE_H}x8x3", opt=f"8x{LINE_H}x320x3", max=f"{MAXN}x{LINE_H}x{MAXW}x3"))


class Engine:
    """TensorRT runner on torch CUDA tensors: Engine(path)(image=uint8 tensor) -> {output name: tensor}."""
    DT = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64}

    def __init__(self, path):
        self.e = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(Path(path).read_bytes())
        self.ctx = self.e.create_execution_context()
        names = [self.e.get_tensor_name(i) for i in range(self.e.num_io_tensors)]
        self.outs = [n for n in names if self.e.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]

    def __call__(self, **inputs):
        for k, x in inputs.items():
            self.ctx.set_input_shape(k, tuple(x.shape))
            self.ctx.set_tensor_address(k, x.data_ptr())
        ys = {n: torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=self.DT[self.e.get_tensor_dtype(n)], device="cuda") for n in self.outs}
        for n, y in ys.items():
            self.ctx.set_tensor_address(n, y.data_ptr())
        assert self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.current_stream().synchronize()
        return ys


def boxes(prob, h, w, box_thr=BOX_THR):
    """DBNet post-processing on the probability map: [(4x2 float corners in the image, score)], top to bottom."""
    r = min(SIDE / h, SIDE / w)
    nh_, nw_ = round(h * r), round(w * r)
    p = prob[:nh_, :nw_]
    cs, _ = cv2.findContours((p > THR).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    res = []
    for c in cs[:3000]:
        (cx, cy), (bw, bh), ang = cv2.minAreaRect(c)
        if min(bw, bh) < 3:
            continue
        x, y, ww, hh = cv2.boundingRect(c)
        m = np.zeros((hh, ww), np.uint8)
        cv2.fillPoly(m, [cv2.boxPoints(((cx - x, cy - y), (bw, bh), ang)).astype(np.int32)], 1)
        score = cv2.mean(p[y:y + hh, x:x + ww], m)[0]  # "fast" score: mean probability inside the box
        if score < box_thr:
            continue
        d = bw * bh * UNCLIP / (2 * (bw + bh))  # unclip: grow by area * ratio / perimeter on every side
        if min(bw, bh) + 2 * d < 5:
            continue
        pts = cv2.boxPoints(((cx, cy), (bw + 2 * d, bh + 2 * d), ang)) / r
        res.append((np.clip(pts, 0, [w - 1, h - 1]), score))
    return sorted(res, key=lambda b: (round(b[0][:, 1].min() / 10), b[0][:, 0].min()))


def crop(img, pts):
    """Perspective crop of one box, upright (tall crops turned), resized to height LINE_H (as PaddleOCR's get_rotate_crop_image + rec resize)."""
    s, d = pts.sum(1), np.diff(pts, axis=1)[:, 0]
    tl, br, tr, bl = pts[s.argmin()], pts[s.argmax()], pts[d.argmin()], pts[d.argmax()]
    w = int(max(np.linalg.norm(tl - tr), np.linalg.norm(bl - br)))
    hh = int(max(np.linalg.norm(tl - bl), np.linalg.norm(tr - br)))
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), np.float32([[0, 0], [w, 0], [w, hh], [0, hh]]))
    c = cv2.warpPerspective(img, M, (max(w, 1), max(hh, 1)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if c.shape[0] >= 1.5 * c.shape[1]:
        c = np.rot90(c)
    nw = min(MAXW, max(8, math.ceil(LINE_H * c.shape[1] / c.shape[0])))
    return cv2.resize(c, (nw, LINE_H), interpolation=cv2.INTER_LINEAR)


def decode(idx, conf, chars):
    """Greedy CTC: drop repeats and blanks. -> (text, mean probability of the kept steps)"""
    out = []
    for i, c in zip(idx, conf):
        keep = (i != 0) & np.r_[True, i[1:] != i[:-1]]
        out.append(("".join(chars[k] for k in i[keep]), float(c[keep].mean()) if keep.any() else 0.0))
    return out


class OCR:
    """OCR(weight/ppocr-<size>)(uint8 HxWx3 RGB numpy) -> [(4x2 corners, text, score)]."""

    def __init__(self, folder):
        f = Path(folder)
        self.det, self.rec = Engine(f / "det.engine"), Engine(f / "rec.engine")
        meta = {p.key: p.value for p in onnx.load(f / "rec.onnx", load_external_data=False).metadata_props}
        self.chars = json.loads(meta["characters"])

    def find(self, img):
        """Text boxes only: [(4x2 corners in img, score)], top to bottom."""
        h, w = img.shape[:2]
        s = min(1.0, MAXIN / max(h, w))  # det engine takes at most MAXIN per side; it shrinks to SIDE anyway
        small = img if s == 1 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        prob = self.det(image=torch.from_numpy(np.ascontiguousarray(small)).cuda()[None])["prob"][0, 0].cpu().numpy()
        return [(p / s, sc) for p, sc in boxes(prob, *small.shape[:2])]

    def __call__(self, img, min_score=0.5):
        bs = self.find(img)
        crops = [crop(img, p) for p, _ in bs]
        texts = [None] * len(crops)
        order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1])  # similar widths per batch, less padding
        for k in range(0, len(order), MAXN):
            ids = order[k:k + MAXN]
            W = max(crops[i].shape[1] for i in ids)
            x = np.full((len(ids), LINE_H, W, 3), 128, np.uint8)
            for j, i in enumerate(ids):
                x[j, :, :crops[i].shape[1]] = crops[i]
            y = self.rec(image=torch.from_numpy(x).cuda())
            for i, t in zip(ids, decode(y["idx"].cpu().numpy(), y["conf"].cpu().numpy(), self.chars)):
                texts[i] = t
        return [(p, t, s) for (p, _), (t, s) in zip(bs, texts) if s >= min_score and t.strip()]
