"""Document parsing as in PaddleOCR-VL-1.8, without Paddle: PP-DocLayoutV4 (layout: 25 region classes, quadrilaterals, reading order; transformers)
then PaddleOCR-VL-1.8 (0.9B) on each region crop with the prompt of its class, assembled into Markdown in reading order. Both FP16, both Apache-2.0.
Simplified against the official pipeline: no page rectification (deformation head unused), overlap filter: containers give way to their regions, then a region over half inside a higher-score one is dropped,
charts / seals / images are kept as image placeholders (as the official default), inline formulas are left to the text region around them.
Weights: cache/PP-DocLayoutV4 (PaddlePaddle/PP-DocLayoutV4_safetensors), cache/PaddleOCR-VL-1.8.
--trtllm reads all regions of a page in one TensorRT-LLM batch (trtllm_vl.py; run with ~/.dev/venvs/trtllm-try/bin/python and TLLM_WORKER_USE_SINGLE_PROCESS=1).
    python doc.py page.png|doc.pdf [--out out/doc] [--pages 1 2] [--dpi 200] [--trtllm]   -> <out>/<name>[-pNN].md and -layout.jpg"""
import argparse, re
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageTextToText, AutoModelForObjectDetection, AutoProcessor

PROMPT = {"table": "Table Recognition:", "display_formula": "Formula Recognition:"}
SKIP = {"inline_formula", "formula_number"}  # read inside their text line / next to the formula
IMAGE = {"image", "chart", "seal", "header_image", "footer_image"}
TITLE = {"doc_title": "# ", "paragraph_title": "## "}


def quad_crop(img, pts, pad=4):
    """Upright crop of a quadrilateral (corners in any order), a few pixels of margin."""
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    if len(pts) != 4:
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    s, d = pts.sum(1), np.diff(pts, axis=1)[:, 0]
    tl, br, tr, bl = pts[s.argmin()], pts[s.argmax()], pts[d.argmin()], pts[d.argmax()]
    w = int(max(np.linalg.norm(tl - tr), np.linalg.norm(bl - br))) + 2 * pad
    h = int(max(np.linalg.norm(tl - bl), np.linalg.norm(tr - br))) + 2 * pad
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), np.float32([[pad, pad], [w - pad, pad], [w - pad, h - pad], [pad, h - pad]]))
    return cv2.warpPerspective(img, M, (max(w, 8), max(h, 8)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def inside(a, b):
    """Fraction of box a's area inside box b (xyxy)."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


class Doc:
    def __init__(self, layout="cache/PP-DocLayoutV4", vl="cache/PaddleOCR-VL-1.8", threshold=0.5, compile=True, trtllm=False):
        self.lp = AutoImageProcessor.from_pretrained(layout)
        self.layout = AutoModelForObjectDetection.from_pretrained(layout, dtype=torch.float16).cuda().eval()
        self.vp = AutoProcessor.from_pretrained(vl)
        self.labels, self.threshold, self.llm = self.layout.config.id2label, threshold, None
        if trtllm:
            import trtllm_vl
            self.llm = trtllm_vl.engine(vl)
            return
        self.vp.tokenizer.padding_side = "left"
        self.vl = AutoModelForImageTextToText.from_pretrained(vl, dtype=torch.float16).cuda().eval()
        self.vl.generation_config.use_cache = True  # the checkpoint ships use_cache=False
        if compile:  # generate() then runs the decode step as a CUDA graph: ~10 ms/token instead of ~50 (eager, bound by kernel launches)
            self.vl.generation_config.cache_implementation = "static"

    @torch.inference_mode()
    def regions(self, img):
        """[(label, score, xyxy, quad)] in reading order, overlaps removed."""
        x = self.lp(images=Image.fromarray(img), return_tensors="pt").to("cuda", torch.float16)
        r = self.lp.post_process_object_detection(self.layout(**x), threshold=self.threshold, target_sizes=[img.shape[:2]])[0]
        dets = [(self.labels[l], s, b, (q.float().cpu().numpy() if torch.is_tensor(q) else np.asarray(q, np.float32)).reshape(-1, 2))
                for s, l, b, q in zip(r["scores"].tolist(), r["labels"].tolist(), r["boxes"].tolist(), r["polygon_points"]) if self.labels[l] not in SKIP]
        n = len(dets)
        # a container holding 2+ regions (the whole reference list around its entries) gives way to them; images keep the labels drawn inside
        parent = {i for i in range(n) if dets[i][0] not in IMAGE and sum(inside(dets[j][2], dets[i][2]) > 0.8 for j in range(n) if j != i) >= 2}
        keep = []
        for i in sorted(set(range(n)) - parent, key=lambda i: -dets[i][1]):  # higher score wins a duplicate (a paragraph's last line found twice)
            if all(inside(dets[i][2], dets[k][2]) <= 0.5 for k in keep):
                keep.append(i)
        return [dets[i] for i in sorted(keep)]  # back to reading order

    @staticmethod
    def cap(patches, prompt):
        """Token cap from the region's patches (dense text ~0.1 token per patch; tables / formulas need more); also stops a repetition loop."""
        return min(2048, max(64, patches // (4 if prompt == "OCR:" else 2)))

    @torch.inference_mode()
    def read(self, items):
        """[(crop, prompt)] -> texts. TensorRT-LLM: one batch (in-flight batching, paged KV cache).
        transformers: one region at a time, under the CUDA graph a padded batch is slower than batch 1,
        and the static cache is the smallest of 1024 / 2048 / 4096 that fits (attention runs over the whole cache every step)."""
        if self.llm:
            import trtllm_vl
            from tensorrt_llm import SamplingParams
            # trtllm_vl does not upscale small crops (lines are fed at ~42 px); a page number alone is then too few patches and decodes to garbage,
            # so crops under the HF default area are upscaled to it here, as transformers does
            up = lambda c: cv2.resize(c, None, fx=(f := max(1.0, (112896 / (c.shape[0] * c.shape[1])) ** 0.5)), fy=f, interpolation=cv2.INTER_CUBIC)
            items = [(up(c), p) for c, p in items]
            reqs = [{"prompt": trtllm_vl.prompt(self.vp, p), "multi_modal_data": {"image": [Image.fromarray(c)]}} for c, p in items]
            sps = [SamplingParams(max_tokens=self.cap(min(c.shape[0] * c.shape[1], 1003520) // 196, p), temperature=0) for c, p in items]
            return [o.outputs[0].text.strip() for o in self.llm.generate(reqs, sps, use_tqdm=False)]
        texts = []
        for c, prompt in items:
            msgs = [[{"role": "user", "content": [{"type": "image", "image": Image.fromarray(c)}, {"type": "text", "text": prompt}]}]]
            x = self.vp.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
            n = self.cap(x["pixel_values"].shape[0], prompt)
            self.vl.generation_config.max_cache_len = next((L for L in (1024, 2048, 4096) if x["input_ids"].shape[-1] + n <= L), 8192)
            out = self.vl.generate(**x, max_new_tokens=n, do_sample=False)[0, x["input_ids"].shape[-1]:]
            texts.append(self.vp.decode(out, skip_special_tokens=True).strip())
        return texts

    def __call__(self, img):
        """uint8 HxWx3 RGB -> (markdown, regions with their text)."""
        regs = self.regions(img)
        ids = [i for i, r in enumerate(regs) if r[0] not in IMAGE]
        texts = [None] * len(regs)
        for i, t in zip(ids, self.read([(quad_crop(img, regs[i][3]), PROMPT.get(regs[i][0], "OCR:")) for i in ids])):
            texts[i] = t
        md = []
        for (name, s, b, q), t in zip(regs, texts):
            if name in IMAGE:
                md.append(f"![{name}]({int(b[0])},{int(b[1])},{int(b[2])},{int(b[3])})")
            elif name == "display_formula":
                md.append(f"$$\n{t}\n$$")
            else:
                md.append(TITLE.get(name, "") + t)
        return "\n\n".join(md), [(name, s, b, q, t) for (name, s, b, q), t in zip(regs, texts)]


def draw(img, regs):
    out = img[..., ::-1].copy()
    for k, (name, s, b, q, _) in enumerate(regs):
        cv2.polylines(out, [q.astype(np.int32)], True, (0, 0, 255), 2)
        cv2.putText(out, f"{k + 1} {name}", (int(b[0]), int(b[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    return out


def plain(md):
    """Markdown / LaTeX / table tags -> plain text (for scoring against a text layer)."""
    from pylatexenc.latex2text import LatexNodes2Text
    md = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md)
    md = re.sub(r"<[^>]+>", " ", md)
    md = re.sub(r"^#+ ", "", md, flags=re.M)
    return LatexNodes2Text(math_mode="text").latex_to_text(re.sub(r"(?<!\\)%", r"\\%", md))  # a bare % would start a LaTeX comment


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", default="out/doc")
    ap.add_argument("--pages", type=int, nargs="*")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--trtllm", action="store_true")
    a = ap.parse_args()
    src, out = Path(a.input), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(src)
        pages = [(f"{src.stem}-p{i:02d}", pdf[i - 1].render(scale=a.dpi / 72).to_numpy()[..., :3]) for i in (a.pages or range(1, len(pdf) + 1))]
    else:
        pages = [(src.stem, cv2.imread(str(src))[..., ::-1])]
    doc = Doc(trtllm=a.trtllm)
    for name, img in pages:
        img = np.ascontiguousarray(img)
        md, regs = doc(img)
        (out / f"{name}.md").write_text(md)
        cv2.imwrite(str(out / f"{name}-layout.jpg"), draw(img, regs))
        print(f"{name}: {len(regs)} regions -> {out / name}.md", flush=True)
