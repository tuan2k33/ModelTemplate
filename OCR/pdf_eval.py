"""OCR of a born-digital PDF scored against its own text layer: pages rendered with pypdfium2, character accuracy (1 - edit distance / length) per page,
whitespace ignored (line order and spacing differ between the text layer and the OCR). Modes:
  ppocr   PP-OCRv6 det + rec (TensorRT FP16)
  linevl  PP-OCRv6 det boxes, each line crop read by PaddleOCR-VL-1.8 (batch, min_pixels lowered, crops at height 48)
  pagevl  PaddleOCR-VL-1.8 on the whole page ("OCR:" prompt, its default page size), markdown symbols dropped before scoring
  doc     doc.py: PP-DocLayoutV4 regions + PaddleOCR-VL-1.8 per region (the full PaddleOCR-VL-1.8 pipeline, simplified), Markdown made plain
  doctrt  doc with VL on TensorRT-LLM, all regions of a page in one batch (run in ~/.dev/venvs/trtllm-try, TLLM_WORKER_USE_SINGLE_PROCESS=1)
VL writes formulas as LaTeX: its text goes through pylatexenc (LaTeX -> Unicode) before scoring. --rescore scores the saved texts in --out again, no model.
    python pdf_eval.py in/paper.pdf [--modes ppocr linevl pagevl] [--pages 1 2] [--dpi 200] [--out out/pdf] [--rescore]"""
import argparse, json, re, time, unicodedata
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from pylatexenc.latex2text import LatexNodes2Text

from model import OCR, crop

ap = argparse.ArgumentParser()
ap.add_argument("pdf")
ap.add_argument("--modes", nargs="+", default=["ppocr", "linevl"])
ap.add_argument("--pages", type=int, nargs="*")
ap.add_argument("--dpi", type=int, default=200)
ap.add_argument("--ppocr", default="weight/ppocr-tiny")
ap.add_argument("--vl", default="cache/PaddleOCR-VL-1.8")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--out", default="out/pdf")
ap.add_argument("--rescore", action="store_true")
a = ap.parse_args()


def dist(x, y):
    p = list(range(len(y) + 1))
    for i, cx in enumerate(x, 1):
        q = [i]
        for j, cy in enumerate(y, 1):
            q.append(min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (cx != cy)))
        p = q
    return p[-1]


def norm(s, vl=False, markdown=False):
    if vl:
        s = LatexNodes2Text(math_mode="text").latex_to_text(re.sub(r"(?<!\\)%", r"\\%", s))  # a bare % would start a LaTeX comment
    s = unicodedata.normalize("NFKC", s.replace("￾", "-"))  # text layer marks a line-break hyphen with U+FFFE
    if markdown:
        s = re.sub(r"[#*_$`|\\]", "", s)
    return re.sub(r"\s+", "", s)


doc = pdfium.PdfDocument(a.pdf)
pages = [p - 1 for p in a.pages] if a.pages else range(len(doc))
DOC = {"doc", "doctrt"}
ppocr = None if a.rescore or set(a.modes) <= DOC else OCR(a.ppocr)
if DOC & set(a.modes):
    from doc import plain
    parser = None if a.rescore else __import__("doc").Doc(trtllm="doctrt" in a.modes)
vl = None
if {"linevl", "pagevl"} & set(a.modes) and not a.rescore:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    vl = AutoModelForImageTextToText.from_pretrained(a.vl, dtype=torch.float16).cuda().eval()
    proc = AutoProcessor.from_pretrained(a.vl)
    proc.tokenizer.padding_side = "left"
    vl.generation_config.use_cache = True  # the checkpoint ships use_cache=False


def vl_read(ims, min_pixels, max_new):
    msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "OCR:"}]}] for im in ims]
    x = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True,
                                 processor_kwargs={"images_kwargs": {"size": {"shortest_edge": min_pixels, "longest_edge": 1280 * 28 * 28}}}).to("cuda")
    with torch.inference_mode():
        out = vl.generate(**x, max_new_tokens=max_new, do_sample=False)[:, x["input_ids"].shape[-1]:]
    return proc.batch_decode(out, skip_special_tokens=True)


out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
res = {m: [] for m in a.modes}
for i in pages:
    page = doc[i]
    gt = norm(page.get_textpage().get_text_range())
    img = None if a.rescore else np.ascontiguousarray(page.render(scale=a.dpi / 72).to_numpy()[..., :3])
    for m in a.modes:
        t0 = time.perf_counter()
        if a.rescore:
            text = (out / f"p{i + 1:02d}-{m}.txt").read_text()
        elif m == "ppocr":
            text = "\n".join(t for _, t, _ in ppocr(img, 0.0))
        elif m == "linevl":
            crops = [crop(img, p) for p, _ in ppocr.find(img)]
            from PIL import Image
            lines = []
            for k in range(0, len(crops), a.batch):
                lines += vl_read([Image.fromarray(c) for c in crops[k:k + a.batch]], 28 * 28, 128)
            text = "\n".join(lines)
        elif m in DOC:
            text = parser(img)[0]
        else:
            from PIL import Image
            text = vl_read([Image.fromarray(img)], 112896, 4096)[0]
        dt = time.perf_counter() - t0
        if not a.rescore:
            (out / f"p{i + 1:02d}-{m}.txt").write_text(text)
        pred = norm(plain(text)) if m in DOC else norm(text, vl=m != "ppocr", markdown=m == "pagevl")
        e = min(dist(pred, gt), len(gt))
        res[m].append((e, len(gt), dt))
        print(f"page {i + 1:2d} {m:6s}: char_acc {100 * (1 - e / len(gt)):6.2f}  ({len(gt)} chars, {dt:5.1f} s)", flush=True)
print(json.dumps({m: dict(char_acc=round(100 * (1 - sum(e for e, _, _ in r) / sum(n for _, n, _ in r)), 2), s_per_page=round(sum(t for *_, t in r) / len(r), 2))
                  for m, r in res.items()}))
