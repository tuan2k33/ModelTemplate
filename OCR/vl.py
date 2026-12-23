"""PaddleOCR-VL-1.8 (0.9B, Apache-2.0, via transformers, no Paddle) against PP-OCRv6 on rendered Vietnamese lines with diacritics.
Weights: cache/PaddleOCR-VL-1.8 (HF repo files). Reports character accuracy (1 - edit distance / length, NFC) and exact lines per model.
    python vl.py [--ppocr weight/ppocr-tiny] [--dtype fp16|bf16]"""
import argparse, json, sys, time, unicodedata

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor

from model import OCR

LINES = ["Cộng hoà Xã hội Chủ nghĩa Việt Nam", "Độc lập - Tự do - Hạnh phúc", "Hoá đơn giá trị gia tăng số 0012345",
         "Tổng tiền thanh toán: 1.250.000 đồng", "Người mua hàng ký, ghi rõ họ tên", "Địa chỉ: 18 Nguyễn Huệ, Quận 1, TP. Hồ Chí Minh",
         "Bệnh nhân nằm viện điều trị từ ngày 03/12/2026", "Chẩn đoán: viêm phổi, theo dõi huyết áp", "Thuốc uống sau bữa ăn, ngày hai lần",
         "Trường Đại học Bách khoa Hà Nội", "Phường Bến Nghé, thành phố Thủ Đức", "Giấy chứng nhận quyền sử dụng đất",
         "Số điện thoại liên hệ: 0912 345 678", "Ngày tháng năm sinh: 25/08/1998", "Ưu đãi giảm giá đặc biệt cuối tuần"]
FONTS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]


def render(t, font, size):
    f = ImageFont.truetype(font, size)
    x0, y0, x1, y1 = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), t, font=f)
    img = Image.new("RGB", (x1 + 40, y1 + 30), (250, 250, 245))
    ImageDraw.Draw(img).text((20, 12), t, fill=(20, 20, 20), font=f)
    return img


def dist(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        q = [i]
        for j, cb in enumerate(b, 1):
            q.append(min(p[j] + 1, q[j - 1] + 1, p[j - 1] + (ca != cb)))
        p = q
    return p[-1]


class VL:
    def __init__(self, path, dtype):
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype).cuda().eval()
        self.proc = AutoProcessor.from_pretrained(path)

    @torch.inference_mode()
    def __call__(self, img):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "OCR:"}]}]
        x = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                                          processor_kwargs={"images_kwargs": {"size": {"shortest_edge": self.proc.image_processor.size["shortest_edge"],
                                                                                       "longest_edge": 1280 * 28 * 28}}}).to("cuda")
        ids = self.model.generate(**x, max_new_tokens=256, do_sample=False)[0, x["input_ids"].shape[-1]:].tolist()
        if ids[-1:] == [self.proc.tokenizer.eos_token_id]:
            ids.pop()
        return self.proc.decode(ids)


ap = argparse.ArgumentParser()
ap.add_argument("--ppocr", default="weight/ppocr-tiny")
ap.add_argument("--vl", default="cache/PaddleOCR-VL-1.8")
ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
a = ap.parse_args()
samples = [(t, render(t, f, s)) for t in LINES for f, s in ((FONTS[0], 32), (FONTS[1], 24))]
nfc = lambda s: unicodedata.normalize("NFC", s.strip())
models = {"ppocr": lambda im: " ".join(t for _, t, _ in sorted(ppocr(np.asarray(im), 0.0), key=lambda r: r[0][:, 0].min())),
          "vl": VL(a.vl, torch.float16 if a.dtype == "fp16" else torch.bfloat16)}
ppocr = OCR(a.ppocr)
res = {}
for name, fn in models.items():
    fn(samples[0][1])  # warm-up
    errs = chars = exact = 0
    t0 = time.perf_counter()
    for gt, im in samples:
        p = nfc(fn(im))
        e = min(dist(p, gt), len(gt))
        errs, chars, exact = errs + e, chars + len(gt), exact + (e == 0)
        if e:
            print(f"{name:5s} | {gt}\n      > {p}", file=sys.stderr)
    res[name] = dict(char_acc=round(100 * (1 - errs / chars), 2), exact_lines=round(100 * exact / len(samples), 1),
                     ms_per_line=round(1000 * (time.perf_counter() - t0) / len(samples), 1))
print(json.dumps(dict(lines=len(samples), dtype=a.dtype, **res)))
