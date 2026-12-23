"""PaddleOCR-VL-1.8 accuracy and speed vs line height fed to the vision encoder (min_pixels lowered so small lines are not upscaled).
    python vl_size.py [--heights 0 56 42 28] [--batch 16]   (0 = the processor default: upscaled to >= 336x336 pixels)"""
import argparse, sys, time, unicodedata

import torch
from PIL import Image

sys.argv, argv = sys.argv[:1], sys.argv
exec(open("vl.py").read().split("ap = argparse")[0])
sys.argv = argv
ap = argparse.ArgumentParser()
ap.add_argument("--heights", type=int, nargs="+", default=[0, 56, 42, 28])
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()

vl = VL("cache/PaddleOCR-VL-1.8", torch.float16)
vl.proc.tokenizer.padding_side = "left"
vl.model.generation_config.use_cache = True  # the checkpoint ships use_cache=False
samples = [(t, render(t, f, s)) for t in LINES for f, s in ((FONTS[0], 32), (FONTS[1], 24))]
samples = samples + samples[:2]


def fit(im, h):
    return im if h == 0 else im.resize((max(28, round(im.width * h / im.height)), h), Image.Resampling.BICUBIC)


@torch.inference_mode()
def run(ims, h):
    size = {"shortest_edge": 112896 if h == 0 else 28 * 28, "longest_edge": 1280 * 28 * 28}
    msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "OCR:"}]}] for im in ims]
    x = vl.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True,
                                    processor_kwargs={"images_kwargs": {"size": size}}).to("cuda")
    torch.cuda.synchronize(); t0 = time.perf_counter()
    vl.model.model.get_image_features(pixel_values=x["pixel_values"], image_grid_thw=x["image_grid_thw"])
    torch.cuda.synchronize(); tv = time.perf_counter() - t0
    out = vl.model.generate(**x, max_new_tokens=64, do_sample=False)[:, x["input_ids"].shape[-1]:]
    return [unicodedata.normalize("NFC", s.strip()) for s in vl.proc.batch_decode(out, skip_special_tokens=True)], x["pixel_values"].shape[0], tv


for h in a.heights:
    ims = [fit(im, h) for _, im in samples]
    run(ims[:a.batch], h)
    t0, errs, chars, exact, patches, tvis = time.perf_counter(), 0, 0, 0, 0, 0
    for k in range(0, len(samples), a.batch):
        texts, n, tv = run(ims[k:k + a.batch], h)
        patches, tvis = patches + n, tvis + tv
        for p, (g, _) in zip(texts, samples[k:k + a.batch]):
            e = min(dist(p, g), len(g))
            errs, chars, exact = errs + e, chars + len(g), exact + (e == 0)
            if e and h:
                print(f"  h={h} | {g}\n         > {p}", file=sys.stderr)
    dt = time.perf_counter() - t0 - tvis  # the separate vision pass is only for timing; generate() runs it again
    print(f"height {h or 'default':>7}: {patches / len(samples):5.0f} patches/line, char_acc {100 * (1 - errs / chars):6.2f}, exact {exact}/{len(samples)}, "
          f"vision {1000 * tvis / len(samples):5.1f} ms/line, total {1000 * dt / len(samples):5.1f} ms/line (batch {a.batch})", flush=True)
