"""Speed of PaddleOCR-VL-1.8 on the vl.py Vietnamese lines: batch size and torch.compile of the decoder (static KV cache).
    python vl_bench.py [--batch 1 16] [--compile]"""
import argparse, sys, time, unicodedata

import torch

sys.argv, argv = sys.argv[:1], sys.argv
exec(open("vl.py").read().split("ap = argparse")[0])
sys.argv = argv

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, nargs="+", default=[1, 16])
ap.add_argument("--compile", action="store_true")
a = ap.parse_args()

vl = VL("cache/PaddleOCR-VL-1.8", torch.float16)
vl.proc.tokenizer.padding_side = "left"
vl.model.generation_config.use_cache = True  # the checkpoint ships use_cache=False: every step re-runs the whole prompt
if a.compile:
    vl.model.generation_config.cache_implementation = "static"  # generate() then compiles only the decode step (CUDA graphs)
    vl.model.generation_config.max_cache_len = 512  # one cache shape for every prompt length, else each new length recompiles
samples = [(t, render(t, f, s)) for t in LINES for f, s in ((FONTS[0], 32), (FONTS[1], 24))]
samples = samples + samples[:2]  # 32 lines: two full batches of 16
size = {"shortest_edge": vl.proc.image_processor.size["shortest_edge"], "longest_edge": 1280 * 28 * 28}


@torch.inference_mode()
def run(ims):
    msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "OCR:"}]}] for im in ims]
    x = vl.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", padding=True,
                                    processor_kwargs={"images_kwargs": {"size": size}}).to("cuda")
    out = vl.model.generate(**x, max_new_tokens=64, do_sample=False, disable_compile=not a.compile)[:, x["input_ids"].shape[-1]:]
    return [unicodedata.normalize("NFC", s.strip()) for s in vl.proc.batch_decode(out, skip_special_tokens=True)], out.shape[-1]


for b in a.batch:
    run([im for _, im in samples[:b]])  # warm-up (and compile)
    run([im for _, im in samples[:b]])
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0, ok, steps = time.perf_counter(), 0, 0
    for k in range(0, len(samples), b):
        chunk = samples[k:k + b]
        texts, n = run([im for _, im in chunk])
        ok, steps = ok + sum(p == g for p, (g, _) in zip(texts, chunk)), steps + n
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"batch {b:2d} compile {a.compile}: {1000 * dt / len(samples):.0f} ms/line, {1000 * dt / steps:.1f} ms/decode step, "
          f"exact {ok}/{len(samples)}, VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
