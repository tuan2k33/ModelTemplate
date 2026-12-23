"""PaddleOCR-VL-1.8 on TensorRT-LLM (PyTorch backend, paged KV cache, in-flight batching), registered from here without touching the package.
Built on TRT-LLM's Qwen2-VL model: the ERNIE-4.5-0.3B text model is a Qwen2 decoder with M-RoPE (same mrope_section 16/24/24) once its missing
q/k/v biases are zero and head_dim is 128; the vision tower and the projector (mlp_AR) are transformers' own modules, run eager.
Runs in ~/.dev/venvs/trtllm-try (tensorrt_llm 1.4.0rc7 on the shared torch 2.16), single process:
    TLLM_WORKER_USE_SINGLE_PROCESS=1 ~/.dev/venvs/trtllm-try/bin/python trtllm_vl.py [image ...]"""
import sys

import torch
from torch import nn
from transformers.models.paddleocr_vl import modeling_paddleocr_vl as hf

from tensorrt_llm._torch.attention.backends.interface import PositionalEmbeddingParams, RopeParams
from tensorrt_llm._torch.models import modeling_qwen2vl as q
from tensorrt_llm._torch.models.modeling_utils import register_auto_model
from tensorrt_llm._torch.attention.rotary_embedding import MRotaryEmbedding
from tensorrt_llm.functional import PositionEmbeddingType
from tensorrt_llm.inputs import (ContentFormat, MultimodalPlaceholderMetadata, MultimodalPlaceholderPlacement, register_input_processor)

PROMPTS = {"ocr": "OCR:", "table": "Table Recognition:", "formula": "Formula Recognition:", "chart": "Chart Recognition:"}


class Vision(q.Qwen2VisionModelBase):
    """transformers' PaddleOCR vision tower + projector behind the Qwen2-VL encoder interface."""

    def __init__(self, model_config, model_class=None):
        nn.Module.__init__(self)
        self.model_config = model_config
        cfg = model_config.pretrained_config
        self.config = cfg.vision_config
        self.model_dtype = cfg.torch_dtype
        self.visual = hf.PaddleOCRVisionModel(cfg.vision_config).to(self.model_dtype).eval()
        self.projector = hf.PaddleOCRProjector(cfg).to(self.model_dtype).eval()

    def load_weights(self, weights):
        # the checkpoint also has a pooling head and a packing table the transformers module does not use
        v = {k[7:]: t for k, t in weights.items() if k.startswith("visual.") and ".head." not in k and "packing_position" not in k}
        self.visual.load_state_dict(v, strict=True)
        self.projector.load_state_dict({k[7:]: t for k, t in weights.items() if k.startswith("mlp_AR.")}, strict=True)

    def _encode_batched(self, pixel_values, grid_thw):
        ps = self.config.patch_size  # TRT-LLM hands the patches over flattened
        px = pixel_values.to(self.model_dtype).reshape(-1, self.config.num_channels, ps, ps)
        x = self.visual(pixel_values=px.unsqueeze(0), grid_thw=grid_thw).last_hidden_state
        return self.projector(x.reshape(-1, x.shape[-1]), grid_thw)


class Processor(q.Qwen2VLInputProcessorBase):
    """The checkpoint's own processor; M-RoPE positions as transformers' PaddleOCR-VL (image grid merged 2x2, text 1-D after it)."""

    @classmethod
    def get_rope_index(cls, config, input_ids=None, image_grid_thw=None, video_grid_thw=None, attention_mask=None, second_per_grid_ts=None):
        m = config.vision_config.spatial_merge_size
        ids = input_ids[0]
        img = (ids == config.image_token_id).tolist()
        grids = iter(image_grid_thw.tolist() if image_grid_thw is not None else [])
        parts, cur, i, n = [], 0, 0, len(img)
        while i < n:
            if img[i]:
                t, h, w = next(grids)
                h, w = h // m, w // m
                p = torch.stack([torch.arange(t).repeat_interleave(h * w), torch.arange(h).repeat_interleave(w).repeat(t), torch.arange(w).repeat(t * h)]) + cur
                i += t * h * w
            else:
                j = i
                while j < n and not img[j]:
                    j += 1
                p = torch.arange(j - i).expand(3, -1) + cur
                i = j
            parts.append(p)
            cur = int(p.max()) + 1
        pos = torch.cat(parts, 1)[:, None, :]
        return pos, torch.tensor([[int(pos.max()) + 1 - n]])

    def __init__(self, model_path, config, *args, **kwargs):
        config.vision_config.temporal_patch_size = 1  # config says 2 (video), the image processor uses 1; TRT-LLM's dummy inputs read the config
        super().__init__(model_path, config, *args, **kwargs)
        # no upscale of small crops to >= 336x336 (the HF default): callers resize lines to ~42 px, which reads as well at ~1/5 of the patches.
        # Set here, not per request: TRT-LLM sizes the image placeholders from the processor's own size.
        self.processor.image_processor.size = {"shortest_edge": 28 * 28, "longest_edge": 1280 * 28 * 28}

    def _preprocess(self, text, mm_data, mm_processor_kwargs):
        return self.processor(text=[text], images=mm_data.get("image"), return_tensors="pt", **dict(mm_processor_kwargs))


@register_auto_model("PaddleOCRVLForConditionalGeneration")
@register_input_processor(Processor, model_type="paddleocr_vl", placeholder_metadata=MultimodalPlaceholderMetadata(
    placeholder_map={"image": "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"},
    placeholder_placement=MultimodalPlaceholderPlacement.BEFORE_TEXT, content_format=ContentFormat.STRING))
class PaddleOCRVL(q.Qwen2VLModelBase):
    supported_encoder_attention_backends = {"vision": frozenset()}

    def __init__(self, model_config, *args, **kwargs):
        cfg = model_config.pretrained_config
        cfg.tie_word_embeddings = cfg.text_config.tie_word_embeddings = False  # lm_head and embed_tokens differ in the checkpoint
        cfg.text_config.rope_parameters["type"] = "mrope"
        cfg.vision_config.temporal_patch_size = 1  # as in Processor
        orig, q.Qwen2VisionModelBase = q.Qwen2VisionModelBase, Vision  # the base builds its encoder by this name
        try:
            super().__init__(model_config, *args, **kwargs)
        finally:
            q.Qwen2VisionModelBase = orig

    def init_mrope_embedding(self, model_config):
        t = model_config.pretrained_config.text_config
        p = PositionalEmbeddingParams(type=PositionEmbeddingType.from_string("mrope"), rope=RopeParams.from_config(t),
                                      mrope_section=t.rope_parameters["mrope_section"])
        self.rotary_emb = MRotaryEmbedding(p.rope, head_dim=t.head_dim, is_neox=p.is_neox, mrope_section=p.mrope_section).to("cuda")  # base uses hidden/heads = 64

    @property
    def multimodal_data_device_paths(self):
        return ["image.pixel_values", "image.image_grid_thw", "multimodal_embedding", "mrope_config.mrope_position_ids", "mrope_config.mrope_position_deltas"]

    def load_weights(self, weights, weight_mapper):
        self.mm_encoder.load_weights(weights)
        t = self.config.text_config
        w = {k: v for k, v in weights.items() if k.startswith(("model.", "lm_head."))}
        for i in range(t.num_hidden_layers):  # Qwen2 attention has q/k/v biases, ERNIE has none
            for n, d in (("q", t.num_attention_heads), ("k", t.num_key_value_heads), ("v", t.num_key_value_heads)):
                w[f"model.layers.{i}.self_attn.{n}_proj.bias"] = torch.zeros(d * t.head_dim, dtype=w["model.norm.weight"].dtype)
        self.llm.load_weights(w, weight_mapper)


def engine(path="cache/PaddleOCR-VL-1.8", max_batch_size=16, max_seq_len=4096, kv_fraction=0.4):
    from tensorrt_llm import LLM
    from tensorrt_llm.llmapi import KvCacheConfig
    return LLM(model=path, dtype="float16", max_batch_size=max_batch_size, max_seq_len=max_seq_len,
               kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=kv_fraction, enable_block_reuse=False))


def prompt(proc, task="ocr"):
    return proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPTS.get(task, task)}]}],
                                    add_generation_prompt=True, tokenize=False)


if __name__ == "__main__":
    import time
    from PIL import Image
    from transformers import AutoProcessor
    from tensorrt_llm import SamplingParams
    llm = engine()
    p = prompt(AutoProcessor.from_pretrained("cache/PaddleOCR-VL-1.8"))
    ims = [Image.open(f).convert("RGB") for f in sys.argv[1:]]
    sp = SamplingParams(max_tokens=512, temperature=0)
    gt = open("in/vl-lines/gt.txt").read().splitlines()
    for h in (0, 42):  # 0 = native line height (58-67 px here)
        fit = lambda im: im if h == 0 else im.resize((max(28, round(im.width * h / im.height)), h), Image.Resampling.BICUBIC)
        req = lambda ims: [{"prompt": p, "multi_modal_data": {"image": [fit(im)]}} for im in ims]
        out = llm.generate(req(ims), sp)
        ok = sum(o.outputs[0].text.strip() == g for o, g in zip(out, gt))
        print(f"height {h or 'default'}: exact {ok}/{len(ims)}")
        for f, o, g in zip(sys.argv[1:], out, gt):
            if o.outputs[0].text.strip() != g:
                print("  ", f, "->", o.outputs[0].text)
        for n in (len(ims), 4 * len(ims)):  # warm runs
            t0 = time.perf_counter()
            out = llm.generate(req((ims * 4)[:n]), sp)
            dt = time.perf_counter() - t0
            tok = sum(len(o.outputs[0].token_ids) for o in out)
            print(f"  {n} images in {dt:.2f} s, {1000 * dt / n:.0f} ms/image, {tok / dt:.0f} tok/s")
