"""Print every tensor D-FINE exposes for one COCO image (shapes per size): what the geometry heads can read. python probe.py n [l]"""
import sys, zipfile

import cv2, numpy as np, torch
from transformers import DFineForObjectDetection

from model import SIZES

z = zipfile.ZipFile("data/coco/val2017.zip")
img = cv2.imdecode(np.frombuffer(z.read(sorted(n for n in z.namelist() if n.endswith(".jpg"))[0]), np.uint8), 1)[..., ::-1]
x = torch.from_numpy(cv2.resize(img, (640, 640))).permute(2, 0, 1)[None].float() / 255
for s in sys.argv[1:] or ["n"]:
    net = DFineForObjectDetection.from_pretrained(SIZES[s]).eval()
    c = net.config
    print(f"== {s}: d_model {c.d_model}, encoder_hidden_dim {c.encoder_hidden_dim}, decoder layers {c.decoder_layers}, eval_idx {c.eval_idx}, "
          f"bins {c.max_num_bins}, levels {c.num_feature_levels}, points {c.decoder_n_points}, heads {c.decoder_attention_heads}, "
          f"params {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M")
    feats = {}
    hk = [net.model.backbone.register_forward_hook(lambda m, i, o: feats.__setitem__("backbone", o)),
          net.model.encoder.register_forward_hook(lambda m, i, o: feats.__setitem__("encoder", o))]
    with torch.no_grad():
        o = net(pixel_values=x, output_hidden_states=True, output_attentions=True)
    for h in hk:
        h.remove()
    show = lambda k, v: print(f"  {k:34s} {tuple(v.shape)}") if torch.is_tensor(v) else None
    for i, (f, _) in enumerate(feats["backbone"]):
        show(f"backbone[{i}]", f)
    for i, f in enumerate(feats["encoder"].last_hidden_state):
        show(f"encoder pan[{i}]", f)
    for k, v in o.items():
        if torch.is_tensor(v):
            show(k, v)
        elif isinstance(v, (tuple, list)):
            for i, t in enumerate(v):
                show(f"{k}[{i}]", t if torch.is_tensor(t) else t[0] if isinstance(t, (tuple, list)) and torch.is_tensor(t[0]) else torch.empty(0))
    p = o.logits.sigmoid().max(-1).values[0]
    print(f"  queries with score > 0.5: {(p > 0.5).sum().item()} / {p.numel()}")
