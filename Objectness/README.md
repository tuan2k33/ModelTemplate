# Objectness

Class-agnostic detection: find every object in a frame as boxes, without naming the class (the box task of a detector without the class task). Research for a box head that generalises to objects never seen in training.

## Run

From this folder, with the project venv:

```bash
HF_HUB_OFFLINE=1 python export.py build --imgsz 960 [--topk 300] [--max-batch 4]     # OWLv2 image-only -> weight/owlv2_960_baked_object/ (ONNX, engine, manifest.json ovd/1, one class "object")
flock ~/.dev/gpu.lock python export.py eval weight/owlv2_960_baked_object --out out/owlv2_960_trt.json
flock ~/.dev/gpu.lock python run_hf.py owlv2 --imgsz 960 --out out/owlv2_960.json  # eager Hugging Face runners: owlv2, owlv2-text, gdino, omdet, dfine
python score.py out/*.json [--n 500] [--csv out/scores.csv]
```

`data/` is the shared `~/.dev/data` (COCO val2017 in `data/coco`). Engines go to `weight/`, predictions and scores to `out/` (both ignored by git). The engine follows the `ovd/1` contract of [deepstream-ovd](https://github.com/tuan2k33/deepstream-ovd) and runs there with `run_baked.py` (class `object`).

**Protocol** (`score.py`): first 500 COCO val2017 images, every box one class. Seen = the 20 PASCAL VOC classes, unseen = the other 60 (the other subset's boxes count as crowd, so a box on a seen object is not a false positive of the unseen score). Metrics: recall at IoU 0.5 with 100 boxes, AR@10, AR@100 (IoU 0.5:0.95), class-less AP@0.5.

## Results

| Unseen classes (60 non-VOC, 500 images) | AR@100 | R@0.5 | class-less AP50 | time |
|---|---|---|---|---|
| OWLv2 B/16 960, image-only (box + objectness head, no text) | 0.627 | 0.872 | 0.483 | 47 ms TensorRT FP16 b1, 184 MB |
| OWLv2 960, text "a photo of an object" | 0.551 | 0.785 | 0.109 | |
| D-FINE-S 640 (COCO-supervised: saw these classes, reference) | 0.625 | 0.879 | 0.673 | |
| Grounding DINO tiny 800, `object.` | 0.619 | 0.838 | 0.384 | 261 ms eager |
| MM-Grounding-DINO tiny 800 | 0.543 | 0.791 | 0.342 | |
| OmDet-Turbo 640, `object` | 0.553 | 0.770 | 0.287 | 54 ms eager |
| SAM3 420, learned prompt-free prompt (SAM3-Edge; trained on all 80 classes) | 0.447 | 0.706 | 0.384 | 79 ms TensorRT |

Scores of every run: `out/scores.csv` (all / seen / unseen columns), `out/scores_sam3_learned.csv`.

- OWLv2 finds the most unseen objects; SAM3 gives masks and runs on the same engine as the named classes.
- OWLv2 only works at 960 (AR@100 over all classes 960: 0.603, 768: 0.385, 640: 0.219, 480: 0.102; no cheaper point without fine-tuning).
- Bilinear resizing is required: nearest-like resizing gives AR@100 0.474 vs 0.593 (all classes, TensorRT) (deepstream-ovd's configs set `scaling-filter=1`).
- One box per 16 px patch: host NMS required.
- The TensorRT engine matches eager on the same stretched input (AR@100 0.593 vs 0.592).

## Licences

- Usable: OWLv2, Grounding DINO, OmDet-Turbo, SAM / SAM 2, OLN, LDET, UDOS, GOOD, RT-DETR / D-FINE / RF-DETR (Apache-2.0 or similar).
- Out: CutLER / VideoCutLER (CC BY-NC-SA), GGN (CC BY-NC), FreeSOLO (NVIDIA non-commercial), YOLO-World (GPL-3.0), YOLOE / Ultralytics / FastSAM (AGPL-3.0).

## Next

- Set the OWLv2 960 threshold on real frames in deepstream-ovd.
- Under 10 ms: distil the 960 engine into a one-class D-FINE-S/M (pseudo-boxes on unlabelled frames plus Objects365 / V3Det collapsed to one class); needs a non-COCO test set (LVIS rare, own footage).
- A box head on a frozen backbone that generalises to unseen classes (the research goal of this folder).
