# SPRINT (2026-11-30)

## Goal

(nháp, chờ user xác nhận)

Plan the two-tier tasks: a light version (INT8, at most FP16, fast) and an accurate version (big backbone, FP16, some layers FP32 if they overflow) of every task. The task list waits for the user to pick models.

## Done when

(nháp, chờ user xác nhận)

Every task has both versions, the accurate one still runs at ~10 fps, every model allows commercial use, and no YOLO is left.

## Doing: plan the two-tier tasks (waits for the user to pick models)

User's rules (2026-11-30):
- Every task gets a **light** version (INT8, at most FP16, fast) and an **accurate** version (big backbone, FP16, some layers FP32 if they overflow, still ~10 fps).
- Every model must allow commercial use; DINOv3 kept. **No YOLO anywhere** (AGPL): Detector, OCR's text-line detector and OCR/dewarp's YOLO26n-pose must be replaced.
- `ActionClassifier/` moved to its own repo `ActionRecognition` (2026-11-30, history kept).

License check of candidates (2026-11-30, details and sources in memory):
- Clean: RF-DETR N/S/M/L + Seg + Keypoint (Apache-2.0, but pretrained on Objects365, "academic purpose only"; Roboflow gives no caveat), D-FINE COCO-only checkpoints, DEIM v1, RT-DETR COCO-only, YOLOX, DINOv2, SAM 2, MediaPipe (all Apache-2.0), PaddleOCR PP-OCRv5/v6, docTR, Tesseract (Apache-2.0), BlazeFace / Face Landmarker (Apache-2.0), AuraFace.
- No: DEIMv2 (non-commercial since 2026-08-24), RF-DETR Atto/Femto/Pico/XL/2XL (PML), EdgeFace, InsightFace packs, Surya over $5M, Sapiens, OpenPifPaf.
- Gaps: no small face-recognition model with clean weights and data (only AuraFace R100); YuNet trained on WIDER FACE (CC BY-NC-ND).
- ImageNet / COCO pretraining: common practice ships Apache weights; not settled legally.

Draft (to confirm with the user):

| Task | Light | Accurate |
|---|---|---|
| Classifier | EfficientNet-Lite0 / MobileNetV3 INT8 | DINOv3 ConvNeXt-T (have) |
| Detector | **D-FINE** (chosen 2026-12-01): N (and S) | **D-FINE** L / X |
| FaceRecognizer (FaceID renamed) | BlazeFace + distilled small AuraFace (to build) | PeopleNet or YuNet face + Face Landmarker align + AuraFace FP16 |
| OCR | PP-OCRv6 tiny | PP-OCRv6 medium |
| Segmentation | Selfie segmenter | RF-DETR-Seg / SAM 2 |
| Pose | MediaPipe Pose Lite | MediaPipe Pose Heavy / RF-DETR Keypoint |
| Motion | one version (have) | |

PeopleNet is a model, not a task (user, 2026-11-30): its INT8 Q/DQ ONNX is on HF; tasks use it (person / face boxes in the light Detector and FaceRecognizer).

## Next
- Detector -> D-FINE (user, 2026-12-01: 5 sizes like YOLO, Apache-2.0): COCO-only checkpoints `ustc-community/dfine-{n,s,m,l,x}-coco`, never `obj2coco` / `obj365`. Export to ONNX with the pre-processing in the engine, FP16 first, INT8 tried on N/S for lite; measure COCO val2017 mAP + ms against the old YOLO26 numbers (COCO must be re-downloaded).
- Replace YOLO: OCR text-line detector (SROIE license also unknown), OCR/dewarp pose option.
- FaceID -> FaceRecognizer: detect + align (5 points) + AuraFace + gallery.
- Motion: CUDA graph in `model.Engine` only if `motion.py` needs more than ~120 fps at 720p.
- FaceID INT8 slower than FP16 (64.7 vs 60.3 ms / 64 faces): find why (layer profile of the conv-only Q/DQ variant, PReLU between int8 convs); FP16 is the default until then.
- HF model cards still say "IntClassifier": refresh with `Classifier/export.py push` next time.
- OCR/dewarp: waits for the user's photos in `data/photos/`.
- Objectness (2026-12-21): a box head that finds objects of classes never trained on. Start: OWLv2 960 threshold on real frames in deepstream-ovd; then distil it into a one-class D-FINE-S/M (< 10 ms) and test on a non-COCO set (LVIS rare, own footage).

## Stuck
- `~/.dev/data` was wiped on 2026-11-28: COCO, test videos are gone (links in each README / dataset.py).
