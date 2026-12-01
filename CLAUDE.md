# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

ModelTemplate turns pre-quantized / pretrained models into **single TensorRT engines** where pre-processing runs inside the engine (raw `uint8` image in). Independent sub-projects, each with its own README (results, options, limits); read it before changing one. The root README is only the overview and the HF link:

- `Classifier/` — frozen INT8 backbone (ResNet50 or DINOv3 ConvNeXt-T, Q/DQ ONNX pulled from the user's HF repos, built by `export.py`) + small MLP head trained on cached embeddings.
- `Detector/` — D-FINE (Apache-2.0, COCO-only checkpoints from HF `ustc-community/dfine-<size>-coco`, sizes n s m l x) as one FP16 engine: stretch-resize to 640 + /255 inside, sigmoid + top-300 post-processing inside, boxes in image pixels. FP16 only, no INT8 (user, 2026-12-01). `probe.py` / `zs.py`: geometry from the frozen model (masks, OBB, semantic) in progress.
- `OCR/` — work in progress: PaddleOCR PP-OCRv6 (tiny / small / medium) as two FP16 engines (`model.py`: det with keep-ratio resize + normalization inside, rec with normalization + argmax inside; DBNet boxes, crops and CTC decoding on the CPU), `export.py`, `ocr.py`, `eval.py` (synthetic pages). PP-OCRv6 and PaddleOCR latin do not read Vietnamese diacritics. Also a deskew benchmark (`deskew.py`) and `dewarp/` (photo of a curved page -> flat A4 on the CPU: image-processing boundary + homography/Coons remap; plan in its README).
- `FaceID/` — AuraFace ResNet100 (Apache-2.0) FP16 engine, `--prec int8` option (onnxruntime static quantization, calibrated on CALFW); the non-commercial ArcFace Zoo INT8 → QDQ kept as `--net arcface`. Evaluated on LFW / CFP-FP / AgeDB-30 (`eval.py` only, no train).
- `Motion/` — background model for fixed cameras as a stateful TensorRT engine (no trained weights); see its README; the module docstrings in `model.py`, `run.py`, `motion.py` document inputs, state layout and options.
- `peoplenet/` — NGC PeopleNet INT8: `patch_qdq.py` (calibration cache -> explicit Q/DQ, result on HF), `run.py` (video demo). Only the code is in git; the NGC files (`cnn/`, `cnn_int8/`, NVIDIA license) and outputs are ignored.

`MODELZOO.md` lists candidate open-source models per task with weights license and training data (checked 2026-11-30); check it before picking a model and keep it current.

Keypoint action models (handwash) moved to `../ActionRecognition` on 2026-11-30.

## Running

No build, lint or test suite. Each sub-project is a set of scripts run **from inside its own directory** (they import siblings like `model`, `dataset` and use relative `data/`, `cache/`, `weight/`). Use the project venv (`.venv` → `~/.dev/venvs/ModelTemplate`, py3.14). Needs an NVIDIA GPU, TensorRT 11 with `trtexec` on `PATH`, and `curl` (datasets and Model Zoo weights download on first use).

```bash
cd Classifier && python train.py cifar10 [--backbone convnext]   # also cifar100, mnist, emnist, tiny-imagenet, or a folder with train/<class>/ and test/<class>/
cd Classifier && python engine.py weight/cifar10          # model.onnx -> model.engine (train.py stops at the ONNX)
cd Classifier && python predict.py weight/cifar10/model.engine image.jpg
cd Detector      && python export.py n s m l x                  # -> weight/dfine-<size>/model.{onnx,engine}
cd Detector      && python predict.py weight/dfine-l/model.engine image.jpg --out result.jpg
cd Detector      && python eval.py weight/dfine-l/model.engine --limit 200   # COCO val2017 mAP; --start/--limit for subsets
cd OCR           && python export.py tiny small medium && python ocr.py weight/ppocr-small image.jpg && python eval.py weight/ppocr-small
cd OCR/dewarp    && python dewarp.py photo.jpg flat.jpg && python bench_uvdoc.py   # UVDoc benchmark in data/uvdoc
cd FaceID        && python eval.py --sets lfw --pairs 600
cd Motion        && python run.py in.mp4 out.mp4                    # background model: moving regions boxed + learned background
cd Motion        && python motion.py in.mp4 --mask out/motion.mp4 --background out/bg.png   # motion video + last background, same engine
```

"Single test" equivalents: `--limit N` (Detector eval), `--pairs N` (FaceID eval), `--per-class N` / `--test-per-class N` (Classifier train).

## Architecture notes

- Each sub-project has `model.py` holding the ONNX graph construction (QDQ rewrite or letterbox/normalize wrapper), `compile_engine` (shells out to `trtexec`) and an `Engine` runner using TensorRT + torch CUDA tensors. Scripts are thin around it.
- Backbones come from `model.BACKBONES` (folders of the public HF repo `tuannw/ModelTemplate`, which also holds the PeopleNet INT8 ONNX; a write token from `../.env` only for `export.py push`); `python export.py resnet50|convnext|push` rebuilds them. ConvNeXt (`export.NHWC`) is the HF model rewritten channels-last: stem/downsample as strided slices + MatMul, transposes only around the 18 depthwise convs (ONNX Conv is NCHW). Q/DQ is hand-placed: int8 only on the stem/downsample MatMuls and pointwise Linears; depthwise, LayerNorm, GELU and the residual stay FP16 (int8 depthwise and a channels-first rewrite were both slower on TensorRT). Both backbones have FP16 pre-processing (ResNet50: opset 19, the first Q takes an FP16 scale). `export.unsubnormal` keeps every INT8 MatMul's act x weight scale out of the FP16 subnormal range (TensorRT's Myelin GEMMs lose ~1 point otherwise); keep it when touching the ConvNeXt export.
- QLinear → QDQ conversion is needed because TensorRT rejects uint8 activations with non-zero zero-points; activations become int8 symmetric. Weights/biases keep exact values.
- Classifier caches backbone embeddings in `cache/<dataset>-<backbone>-*.npz`, trains the head on the GPU on those, then appends the int8-quantized head to the backbone graph (`model.onnx`); `engine.py` builds and checks the engine of a run worth keeping. Output is label + logits; confidence = sigmoid(logit) computed by the caller (no `exp()` in the engine).
- Outputs go to `weight/<name>/` (Classifier: `model.onnx`, `metrics.json`, `train.log`, plus `model.engine` from `engine.py`; Detector: `weight/dfine-<size>/`) and a rerun replaces the previous one. `predict.py` reads class names from the `.onnx` next to the `.engine`.
- Motion keeps its memory outside the engine: `state` [B,8,180,320] goes in and `state_out` comes out, one row per camera; state stays FP32 on purpose (FP16 loses the small updates). Raise `VER` in `Motion/model.py` when its graph changes (part of the engine cache name).
- Hand-placed Q/DQ on TensorRT 11.5: a conv whose input DQ TensorRT cannot fuse (shared by two convs, or also feeding a Concat) runs in FP16 with the DQ'd per-channel weights and silently returns NaN/0 (`Classifier/qdq_unit.py`). Check with `Classifier/qdq_layers.py` (lists such convs); compare TensorRT with onnxruntime layer by layer with ORT graph optimizations off (its own Q/DQ fusion is not a reference).
- Engines are tied to the GPU + TensorRT version that built them; `data/`, `cache/`, `weight/`, `__pycache__/` are git-ignored per sub-project.

## What each sub-project taught

Measured results that should steer new work (RTX 3050 Ti Laptop, TensorRT 11.x). Details and tables are in each README.

- **Detector:** D-FINE FP16 engines match the paper's FP32 mAP within 0.1 (n 42.79 / 2.5 ms ... x 55.69 / 14.6 ms). D-FINE-n has only stride 16/32 encoder maps (s-x add stride 8). Its cross-attention has no value projection, so a query's attention output is a mean of encoder feature vectors (a prototype in feature space). Earlier, with YOLO26 (removed 2026-12-01 for AGPL): INT8 did not pay on YOLO26. SiLU cannot fuse into the conv, so each layer becomes conv + DQ + float SiLU + Q. FP16 gives 44.8 mAP at 1.52 ms; Q/DQ INT8 gives 43.2 at 1.7-2.1 ms; SiLU as an int8 lookup table gives 42.8 at 3.0 ms (the Gather stays a separate kernel). Recalibrating on COCO did not beat the Ultralytics calibration. Swapping SiLU for ReLU without retraining kills every box.
- **Classifier:**
  - The ceiling is the frozen embeddings: lr, patience and head type change nothing.
  - DINOv3 ConvNeXt-T beats ResNet50 on CIFAR-10 (~95% vs ~90%) at 2-3x the time.
  - Upscaling small images to 224 is what keeps the frozen filters at their learned scale. 192/160 inputs, or a ResNet stem without stride, lose accuracy.
  - "Full int8 / no transposes" was chased hard and lost to the standard-op graph on TensorRT. Attempts that lost: int8 depthwise, NCHW LayerNorm, an int8 residual stream (a few channels are 100-500x the median), and LayerNorm reading int8. A custom NVRTC plugin was faster (33.7 vs 46.7 ms at batch 64) but was dropped by choice: no custom ops.
  - Refit to reuse an engine either crashes or makes the engine 25-48% slower.
- **FaceID:** a QLinear model with uint8 activations and non-zero zero-points converts to int8 Q/DQ with exact weights and no accuracy loss (ArcFace LFW 99.62). AuraFace INT8 keeps FP32 accuracy but is slower than FP16 (64.7 vs 60.3 ms per 64 faces; onnxruntime's Q/DQ on every op: 100.7), so FP16 is the default; cause still open. onnxruntime calibration on 7 GB RAM needs `CalibMaxIntermediateOutputs` and `QuantizeBias: False` (TensorRT rejects int32 DequantizeLinear).
- **PeopleNet:** TensorRT 10/11 ignores implicit calibration caches. Turn the cache into explicit Q/DQ: 3.6 ms INT8 vs 5.0 ms FP16, same person counts. Give every conv its own Q/DQ pair (see the NaN bug above).
- **Motion:**
  - Boosting detector scores with the motion mask does not help on clear video: 93-95% of the low-score false boxes sit on real moving objects. It helped only on degraded frames with a small model; the fusion with YOLO26 was removed on 2026-11-30 (the user's call), Motion is the background model alone.
- **OCR:**
  - For deskew, Fourier beats the projection profile (median 0.03°).
  - Dewarp is classical on the CPU (boundary + homography/Coons). The UVDoc benchmark is unfair to it: 49 of 50 pages touch the border. The YOLO pose-model alternative was removed with YOLO.

## Conventions

- Test/run precision order: FP16 >> BF16 >> FP32; no autocast on FP32 weights.
- Videos written by scripts must be H264.
- Keep inputs/outputs inside the project, not `/tmp`. No `Co-Authored-By` or AI trailers in commits; AI disclosure goes in the README ("AI Disclosure" section).
- Project decisions that cannot be read from code are kept in `/mnt/c/Dev/.claude/memory/project_ModelTemplate.md`.
