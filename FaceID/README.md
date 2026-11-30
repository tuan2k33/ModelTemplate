# FaceID

Face verification as **one TensorRT engine**: aligned face as raw `uint8` in, 512-d embedding out. Evaluation only, nothing is trained. Default model **AuraFace-v1** (fal, Apache-2.0, ResNet100 trained with the ArcFace loss on a commercial dataset), FP16; INT8 is an option. The earlier ONNX Model Zoo ArcFace ResNet100 INT8 stays available as `--net arcface`, but its weights come from InsightFace (MS1M) and are for non-commercial research only.

```
uint8 aligned face [N,H,W,3] RGB (any size up to 512)
  -> resize 112x112, (x - 127.5) / 127.5     (inside the engine; arcface: / 128)
  -> AuraFace ResNet100, FP16                 (--prec int8: Q/DQ on the Conv / Gemm inputs, calibrated on 512 CALFW faces)
  -> float embedding [N,512]                  (not normalized; compare with cosine)
```

## Results

Verification accuracy, 10-fold (cosine threshold picked on 9 folds, tested on the 10th), one embedding per face (no flip), RTX 3050 Ti Laptop, TensorRT 11.5; speed = GPU time for a batch of 64 faces at 112x112 (trtexec median):

| Model | LFW | CFP-FP | AgeDB-30 | ms / 64 faces | Commercial use |
|---|---|---|---|---|---|
| **AuraFace FP16 (default)** | 99.32 +- 0.46 | 94.24 +- 1.10 | 95.08 +- 1.21 | **60.3** | yes |
| AuraFace FP32 | 99.32 | 94.27 | 95.17 | | yes |
| AuraFace INT8 (`--prec int8`) | 99.22 +- 0.43 | 94.57 +- 1.02 | 95.15 +- 1.17 | 64.7 | yes |
| ArcFace Zoo INT8 (`--net arcface`) | 99.62 +- 0.33 | 94.83 +- 1.09 | 97.52 +- 0.97 | 66.8 | no |

- AuraFace is ~2.4 points under ArcFace on AgeDB-30 (age gaps); its card reports 99.65 / 95.19 / 96.10, likely with InsightFace's protocol (embedding + flipped embedding), not reproduced here. RGB input is right: BGR loses 0.8 on AgeDB.
- INT8 keeps the accuracy but is **slower than FP16** on this GPU, so FP16 is the default. Tried: onnxruntime Q/DQ on every op (100.7 ms: ~670 unfused Q/DQ layers around PReLU / BatchNorm / Add, FP32 in between), then BatchNorm folded + float ops in FP16 (67.2 ms), then Q/DQ only on the Conv / Gemm inputs at opset 19 (64.7 ms). The cause is still open (next: layer profile of the last variant, PReLU between int8 convs).
- Calibration runs on the CPU in onnxruntime and needs ~4 GB of RAM with batches of 8 (the default keeps every activation and was killed at 6 GB).

The sets are the InsightFace `.bin` files (faces already aligned to 112x112), downloaded on first use from the `gaunernst/face-recognition-eval` dataset on Hugging Face; `calfw.bin` from the same place is used only for calibration. JPEG decoding (nvJPEG), the engine, the cosine and the folds all run on the GPU.

ArcFace Zoo conversion: the Model Zoo graph is QLinear with uint8 activations and non-zero zero-points, which TensorRT does not take; `model.qdq_model` rewrites it as int8 Q/DQ with zero-point 0 (activation scale s becomes 2s after a ReLU-like zero-point 0, `max(zp, 255 - zp) * s / 127` otherwise). Weights keep their exact values.

## Usage

Run from `FaceID/`:

```bash
python eval.py                                   # AuraFace FP16, all three sets (model downloaded and engine built on first use into cache/)
python eval.py --prec int8 [--calib minmax]      # AuraFace INT8 (calibrated on CALFW), or --prec fp32
python eval.py --net arcface                     # the Model Zoo ArcFace INT8 (non-commercial weights)
python eval.py --sets lfw --pairs 600            # quick check on the first 600 pairs
python eval.py --models engine,qdq,orig          # also the ONNX and the original model on the CPU (onnxruntime, slow)
```

Code: `model.py` (AuraFace with the uint8 front end and its INT8 quantization, Model Zoo ArcFace QLinear to Q/DQ, engine build and runner), `dataset.py` (download and GPU decoding of the sets), `eval.py`. Embeddings are cached per set and model in `cache/emb-<set>-<tag>-<model>.npz` and recomputed when the model is newer.

## Limits

- Faces must already be aligned (5-point, 112x112 crop as in InsightFace); there is no face detector or alignment here.
- License: `--net arcface` weights come from InsightFace (trained on MS1M) and are for non-commercial research only, whatever the ONNX Model Zoo file says; AuraFace (default) is Apache-2.0.
- The engine is specific to the GPU and TensorRT version that built it.
