# Detector

[D-FINE](https://github.com/Peterande/D-FINE) object detection (Apache-2.0, COCO 80 classes) as **one FP16 TensorRT engine**: raw `uint8` image of any size in, boxes in image pixels out, all on the GPU. Five sizes, no lite / exact split: pick the size.

```
uint8 image [1,H,W,3] RGB
  -> resize to 640x640 (stretched, as D-FINE was trained), /255     (inside the engine)
  -> D-FINE, FP16                                                     (Hugging Face ustc-community/dfine-<size>-coco)
  -> sigmoid, top 300 over queries x classes, boxes scaled to H x W  (inside the engine, D-FINE's own post-processor)
  -> dets [1,300,6]  x1 y1 x2 y2 score class
```

No NMS: a DETR gives one box per query.

## Results

COCO val2017, all 5000 images, pycocotools. Time is GPU time per 640x640 image (`trtexec`, CUDA graph) on an RTX 3050 Ti Laptop (4 GB), TensorRT 11.5, batch 1.

| Size | Params | mAP50-95 | mAP50 | mAP75 | Time | Paper mAP |
|---|---|---|---|---|---|---|
| n | 3.8M | 42.79 | 60.23 | 45.44 | 2.5 ms | 42.8 |
| s | 10M | 48.42 | 65.41 | 52.52 | 4.9 ms | 48.5 |
| m | 19M | 52.23 | 69.82 | 56.52 | 7.6 ms | 52.3 |
| l | 31M | 53.92 | 71.65 | 58.33 | 9.1 ms | 54.0 |
| x | 62M | 55.69 | 73.76 | 60.12 | 14.6 ms | 55.8 |

The FP16 engines match the paper's FP32 numbers within 0.1 point. A 1080p input costs about 0.2 ms more than 640x640 (the resize). The YOLO26n FP16 engine this folder used before gave 40.2 mAP at 1.5 ms; D-FINE-n gives 42.8 at 2.5 ms.

Only the COCO-only checkpoints are used: the `obj2coco` / `obj365` ones are pretrained on Objects365, whose terms are "academic purpose only" (see [MODELZOO.md](../MODELZOO.md)).

## Usage

Needs an NVIDIA GPU, PyTorch with CUDA, TensorRT 11 (Python package plus `trtexec` on `PATH`), `transformers` (D-FINE), `onnx`, `cuda-python`, `torchvision`, `pycocotools`, `pillow`. Run from `Detector/`:

```bash
python export.py n s m l x                            # -> weight/dfine-<size>/model.onnx, model.engine
python predict.py weight/dfine-l/model.engine image.jpg --out result.jpg
python eval.py weight/dfine-l/model.engine [--limit 500]   # COCO val2017 mAP, needs data/coco (images.cocodataset.org)
```

`predict.py` reads the class names from the `.onnx` next to the engine. `probe.py` prints every tensor D-FINE exposes (encoder maps, query vectors, box-edge distributions, cross-attention); `zs.py` tests instance masks from them with nothing trained (work in progress).

Code: `model.py` (export with pre- and post-processing, engine runner), `export.py`, `predict.py`, `eval.py`. `lut_unit4.py` and `lut_layers.py` are TensorRT Q/DQ debugging tools kept for the INT8 backbones of Classifier.

## Limits

- The engine is specific to the GPU and TensorRT version that built it. Batch 1, image sides from 8 to 2048.
- The image is stretched to 640x640 (D-FINE's training resize), so very wide or tall images lose detail on their long side.
- Boxes can fall slightly outside the image; clip them if you need to.
- No fine-tuning script: the COCO checkpoints are used as they are.
