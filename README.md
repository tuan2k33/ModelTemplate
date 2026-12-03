# ModelTemplate

Templates for turning pretrained and pre-quantized vision models into **single TensorRT engines** for edge GPUs: the pre-processing (resize, letterbox, normalization) is built into the engine, so a raw `uint8` image goes in and results come out, all on the GPU. Each folder is an independent project with its own README (results, usage, limits).

| Folder | What | Engine |
|---|---|---|
| [Classifier](Classifier/README.md) | Image classifier: frozen INT8 backbone (ResNet50 or DINOv3 ConvNeXt-Tiny) + small int8 MLP head trained in under a minute | INT8 |
| [FaceID](FaceID/README.md) | AuraFace ResNet100 face verification (Apache-2.0), LFW / CFP-FP / AgeDB-30; INT8 option; the non-commercial ArcFace Zoo INT8 kept for comparison | FP16 |
| [Motion](Motion/README.md) | Background model for fixed cameras as a stateful engine, several cameras per call | FP32 state |
| [OCR](OCR/README.md) | Work in progress: moving to PaddleOCR PP-OCRv6 (Apache-2.0, FP16 engines), page deskew, and [dewarp](OCR/dewarp/README.md) (phone photo of a curved page to a flat A4, CPU) | FP16 |
| [peoplenet](peoplenet/README.md) | NVIDIA PeopleNet detector: NGC calibration cache turned into explicit Q/DQ for TensorRT 11 | INT8 |

Moved to their own repos: the keypoint action models (WHO hand washing, later posture and falls) to [ActionRecognition](https://github.com/tuan2k33/ActionRecognition) on 2026-11-30, and the detector to [dfine-tasks](https://github.com/tuan2k33/dfine-tasks) on 2026-12-01 (D-FINE n-x with det / instance seg / oriented boxes from one frozen detector, Apache-2.0).

## Models on Hugging Face

The INT8 Q/DQ ONNX models are in [tuannw/ModelTemplate](https://huggingface.co/tuannw/ModelTemplate), one folder per model with its model card and license: the ResNet50 and DINOv3 ConvNeXt-Tiny backbones used by Classifier (downloaded on first use) and the PeopleNet detector. Build the engine on the target GPU.

`Classifier/export.py convnext` now rewrites the ConvNeXt-Tiny backbone channels-last with [ChannelLastOps](https://github.com/tuan2k33/ChannelLastOps) (Apache-2.0, same author): its 18 depthwise convs run as NHWC TensorRT plugins, so the graph has no transposes (about 25-40% faster). The file on the Hub is still the standard-op graph until the next upload. Building the rewritten engine needs that package (`pip install git+https://github.com/tuan2k33/ChannelLastOps`; `trtexec --onnx` cannot build it); the built engine runs on plain TensorRT.

## Setup

Needs an NVIDIA GPU, CUDA 13, Python 3.14, PyTorch with CUDA, TensorRT 11 (Python package and `trtexec` on `PATH`), `onnx`, `onnxruntime`, `cuda-python`, `torchvision`, `opencv-python`, `huggingface_hub`, `cuda-core` and [ChannelLastOps](https://github.com/tuan2k33/ChannelLastOps) (Classifier ConvNeXt backbone), and per project `h5py` (OCR/dewarp benchmark), `onnxconverter_common` (FaceID INT8). Datasets and Model Zoo weights are downloaded on first use with `curl`. The Hugging Face repo is public, no token needed to download. Every script runs from inside its own folder and writes to its `data/`, `cache/` and `weight/` (git-ignored).

Measurements in the READMEs come from an RTX 3050 Ti Laptop (4 GB) with TensorRT 11.4 or 11.5 (stated where it matters). Engines are tied to the GPU and TensorRT version that built them.

## Plan

Candidate models per task, with the license of their weights and their training data: [MODELZOO.md](MODELZOO.md).

Every model must allow **commercial use**; a model that does not gets replaced. DINOv3 stays under its own license. YOLO (AGPL) was dropped on 2026-12-01: detection is D-FINE (now in dfine-tasks), OCR moves to PaddleOCR (both Apache-2.0). Models that come in sizes ship every size as FP16 engines. Today:

| Folder | Model | License | Commercial use |
|---|---|---|---|
| Classifier | ResNet50 (ONNX Model Zoo) | Apache-2.0 | yes |
| Classifier | DINOv3 ConvNeXt-Tiny | DINOv3 License | yes (no military / ITAR uses), kept |
| (dfine-tasks) | D-FINE n-x, COCO-only checkpoints | Apache-2.0 (COCO data) | yes, moved to its own repo |
| OCR | PaddleOCR PP-OCRv6 tiny / small / medium | Apache-2.0 | yes (in progress) |
| FaceID | AuraFace-v1 (default) | Apache-2.0 | yes |
| FaceID | ArcFace ResNet100 (ONNX Model Zoo, `--net arcface`) | files Apache-2.0, weights from InsightFace (MS1M-trained) | **no**: non-commercial research only; kept for comparison |
| OCR | text-line detector fine-tuned on SROIE | dataset license unclear | to check: retrain on a dataset with clear terms before commercial use |
| peoplenet | PeopleNet | NVIDIA Open Model License | yes (NGC: "ready for commercial use") |

## Licenses

The code is licensed under the [GNU AGPL-3.0](LICENSE) (chosen when Detector and OCR were built on Ultralytics YOLO26, removed on 2026-12-01). The models keep their own licenses: D-FINE and PP-OCRv6 are Apache-2.0, DINOv3 under the DINOv3 License, PeopleNet under the NVIDIA Open Model License, ResNet50 under Apache-2.0; FaceID's default AuraFace is Apache-2.0, its optional ArcFace weights come from InsightFace and are for non-commercial research only (see Plan). See the model cards on Hugging Face.

## AI Disclosure

Written with Claude Code (Anthropic) under the author's direction: the author chooses what to build and which approaches to keep or drop, and reviews the results. The measurements quoted in the READMEs come from runs on the author's machine.
