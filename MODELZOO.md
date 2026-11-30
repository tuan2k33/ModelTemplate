# Model zoo

Open-source models considered for ModelTemplate, with the license of their **weights** and what they were **trained on**. Rule of the repo: every model must allow commercial use; DINOv3 is kept under its own license. Ready models are used as they are; fine-tuning is not a priority.

Checked on 2026-11-30 at the source: Hugging Face model cards (API `license` field), the LICENSE file or license section of each GitHub repo, and the README of each OpenCV zoo folder. This is a reading of licenses, not legal advice.

| Mark | Meaning |
|---|---|
| ✅ | permissive weights, data owned by the publisher or with clear terms |
| 🟡 | permissive weights, trained on COCO / ImageNet / undisclosed public data: how everyone ships pretrained models, not settled legally (ImageNet terms say non-commercial research, COCO images follow the Flickr terms) |
| ⚠️ | permissive weights, but trained on data whose terms say research-only or non-commercial |
| ❌ | the weights' own license does not allow commercial use (or only under conditions we do not take) |

Tier: **lite** = INT8 (at most FP16), fast; **exact** = large backbone, FP16, ~10 fps. "In repo" = already built here.

## Classification

| Model | Weights | Data | | Source | Tier |
|---|---|---|---|---|---|
| ResNet50 (ONNX Model Zoo) | Apache-2.0 | ImageNet-1k | 🟡 | github.com/onnx/models | lite, **in repo** (INT8) |
| MobileNet V1 / V2 (OpenCV zoo) | Apache-2.0 | ImageNet-1k | 🟡 | opencv_zoo `image_classification_mobilenet` | lite |
| PP-ResNet50 (OpenCV zoo) | Apache-2.0 | ImageNet-1k | 🟡 | opencv_zoo `image_classification_ppresnet` | lite |
| EfficientNet-Lite0 / Lite2 (MediaPipe) | Apache-2.0 | ImageNet-1k | 🟡 | ai.google.dev/edge/mediapipe, Kaggle `tensorflow/efficientnet` | lite |
| DINOv3 ConvNeXt-T / B, ViT-B/16 | DINOv3 License (custom: commercial allowed; no military / ITAR / nuclear / weapons use, redistribute only with the license, patent-suit termination, Meta may change it) | LVD-1689M (Meta) | ✅ with those restrictions | HF `facebook/dinov3-*` (gated) | ConvNeXt-T **in repo** (INT8); exact: ConvNeXt-B or ViT-B in FP16 |
| DINOv2 | Apache-2.0 | LVD-142M (Meta) | ✅ | HF `facebook/dinov2-*` | exact (alternative without DINOv3's terms) |

## Object detection

| Model | Weights | Data | | Source | Tier |
|---|---|---|---|---|---|
| D-FINE N / S / M / L / X, `*-coco` | Apache-2.0 | COCO | 🟡 | HF `ustc-community/dfine-*-coco`, github.com/Peterande/D-FINE | **chosen for Detector** (2026-12-01): N / S lite, L / X exact |
| D-FINE `*_obj365`, `*_obj2coco` | Apache-2.0 tag, but the repo says *"should not be assumed to be commercially cleared"* | Objects365 ("academic purpose only") | ⚠️ | same | — |
| RF-DETR Nano / Small / Medium / Large | Apache-2.0 | COCO, **pretrained on Objects365** (paper arXiv 2511.09554; no caveat from Roboflow) | ⚠️ | github.com/roboflow/rf-detr, HF `Roboflow/rf-detr-*` | candidate |
| RF-DETR Atto / Femto / Pico / XL / 2XL, NAS | Roboflow PML 1.0 (self-hosted commercial use needs the Enterprise add-on) | | ❌ | `pip install "rfdetr[plus]"` | — |
| RT-DETR / RT-DETRv2 (COCO) | Apache-2.0 | COCO | 🟡 | github.com/lyuwenyu/RT-DETR, HF `PekingU/rtdetr_*` | candidate; `_coco_o365` variants ⚠️ |
| DEIM (v1) | Apache-2.0 | COCO | 🟡 | github.com/Intellindust-AI-Lab/DEIM | candidate |
| DEIMv2 | non-commercial since 2026-08-24 | | ❌ | github.com/Intellindust-AI-Lab/DEIMv2 | — |
| YOLOX nano / tiny / s | Apache-2.0 | COCO | 🟡 | github.com/Megvii-BaseDetection/YOLOX, opencv_zoo `object_detection_yolox` | lite |
| NanoDet-Plus | Apache-2.0 | COCO | 🟡 | github.com/RangiLyu/nanodet, opencv_zoo `object_detection_nanodet` | lite |
| EfficientDet-Lite0 / Lite2, SSD MobileNetV2 (MediaPipe) | Apache-2.0 | COCO | 🟡 | Kaggle `tensorflow/efficientdet`, `ssd-mobilenet-v2` | lite |
| PeopleNet (person, bag, face) | NVIDIA Open Model License | NVIDIA's own | ✅ (NGC: "ready for commercial use") | NGC `nvidia/tao/peoplenet`, our HF `tuannw/ModelTemplate/peoplenet-qdq-int8` | lite, **in repo** (INT8) |
| YOLO26 / YOLO11 (Ultralytics) | AGPL-3.0 (closed source needs the Enterprise License) | COCO | ❌ by the repo rule | ultralytics.com/license | **in repo, to be removed** (Detector, OCR) |

## Body and hand pose

| Model | Weights | Data | | Source | Tier |
|---|---|---|---|---|---|
| MediaPipe person detector + Pose Landmarker (33 points), Lite / Full / Heavy | Apache-2.0 | Google's own (3D part synthetic) | ✅ | HF `litert-community/MediaPipe-PoseLandmarker-*`; ONNX in opencv_zoo `person_detection_mediapipe`, `pose_estimation_mediapipe` | Lite: lite; Heavy: exact |
| MediaPipe palm detector + Hand Landmarker (21 points) | Apache-2.0 | Google's own | ✅ | HF `litert-community/MediaPipe-HandLandmarker-Full`, opencv_zoo `palm_detection_mediapipe`, `handpose_estimation_mediapipe` | used by ActionRecognition |
| RF-DETR Keypoint (preview) | Apache-2.0 | COCO keypoints, RF-DETR backbone pretraining (Objects365) | ⚠️ | github.com/roboflow/rf-detr | exact candidate |
| MoveNet Lightning / Thunder | Apache-2.0 (model card link; PDF not read) | COCO + Google data | 🟡 likely | storage.googleapis.com/movenet | single person only |
| RTMPose / RTMO, COCO-only checkpoints | Apache-2.0 (repo) | COCO | 🟡 | github.com/open-mmlab/mmpose | candidate |
| RTMPose body7 / RTMW, ViTPose multi-dataset, DWPose | Apache-2.0 (repo) | MPII, AI Challenger, COCO-WholeBody, Human-Art (non-commercial) | ⚠️ | mmpose, ViTPose, DWPose | — |
| Sapiens | CC BY-NC 4.0 | | ❌ | github.com/facebookresearch/sapiens | — |
| OpenPifPaf, Ultralytics pose | AGPL-3.0 | | ❌ | | — |

## Face

| Model | Weights | Data | | Source | Tier |
|---|---|---|---|---|---|
| BlazeFace short-range (128 px, ~2 m) / full-range (192 px, ~5 m) | Apache-2.0 | Google's own | ✅ | HF `litert-community/MediaPipe-FaceDetector-BlazeFace-*` | lite detector (6 points, no mouth corners) |
| MediaPipe Face Landmarker (478 points) | Apache-2.0 | Google's own | ✅ | HF `litert-community/MediaPipe-FaceLandmarker` | alignment (5 points from the mesh) |
| AuraFace-v1 (ResNet100, 512-d) | Apache-2.0 | "commercially and publicly available data" (fal) | ✅ | HF `fal/AuraFace-v1` | **in repo** (FP16 default, INT8 option); no smaller version exists |
| YuNet | MIT | WIDER FACE (CC BY-NC-ND) | ⚠️ | opencv_zoo `face_detection_yunet`, github.com/ShiqiYu/libfacedetection.train | — |
| SFace (MobileFaceNet) | Apache-2.0 | paper: CASIA-WebFace, VGGFace2, MS-Celeb-1M | ⚠️ | opencv_zoo `face_recognition_sface` | — |
| Facial expression (MobileFaceNet) | Apache-2.0 | evaluated on RAF-DB (non-commercial); training set not stated | ⚠️ | opencv_zoo `facial_expression_recognition` | — |
| eDifFIQA (face image quality) | CC-BY-4.0 | not checked | 🟡 | opencv_zoo `face_image_quality_assessment_ediffiqa` | — |
| ArcFace ResNet100 (ONNX Model Zoo) | files Apache-2.0, weights from InsightFace: non-commercial research only | MS1M | ❌ | | **in repo** as `--net arcface`, comparison only |
| InsightFace packs (buffalo_*, SCRFD, glintr100), EdgeFace (CC BY-NC-SA), ElasticFace, GhostFaceNets, AdaFace | non-commercial or trained on non-commercial sets | | ❌ | | — |
| NVIDIA TAO FaceDetect / FPENet | NVIDIA Model EULA, only inside TAO / DeepStream / TensorRT | NVIDIA + Multi-PIE | unclear | NGC | — |

No small face-recognition model with clean weights and data was found (synthetic sets such as DigiFace-1M forbid commercial use of models trained on them).

## OCR

| Model | Weights | Data | | Source | Tier |
|---|---|---|---|---|---|
| PP-OCRv6 tiny / small / medium (det + rec, 1.5-34.5M params) | Apache-2.0 | not described | 🟡 | HF `PaddlePaddle/PP-OCRv6_*` | tiny: lite; medium: exact |
| PP-OCRv5 mobile / server (det + rec) | Apache-2.0 | not described | 🟡 | HF `PaddlePaddle/PP-OCRv5_*` | alternative |
| PP-OCRv3 det (OpenCV zoo) | Apache-2.0 | ICDAR 2015 / MSRA-TD500 (research benchmarks) | ⚠️ | opencv_zoo `text_detection_ppocr` | — |
| CRNN (OpenCV zoo) | Apache-2.0 (upstream MIT) | not stated | 🟡 | opencv_zoo `text_recognition_crnn` | — |
| docTR | Apache-2.0 | not described | 🟡 | github.com/mindee/doctr | alternative |
| Tesseract (tessdata_best / fast) | Apache-2.0 | Google | ✅ | github.com/tesseract-ocr | CPU fallback |
| EasyOCR | Apache-2.0 (CRAFT detector MIT) | synthetic + not described | 🟡 | github.com/JaidedAI/EasyOCR | — |
| Surya | modified OpenRAIL-M: free under $5M funding / revenue | | ❌ | github.com/datalab-to/surya | — |
| YOLO26 text-line detector (ours, fine-tuned on SROIE) | AGPL-3.0 | SROIE (terms not found) | ❌ | `OCR/det.py` | **in repo, to be replaced** |

## Segmentation

| Model | Weights | Data | | Source | Tier |
|---|---|---|---|---|---|
| MediaPipe selfie (square / landscape), multiclass selfie, hair | Apache-2.0 | Google's own | ✅ | HF `litert-community/MediaPipe-ImageSegmenter-*` | lite (people only) |
| PP-HumanSeg | Apache-2.0 | Baidu's large human set + Supervisely Person (mix not detailed) | 🟡 | opencv_zoo `human_segmentation_pphumanseg`, PaddleSeg | lite (people only) |
| SAM 2 / 2.1 | Apache-2.0 | SA-1B + SA-V (Meta) | ✅ | HF `facebook/sam2.1-*` | exact (prompted) |
| EfficientSAM, MobileSAM | Apache-2.0 | SA-1B (SA-1B Dataset Research License) | ⚠️ | opencv_zoo `image_segmentation_efficientsam` | — |
| RF-DETR-Seg (all sizes) | Apache-2.0 | Objects365 pretraining, pseudo-labelled with SAM 2 | ⚠️ | github.com/roboflow/rf-detr | candidate |
| DeepLab-V3 (MediaPipe) | Apache-2.0 | PASCAL VOC classes (inferred) | 🟡 | Kaggle `tensorflow/deeplabv3` | — |

## Tracking, re-identification, other (OpenCV zoo)

| Model | Weights | Data | | Source |
|---|---|---|---|---|
| VitTrack (single-object tracker) | Apache-2.0 | tracking benchmarks (LaSOT and others; terms not checked) | 🟡 | opencv_zoo `object_tracking_vittrack` |
| YoutuReID (person re-id) | Apache-2.0 | Market-1501, DukeMTMC (withdrawn) | ⚠️ | opencv_zoo `person_reid_youtureid` |
| LPD-YuNet (licence plates, Chinese plates) | Apache-2.0 | not stated | 🟡 | opencv_zoo `license_plate_detection_yunet` |
| RAFT (optical flow) | BSD-3-Clause (ONNX conversion MIT) | synthetic flow sets | 🟡 | opencv_zoo `optical_flow_estimation_raft` |
| LaMa (inpainting) | Apache-2.0 | Places2 (research terms) | ⚠️ | opencv_zoo `inpainting_lama` |
| NAFNet (deblurring), DexiNed (edges) | MIT | GoPro, BIPED | 🟡 | opencv_zoo |
| WeChat QR code | Apache-2.0 | WeChat | ✅ | opencv_zoo `qrcode_wechatqrcode` |

## Notes

- OpenCV zoo: every folder states *"All files in this directory are licensed under ..."*; the repo itself is Apache-2.0. The MediaPipe models there are ONNX conversions of Google's (same license).
- MediaPipe model cards also say face, hand and pose models are not meant for surveillance or identity recognition; that is a statement of scope, not a license term.
- Not verified at the source: the Google PDF model cards (read through the Hugging Face cards), ImageNet and SROIE terms pages (unreachable), what AuraFace and PP-OCR were trained on exactly.
