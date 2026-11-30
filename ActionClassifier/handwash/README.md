# Hand washing steps

Which WHO hand-washing movement (routine / antiseptic washing with water) is being done, from 1 s of hand landmarks, and whether a wash lasted the WHO 40 s. Two TensorRT engines:

```
video -> hands engine (hands.py): MediaPipe Hands as one graph, uint8 frame + tracking state in, 2 hands x 21 landmarks out, ~1.1 ms/frame
      -> 2 slots kept apart by wrist position (MediaPipe's left/right flips when seen from above)
      -> one window per frame: 10 frames (1 s at 10 fps, resampled from the video), labelled at its middle
      -> classifier engine (train.Window): missing hand filled with a copy of the other one (presence flag kept),
         normalized by mean wrist and hand size, + frame differences, TCN -> 7 classes: other + WHO movements 1-6
      -> washing time = first to last frame with a hand; alert under 40 s
```

Settled scoring (the user's call): frames count as right within +-1 s of a label (a step change is not frame-exact), and a wash is judged by **time**: hand span under 40 s raises the alert. On the whole PSKUS set (another country's hospitals, 3000 videos of staff at work, never seen in training), default model `weight/tcn-r10-s1-center-v2`:

| | Result |
|---|---|
| frames, +-1 s (+-0.5 s) | accuracy 92.3 (91.0), macro 73.0 (67.8) |
| washes under 40 s (alert) | **5% of the 602 long-enough washes alerted, 92% of the short ones caught** |
| a step missing (each >= 1 s labelled, alert when < 0.5 s predicted) | 42% of the 225 complete washes alerted, 98% of incomplete ones caught: not usable yet |

On METC validation (14 people never seen in training) frames +-1 s are 79.4 / 76.0.

This window model is now the fallback: `run.py` uses the whole-video model below by default (test PSKUS 2 + 7: 87.6 / 86.0 at +-1 s, no flicker, 1-3% false alarms, 80% of non-compliant washes caught).

## Whole-video model (seg.py, default in run.py)

The 1 s window above flickers by construction (`1116222203433`). `seg.py` labels the whole video at once instead:

```
landmarks (any fps) -> 10 fps, same filling / normalization as the window (hand size averaged over 1 s) + diffs + presence
  -> MS-TCN: 3 stages x 10 dilated residual Conv1d (dilation 1..512, ~100 s of context), width 64, 514k params
  -> mean of 2 seeds x 8 test-time views (4 rotations x mirror)
  -> Viterbi with a fixed penalty per step change (5, from val) -> one clean segment per step
```

Trained on METC + PSKUS with the split by DataSet (whole sites and periods unseen, never a random video split): train METC + PSKUS 1, 3, 4, 5, 6, 8, 9 (2057 videos), **val PSKUS 10 + 11** (559, every choice tuned here), **test PSKUS 2 + 7** (595). Val was first DataSet 8 alone, but its staff switch steps half as often as everywhere else (labels 4.0 changes per minute; 7-10 in the other DataSets, 8.3 in test), so it was swapped for 10 + 11 (7.6) after the first test run. Training crops videos longer than 300 s (one is 45 min and padded the batch out of the 4 GB GPU). Loss: cross-entropy weighted by (1/frequency)^0.6 + the MS-TCN smoothing loss (0.15), 40 epochs, EMA weights; augmentation: 360 rotation + mirror, hand drop, speed 0.8-1.25. A step is "done" when its expected time (sum of probabilities) reaches 2 s, not when the Viterbi path keeps it: the path drops short steps, and that alone gave 51% false alarms.

Default `weight/seg-v2-s0` + `s1`, penalty 5, alert under 2 s (positive = non-compliant wash):

| | val (DataSet 10 + 11) | **test (DataSet 2 + 7)** | target |
|---|---|---|---|
| frames +-1 s: accuracy / macro | 91.6 / 78.7 | **87.6 / 86.0** | 90 / 80 |
| frames +-0.5 s | 89.9 / 71.9 | 85.2 / 82.3 | |
| per class +-1 s (other, 1-6) | 94 82 82 75 81 69 67 | 89 82 87 82 90 84 89 | |
| step changes per minute (labels) | 4.1 (7.6) | 6.4 (8.3) | smooth |
| segments < 1 s per minute | 0.1 | 0.2 | |
| steps rule: complete washes alerted / incomplete caught | 0% of 13 / 93% | **2.1% of 141 / 79.3%** | <= 10% / > 80% |
| 40 s rule | 15.9% of 63 / 97% | **2.6% of 270 / 84%** | <= 10% / > 80% |
| either rule | 0% of 12 / 95% | **0.8% of 126 / 80.4%** | <= 10% / > 80% |

- Smooth timeline, false alarms and catch rate meet the targets on test (the steps rule alone is 0.7 under 80%); frame accuracy stays ~2 points under 90 with either val set (87.9 with the DataSet 8 model), so it is not the smoothing: the penalty moves val accuracy by only 1 point (0 -> 8: 90.8 -> 91.9).
- Test was run once with the DataSet 8 setup (87.9 / 86.3, steps rule 0% / 59% at 1.5 s) and once with this one, printing alerts 1.5 / 2 / 2.5 s (2.5 s: 7.8% / 85.7%); 2 s was picked on val.
- The 40 s rule does not use the step model; its 15.9% on val comes from DataSet 10 (12% in the whole-PSKUS table below).
- Tried and dropped on val: logit adjustment by class prior (worse).

```bash
python seg.py train --name seg-v2-s0 --epochs 40 --wpow 0.6 --seed 0         # -> weight/<name>/model.pt, model.onnx (dynamic batch and length), metrics.json
python seg.py eval weight/seg-v2-s0 weight/seg-v2-s1 --set val --penalty 5 --alert 2 --soft --tta   # --set test once
python run.py video.mp4 --out out/video.mp4                                   # seg ensemble by default; --model weight/tcn-r10-s1-center-v2 for the window model
```

## Data

[METC subset](https://zenodo.org/records/5808789) of the Latvian hand-washing dataset (CC-BY-4.0): 212 videos (211 distinct), 72 people each washing at 3 sinks, camera above the sink, 640x480 at 16 fps, one label per frame. Downloaded to `data/handwash/metc/` (shared `~/.dev/data`). Validation = the 14 people with id % 5 == 0 (42 videos), never seen in training.

## Hand landmarks

Hand recall = hands found / 2 (both hands are always in the sink), 12 videos:

| Detector | Recall | Step 2 frames with 0/1/2 hands |
|---|---|---|
| MediaPipe VIDEO mode, conf 0.5 | 51-58% | 3/88/9 |
| MediaPipe VIDEO, conf 0.3 / 0.7 | 49% / 45% | |
| MediaPipe IMAGE mode, conf 0.3 | 49% | |
| hands engine, 0.5 (MediaPipe's threshold) | 52% / 48% (METC / PSKUS) | |
| **hands engine, 0.3, duplicates removed by landmarks** | **67% / 69%** | |

Tried and dropped: a YOLOv8n hand detector (Bingsu/adetailer, 52%, boxes only) and a YOLO26s hand pose trained on the Ultralytics hand-keypoints set (marceloeatworld/yolo26-training, 33% at conf 0.1: it misses clear hands and boxes forearms at the frame edge; that set has few views from above).

All 211 videos with MediaPipe VIDEO 0.5: 0/1/2 hands per step 1-6: 15/71/14, 9/82/9, 16/69/15, 20/58/22, 18/57/25, 9/47/44. Landmarks of the hands found look right, also on top of each other; the misses are mostly visible hands that are blurred by motion or enter from the frame edge.

Lowering the threshold alone finds the same hand twice (a new palm on a tracked hand, or both slots on one hand). Box IoU cannot tell those from two real hands, which overlap most of the time while washing; landmarks can: a palm whose wrist and middle knuckle sit within half a hand size of a tracked hand's is the same hand, and two slots whose 21 landmarks are on average within a quarter hand size are one (`hands.DEDUP`, `thr_test.py`). No frame with a duplicated hand was left in the 12 test videos.

## Hands engine

`hands.py` rebuilds MediaPipe's HandLandmarker (VIDEO mode, 2 hands) as one ONNX graph: the two networks of `hand_landmarker.task` (converted with tf2onnx, FP16 weights) and the steps between them in torch, exported and spliced in (as Motion does):

- letterbox to 192x192 with `GridSample`, palm detector, 2016 anchors decoded with Mul/Add;
- NMS without an NMS op, fixed shapes: ArgMax, palms overlapping it (IoU > 0.3) averaged by score (MediaPipe's weighted NMS) and removed, ArgMax again;
- per slot, the hand tracked from the previous frame (`state`: rect, wrist and middle knuckle) or a new palm (palms on a tracked hand dropped, by landmarks), palm rect x2.6 shifted 0.5 up;
- rotated 224x224 crop with `GridSample` (edge pixels repeated: closer to MediaPipe than zeros, median landmark error 1.5-3.4 px vs 2-5 px), landmark model at batch 2;
- landmarks back to the frame, next rect from 12 landmarks (x2.0, shifted 0.1 up) -> `state_out`.

RTX 3050 Ti Laptop, TensorRT 11.5: 1.08 ms of GPU time per frame for everything (palm detector alone 0.59 ms FP16 / 0.78 FP32, landmarks 0.33 / 0.53 ms per hand). Against MediaPipe on the CPU (~50 ms/frame): hand recall 48% vs 51% on 12 videos, step-2 frames with 0/1/2 hands 4/88/8 vs 3/89/8; the differences are mostly palms right at the 0.5 threshold, after which the two trackers follow different hands. The classifier trained on the engine's landmarks scores the same as on MediaPipe's (70.6 / 71.3 vs 70.7 / 70.2, two seeds). `check_hands.py` compares the same graph run eagerly (onnxruntime) with the CPU landmarks.

Launched from Python the engine costs ~4.5 ms of CPU per frame (200+ small layers to enqueue, while trtexec enqueues it in 0.07 ms), so `hands.Engine` captures it once in a CUDA graph and replays it (0.01 ms CPU): the whole loop of `run.landmarks` (OpenCV decode 1.1 ms, upload, engine) went from 10.6 to 3.5 ms per frame. Decoding is not the bottleneck: OpenCV reads 640x480 at ~690 fps and 320x240 at ~1700 fps (video-reader-rs from pip was slower on the CPU and its FFmpeg has no CUDA filters).

Two TensorRT details: it does not transpose uint8 (cast first), and ArgMax needs a 2-d input. The classifier engine stays FP32 (330k parameters, 0.27 ms for 64 windows); converting it to FP16 left mixed types in the normalization that TensorRT rejects.

## Results

Classifier, validation windows (every 4th frame), 30 epochs, label of the window's last frame, MediaPipe CPU landmarks:

| Head | Fill | Rotation (train) | Hand drop | Acc | Macro | Params |
|---|---|---|---|---|---|---|
| MLP | copy | none | 0.3 | 70.6 | 67.7 | 4.3M |
| MLP | copy | 360 + mirror | 0.3 | 68.4 | 64.7 | 4.3M |
| MLP | zero | 360 + mirror | 0.3 | 65.2 | 60.6 | 4.3M |
| TCN | copy | none | 0.3 | 72.8 | 70.0 | 330k |
| TCN | copy | +-30 + mirror | 0.3 | 71.1 | 68.8 | 330k |
| TCN | copy | 360 + mirror | 0.3 | 70.7 / 70.2 | 69.1 / 68.2 | 330k |
| TCN | hold | 360 + mirror | 0.3 | 70.8 | 68.4 | 330k |
| TCN | zero | 360 + mirror | 0.3 | 68.7 / 67.9 | 66.5 / 65.7 | 330k |
| TCN | copy | 360 + mirror | 0 | 68.7 | 66.5 | 330k |
| TCN | copy | 360 + mirror | 0.6 | 70.7 | 68.8 | 330k |

(two values: seeds 0 / 1.) Copying the other hand beats zeros by about 2 points; dropping a hand during training helps (0 -> 0.3), more does not. Full rotation costs about 2 points here because all METC cameras look roughly the same way; it is kept for cameras placed differently. Mirroring is safe: the labels do not say which hand is on top.

## Usage

Run from `ActionClassifier/handwash/`:

```bash
python extract.py --mode engine --conf 0.3            # landmarks of all METC videos with the hands engine -> cache/kpt-engine-0.3/ (--mode video|image: MediaPipe CPU)
python stats.py cache/kpt-engine-0.3                    # 0/1/2 hands per step
python train.py --kpt cache/kpt-engine-0.3 --head tcn --fill copy --rate 10 --seconds 1 --anchor center --name tcn-r10-s1-center-v2   # -> weight/<name>/model.pt, model.onnx, metrics.json
python run.py video.mp4 [--out out/video.mp4] [--labels annotation.json] [--model weight/tcn-r10-s1-center-v2] [--landmarks] [--window model|native]   # step per frame, seconds per step, washing time and the 40 s alert; engines built on first use
python eval.py weight/tcn-r10-s1-center-v2               # whole videos: frames +-0.5 s | +-1 s, missing steps per video; METC val and 30 PSKUS DataSet7 videos
python pskus_eval.py                                     # whole PSKUS (data/handwash/pskus/DataSet1-11, landmarks cached in cache/kpt-pskus/): frames, steps and 40 s rule per DataSet
python extract.py --mode engine --fps 20                 # METC re-encoded to 20 fps first; train with --kpt cache/kpt-engine-0.5-20fps --src-fps 20
```

`run.py` reads the whole video through the hands engine (one frame per call, the tracking needs the previous frame; ~3.5 ms per frame with decoding), then classifies one window per frame in batches of 512 (all 1980 windows of a 2-minute video in ~0.2 s) and prints the steps with their times. Other frame rates are resampled to the model's rate inside the windows.

## Window length and frame rate

The sections below are the experiments that led to the default (scored strict or +-0.5 s at the time, older hands engine; the frame-rate table came from a script since removed).

The window is `--seconds` long with frames `--rate` per second (8 = every 2nd METC frame). `run.py` resamples any video to the model's rate (`--window model`, default) or feeds every frame (`--window native`). Two test sets: METC validation windows, and 30 PSKUS videos (zenodo 4537209 DataSet7: another hospital, staff at work, 320x240 at 30 fps, re-encoded to 25 and 10 fps with ffmpeg), frames after 1 s smoothing. Accuracy / macro (mean over the steps; PSKUS frames are 60% "other"):

| Window | METC val | PSKUS 30 fps | 25 fps | 10 fps | 30 fps native | 25 fps native | 10 fps native |
|---|---|---|---|---|---|---|---|
| 16 fps x 2 s | 70.6 / 68.8 | 80.2 / 62.4 | 80.1 / 59.8 | 78.9 / 57.5 | 82.0 / 63.0 | 82.5 / 62.2 | 76.5 / 55.1 |
| 16 fps x 3 s | 72.5 / 71.0 | 77.6 / 59.3 | 77.9 / 56.9 | 77.5 / 53.9 | | | |
| 16 fps x 4 s | 72.5 / 71.4 | 76.8 / 57.0 | 76.8 / 54.4 | 76.1 / 51.6 | | | |
| 16 fps x 5 s | 73.1 / 72.8 | 74.5 / 48.7 | 75.7 / 49.6 | 75.1 / 45.3 | | | |
| **10 fps x 2 s** | 73.0 / 71.6 | 78.5 / 61.0 | 78.7 / 60.8 | 77.8 / 59.4 | 78.2 / 53.1 | 80.8 / 57.1 | 77.8 / 59.4 |
| 10 fps x 2.5 s | 73.9 / 72.6 | 78.3 / 60.7 | 78.9 / 58.9 | 77.0 / 58.1 | | | |
| 10 fps x 3 s | 74.4 / 73.0 | 76.8 / 58.4 | 77.8 / 57.5 | 76.3 / 56.2 | | | |
| 8 fps x 2 s | 72.7 / 71.2 | 79.9 / 62.4 | 80.7 / 60.9 | 79.0 / 60.2 | 76.6 / 45.0 | 78.8 / 49.6 | 79.3 / 60.7 |
| 8 fps x 3 s | 74.5 / 73.4 | 78.3 / 59.0 | 79.0 / 58.1 | 77.0 / 56.4 | | | |
| 8 fps x 4 s | 75.0 / 74.1 | 77.6 / 58.7 | 78.6 / 57.3 | 78.0 / 56.1 | | | |
| 8 fps x 5 s | 74.5 / 73.8 | 75.2 / 55.0 | 76.4 / 55.0 | 76.1 / 53.7 | | | |

- 8-10 fps beats 16 fps inside the window: frames 1/16 s apart barely move. 8 and 10 fps are within a point of each other (about the spread between seeds). 10 fps is resampled from METC's 16 fps to the nearest frame.
- The best length follows how long a step lasts: METC volunteers hold a step for 6.8 s (median segment), so 4-5 s windows win there; PSKUS staff switch every 2.6 s, so anything above 2 s mixes steps and loses. 2 s is the safe default until there is footage from the target sinks.
- Native windows (every frame) only work when the video's rate is close to the model's: a 16 fps model on 25-30 fps video gains a little, an 8 fps model on 25-30 fps video loses 13-17 macro points. Resampling to the model's rate is the general setting; `weight/tcn-r10-s2` (10 fps x 2 s = 20 frames) is the default of `run.py` (59-61 macro at 10-30 fps).
- The 10 fps column also runs the hands engine on 10 fps video (tracking with 3x larger steps between frames): 1.6 macro points below 30 fps, for a third of the work.

## Short windows, label at the middle

Most errors sit at step changes (10 fps x 2 s, label at the window's end): on PSKUS 43% right within 1 s of a change against 90% inside a step. Two fixes, measured on whole videos with `eval.py` (1 s smoothing; "+-0.5 s" also counts a prediction that matches any label within half a second, since the two PSKUS annotators agree on 92.9% of frames and differ mostly at changes). Accuracy / macro:

| Model | METC val strict | METC +-0.5 s | PSKUS strict | PSKUS +-0.5 s |
|---|---|---|---|---|
| 10 fps x 2 s, label at the end | 77.1 / 75.0 | 81.3 / 79.6 | 78.5 / 61.0 | 82.6 / 70.3 |
| 10 fps x 2 s, label at the middle | 73.0 / 70.1 | 77.7 / 75.2 | 82.3 / 64.8 | 86.1 / 73.4 |
| 16 fps x 2 s, end | 75.0 / 72.5 | 79.1 / 76.9 | 80.2 / 62.4 | 84.2 / 71.7 |
| 16 fps x 1 s, end | 72.2 / 68.6 | 76.8 / 73.6 | 84.2 / 69.1 | 87.8 / 77.2 |
| **16 fps x 1 s, middle** | 68.8 / 65.1 | 74.1 / 71.0 | **85.9 / 71.9** | **88.7 / 78.5** |
| 10 fps x 1 s, middle | 69.5 / 66.0 | 74.7 / 71.7 | 85.3 / 70.9 | 88.2 / 77.3 |

- A label at the window's end is about half a window late; at the middle (`--anchor center`, needs half a window of future: fine offline, a 0.5 s delay live) it lines up with the step.
- 1 s windows fit staff who switch steps every 2.6 s (one or two rubs per second, the user's reasoning); METC volunteers hold a step for 6.8 s and prefer 2 s. The two sets pull in opposite directions; the hospital footage is the one that looks like deployment, so `run.py` defaults to a 1 s window labelled at its middle (now at 10 fps, see below).
- 20-25 fps cannot be trained from METC (16 fps); PSKUS (30 fps) would allow it.

## 20 fps, interpolation, whole videos

`eval.py`, same sets, accuracy / macro (strict | +-0.5 s). 20 fps training data is METC re-encoded with ffmpeg (`extract.py --fps 20`: one frame in four repeated, no new motion); `--interp` fills a hand missing up to that many seconds by straight lines between where it was last and next seen (offline; its presence flag stays 0):

| Model | METC val | PSKUS |
|---|---|---|
| 10 fps x 2 s, end | 77.1 / 75.0 \| 81.3 / 79.6 | 78.5 / 61.0 \| 82.6 / 70.3 |
| **10 fps x 1 s, middle** | 69.5 / 66.0 \| 74.7 / 71.7 | **85.3 / 70.9 \| 88.2 / 77.3** |
| 10 fps x 1 s, middle, interp 0.5 s | 69.2 / 65.2 \| 74.4 / 70.9 | 85.2 / 70.9 \| 88.1 / 77.3 |
| 10 fps x 1 s, middle, interp 3 s | 68.2 / 65.2 \| 73.3 / 70.7 | 83.0 / 66.8 \| 86.1 / 73.9 |
| 10 fps x 1 s, middle, interp 10 s | 67.2 / 63.9 \| 72.1 / 69.1 | 82.0 / 64.7 \| 85.3 / 72.1 |
| 20 fps x 2 s, end | 76.3 / 74.1 \| 80.4 / 78.6 | 78.5 / 60.5 \| 82.7 / 70.3 |
| 20 fps x 2 s, middle | 71.6 / 68.0 \| 76.3 / 73.1 | 83.0 / 65.2 \| 86.7 / 73.4 |
| 20 fps x 1 s, middle | 69.3 / 65.4 \| 74.6 / 71.2 | 84.1 / 66.4 \| 87.1 / 74.0 |
| 20 fps x 1 s, middle, interp 3 s | 67.8 / 64.1 \| 72.8 / 69.7 | 83.2 / 67.1 \| 86.2 / 74.2 |

- 20 fps does not beat 10 fps (with repeated frames, so not a fair test of real 20 fps footage). The TCN sees 17 frames per output position: 1.7 s at 10 fps, 0.85 s at 20 fps.
- Interpolation does not help: short gaps change nothing, long ones (3-10 s) cost 2-6 macro points; a straight line drawn across seconds is motion that did not happen. Copying the other hand stays.

What matters in use is whether a wash missed a step. Per video, a step is done when it has >= 1 s in the labels and reported done when it has >= 1 s predicted (10 fps x 1 s, middle):

| | METC val (42 videos) | PSKUS (30 videos) |
|---|---|---|
| missing steps caught | 20 / 31 | 74 / 90 |
| done steps reported missing (false alarms) | 10 / 221 | 12 / 90 |
| incomplete washes caught | 9 / 11 | 23 / 25 |
| complete washes reported incomplete | 2 / 31 | 2 / 5 |

Requiring 2 s of a step before calling it done catches more missing steps (22 / 31, 83 / 90) for about twice the false alarms; `eval.py` prints 0.5, 1 and 2 s for every model. Only 5 of the 30 PSKUS videos are complete washes, so the last line there is thin.

## Post-processing

`eval.py` saves the per-frame logits (cache/probs/<model>.npy; `run.py --csv` writes them for one video) and `post.py` tries rules on them (softmax only there). 10 fps x 1 s, middle, PSKUS:

| After the classifier | strict | +-0.5 s | missing steps caught | false alarms | incomplete washes caught |
|---|---|---|---|---|---|
| most frequent label within 1 s (run.py) | 85.4 / 70.8 | 88.2 / 77.2 | 73 / 90 | 12 / 90 | 23 / 25 |
| mean of the softmax over 1 s (earlier) | 85.3 / 70.9 | 88.2 / 77.3 | 74 / 90 | 12 / 90 | 23 / 25 |
| argmax per frame, no vote | 79.4 / 65.8 | 81.9 / 71.3 | 62 / 90 | 8 / 90 | 20 / 25 |
| "other" only in the first and last 5 s | 39.1 / 68.7 | 41.9 / 73.1 | 33 / 90 | 5 / 90 | 14 / 25 |
| inside the wash (first to last 1 s of steps), next best step when P(other) <= 0.5 | 81.1 / 74.4 | 83.9 / 80.2 | 66 / 90 | 10 / 90 | 22 / 25 |
| HMM, step order from METC training labels | 75.0 / 74.6 | 77.8 / 79.6 | 50 / 90 | 10 / 90 | 19 / 25 |

"Other" is not only at the ends: 10-16% of the frames between the first and last step, and PSKUS staff spend a median 31 s after the last step (rinsing, drying, the tap). Replacing "other" by a step raises the macro but reports steps that were not done, so fewer incomplete washes are caught: keep the plain vote to judge a wash, use the in-wash rule only to draw a cleaner timeline.

## Compliant or not

Goal: per wash, compliant or not, with at most ~10% of compliant washes alerted. PSKUS has no compliance field, so two definitions from its data: **steps** (all six have >= 1 s in the labels) and **time** (washing >= 40 s in its `statistics.csv`, the WHO duration). `pskus_eval.py`, positive = non-compliant (the alert), 3000 videos:

| DataSet | Videos | Frames +-1 s | 40 s rule: long-enough washes alerted | short ones caught |
|---|---|---|---|---|
| 1 | 117 | 84.2 / 67.2 | 0% of 47 | 83% |
| 2 | 387 | 86.8 / 74.1 | 1% of 180 | 81% |
| 3 | 240 | 90.9 / 65.5 | 0% of 1 | 96% |
| 4 | 41 | 88.1 / 57.2 | (none) | 93% |
| 5 | 139 | 94.1 / 69.4 | 12% of 16 | 93% |
| 6 | 528 | 95.9 / 83.6 | 0% of 49 | 91% |
| 7 | 208 | 89.9 / 78.5 | 6% of 90 | 90% |
| 8 | 567 | 95.1 / 65.9 | 8% of 156 | 92% |
| 9 | 214 | 96.7 / 82.6 | (none) | 98% |
| 10 | 210 | 92.3 / 68.7 | 12% of 60 | 92% |
| 11 | 349 | 94.6 / 65.5 | 3 of 3 | 100% |
| **all** | **3000** | **92.3 / 73.0** | **5% of 602** | **92%** |

- The time rule needs no step model: the span from the first to the last frame with a hand matches the annotated washing time (median error 1.4 s), whatever the hand recall in between.
- The step rule alerts 42% of the 225 complete washes (56% with 2.5 s / 1.25 s): the model, trained on METC volunteers who hold a step ~7 s, misses the short steps of hospital staff (median 0-1.5 s; only 7% of PSKUS washes have all six steps >= 1 s). Training on PSKUS is the next step if steps are wanted.
- DataSet5 camera105 (185 videos) is left out: red and green are swapped and the hands enter at the frame edge with the palm outside it; MediaPipe itself finds a hand in 0 of 55 sampled washing frames at its default threshold (21 after swapping the colours at 0.1). Kept in, it alone raises the time rule's false alarms from 5% to 12%. The camera id is reused in DataSet6 and 8, which are fine.

## Limits

- Only routine / antiseptic hand washing (one model). Surgical scrub needs its own data: no public RGB set with step labels was found (MIVIA's surgical hand-washing set is depth only).
- The hands engine is built for one frame size and one camera per call; the classifier engine takes any batch of windows.
- Landmarks find about two thirds of the hands (motion blur, hands entering from the frame edge, hands on top of each other), and none when only the fingers are in view: the camera must see the palms and wrists.
- A sink with motion but no hand found reads as a short wash; a camera check (motion without hands) would tell a broken camera from a short wash.
