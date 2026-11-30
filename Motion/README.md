# Motion

Background model for fixed cameras as **one TensorRT engine** with its memory passed in and out, no trained weights. Several cameras per call: build with `compile_engine(..., batch=N)` and run with `model.Engine(engine, cameras=N)`.

```
uint8 frame [B,H,W,3] RGB + state [B,8,180,320] float   (zeros at the start; one row per camera)
  -> background update and comparison, at 180x320
  -> mask [B,1,180,320] uint8 (1 = differs from the background), state_out (same layout as state)
```

Channels of the state: 0-2 background RGB, 3 its weight (updates it has been seen for, at most `cap`), 4-6 candidate RGB, 7 candidate count. A pixel that matches the background raises its weight; one that does not feeds the candidate, which replaces the background once its count passes that weight, so a newcomer has to outlast what it replaces and the first frame is the background. When most of the frame stops matching at once (lights, camera moved), the weights drop to `form` seconds so the background re-forms quickly. The state stays FP32: FP16 loses the small updates.

Rows never see each other; the caller hands each row the state of its own camera (`model.Engine` does).

Re-scoring detector boxes with the mask was tried and removed (2026-11-30): it did not help on clear video (93-95% of the low-score false boxes sit on real moving objects), only on degraded frames with a small model.

## Usage

Run from `Motion/`:

```bash
python run.py in.mp4 out.mp4                          # left: moving regions boxed, right: the learned background (H264)
python motion.py in.mp4 --mask out/motion.mp4 --background out/bg.png   # motion video (white = moving, H264, video size) + the background after the last frame
```

Options: `--every` (update the background every Nth frame, default 5; the mask is computed on every frame), `--form` (seconds to re-form after a global change, 5), `--cap` (most weight a background can gather in seconds, so the longest a still object stays foreground, 600), `--thr` (a pixel matches when no channel differs by more than this, 0..255, default 25), `--min-area`.

Code: `model.py` (the background graph, engine runner keeping one state per camera), `run.py`, `motion.py`.

## Limits

- Fixed cameras only: a moving or shaking camera makes everything foreground.
- The engine is specific to the GPU and TensorRT version that built it; raise `VER` in `model.py` when the graph changes (part of the engine cache name).
