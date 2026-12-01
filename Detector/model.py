"""D-FINE (COCO-only checkpoints, Apache-2.0) as one FP16 TensorRT engine with its pre- and post-processing inside, and the engine runner.
Input: uint8 NHWC image of any size (batch 1, sides <= MAXHW). Inside: stretch to 640x640 (D-FINE's own resize, no letterbox), /255, network, sigmoid + top-300 over
queries x classes (D-FINE's post-processor). Output `dets` float [1,300,6]: x1 y1 x2 y2 score class, boxes in the input image's pixels."""
import json, subprocess
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
import torch.nn.functional as F
from cuda.bindings import runtime as cudart

CACHE = Path("cache")
SIDE, TOP = 640, 300
MAXHW = 2048
SIZES = {s: f"ustc-community/dfine-{n}-coco" for s, n in dict(n="nano", s="small", m="medium", l="large", x="xlarge").items()}  # never *-obj2coco: Objects365 terms


class Wrapped(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        wh = torch._shape_as_tensor(image)[1:3].flip(0).to(image.device, torch.float32)  # [W, H] of the input, kept dynamic in the graph
        x = F.interpolate(image.float().permute(0, 3, 1, 2), size=(SIDE, SIDE), mode="bilinear", align_corners=False) / 255
        out = self.net(pixel_values=x.half())
        nc = out.logits.shape[-1]
        score, idx = out.logits.float().sigmoid().flatten(1).topk(TOP, 1)
        cxcywh = out.pred_boxes.float().gather(1, (idx // nc)[..., None].expand(-1, -1, 4))
        xyxy = torch.cat([cxcywh[..., :2] - cxcywh[..., 2:] / 2, cxcywh[..., :2] + cxcywh[..., 2:] / 2], -1) * wh.repeat(2)
        return torch.cat([xyxy, score[..., None], (idx % nc).float()[..., None]], -1)


def export(size, path):
    """HF checkpoint -> ONNX: FP16 network, FP32 front end and post-processing (small, and the box arithmetic stays exact). Class names in the metadata."""
    import onnx
    from transformers import DFineForObjectDetection
    net = DFineForObjectDetection.from_pretrained(SIZES[size]).cuda().half().eval()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(Wrapped(net), (torch.zeros(1, 480, 640, 3, dtype=torch.uint8, device="cuda"),), str(path), input_names=["image"], output_names=["dets"],
                          dynamic_axes={"image": {1: "H", 2: "W"}}, opset_version=17, dynamo=False)
    m = onnx.load(path)
    m.metadata_props.add(key="classes", value=json.dumps([net.config.id2label[i] for i in range(len(net.config.id2label))]))
    onnx.save(m, path)


class Engine:
    """TensorRT engine runner: uint8 [1,H,W,3] (H, W <= MAXHW; numpy, or a torch tensor on the GPU) -> list of numpy arrays."""
    DT = {trt.float32: np.float32, trt.float16: np.float16, trt.int32: np.int32, trt.int64: np.int64}

    def __init__(self, path):
        self.e = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(Path(path).read_bytes())
        self.ctx = self.e.create_execution_context()
        self.stream = cudart.cudaStreamCreate()[1]
        self.din = cudart.cudaMalloc(MAXHW * MAXHW * 3)[1]
        self.outs = [(n, self.DT[self.e.get_tensor_dtype(n)], tuple(self.e.get_tensor_shape(n)))
                     for n in (self.e.get_tensor_name(i) for i in range(self.e.num_io_tensors))
                     if self.e.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.dout = [cudart.cudaMalloc(int(np.prod(sh)) * np.dtype(dt).itemsize)[1] for _, dt, sh in self.outs]

    def __call__(self, img):
        on_gpu = isinstance(img, torch.Tensor)
        x = img.contiguous() if on_gpu else np.ascontiguousarray(img)
        ys = [np.empty(sh, dt) for _, dt, sh in self.outs]
        self.ctx.set_input_shape("image", tuple(x.shape))
        self.ctx.set_tensor_address("image", int(self.din))
        for (name, _, _), d in zip(self.outs, self.dout):
            self.ctx.set_tensor_address(name, int(d))
        if on_gpu:
            cudart.cudaMemcpy(self.din, x.data_ptr(), x.nelement(), cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice)
        else:
            cudart.cudaMemcpy(self.din, x.ctypes.data, x.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
        assert self.ctx.execute_async_v3(int(self.stream))
        cudart.cudaStreamSynchronize(self.stream)
        for y, d in zip(ys, self.dout):
            cudart.cudaMemcpy(y.ctypes.data, d, y.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)
        return ys


def compile_engine(onnx_path, engine_path):
    r = subprocess.run(["trtexec", f"--onnx={onnx_path}", f"--saveEngine={engine_path}", "--minShapes=image:1x8x8x3",
                        f"--optShapes=image:1x{SIDE}x{SIDE}x3", f"--maxShapes=image:1x{MAXHW}x{MAXHW}x3"], capture_output=True, text=True)
    assert r.returncode == 0, "\n".join(l for l in r.stdout.splitlines() if "[E]" in l)


class Features(torch.nn.Module):
    """Frozen D-FINE for training heads on it: uint8 [B,640,640,3] RGB -> query vectors, logits, boxes (cxcywh 0..1), encoder PAN maps, backbone stages 2 and 1."""

    def __init__(self, net):
        super().__init__()
        self.net, self.st = net, {}
        net.model.backbone.model.encoder.stages[1].register_forward_hook(lambda m, i, o: self.st.__setitem__("s2", o))
        net.model.backbone.model.encoder.stages[0].register_forward_hook(lambda m, i, o: self.st.__setitem__("s1", o))  # stride 4

    def forward(self, image):
        o = self.net(pixel_values=(image.float().permute(0, 3, 1, 2) / 255).half())
        return (o.last_hidden_state, o.logits, o.pred_boxes, *o.encoder_last_hidden_state, self.st["s2"], self.st["s1"])


def export_features(size, path, batch=8):
    from transformers import DFineForObjectDetection
    net = DFineForObjectDetection.from_pretrained(SIZES[size]).cuda().half().eval()
    f = Features(net)
    n = len(net.config.feat_strides)
    names = ["q", "logits", "boxes"] + [f"enc{i}" for i in range(n)] + ["s2", "s1"]
    with torch.no_grad():
        torch.onnx.export(f, (torch.zeros(1, SIDE, SIDE, 3, dtype=torch.uint8, device="cuda"),), str(path), input_names=["image"], output_names=names,
                          dynamic_axes={k: {0: "B"} for k in ["image"] + names}, opset_version=17, dynamo=False)
    r = subprocess.run(["trtexec", f"--onnx={path}", f"--saveEngine={Path(path).with_suffix('.engine')}", f"--minShapes=image:1x{SIDE}x{SIDE}x3",
                        f"--optShapes=image:{batch}x{SIDE}x{SIDE}x3", f"--maxShapes=image:{batch}x{SIDE}x{SIDE}x3"], capture_output=True, text=True)
    assert r.returncode == 0, "\n".join(l for l in r.stdout.splitlines() if "[E]" in l)


class TorchEngine:
    """TensorRT runner on torch CUDA tensors: TorchEngine(path)(image=uint8 tensor) -> {output name: tensor}."""
    DT = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64, trt.uint8: torch.uint8}

    def __init__(self, path):
        self.e = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(Path(path).read_bytes())
        self.ctx = self.e.create_execution_context()
        names = [self.e.get_tensor_name(i) for i in range(self.e.num_io_tensors)]
        self.outs = [n for n in names if self.e.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]

    def __call__(self, **inputs):
        for k, x in inputs.items():
            self.ctx.set_input_shape(k, tuple(x.shape))
            self.ctx.set_tensor_address(k, x.data_ptr())
        ys = {n: torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=self.DT[self.e.get_tensor_dtype(n)], device="cuda") for n in self.outs}
        for n, y in ys.items():
            self.ctx.set_tensor_address(n, y.data_ptr())
        assert self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return ys
