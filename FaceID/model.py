"""Face embedding engines for TensorRT, plus an engine runner. Input: uint8 NHWC aligned face (112x112 RGB). Output: float [N,512] embedding (not normalized).
Model: fal/AuraFace-v1 ResNet100 FP32 (Apache-2.0), built FP16, or quantized here to INT8 Q/DQ (onnxruntime static quantization, calibrated on CALFW faces)."""
import subprocess
from pathlib import Path

import numpy as np
import onnx
import tensorrt as trt
import torch
from cuda.bindings import runtime as cudart
from onnx import TensorProto as T, helper as h, numpy_helper as nh

CACHE = Path("cache")
AURA = CACHE / "auraface.onnx"
AURA_URL = "https://huggingface.co/fal/AuraFace-v1/resolve/main/glintr100.onnx"
MAXHW = 512
BATCH = 64
SIDE = 112


def front_end(out="data", std=127.5):
    """uint8 NHWC `image` of any size -> float NCHW `out` (112x112, (x-127.5)/std), inside the engine."""
    i64 = lambda n, v: nh.from_array(np.array(v, np.int64), n)
    f32 = lambda n, v: nh.from_array(np.array(v, np.float32), n)
    inits = [f32("pre_sub", 127.5), f32("pre_mul", 1 / std), i64("pre_s0", [0]), i64("pre_s2", [2]), i64("pre_hw", [SIDE, SIDE])]
    nodes = [h.make_node("Cast", ["image"], ["pre_f0"], to=T.FLOAT), h.make_node("Transpose", ["pre_f0"], ["pre_f"], perm=[0, 3, 1, 2]),
             h.make_node("Shape", ["pre_f"], ["pre_shp"]), h.make_node("Slice", ["pre_shp", "pre_s0", "pre_s2"], ["pre_nc"]),
             h.make_node("Concat", ["pre_nc", "pre_hw"], ["pre_sizes"], axis=0),
             h.make_node("Resize", ["pre_f", "", "", "pre_sizes"], ["pre_r"], mode="linear", coordinate_transformation_mode="half_pixel"),
             h.make_node("Sub", ["pre_r", "pre_sub"], ["pre_c"]), h.make_node("Mul", ["pre_c", "pre_mul"], [out])]
    return nodes, inits


def fetch(path, url):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-fsSL", "-C", "-", "-o", str(path), url], check=True)
    return path


def aura_model(calib=None, method="minmax"):
    """AuraFace with the uint8 front end ((x-127.5)/127.5, RGB as InsightFace). calib: float NCHW normalized faces [n,3,112,112] -> INT8 Q/DQ
    (Q/DQ only on the Conv / Gemm inputs, int8 symmetric activations, per-channel weights; PReLU, BatchNorm, Add stay FP16), else the FP32 graph (built FP16 by TensorRT)."""
    m = onnx.load(fetch(AURA, AURA_URL))
    m.graph.output[0].type.tensor_type.shape.dim[0].dim_param = "N"
    if calib is not None:
        from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.it = iter([{"data": calib[i:i + 8]} for i in range(0, len(calib), 8)])

            def get_next(self):
                return next(self.it, None)

        from onnxruntime.quantization.shape_inference import quant_pre_process
        src, dst = CACHE / "auraface-dyn.onnx", CACHE / "auraface-qdq-bare.onnx"
        onnx.save(onnx.version_converter.convert_version(m, 19), src)  # opset 19: Q/DQ take the FP16 scales of the converted graph (no Casts around them)
        quant_pre_process(str(src), str(src), skip_symbolic_shape=True)  # folds BatchNorm into the conv before it, so no Q/DQ sits between them
        quantize_static(str(src), str(dst), Reader(), quant_format=QuantFormat.QDQ, op_types_to_quantize=["Conv", "Gemm"], activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        per_channel=True, calibrate_method={"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
                                                            "entropy": CalibrationMethod.Entropy}[method],
                        extra_options={"ActivationSymmetric": True, "WeightSymmetric": True, "QuantizeBias": False, "CalibMaxIntermediateOutputs": 3})  # 7 GB RAM: reduce every 3 batches (ORT raises "No data" when the batch count is a multiple of it); float biases: TensorRT takes no int32 DequantizeLinear
        from onnxconverter_common import float16
        m = float16.convert_float_to_float16(onnx.load(dst), keep_io_types=True)  # the float ops between Q/DQ (PReLU, BatchNorm, Add) in FP16
    nodes, inits = front_end()
    g = m.graph
    del g.input[:]
    g.input.append(h.make_tensor_value_info("image", T.UINT8, ["N", "H", "W", 3]))
    rest = list(g.node)
    del g.node[:]
    g.node.extend(nodes + rest)
    g.initializer.extend(inits)
    return m


class Engine:
    """TensorRT engine runner: uint8 [N,H,W,3] (H, W <= MAXHW; numpy, or a torch tensor on the GPU) -> list of outputs
    (numpy, or torch tensors on the GPU if gpu), N <= BATCH."""
    DT = {trt.float32: np.float32, trt.int32: np.int32, trt.int8: np.int8}
    TDT = {np.float32: torch.float32, np.int32: torch.int32, np.int8: torch.int8}

    def __init__(self, path):
        self.e = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(Path(path).read_bytes())
        self.ctx = self.e.create_execution_context()
        self.stream = cudart.cudaStreamCreate()[1]
        self.din = cudart.cudaMalloc(BATCH * MAXHW * MAXHW * 3)[1]
        self.outs = [(n, self.DT[self.e.get_tensor_dtype(n)], tuple(self.e.get_tensor_shape(n))[1:])
                     for n in (self.e.get_tensor_name(i) for i in range(self.e.num_io_tensors))
                     if self.e.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.dout = [cudart.cudaMalloc(BATCH * int(np.prod(sh)) * np.dtype(dt).itemsize)[1] for _, dt, sh in self.outs]

    def __call__(self, imgs, gpu=False):
        K = cudart.cudaMemcpyKind
        on_gpu = isinstance(imgs, torch.Tensor)
        x = imgs.contiguous() if on_gpu else np.ascontiguousarray(imgs)
        n = len(x)
        ys = [torch.empty((n, *sh), dtype=self.TDT[dt], device="cuda") if gpu else np.empty((n, *sh), dt) for _, dt, sh in self.outs]
        self.ctx.set_input_shape("image", tuple(x.shape))
        self.ctx.set_tensor_address("image", int(self.din))
        for (name, _, _), d in zip(self.outs, self.dout):
            self.ctx.set_tensor_address(name, int(d))
        if on_gpu:
            cudart.cudaMemcpy(self.din, x.data_ptr(), x.nelement(), K.cudaMemcpyDeviceToDevice)
        else:
            cudart.cudaMemcpy(self.din, x.ctypes.data, x.nbytes, K.cudaMemcpyHostToDevice)
        assert self.ctx.execute_async_v3(int(self.stream))
        cudart.cudaStreamSynchronize(self.stream)
        for y, d in zip(ys, self.dout):
            if gpu:
                cudart.cudaMemcpy(y.data_ptr(), d, y.nelement() * y.element_size(), K.cudaMemcpyDeviceToDevice)
            else:
                cudart.cudaMemcpy(y.ctypes.data, d, y.nbytes, K.cudaMemcpyDeviceToHost)
        return ys


def compile_engine(onnx_path, engine_path):
    r = subprocess.run(["trtexec", f"--onnx={onnx_path}", f"--saveEngine={engine_path}", "--minShapes=image:1x8x8x3",
                        f"--optShapes=image:{BATCH}x{SIDE}x{SIDE}x3", f"--maxShapes=image:{BATCH}x{MAXHW}x{MAXHW}x3"], capture_output=True, text=True)
    assert r.returncode == 0, "\n".join(l for l in r.stdout.splitlines() if "[E]" in l)
