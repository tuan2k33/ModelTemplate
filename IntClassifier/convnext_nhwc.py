"""DINOv3 ConvNeXt-T as a channels-last (NHWC) INT8 graph with no transposes, built straight from the HF weights:
    stem 4x4/4 and downsample 2x2/2 = strided slices + Concat + one MatMul; every block = the `modeledge::dwln` plugin (depthwise 7x7 + LayerNorm
    over channels + int8, dwln.py, compiled to PTX and baked into the engine: TensorRT AOT plugin) -> int8 MatMul + GELU -> int8 MatMul (layer scale
    folded) -> residual add. uint8 NHWC image in, int8 `feat_q` [N,768] out, as export.convnext.
    python convnext_nhwc.py          # writes weight/backbone/dinov3-convnext-tiny-nhwc-int8.{onnx,engine}, checks it against HF and times it"""
import os, sys
from pathlib import Path
from typing import Tuple, Union

import numpy as np, onnx, tensorrt as trt, tensorrt.plugin as trtp, torch
from onnx import TensorProto as T, helper as h, numpy_helper as nh

import export
from dwln import TILE, compile_dwln
from model import BATCH, MAXHW, MEAN, STD

NS = "modeledge"


@trtp.register(f"{NS}::dwln")
def dwln_desc(x: trtp.TensorDesc, w: trtp.TensorDesc, b: trtp.TensorDesc, g: trtp.TensorDesc, be: trtp.TensorDesc, inv_s: float, eps: float) -> trtp.TensorDesc:
    q = x.like()
    q.dtype = trt.int8
    return q


@trtp.aot_impl(f"{NS}::dwln")
def dwln_aot(x: trtp.TensorDesc, w: trtp.TensorDesc, b: trtp.TensorDesc, g: trtp.TensorDesc, be: trtp.TensorDesc, inv_s: float, eps: float,
             outputs: Tuple[trtp.TensorDesc], tactic: int) -> Tuple[Union[str, bytes], Union[str, bytes], trtp.KernelLaunchParams, trtp.SymExprs]:
    C = x.shape_expr[3]
    C = int(C) if not hasattr(C, "is_constant") else C.constant_value()
    TH = TILE[C]
    name, obj, _ = compile_dwln(C, 1.0 / inv_s, eps, fmt="ptx")
    p = trtp.KernelLaunchParams()
    p.grid_x = x.shape_expr[0] * trtp.cdiv(x.shape_expr[1], TH) * trtp.cdiv(x.shape_expr[2], 8)
    p.block_x = 256
    p.shared_mem = 0  # static shared memory only
    extra = trtp.SymIntExprs(2)
    extra[0], extra[1] = trtp.SymInt32(x.shape_expr[1]), trtp.SymInt32(x.shape_expr[2])
    return name.encode(), obj.code, p, extra


def build_onnx(hf, mods, amax, famax):
    """ONNX graph (opset 20) from the FP16 HF model and the calibration amax of export.calibrate."""
    nodes, inits = [], []
    n = lambda op, i, o, **kw: nodes.append(h.make_node(op, i, [o], name=o, **kw)) or o
    c = lambda name, a: inits.append(nh.from_array(np.asarray(a), name)) or name
    f16 = lambda name, a: c(name, np.asarray(a, np.float16))
    i64 = lambda name, a: c(name, np.asarray(a, np.int64))
    z8 = c("z8", np.array(0, np.int8))

    def qdq(x, a, k):  # per-tensor activation fake quant -> int8 MatMul input
        s = f16(k + "_as", a / 127)
        return n("DequantizeLinear", [n("QuantizeLinear", [x, s, z8], k + "_q"), s, z8], k + "_dq")

    def matmul(x, Wt, bias, k):  # x [..., in] @ W [in, out] with per-output-channel int8 weights
        Wt = Wt.astype(np.float32)
        ws = np.maximum(np.abs(Wt).max(0), 1e-8) / 127
        wq = c(k + "_wq", np.clip(np.round(Wt / ws), -127, 127).astype(np.int8))
        Wd = n("DequantizeLinear", [wq, f16(k + "_ws", ws), c(k + "_wz", np.zeros(len(ws), np.int8))], k + "_w", axis=1)
        return n("Add", [n("MatMul", [x, Wd], k + "_mm"), f16(k + "_b", bias)], k + "_out")

    def ln(x, mod, k):
        return n("LayerNormalization", [x, f16(k + "_g", mod.weight.detach().float().cpu()), f16(k + "_be", mod.bias.detach().float().cpu())], k, axis=-1, epsilon=mod.eps)

    def patchify(x, conv, k):  # Conv kxk stride k (NCHW weights) on NHWC: k*k strided slices, Concat, one MatMul
        Wc = conv.weight.detach().float().cpu().numpy()  # [out, in, k, k]
        kk = Wc.shape[2]
        parts = [n("Slice", [x, i64(f"{k}_st{i}{j}", [i, j]), i64(f"{k}_en{i}{j}", [2**31 - 1] * 2), i64(f"{k}_ax", [1, 2]) if (i, j) == (0, 0) else f"{k}_ax",
                            i64(f"{k}_sp", [kk, kk]) if (i, j) == (0, 0) else f"{k}_sp"], f"{k}_s{i}{j}") for i in range(kk) for j in range(kk)]
        cat = n("Concat", parts, k + "_cat", axis=-1)
        Wt = np.concatenate([Wc[:, :, i, j].T for i in range(kk) for j in range(kk)], 0)  # [(i,j,in), out], same order as the Concat
        return matmul(qdq(cat, amax[id(conv)], k + "_in"), Wt, conv.bias.detach().float().cpu().numpy(), k)

    x = n("Cast", ["image"], "img_h", to=T.FLOAT16)
    shp = n("Shape", [x], "img_shape")
    sizes = n("Concat", [n("Slice", [shp, i64("s0", [0]), i64("s1", [1])], "img_n"), i64("hw3", [224, 224, 3])], "sizes", axis=0)
    x = n("Resize", [x, "", "", sizes], "img_r", mode="linear", coordinate_transformation_mode="half_pixel")
    x = n("Add", [n("Mul", [x, f16("pre_scale", 1 / (255 * STD))], "img_m"), f16("pre_shift", -MEAN / STD)], "img_norm")
    ki = 0
    for s, st in enumerate(hf.model.stages):
        d = st.downsample_layers
        if s == 0:
            x = ln(patchify(x, d[0], "stem"), d[1], "stem_ln")
        else:
            x = patchify(ln(x, d[0], f"down{s}_ln"), d[1], f"down{s}")
        for L in st.layers:
            k = f"b{ki}"; ki += 1
            C = L.depthwise_conv.out_channels
            a1 = amax[id(L.pointwise_conv1)]
            dw = L.depthwise_conv.weight.detach().float().cpu().numpy()[:, 0].transpose(1, 2, 0)  # [7,7,C]
            q = n("dwln", [x, f16(k + "_dww", dw), c(k + "_dwb", L.depthwise_conv.bias.detach().float().cpu().numpy()),
                           c(k + "_lng", L.layer_norm.weight.detach().float().cpu().numpy()), c(k + "_lnb", L.layer_norm.bias.detach().float().cpu().numpy())],
                  k + "_dwln", domain="", plugin_namespace=NS, aot=1, inv_s=float(127 / a1), eps=float(L.layer_norm.eps))
            s1 = f16(k + "_s1", a1 / 127)
            y = n("DequantizeLinear", [q, s1, z8], k + "_dq1")
            y = n("Gelu", [matmul(y, L.pointwise_conv1.weight.detach().float().cpu().numpy().T, L.pointwise_conv1.bias.detach().float().cpu().numpy(), k + "_pw1")], k + "_gelu")
            gm = L.gamma.detach().float().cpu().numpy()
            y = matmul(qdq(y, amax[id(L.pointwise_conv2)], k + "_pw2in"), (L.pointwise_conv2.weight.detach().float().cpu().numpy() * gm[:, None]).T,
                       L.pointwise_conv2.bias.detach().float().cpu().numpy() * gm, k + "_pw2")
            x = n("Add", [x, y], k + "_res")
    x = ln(n("ReduceMean", [x, i64("hw_axes", [1, 2])], "pool", keepdims=0), hf.layer_norm, "head_ln")
    fs = famax / 127
    n("QuantizeLinear", [x, f16("feat_s", fs), z8], "feat_q")
    g = h.make_graph(nodes, "convnext_nhwc", [h.make_tensor_value_info("image", T.UINT8, ["N", "H", "W", 3])],
                     [h.make_tensor_value_info("feat_q", T.INT8, ["N", 768])], inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 20)], ir_version=9)
    for key, v in dict(feat_scale=str(fs), source=f"https://huggingface.co/{export.CONVNEXT}", license="DINOv3 License (LICENSE.md)",
                       layout="NHWC throughout; modeledge::dwln AOT plugin (depthwise 7x7 + channel LayerNorm + int8) baked into the engine").items():
        m.metadata_props.add(key=key, value=v)
    return m


def build_engine(onnx_path, engine_path):
    """Built from Python (the plugin must be registered while building); the engine itself runs on plain TensorRT (the kernels are inside)."""
    L = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(L); net = b.create_network(0)
    p = trt.OnnxParser(net, L)
    assert p.parse_from_file(str(onnx_path)), "\n".join(str(p.get_error(i)) for i in range(p.num_errors))
    cfg = b.create_builder_config()
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED  # layer names, types and formats readable from the engine
    prof = b.create_optimization_profile()
    prof.set_shape("image", (1, 8, 8, 3), (BATCH, 64, 64, 3), (BATCH, MAXHW, MAXHW, 3))
    cfg.add_optimization_profile(prof)
    eng = b.build_serialized_network(net, cfg)
    assert eng is not None, "engine build failed"
    Path(engine_path).write_bytes(bytes(eng))


if __name__ == "__main__":
    from model import Engine, arr
    from dataset import load
    out = export.OUT / "dinov3-convnext-tiny-nhwc-int8"
    hf, net, imgs, mods, amax, famax = export.calibrate()
    m = build_onnx(hf, mods, amax, famax)
    onnx.save(m, out.with_suffix(".onnx"))
    build_engine(out.with_suffix(".onnx"), out.with_suffix(".engine"))
    _, _, te, _, _ = load("cifar10", 1, 25)
    x = np.stack([arr(i) for i in te[:BATCH]])
    with torch.no_grad():
        ref = net(torch.as_tensor(x, device="cuda")).float().cpu().numpy()
    got = Engine(out.with_suffix(".engine"))(x)[0].astype(np.float32) * famax / 127
    cos = (ref * got).sum(1) / np.linalg.norm(ref, axis=1) / np.linalg.norm(got, axis=1)
    print(f"NHWC engine vs HF FP16: cos mean {cos.mean():.4f} min {cos.min():.4f}; transposes in graph: {sum(nd.op_type == 'Transpose' for nd in m.graph.node)}")
