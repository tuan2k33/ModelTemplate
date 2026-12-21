"""Export helpers for Objectness: ONNX export, FP16 conversion with an fp32 pixel_values input, and the strongly typed trtexec build."""
import ctypes, gc, os, subprocess, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def export_onnx(module, dummy, path, input_names, output_names, dynamic_axes, opset):
    print(f"[Export] {path} ...", flush=True)
    with torch.no_grad():
        torch.onnx.export(module, dummy, path, input_names=input_names, output_names=output_names, dynamic_axes=dynamic_axes,
                          opset_version=opset, dynamo=False)
    print(f"[Export] Saved: {path}  ({os.path.getsize(path) / 1e6:.0f} MB)")


def free_memory():
    gc.collect()
    torch.cuda.empty_cache()
    ctypes.CDLL("libc.so.6").malloc_trim(0)


def onnx_to_fp16(fp32_path, fp16_path):
    import onnx
    from onnx import TensorProto
    from onnxconverter_common import float16
    t0 = time.perf_counter()
    m = onnx.load(fp32_path)
    m = float16.convert_float_to_float16(m, keep_io_types=False, disable_shape_infer=True)
    for nd in m.graph.node:
        if nd.op_type == "Cast":
            for a in nd.attribute:
                if a.name == "to" and a.i == TensorProto.FLOAT:
                    a.i = TensorProto.FLOAT16
    for i in m.graph.input:
        if i.name == "pixel_values":
            i.type.tensor_type.elem_type = TensorProto.FLOAT
            for nd in m.graph.node:
                nd.input[:] = ["pixel_values_fp16" if x == "pixel_values" else x for x in nd.input]
            m.graph.node.insert(0, onnx.helper.make_node("Cast", ["pixel_values"], ["pixel_values_fp16"], to=TensorProto.FLOAT16))
    onnx.save(m, fp16_path)
    print(f"[FP16] {fp16_path}  ({os.path.getsize(fp16_path)/1e6:.0f} MB, {time.perf_counter()-t0:.0f}s)")


def run_trtexec(onnx_path, engine_path, shapes, extra_args=()):
    cmd = ["trtexec", f"--onnx={onnx_path}", f"--saveEngine={engine_path}", "--stronglyTyped"]
    for flag, idx in (("--minShapes", 0), ("--optShapes", 1), ("--maxShapes", 2)):
        if shapes:
            cmd.append(f"{flag}=" + ",".join(f"{n}:{v[idx]}" for n, v in shapes.items()))
    cmd += extra_args
    print(f"\n[TRT] {' '.join(cmd)}\n", flush=True)
    t0 = time.perf_counter()
    if subprocess.run(cmd).returncode != 0:
        raise RuntimeError("trtexec failed")
    print(f"[TRT] {os.path.basename(engine_path)} built in {time.perf_counter() - t0:.0f}s", flush=True)
