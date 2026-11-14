"""ConvNeXt block front as one kernel on NHWC: depthwise 7x7 conv (+bias) -> LayerNorm over channels (gamma, beta) -> int8 (per-tensor scale).
x fp16 [N,H,W,C] -> q int8 [N,H,W,C]. One program = BW consecutive pixels of one row, all channels in registers (C padded to a power of two).
    python dwln.py      # check against torch and time against the same segment built by TensorRT (depthwise -> transpose -> LayerNorm -> Q)"""
import sys

import torch, triton, triton.language as tl


@triton.jit
def dwln_kernel(x_ptr, w_ptr, b_ptr, g_ptr, be_ptr, q_ptr, H, W, inv_s, eps,
                C: tl.constexpr, BC: tl.constexpr, BW: tl.constexpr):
    pid = tl.program_id(0)
    nwb = tl.cdiv(W, BW)
    wb, nh = pid % nwb, pid // nwb  # nh = n*H + h
    h = nh % H
    w0 = wb * BW
    pw = w0 + tl.arange(0, BW)  # [BW] output columns
    c = tl.arange(0, BC)
    cm = c < C
    acc = tl.zeros((BW, BC), tl.float32) + tl.load(b_ptr + c, mask=cm, other=0.0).to(tl.float32)[None, :]
    row0 = nh - h  # n*H
    for i in tl.static_range(7):
        hh = h + i - 3
        hok = (hh >= 0) & (hh < H)
        for j in tl.static_range(7):
            ww = pw + j - 3
            m = hok & (ww >= 0) & (ww < W)
            xv = tl.load(x_ptr + ((row0 + hh) * W + ww)[:, None] * C + c[None, :], mask=m[:, None] & cm[None, :], other=0.0)
            wv = tl.load(w_ptr + (i * 7 + j) * C + c, mask=cm, other=0.0)
            acc += xv.to(tl.float32) * wv.to(tl.float32)[None, :]
    mean = tl.sum(acc, 1) / C
    d = tl.where(cm[None, :], acc - mean[:, None], 0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(d * d, 1) / C + eps)
    y = d * rstd[:, None] * tl.load(g_ptr + c, mask=cm, other=0.0)[None, :] + tl.load(be_ptr + c, mask=cm, other=0.0)[None, :]
    q = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(y * inv_s), -128.0), 127.0)  # round half to even, as QuantizeLinear
    om = (pw < W)[:, None] & cm[None, :]
    tl.store(q_ptr + ((nh * W + pw)[:, None]) * C + c[None, :], q.to(tl.int8), mask=om)


def dwln(x, w, b, g, be, scale, eps=1e-6, BW=4, num_warps=4):
    """x fp16 [N,H,W,C]; w [7,7,C]; b, g, be [C] (fp32); scale = int8 step of the output."""
    N, H, W, C = x.shape
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    dwln_kernel[(N * H * triton.cdiv(W, BW),)](x, w, b, g, be, q, H, W, 1.0 / scale, eps, C=C, BC=triton.next_power_of_2(C), BW=BW, num_warps=num_warps)
    return q


def reference(x, w, b, g, be, scale, eps=1e-6):
    y = torch.nn.functional.conv2d(x.permute(0, 3, 1, 2).float(), w.float().permute(2, 0, 1)[:, None], b.float(), padding=3, groups=x.shape[3])
    y = torch.nn.functional.layer_norm(y.permute(0, 2, 3, 1), (x.shape[3],), g.float(), be.float(), eps)
    return torch.round(y / scale).clamp(-128, 127).to(torch.int8)


CUDA = r"""
#include <cuda_fp16.h>
// one block (256 threads, 8 warps) = a TH x 8 tile of output pixels of one image, all C channels.
// Work item = (32-channel chunk, tile row); the 8 warps take items round-robin, so even batch 1 keeps many warps busy.
// A lane = one channel; sliding window: per filter row it loads the 14 inputs of its row (global, cached) once for its 8 outputs.
extern "C" __global__ void __launch_bounds__(256) dwln(const __half* __restrict__ x, const __half* __restrict__ w, const float* __restrict__ bias,
        const float* __restrict__ g, const float* __restrict__ be, int H, int W, signed char* __restrict__ q) {  // TensorRT AOT order: inputs, scalars, outputs
    constexpr int CK = 32, TW = 8, RW = TW + 6, P = TH * TW, NW = 8;
    __shared__ __half ys[P * C];      // depthwise output of the tile, all channels (fp16)
    __shared__ float mean_s[P], rstd_s[P];
    const int tilesW = (W + TW - 1) / TW, tilesH = (H + TH - 1) / TH;
    int b = blockIdx.x; const int tw = b % tilesW; b /= tilesW; const int th = b % tilesH; const int n = b / tilesH;
    const int h0 = th * TH, w0 = tw * TW;
    const __half* xn = x + (size_t)n * H * W * C;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int item = warp; item < (C / CK) * TH; item += NW) {
        const int c = (item / TH) * CK + lane, r = item % TH;
        float a[TW];
        const float bc = bias[c];
        #pragma unroll
        for (int o = 0; o < TW; o++) a[o] = bc;
        #pragma unroll
        for (int i = 0; i < 7; i++) {
            const int hh = h0 + r + i - 3;
            float row[RW];
            #pragma unroll
            for (int k = 0; k < RW; k++) {
                const int ww = w0 + k - 3;
                row[k] = (hh >= 0 && hh < H && ww >= 0 && ww < W) ? __half2float(xn[((size_t)hh * W + ww) * C + c]) : 0.f;
            }
            #pragma unroll
            for (int j = 0; j < 7; j++) {
                const float wv = __half2float(w[(i * 7 + j) * C + c]);
                #pragma unroll
                for (int o = 0; o < TW; o++) a[o] += row[o + j] * wv;
            }
        }
        #pragma unroll
        for (int o = 0; o < TW; o++) ys[(r * TW + o) * C + c] = __float2half(a[o]);
    }
    __syncthreads();
    for (int p = warp; p < P; p += NW) {  // warp per pixel: mean, var over C
        float s = 0.f;
        for (int c = lane; c < C; c += 32) s += __half2float(ys[p * C + c]);
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        const float m = s / C;
        float v = 0.f;
        for (int c = lane; c < C; c += 32) { const float d = __half2float(ys[p * C + c]) - m; v += d * d; }
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0) { mean_s[p] = m; rstd_s[p] = rsqrtf(v / C + EPS); }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < P * C; i += blockDim.x) {
        const int c = i % C, p = i / C, hh = h0 + p / TW, ww = w0 + p % TW;
        if (hh < H && ww < W) {
            const float y = (__half2float(ys[i]) - mean_s[p]) * rstd_s[p] * g[c] + be[c];
            q[((size_t)n * H * W + (size_t)hh * W + ww) * C + c] = (signed char)fminf(fmaxf(rintf(y * INV_S), -128.f), 127.f);
        }
    }
}
"""
TILE = {96: 2, 192: 4, 384: 2, 768: 2}  # TH (tile = TH x 8 pixels), best at batch 64 without losing at batch 1; ys <= 24 KB


def compile_dwln(C, scale, eps=1e-6, fmt="cubin", tile=None):
    """CUDA source with the layer constants baked in -> (kernel name, compiled code, (TH, TW)). PTX for the TensorRT AOT plugin, cubin to run here."""
    from cuda.core import Program, ProgramOptions
    TH = tile or TILE[C]
    src = f"#define C {C}\n#define TH {TH}\n#define EPS {eps!r}f\n#define INV_S {1.0 / scale!r}f\n" + CUDA
    from cuda.core import Device
    cc = "".join(map(str, Device().compute_capability))  # the GPU that builds the engine
    opts = ProgramOptions(arch=f"compute_{cc}" if fmt == "ptx" else f"sm_{cc}", std="c++17", include_path=["/usr/local/cuda/include"])
    return "dwln", Program(src, "c++", opts).compile(fmt), TH


def dwln_cuda(x, w, b, g, be, scale, eps=1e-6, tile=None):
    import numpy as np
    from cuda.core import LEGACY_DEFAULT_STREAM, Device, LaunchConfig, launch
    Device().set_current()
    N, H, W, C = x.shape
    key = (C, scale, eps, tile)
    if key not in _cache:
        name, obj, TH = compile_dwln(C, scale, eps, tile=tile)
        _cache[key] = (obj.get_kernel(name), TH)
    k, TH = _cache[key]
    TW = 8
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    grid = N * triton.cdiv(H, TH) * triton.cdiv(W, TW)
    launch(LEGACY_DEFAULT_STREAM, LaunchConfig(grid=grid, block=256), k, *(t.data_ptr() for t in (x, w, b, g, be)), np.int32(H), np.int32(W), q.data_ptr())
    return q


_cache = {}


def trt_segment(N, C, H, w, b, g, be, scale):
    """The same segment as TensorRT runs it today: NCHW fp16 depthwise -> transpose -> LayerNorm (last axis) -> Q int8."""
    import numpy as np, tensorrt as trt
    L = trt.Logger(trt.Logger.ERROR)
    bld = trt.Builder(L); net = bld.create_network(0)
    x = net.add_input("x", trt.float16, (N, C, H, H))
    cv = net.add_convolution_nd(x, C, (7, 7), trt.Weights(w.permute(2, 0, 1)[:, None].contiguous().cpu().numpy()), trt.Weights(b.half().cpu().numpy()))
    cv.num_groups, cv.padding_nd = C, (3, 3)
    t = net.add_shuffle(cv.get_output(0)); t.first_transpose = (0, 2, 3, 1)
    cs = (1, 1, 1, C)
    gs = net.add_constant(cs, g.half().cpu().numpy().reshape(cs)).get_output(0)
    bs = net.add_constant(cs, be.half().cpu().numpy().reshape(cs)).get_output(0)
    ln = net.add_normalization_v2(t.get_output(0), gs, bs, 1 << 3); ln.epsilon = 1e-6
    sc = net.add_constant((), np.array(scale, np.float16)).get_output(0)
    qz = net.add_quantize(ln.get_output(0), sc, trt.int8)
    net.mark_output(qz.get_output(0))
    eng = trt.Runtime(L).deserialize_cuda_engine(bld.build_serialized_network(net, bld.create_builder_config()))
    ctx = eng.create_execution_context()
    xi = torch.randn((N, C, H, H), device="cuda", dtype=torch.float16); yo = torch.empty((N, H, H, C), device="cuda", dtype=torch.int8)
    ctx.set_tensor_address("x", xi.data_ptr()); ctx.set_tensor_address(eng.get_tensor_name(1), yo.data_ptr())
    s = torch.cuda.current_stream().cuda_stream
    return lambda: ctx.execute_async_v3(s)


def bench(f, n=100):
    for _ in range(10): f()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record(); [f() for _ in range(n)]; b.record(); b.synchronize()
    return a.elapsed_time(b) / n * 1e3  # us


if __name__ == "__main__":
    torch.manual_seed(0)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    tot = {"trt": 0.0, "dwln": 0.0}
    blocks = {96: 3, 192: 3, 384: 9, 768: 3}
    for C, H in ((96, 56), (192, 28), (384, 14), (768, 7)):
        x = (torch.randn(N, H, H, C, device="cuda") * 0.5).half()
        w = (torch.randn(7, 7, C, device="cuda") * 0.1).half()
        b, g, be = torch.randn(C, device="cuda") * 0.01, torch.rand(C, device="cuda") + 0.5, torch.randn(C, device="cuda") * 0.1
        scale = 4.0 / 127
        ref = reference(x, w, b, g, be, scale)
        qc = dwln_cuda(x, w, b, g, be, scale)
        dc = (qc.int() - ref.int()).abs()
        f, ft = (lambda: dwln_cuda(x, w, b, g, be, scale)), trt_segment(N, C, H, w, b, g, be, scale)
        tc, tt = zip(*[(bench(f), bench(ft)) for _ in range(5)])  # interleaved, min of 5: the laptop GPU clock moves between runs
        tc, tt = min(tc), min(tt)
        best = (tc, TILE[C], 8, int(dc.max()), float((dc > 0).float().mean()))
        print(f"C={C:3d} H={H:2d}: TensorRT {tt:7.1f} us | CUDA dwln {best[0]:7.1f} us (tile {best[1]}x{best[2]}, max int8 diff {best[3]}, {best[4]*100:.2f}% off by 1)")
        tot["trt"] += tt * blocks[C]; tot["dwln"] += best[0] * blocks[C]
    print(f"18 blocks: TensorRT {tot['trt'] / 1e3:.2f} ms | dwln {tot['dwln'] / 1e3:.2f} ms")
