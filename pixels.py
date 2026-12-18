"""Convert nonlinear [T,H,W,C] or [T,C,H,W] RGB to limited-range 4:2:0."""
from functools import lru_cache

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic


@intrinsic
def _half_to_float(typingctx, value):
    # Numba does not accept float16 arrays, so load their IEEE bits as uint16.
    def codegen(context, builder, signature, args):
        half = builder.bitcast(args[0], ir.HalfType())
        return builder.fpext(half, ir.FloatType())
    return types.float32(types.uint16), codegen


@intrinsic
def _bf16_to_float(typingctx, value):
    def codegen(context, builder, signature, args):
        i32 = ir.IntType(32)
        bits = builder.shl(builder.zext(args[0], i32), ir.Constant(i32, 16))
        return builder.bitcast(bits, ir.FloatType())
    return types.float32(types.int16), codegen


@njit(inline="always")
def _load(x):
    if isinstance(x, np.uint16):
        return _half_to_float(x)
    if isinstance(x, np.int16):
        return _bf16_to_float(x)
    return x


@lru_cache(None)
def kernel(hdr, chw):
    kr, kb = (.2627, .0593) if hdr else (.2126, .0722)
    m = 4 if hdr else 1
    rs, gs, bs = map(np.float32, (kr, 1 - kr - kb, kb))
    ys, yo = np.float32(219*m), np.float32(16*m + .5)
    us, vs = np.float32(28*m/(1-kb)), np.float32(28*m/(1-kr))
    co = np.float32(128*m + .5)
    zero, one = np.float32(0), np.float32(1)

    @njit(cache=True, fastmath=True, nogil=True)
    def pack(red, green, blues, dst, w, h, a, b):
        n = w * h
        step = 1 if chw else 3
        # Accumulate colour differences at full precision before subsampling.
        u = np.empty((2, 1024), np.float32)
        v = np.empty((2, 1024), np.float32)
        for y in range(0, h, 2):
            for x in range(0, w, 1024):
                size = min(1024, w-x)
                for j in range(2):
                    base = (y+j)*w + x
                    offset = step*base
                    out = dst[base:]
                    rrow, grow, brow = red[offset:], green[offset:], blues[offset:]
                    urow, vrow = u[j], v[j]
                    for i in range(size):
                        k = step*i
                        r = min(one, max(zero, _load(rrow[k])*a+b))
                        g = min(one, max(zero, _load(grow[k])*a+b))
                        blue = min(one, max(zero, _load(brow[k])*a+b))
                        luma = rs*r + gs*g + bs*blue
                        out[i] = np.int32(luma*ys+yo)
                        urow[i] = blue-luma
                        vrow[i] = r-luma
                start = (y*w//2+x)//2
                ud, vd = dst[n+start:], dst[n+n//4+start:]
                for i in range(size//2):
                    k = 2*i
                    du = u[0,k]+u[0,k+1]+u[1,k]+u[1,k+1]
                    dv = v[0,k]+v[0,k+1]+v[1,k]+v[1,k+1]
                    ud[i] = np.int32(du*us+co)
                    vd[i] = np.int32(dv*vs+co)
    return pack


def convert(frame, buf, pack, a, b):
    h, w = buf.shape[0]*2//3, buf.shape[1]
    if frame.dtype == np.float16:
        frame = frame.view(np.uint16)
    elif frame.dtype != np.int16:  # signed int16 holds PyTorch bfloat16 bits
        frame = frame.astype(np.float32, copy=False)
    if frame.shape[0] == 3:
        red, green, blue = (np.ascontiguousarray(c).reshape(-1) for c in frame)
    else:
        red = np.ascontiguousarray(frame).reshape(-1)
        green, blue = red[1:], red[2:]
    pack(red, green, blue, buf.reshape(-1), w, h, a, b)
    return buf
