"""Fast synchronous MP4 writer for floating-point RGB video."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from fractions import Fraction
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from time import perf_counter

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np

from pixels import convert, kernel


def _frame_count(path):
    # The single video track we write uses a regular (non-fragmented) stsz box.
    def scan(f, end):
        while f.tell() + 8 <= end:
            start = f.tell()
            size, tag = struct.unpack(">I4s", f.read(8))
            if size == 1:
                size, = struct.unpack(">Q", f.read(8))
            if size < f.tell()-start or start+size > end:
                break
            if tag == b"stsz" and start+size >= f.tell()+12:
                return struct.unpack(">III", f.read(12))[2]
            if tag in (b"moov", b"trak", b"mdia", b"minf", b"stbl"):
                count = scan(f, start+size)
                if count is not None:
                    return count
            f.seek(start+size)
    with path.open("rb") as f:
        return scan(f, path.stat().st_size)


def _params(mode, quality, threads):
    hdr = mode != "sdr"
    fmt = "yuv420p10le" if hdr else "yuv420p"
    trc = {"sdr": "bt709", "pq": "smpte2084", "hlg": "arib-std-b67"}[mode]
    flags = ["-color_range", "tv", "-color_primaries", "bt2020" if hdr else "bt709",
             "-colorspace", "bt2020nc" if hdr else "bt709", "-color_trc", trc,
             "-chroma_sample_location", "center"]
    raw_flags = flags.copy()
    if hdr:
        flags += ["-tag:v", "hvc1", "-profile:v", "main10"]
    codec = "libx265" if hdr else "libx264"
    flags += ["-preset", "ultrafast", "-crf", str(quality)]
    if hdr:
        frames = max(2, min(6, threads//2))
        flags += ["-x265-params", f"log-level=error:pools={threads}:chromaloc=1:"
                  f"bframes=0:rc-lookahead=0:cutree=0:scenecut=0:frame-threads={frames}"]
    else:
        flags += ["-threads", str(threads)]
    return codec, fmt, raw_flags, flags


@contextmanager
def _writer(path, w, h, rate, mode, params):
    codec, fmt, raw_flags, flags = params
    if mode == "sdr":
        # ImageIO sees a packed 2-D buffer. Tell rawvideo the actual geometry.
        with imageio.get_writer(str(path), format="FFMPEG", fps=rate, codec=codec,
                                quality=None, macro_block_size=1, pixelformat=fmt,
                                input_params=["-pix_fmt", fmt, "-s", f"{w}x{h}", *raw_flags],
                                output_params=flags, ffmpeg_log_level="error") as writer:
            yield writer.append_data
    else:
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", fmt, "-s", f"{w}x{h}",
               "-r", str(rate), *raw_flags, "-i", "pipe:0", "-an", "-c:v", codec,
               "-pix_fmt", fmt, *flags, str(path)]
        with tempfile.TemporaryFile() as errors, subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stderr=errors) as proc:
            try:
                yield proc.stdin.write
                proc.stdin.close()
            except BrokenPipeError:
                pass
            except BaseException:
                proc.kill()
                raise
            if proc.wait():
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors="replace"))


def _host(frames, start, stop):
    block = frames[start:stop]
    if isinstance(block, np.ndarray):
        return block
    block = block.detach().cpu()
    if str(block.dtype) == "torch.bfloat16":
        import torch
        block = block.view(torch.int16)
    return block.numpy()


def _stream(frames, write, mode, chw, w, h, workers, value_range):
    lo, hi = value_range
    a, b = np.float32(1/(hi-lo)), np.float32(-lo/(hi-lo))
    hdr = mode != "sdr"
    # A permute() may change the visible layout while keeping planar storage.
    strides = frames.strides if isinstance(frames, np.ndarray) else frames.stride()
    if chw and abs(strides[1]) < abs(strides[3]):
        frames = frames.transpose(0,2,3,1) if isinstance(frames,np.ndarray) else frames.permute(0,2,3,1)
        chw = False
    elif not chw and abs(strides[3]) > abs(strides[2]):
        frames = frames.transpose(0,3,1,2) if isinstance(frames,np.ndarray) else frames.permute(0,3,1,2)
        chw = True
    pack = kernel(hdr, chw)
    pending = deque()
    count = len(frames)
    batch = 1 if isinstance(frames, np.ndarray) or frames.device.type == "cpu" else 4
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, count, batch):
            for frame in _host(frames, start, min(start+batch, count)):
                if len(pending) >= workers+2:
                    buf = pending.popleft().result()
                    write(buf)
                else:
                    buf = np.empty((h*3//2, w), np.uint16 if hdr else np.uint8)
                pending.append(pool.submit(convert, frame, buf, pack, a, b))
        for future in pending:
            write(future.result())


def save_video(frames, path, *, mode="sdr", fps=30, layout="auto",
               value_range=(0, 1), quality=14, workers=None, threads=None):
    """Write float RGB frames in BT.709, BT.2020 PQ or BT.2020 HLG. Return timing."""
    start = perf_counter()
    path = Path(path).absolute()
    if path.suffix.lower() != ".mp4" or mode not in ("sdr", "pq", "hlg"):
        raise ValueError("Expected .mp4 and mode sdr, pq or hlg")
    if len(frames.shape) != 4 or len(frames) < 1:
        raise ValueError("Expected nonempty THWC or TCHW frames")
    if isinstance(frames, np.ndarray):
        if frames.dtype.kind != "f":
            raise TypeError("Expected floating-point RGB")
    elif not frames.is_floating_point():
        raise TypeError("Expected floating-point tensor")
    if layout == "auto":
        layout = "THWC" if frames.shape[-1] == 3 else "TCHW"
    chw = layout == "TCHW"
    if layout not in ("TCHW", "THWC") or frames.shape[1 if chw else 3] != 3:
        raise ValueError("Expected three RGB channels")
    h, w = map(int, frames.shape[2:] if chw else frames.shape[1:3])
    if min(w,h) <= 0 or h%2 or w%2:
        raise ValueError("4:2:0 requires positive even width and height")
    if not np.isfinite(value_range).all() or not value_range[0] < value_range[1]:
        raise ValueError("Expected a finite increasing value_range")
    rate = Fraction(str(fps)).limit_denominator(1000000)
    if rate <= 0 or not 1 <= quality <= 51:
        raise ValueError("Invalid fps or quality")
    cores = len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else os.cpu_count() or 4
    if workers is None:
        workers = min(8, max(2, cores//2))
    if threads is None:
        threads = max(1, cores-workers//2)
    if workers < 1 or threads < 1:
        raise ValueError("workers and threads must be positive")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".mp4", delete=False) as tmp:
        part = Path(tmp.name)
    try:
        params = _params(mode, quality, threads)
        with _writer(part, w, h, rate, mode, params) as write:
            _stream(frames, write, mode, chw, w, h, workers, value_range)
        if _frame_count(part) != len(frames):
            raise RuntimeError(f"Incomplete {params[0]} output, check encoder support")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return {"encoder": params[0], "frames": len(frames), "seconds": round(perf_counter()-start,4)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", help="floating-point RGB .npy")
    p.add_argument("output")
    p.add_argument("--fps", default="30")
    p.add_argument("--mode", choices=["sdr","pq","hlg"], default="sdr")
    p.add_argument("--quality", type=int, default=14)
    p.add_argument("--signed", action="store_true", help="input range [-1,1]")
    args = p.parse_args()
    print(save_video(np.load(args.input, mmap_mode="r"), args.output, mode=args.mode,
                     quality=args.quality, fps=args.fps,
                     value_range=(-1,1) if args.signed else (0,1)))
