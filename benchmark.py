"""Measure complete in-memory float RGB -> MP4 saves, then verify decoded YUV."""
import argparse
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from save_video import save_video


def scene(n, h, dtype="float32", chw=False):
    w = h*16//9
    rng = np.random.default_rng(97)
    # Continuous pan across a textured gradient with moving saturated details.
    y, x = np.mgrid[:h, :w+4*n].astype("f")
    r = .45 + .35*np.sin(x*.012) + .08*np.cos(y*.05)
    g = .1 + .75*y/h + .05*np.sin((x+y)*.04)
    b = .5 + .22*np.cos(x*.03+y*.02) + .16*np.cos(x*.09)
    canvas = np.stack([r,g,b], axis=-1)
    canvas += rng.standard_normal((*x.shape,1), dtype="f")*.018
    canvas = np.clip(canvas,0,1).astype(dtype)
    video = np.empty((n,3,h,w) if chw else (n,h,w,3), dtype)
    for i, f in enumerate(video):
        if chw:
            f = f.transpose(1,2,0)
        f[:] = canvas[:,4*i:4*i+w]
        top, left = h//3+int(h*.22*np.sin(i*.09)), i*(w-h//4)//n
        f[top:top+h//5, left:left+h//5] = (.95,.15,.1)
        for bit in range(10):
            f[-32:,bit*32:(bit+1)*32] = (i>>bit)&1
    return video


def verify(path, video, mode, chw=False):
    # Independent reference: float64 coefficients, rounded before comparison.
    hdr = mode != "sdr"
    h, w = video.shape[-2:] if chw else video.shape[1:3]
    fmt = "yuv420p10le" if hdr else "yuv420p"
    tag = {"sdr":"bt709", "pq":"bt2020nc/bt2020/smpte2084",
           "hlg":"bt2020nc/bt2020/arib-std-b67"}[mode]
    cmd = [get_ffmpeg_exe(), "-hide_banner", "-nostats", "-xerror", "-i", str(path),
           "-f", "rawvideo", "-pix_fmt", fmt, "pipe:1"]
    m = 4 if hdr else 1
    kr, kb = (.2627,.0593) if hdr else (.2126,.0722)
    size = h*w*3 if hdr else h*w*3//2
    total = np.zeros(3)
    with tempfile.TemporaryFile() as log, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log) as p:
        try:
            for i, frame in enumerate(video):
                data = p.stdout.read(size)
                if len(data) != size:
                    raise ValueError(f"Missing frame {i}")
                # Use a different spatial grid in each frame to check luma and chroma.
                y, x = i%8*2, (i//8)%8*2
                rgb = frame.transpose(1,2,0) if chw else frame
                sub = np.stack([rgb[y+j::16,x+k::16] for j in range(2) for k in range(2)])
                r,g,b = np.moveaxis(sub.astype("d"), -1, 0)
                l = r*kr + g*(1-kr-kb) + b*kb
                ref = [(16+219*l[0])*m, (128+112*(b-l).mean(0)/(1-kb))*m,
                       (128+112*(r-l).mean(0)/(1-kr))*m]
                raw = np.frombuffer(data, "<u2" if hdr else "u1")
                y_plane = raw[:h*w].reshape(h,w)
                u,v = raw[h*w:].reshape(2,h//2,w//2)
                got = [y_plane[y::16,x::16], u[y//2::8,x//2::8], v[y//2::8,x//2::8]]
                for k in range(3):
                    total[k] += np.square(got[k]-np.rint(ref[k])).mean()
                marker = sum(int(y_plane[-16,bit*32+16] > 126*m)<<bit for bit in range(10))
                if marker != i:
                    raise ValueError(f"Frame marker mismatch at {i}")
            if p.stdout.read(1) or p.wait():
                raise ValueError("Decode failed or extra frames")
        except BaseException:
            p.kill()
            raise
        log.seek(0)
        info = log.read().decode(errors="replace").split("Stream mapping:")[0]
        required = [tag, f"{w}x{h}", fmt, "hvc1" if hdr else "avc1", "30 fps"]
        if not all(s in info for s in required):
            raise ValueError(info)
    return np.round(10*np.log10((1023 if hdr else 255)**2*len(video)/np.maximum(total,1e-10)),2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", nargs="+", type=int, default=[1080,1440])
    parser.add_argument("--frames", nargs="+", type=int, default=[61,120,210])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--mode", nargs="+", default=["sdr","pq"])
    parser.add_argument("--workers", nargs="+", type=int, default=[None])
    parser.add_argument("--quality", type=int, default=14)
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--chw", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=".") as folder:
        out = Path(folder)/"test.mp4"
        for height in args.height:
            frames = scene(max(args.frames),height,args.dtype,args.chw)
            for mode in args.mode:
                opts = dict(mode=mode,quality=args.quality)
                print("warmup", height, save_video(frames[:8],out,**opts), flush=True)
                for count in args.frames:
                    for workers in args.workers:
                        results, metrics = [], []
                        for _ in range(args.repeat):
                            results.append(save_video(frames[:count],out,workers=workers,**opts)["seconds"])
                            if not args.skip_verify:
                                metrics.append(verify(out,frames[:count],mode,args.chw))
                        print(height, count, mode, workers, median(results), results,
                              f"{out.stat().st_size/1e6:.2f} MB", flush=True)
                        if metrics:
                            print("min PSNR Y/U/V", np.min(metrics,axis=0),flush=True)
            del frames
