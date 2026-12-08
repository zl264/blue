"""Approximate a flash: white onset, defocus, warm bloom, and gradual refocus.

--center N and --start-frame N both mean: frame N is the first flash and is
fully white; frame N-1 is untouched. By default the next 28 current source
frames recover with independent background/subject exposure and focus curves.
This is approximately 0.97 s at 30 fps, matching the longer reference tails.
No repeated photograph, crossfade, retiming, or synthetic particles.

Requires numpy, opencv-python, onnxruntime and imageio-ffmpeg.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np


@dataclass
class Config:
    # 29 total frames: about 0.97 s at 30 fps. The reference clips are not all
    # fixed to this duration; --release permits an explicit different tail.
    release_frames: int = 28
    exposure: float = 5.6
    bloom: float = 1.8
    diffusion: float = 0.94
    # Unitless curves are resampled to the requested window. Exposure returns
    # continuously to zero, while focus recovers more slowly in the tail.
    background_flash: tuple[float, ...] = (
        1.0, .36, .31, .27, .23, .195,
        .165, .137, .112, .090, .071, .054,
        .040, .029, .020, .014, .0095, .0063,
        .0040, .0024, .0013, .0007, .00035,
        .00017, .00008, .000035, .000012, .000003, .0,
    )
    subject_flash: tuple[float, ...] = (
        1.0, .96, .92, .88, .83, .78,
        .72, .66, .60, .54, .48, .42,
        .36, .30, .25, .20, .155, .115,
        .085, .061, .042, .028, .018,
        .011, .0065, .0035, .0015, .0005, .0,
    )
    # Reference sigmas at a 1080-pixel short side. The previous v6 assumed a
    # 1574-pixel reference height, so its fixed values varied with resolution.
    focus_blur: tuple[float, ...] = (
        0., 11., 10.5, 10., 9.4,
        8.8, 8.2, 7.5, 6.8, 6.1,
        5.4, 4.7, 4.0, 3.4, 2.8,
        2.3, 1.8, 1.4, 1.1, .85,
        .62, .43, .29, .18, .10, .055, .022, .005, 0.,
    )


def resample_curve(values: tuple[float, ...], count: int) -> np.ndarray:
    if count < 1:
        raise ValueError("Flash window must contain at least one frame")
    if count == 1:
        return np.array([values[0]], dtype=np.float32)
    return np.interp(np.linspace(0, len(values)-1, count),
                     np.arange(len(values)), values).astype(np.float32)


class SubjectMask:
    """1024px BiRefNet matte with per-frame disconnected-foreground rejection."""

    def __init__(self, model_path: Path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError("BiRefNet ONNX must have exactly one image input")
        self.name = inputs[0].name
        if inputs[0].shape[2:] != [1024, 1024]:
            raise ValueError(f"Expected a 1024x1024 BiRefNet model: {model_path}")
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.previous: np.ndarray | None = None

    def reset(self) -> None:
        self.previous = None

    def infer(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (1024, 1024), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - self.mean) / self.std
        logits = self.session.run(
            None, {self.name: rgb.transpose(2, 0, 1)[None].astype(np.float32)})[0]
        # BiRefNet outputs logits, unlike MODNet's already-normalized matte.
        matte = 1.0 / (1.0 + np.exp(-np.clip(np.squeeze(logits), -30, 30)))
        matte = cv2.resize(matte, (w, h), interpolation=cv2.INTER_LINEAR)
        matte = np.clip(matte, 0, 1).astype(np.float32)

        if self.previous is not None:
            # A six-pixel tolerance accommodates this frozen-pose camera turn,
            # without progressively absorbing nearby moving sand into the matte.
            near_previous = cv2.dilate(
                (self.previous > 0.03).astype(np.float32),
                np.ones((13, 13), np.uint8))
            matte *= near_previous

        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (matte >= 0.5).astype(np.uint8), connectivity=8)
        if count < 2:
            raise RuntimeError("BiRefNet did not detect a foreground subject")
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        # Preserve the model's original soft hair/finger/clothes edge. The
        # 2px tolerance retains antialiasing without admitting distant islands.
        keep = cv2.dilate((labels == largest).astype(np.float32),
                          np.ones((5, 5), np.uint8))
        matte *= keep
        self.previous = matte.copy()
        return matte.astype(np.float32)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92,
                    ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.0031308, rgb * 12.92,
                    1.055 * np.maximum(rgb, 0) ** (1 / 2.4) - 0.055)


def flash_frame(frame: np.ndarray, mask: np.ndarray, step: int,
                s: Config, scale: float = 1.0) -> np.ndarray:
    """Use the original v6 optical recipe with a resampled recovery window."""
    if step == 0:
        # Keep the requested explicit first-frame white flash. It is a flash
        # frame, not a held photograph or a dissolve to another image.
        return np.full_like(frame, 255)
    count = s.release_frames + 1
    background = float(resample_curve(s.background_flash, count)[step])
    subject = float(resample_curve(s.subject_flash, count)[step])
    if subject <= 0 and background <= 0:
        return frame.copy()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    linear = srgb_to_linear(rgb)
    m = mask[..., None]
    gain = background * (1.0 - m) + subject * m

    # Strong illumination exposes dark subject details rather than clipping a
    # uniform white silhouette. The matte affects light, not source geometry.
    lit = linear * np.exp2(s.exposure * gain)
    original_luma = np.sum(linear * np.float32([0.2126, 0.7152, 0.0722]), axis=2)
    shadow_fill = np.clip((0.40 - original_luma) / 0.40, 0, 1)[..., None]
    lit += m * shadow_fill * (0.35 * subject ** 1.5)
    # A weak neutral scatter fills the frame during the flash. Unlike strong
    # background exposure it does not turn blue sky orange or skin cyan.
    scatter = (0.28 * background + 0.025 * subject) * (1.0 - 0.7 * m)
    lit += scatter

    # Highlights spread into a warm optical veil beyond the matte. Fine bright
    # background features (real particles/reflections) also receive weak bloom,
    # but no synthetic snow, petals, or other particles are introduced.
    y = np.max(lit, axis=2)
    high = lit * np.maximum(y - 0.72, 0)[..., None] / np.maximum(
        y[..., None], 1e-4)
    local_floor = cv2.GaussianBlur(y, (0, 0), 18.0)
    sparkle = np.clip((y - local_floor - 0.12) / 0.7, 0, 1)
    high *= np.maximum(m, sparkle[..., None] * 0.55)
    halo = np.zeros_like(lit)
    for sigma, weight in ((4.0, 0.24), (14.0, 0.40), (36.0, 0.36)):
        halo += cv2.GaussianBlur(high, (0, 0), sigma) * weight
    # RGB order here: reduce blue slightly for warm optical scatter.
    halo *= np.float32([1.0, 0.94, 0.82])
    lit += halo * (s.bloom * subject) * (1.0 - 0.50 * m)

    # Reference measurements show a near-total loss of sharpness at the burst,
    # followed by gradual refocusing during the tail. Apply this to the entire
    # image, including the background, before the final soft highlight shoulder.
    sigma = float(resample_curve(s.focus_blur, count)[step]) * scale
    if sigma > 0:
        soft = cv2.GaussianBlur(lit, (0, 0), sigma)
        lit = lit * (1.0 - s.diffusion) + soft * s.diffusion
    mapped = lit / (1.0 + 0.055 * np.maximum(lit - 0.80, 0))
    out = linear_to_srgb(mapped) * 255.0
    return cv2.cvtColor(np.clip(out + 0.5, 0, 255).astype(np.uint8),
                        cv2.COLOR_RGB2BGR)


def save_contact_sheet(path: Path, snapshots: list[np.ndarray]) -> None:
    rows = [np.concatenate(snapshots[j:j + 5], axis=1)
            for j in range(0, len(snapshots), 5)]
    width = max(row.shape[1] for row in rows)
    rows = [cv2.copyMakeBorder(row, 0, 0, 0, width-row.shape[1],
                              cv2.BORDER_CONSTANT, value=(255, 255, 255))
            for row in rows]
    cv2.imencode(".jpg", np.concatenate(rows, axis=0),
                 [cv2.IMWRITE_JPEG_QUALITY, 96])[1].tofile(str(path))


def mask_review_frame(frame: np.ndarray, mask: np.ndarray, index: int,
                      fps: float) -> np.ndarray:
    """Red tint shows coverage; yellow shows the 50% matte boundary."""
    h, w = frame.shape[:2]
    tint = np.full_like(frame, (20, 20, 255))
    review = cv2.addWeighted(frame, 0.58, tint, 0.42, 0)
    review[mask < 0.08] = frame[mask < 0.08]
    contours, _ = cv2.findContours((mask >= 0.5).astype(np.uint8),
                                  cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(review, contours, -1, (0, 255, 255), 2)
    review = cv2.resize(review, (324, round(324 * h / w)))
    cv2.putText(review, f"{index} {index/fps:.2f}s", (5, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
    return review


def process(source: Path, target: Path, preview: Path, model: SubjectMask,
            s: Config, start_frame: int):
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames or fps <= 0:
        raise RuntimeError(f"Cannot read video: {source}")
    if not 0 <= start_frame < len(frames):
        raise ValueError(f"Frame {start_frame} is outside 0..{len(frames)-1}")
    if len(s.background_flash) < 2 or len(s.subject_flash) < 2 or len(s.focus_blur) < 2:
        raise ValueError("Flash curve templates must contain at least two values")

    end = min(len(frames) - 1, start_frame + s.release_frames)
    print(f"{source.name}: full-screen white at zero-based frame {start_frame}, "
          f"{start_frame/fps:.3f}s; previous frame unchanged", flush=True)
    h, w = frames[0].shape[:2]
    model.reset()
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s:v", f"{w}x{h}",
               "-r", f"{fps:.12g}", "-i", "pipe:0", "-an",
               "-c:v", "libx264", "-preset", "medium", "-crf", "16",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    snapshots = []
    mask_reviews = []
    try:
        for i, frame in enumerate(frames):
            output = frame
            if start_frame <= i <= end:
                step = i - start_frame
                mask = model.infer(frame)
                mask_reviews.append(mask_review_frame(frame, mask, i, fps))
                output = flash_frame(frame, mask, step, s, min(h, w)/1080.0)
                if i == start_frame:
                    mask_preview = np.clip(mask * 255 + 0.5, 0, 255).astype(np.uint8)
                    mask_path = target.with_name(target.stem + "_subject_mask.png")
                    cv2.imencode(".png", mask_preview)[1].tofile(str(mask_path))
                mask_path = target.with_name(
                    f"{target.stem}_mask_{i:03d}.png")
                cv2.imencode(".png", np.clip(mask * 255 + 0.5, 0, 255).astype(
                    np.uint8))[1].tofile(str(mask_path))
            encoder.stdin.write(output.tobytes())
            if start_frame - 1 <= i <= end:
                thumb = cv2.resize(output, (216, round(216 * h / w)))
                cv2.putText(thumb, f"{i} {i/fps:.2f}s", (4, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                snapshots.append(thumb)
            if i % 30 == 0:
                print(f"  {i + 1}/{len(frames)}", flush=True)
    finally:
        encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError(f"Encoding failed: {target}")
    if snapshots:
        save_contact_sheet(preview, snapshots)
    if mask_reviews:
        mask_review = target.with_name(target.stem + "_mask_review.jpg")
        save_contact_sheet(mask_review, mask_reviews)
    return {"frame": start_frame, "time": start_frame / fps,
            "first_flash_frame": start_frame, "last_flash_frame": end,
            "flash_frame_count": end-start_frame+1,
            "fps": fps, "width": w, "height": h, "source_frame_count": len(frames),
            "duration_seconds": len(frames)/fps,
            "peak": "full_screen_white", "pre_flash": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="One input MP4")
    parser.add_argument("--output", type=Path,
                        default=Path("转场闪光_光学柔焦_v6"))
    parser.add_argument("--center", type=int,
                        help="First strongest flash frame, zero-based")
    parser.add_argument("--start-frame", type=int,
                        help="Alias of --center; also first strongest flash, zero-based")
    parser.add_argument("--model", type=Path,
                        default=Path("models/birefnet_portrait_1024.onnx"),
        help="1024x1024 portrait BiRefNet ONNX; MODNet is incompatible")
    parser.add_argument("--release", type=int, default=None,
                        help="Frames after white onset; default 28 = 29 total. 14 restores old 15-frame timing")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("This script accepts one input video file")
    if args.center is None and args.start_frame is None:
        parser.error("Specify --center N or --start-frame N (zero-based)")
    if args.center is not None and args.start_frame is not None:
        parser.error("Use only one of --center and --start-frame")
    start = args.center if args.center is not None else args.start_frame
    if start < 0:
        parser.error("Flash frame must be zero or greater")
    if args.release is not None and args.release < 0:
        parser.error("--release must be zero or greater")
    if not args.model.is_file():
        parser.error(f"Foreground model not found: {args.model}")

    args.output.mkdir(parents=True, exist_ok=True)
    s = Config(release_frames=28 if args.release is None else args.release)
    model = SubjectMask(args.model)
    target = args.output / (args.input.stem + "_transition_flash.mp4")
    preview = args.output / (args.input.stem + "_transition_frames.jpg")
    info = process(args.input, target, preview, model, s, start)
    (args.output / "transition_times.json").write_text(
        json.dumps([{"source": args.input.name, "output": target.name, **info}],
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "settings.json").write_text(
        json.dumps(asdict(s), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
