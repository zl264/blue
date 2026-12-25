"""标定奖励的参考值。

奖励里有两个参数必须用你自己的训练数据来定，否则分数分布是歪的：

- ``sharpness.params.ref_var``   —— 训练视频的拉普拉斯方差中位数
- ``motion_guard.params.target_px`` —— 训练视频的光流幅度中位数（工作分辨率下）

用法::

    python scripts/calibrate_reward.py --config configs/wan22_5b_nft.yaml \\
        --videos /path/to/train_videos --num 20
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from videorl.config import load_config


def read_video(path: str, max_frames: int = 49) -> torch.Tensor | None:
    import imageio.v3 as iio

    try:
        arr = iio.imread(path, plugin="pyav")
    except Exception:
        try:
            import cv2

            cap = cv2.VideoCapture(path)
            frames = []
            while len(frames) < max_frames:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            cap.release()
            if not frames:
                return None
            arr = np.stack(frames)
        except Exception as e:
            print(f"  读取失败 {os.path.basename(path)}: {e}")
            return None

    if arr.ndim != 4:
        return None
    arr = arr[:max_frames]
    v = torch.from_numpy(np.ascontiguousarray(arr)).permute(3, 0, 1, 2).float() / 255.0
    return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--videos", required=True, help="训练视频目录")
    ap.add_argument("--num", type=int, default=20)
    ap.add_argument("--max_frames", type=int, default=49)
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths: list[str] = []
    for ext in ("mp4", "mov", "avi", "mkv", "webm"):
        paths += glob.glob(os.path.join(args.videos, f"**/*.{ext}"), recursive=True)
    paths = sorted(paths)[: args.num]
    if not paths:
        print(f"在 {args.videos} 里没找到视频")
        sys.exit(1)
    print(f"找到 {len(paths)} 个视频")

    from videorl.rewards import (GeometryConfig, GeometryReward, MotionGuardConfig,
                                 MotionGuardReward, SharpnessConfig, SharpnessReward,
                                 _to_gray_frames)

    sh = SharpnessReward(SharpnessConfig(**(cfg.rewards.get("sharpness", {}).get("params", {}) or {})))
    mg = MotionGuardReward(MotionGuardConfig(**(cfg.rewards.get("motion_guard", {}).get("params", {}) or {})))
    ge = GeometryReward(GeometryConfig(**(cfg.rewards.get("geometry", {}).get("params", {}) or {})))

    lap, flow, geo, fm = [], [], [], []
    for i, p in enumerate(paths):
        v = read_video(p, args.max_frames)
        if v is None:
            continue
        lap.append(sh(v, "")["lap_var"])
        flow.append(mg(v, "")["flow_median_px"])
        g = ge(v, "")
        geo.append(g["geometry"])
        fm.append(g["geo_matches"])
        if (i + 1) % 5 == 0:
            print(f"  {i + 1}/{len(paths)}")

    if not lap:
        print("没有成功读取任何视频")
        sys.exit(1)

    lap_a, flow_a, geo_a = np.array(lap), np.array(flow), np.array(geo)
    print("\n=== 标定结果 ===")
    print(f"拉普拉斯方差   中位={np.median(lap_a):8.1f}  p25={np.percentile(lap_a,25):8.1f}  "
          f"p75={np.percentile(lap_a,75):8.1f}")
    print(f"光流中位幅度   中位={np.median(flow_a):8.2f}px  p25={np.percentile(flow_a,25):8.2f}  "
          f"p75={np.percentile(flow_a,75):8.2f}")
    print(f"几何一致性     中位={np.median(geo_a):8.3f}  p25={np.percentile(geo_a,25):8.3f}  "
          f"p75={np.percentile(geo_a,75):8.3f}  (匹配点数中位={np.median(fm):.0f})")

    print("\n把下面两项填进 config:")
    print(f"  rewards.sharpness.params.ref_var: {np.median(lap_a):.1f}")
    print(f"  rewards.motion_guard.params.target_px: {np.median(flow_a):.2f}")
    print("\n参考：几何一致性的 p25 是你 RL 能接受的起点（当前模型应在此附近或以下），"
          "p75 是数据的上限。")


if __name__ == "__main__":
    main()
