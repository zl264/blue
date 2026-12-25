"""诊断几何损失的来源：数据、蒸馏、还是 LoRA 容量。

你的问题是「合成训练数据是不是导致补全不合理」。这个问题可以量化：
把不同来源的视频用同一套奖励打分，看几何一致性落在哪一档。

用法::

    python scripts/diagnose_source.py --config configs/wan22_5b_nft.yaml \\
        --groups synth=/data/train_videos real=/data/real_videos gen8=outputs/gen_8step \\
        --num 20

    # 想区分「蒸馏的损失」和「LoRA 的损失」，把原始底模的生成也加进来
    --groups synth=... real=... gen8=... gen50=...

分组含义（自己命名即可，脚本只比较分数）：
  synth  训练 LoRA 用的合成视频        —— LoRA 见过的分布
  real   真实视频                        —— 「什么叫合理」的参考
  gen8   你的 8 步模型生成               —— 当前实际水平
  gen50  原始多步底模生成（可选）        —— 用来隔离蒸馏的损失

注意：清晰度在真实视频和生成视频之间不可直接比较（真实视频本来就锐利得多），
**几何一致性才是公平的对比维度**。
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

VIDEO_EXT = ("mp4", "mov", "avi", "mkv", "webm")


def read_video(path: str, max_frames: int = 49) -> torch.Tensor | None:
    """读视频 -> (C,F,H,W) float[0,1]，失败返回 None。"""
    try:
        import imageio.v3 as iio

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
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(3, 0, 1, 2).float() / 255.0


def collect(path: str, num: int) -> list[str]:
    out: list[str] = []
    for ext in VIDEO_EXT:
        out += glob.glob(os.path.join(path, f"**/*.{ext}"), recursive=True)
    return sorted(out)[:num]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--groups", nargs="+", required=True,
                    help="name=路径 对，可给多组")
    ap.add_argument("--num", type=int, default=20, help="每组最多几个视频")
    ap.add_argument("--max_frames", type=int, default=49)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from videorl.rewards import build_reward

    rf = build_reward(cfg, device)
    print(f"奖励: " + ", ".join(f"{s.name}×{s.weight}" for s in rf.specs))
    print(f"每组最多 {args.num} 个视频\n")

    groups: dict[str, dict[str, list[float]]] = {}
    for spec in args.groups:
        if "=" not in spec:
            print(f"跳过格式不对的分组: {spec!r}（应为 name=路径）")
            continue
        name, path = spec.split("=", 1)
        paths = collect(path, args.num)
        if not paths:
            print(f"[{name}] 在 {path} 里没找到视频，跳过")
            continue
        print(f"[{name}] {len(paths)} 个视频  ({path})")
        agg: dict[str, list[float]] = {}
        for i, p in enumerate(paths):
            v = read_video(p, args.max_frames)
            if v is None:
                continue
            r = rf(v, "")
            for k, val in r.items():
                agg.setdefault(k, []).append(float(val))
            if (i + 1) % 5 == 0:
                print(f"  {i + 1}/{len(paths)}")
        if agg:
            groups[name] = agg

    if not groups:
        print("\n没有任何分组成功打分")
        sys.exit(1)

    # ---------------- 对比表 ----------------
    cols = [("geometry", "几何"), ("geo_inlier", "内点率"), ("cycle", "循环"),
            ("sharpness", "清晰度"), ("motion_guard", "运动守卫")]
    print("\n" + "=" * 78)
    print("各组中位数（p25 ~ p75）")
    print("=" * 78)
    header = f"{'组':<12}" + "".join(f"{label:>15}" for _, label in cols)
    print(header)
    print("-" * 78)
    med: dict[str, dict[str, float]] = {}
    for name, agg in groups.items():
        med[name] = {}
        cells = []
        for key, _ in cols:
            if key not in agg:
                cells.append(f"{'-':>15}")
                continue
            a = np.array(agg[key])
            med[name][key] = float(np.median(a))
            cells.append(f"{np.median(a):>7.3f}({np.percentile(a,25):.2f}~{np.percentile(a,75):.2f})")
        print(f"{name:<12}" + "".join(cells))

    # ---------------- 判读 ----------------
    print("\n" + "=" * 78)
    print("判读")
    print("=" * 78)
    g = {n: m.get("geometry", float("nan")) for n, m in med.items()}
    has = lambda *ks: all(k in g for k in ks)  # noqa: E731

    data_bottleneck = model_capped = distill_cost = False

    if has("synth", "real"):
        gap = g["real"] - g["synth"]
        print(f"\n[数据]  real {g['real']:.3f}  vs  synth {g['synth']:.3f}   差 {gap:+.3f}")
        if gap > 0.10:
            data_bottleneck = True
            print("  → 合成数据的几何一致性明显更差，证实了你的怀疑。")
            print("    LoRA 学进了这些几何错误；RL 要超越训练数据。")
            print("    注意 KL 锚点就是 LoRA 本身，会拖慢修正 —— 必要时调小 rl.kl_beta。")
        elif gap > 0.03:
            print("  → 合成数据略差，但差距不大。可能是次要因素。")
        else:
            print("  → 合成数据的几何一致性和真实视频相当。")
            print("    **数据不是瓶颈**，问题在 LoRA 或 8 步蒸馏。")

    if has("gen8", "synth"):
        gap = g["synth"] - g["gen8"]
        print(f"\n[模型 vs 训练数据]  synth {g['synth']:.3f}  vs  gen8 {g['gen8']:.3f}   差 {gap:+.3f}")
        if gap > 0.15:
            print("  → 模型远差于它见过的数据 —— LoRA 或蒸馏损失了大量几何信息。")
            print("    RL 空间很大，这是好情况。")
        elif gap > 0.05:
            print("  → 模型比训练数据差一些，RL 有明确改进空间。")
        else:
            model_capped = True
            print("  → 模型已经接近其训练数据的水平。")
            print("    RL 的上限受数据限制；要突破需要靠奖励把模型推到数据分布之外。")

    if has("gen50", "gen8"):
        gap = g["gen50"] - g["gen8"]
        print(f"\n[蒸馏的代价]  gen50 {g['gen50']:.3f}  vs  gen8 {g['gen8']:.3f}   差 {gap:+.3f}")
        if gap > 0.08:
            distill_cost = True
            print("  → 8 步蒸馏本身损失了几何一致性。")
            print("    RL 在补蒸馏的债；也可以考虑重新蒸馏（保留几何的蒸馏目标）。")
        else:
            print("  → 蒸馏没有明显损失几何一致性，瓶颈不在步数。")

    # ---------------- 综合结论 ----------------
    print("\n" + "=" * 78)
    print("综合结论")
    print("=" * 78)
    ceiling = max([v for k, v in g.items() if k in ("real", "synth")] or [float("nan")])
    if "gen8" in g and np.isfinite(ceiling):
        room = ceiling - g["gen8"]
        print(f"\nRL 可改进空间: gen8 {g['gen8']:.3f} → 上限 {ceiling:.3f}   共 {room:+.3f}"
              f"  ({room / max(ceiling, 1e-6) * 100:.0f}%)")

    # 两个瓶颈同时成立时，优先解决数据 —— 否则 RL 会在错误的目标上优化
    if data_bottleneck and model_capped:
        print("\n★ 数据是主要瓶颈：模型已经学会了合成数据的几何水平，")
        print("  而这个水平本身就不够好。此时继续调 RL 超参收益有限，")
        print("  优先做：混入真实首帧图做条件（不需要配套视频，见 README 3.4）。")
    elif data_bottleneck:
        print("\n★ 数据有缺陷，但模型还没学会全部 —— RL 仍能改进，且可以超越数据")
        print("  （几何奖励是可验证的，不依赖数据里的『正确答案』）。")
        print("  建议：混入真实首帧图 + 把 rl.kl_beta 调小，别让 KL 拉回 LoRA 的错误。")
    elif model_capped:
        print("\n★ 数据没问题，模型已接近数据水平 —— RL 仍有空间，")
        print("  但要靠奖励把模型推到训练分布之外。保持 kl_beta 较小。")
    elif distill_cost:
        print("\n★ 蒸馏是主要代价 —— RL 在补蒸馏的债。")
        print("  除了 RL，也可以考虑用保留几何的目标重新蒸馏。")
    else:
        print("\n★ 没有发现单一瓶颈。RL 有明确改进空间，按 README 正常开训即可。")

    print("\n" + "-" * 78)
    print("提醒：不要用合成视频标定 rewards.*.target_px / ref_var —— 阈值定义了「什么叫好」，")
    print("      用有几何缺陷的数据标定会把错误的目标当成标准。")


if __name__ == "__main__":
    main()
