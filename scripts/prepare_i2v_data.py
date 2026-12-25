"""构建 I2V 训练样本（jsonl）：首帧图 + prompt。

**训练全程不读任何真值视频。** RL 的监督信号来自奖励，数据只提供条件图和 prompt。
所以图像来源既可以是视频抽帧，也可以是任意现成图像目录。

用法::

    # A) 从视频抽首帧（保持与 LoRA 训练分布一致）
    python scripts/prepare_i2v_data.py --videos /data/train_videos --out data \\
        --prompt_mode motion --per_item 3

    # B) 纯图像目录，不需要任何视频
    python scripts/prepare_i2v_data.py --images /data/photos --out data \\
        --prompt_mode bare

prompt 模式（关键）
-------------------
相机轨迹如果已经由 LoRA 学到，prompt 里就**不该**再描述运动 ——
prompt 的作用是匹配 LoRA 训练时的分布，不是控制轨迹。

  motion  base + 随机运动模板（默认；适用于 LoRA 训练时 prompt 带运动描述）
  bare    base 原样使用，不加运动描述（轨迹完全交给 LoRA）
  fixed   全部用 --fixed_prompt（适用于 LoRA 训练时所有视频共用一条 prompt）

base 来源优先级：``--captions`` jsonl > 同名 ``.txt`` 旁挂文件 > 无

产物::

    data/images/00000.jpg     条件图（已缩放到训练分辨率）
    data/train.jsonl          {"image": "images/00000.jpg", "prompt": "..."}
    data/val.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

VIDEO_EXT = ("mp4", "mov", "avi", "mkv", "webm")
IMAGE_EXT = ("jpg", "jpeg", "png", "webp", "bmp")

# 仅 --prompt_mode motion 时使用。按你 LoRA 训练时的运动分布调整。
MOTION_TEMPLATES = [
    "the camera slowly pans to the right",
    "the camera slowly pans to the left",
    "the camera tilts up slowly",
    "the camera tilts down slowly",
    "the camera slowly pushes in",
    "the camera slowly pulls back",
    "the camera orbits around slowly",
    "the camera tracks to the right",
    "the camera tracks to the left",
    "the camera slowly cranes up",
]


# --------------------------------------------------------------------------- #
# 读入
# --------------------------------------------------------------------------- #
def read_first_frame(path: str):
    """读视频首帧，返回 RGB ndarray 或 None。"""
    try:
        import imageio.v3 as iio

        arr = iio.imread(path, plugin="pyav", index=0)
        if arr.ndim == 3:
            return np.asarray(arr)
    except Exception:
        pass
    try:
        import cv2

        cap = cv2.VideoCapture(path)
        ok, fr = cap.read()
        cap.release()
        if ok:
            return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    except Exception as e:
        print(f"  读取失败 {os.path.basename(path)}: {e}")
    return None


def read_image(path: str):
    """读单张图像，返回 RGB ndarray 或 None。"""
    try:
        from PIL import Image

        return np.asarray(Image.open(path).convert("RGB"))
    except Exception as e:
        print(f"  读取失败 {os.path.basename(path)}: {e}")
    return None


def sidecar_text(path: str) -> str:
    """图像/视频旁的同名 .txt（``0001.jpg`` -> ``0001.txt``）。"""
    stem = os.path.splitext(path)[0]
    cand = stem + ".txt"
    if os.path.exists(cand):
        with open(cand, "r", encoding="utf-8") as f:
            return f.read().strip()
    return ""


# --------------------------------------------------------------------------- #
# 写出
# --------------------------------------------------------------------------- #
def save_resized(frame: np.ndarray, path: str, height: int, width: int, mode: str) -> None:
    from PIL import Image

    img = Image.fromarray(frame)
    if mode == "resize":
        img = img.resize((width, height), Image.LANCZOS)
    elif mode == "center_crop":
        w, h = img.size
        s = max(width / w, height / h)
        img = img.resize((int(round(w * s)), int(round(h * s))), Image.LANCZOS)
        w, h = img.size
        left, top = (w - width) // 2, (h - height) // 2
        img = img.crop((left, top, left + width, top + height))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img.convert("RGB").save(path, quality=95)


def build_prompts(base: str, mode: str, fixed: str | None, n: int,
                  rng: random.Random) -> list[str]:
    if mode == "fixed":
        if not fixed:
            raise ValueError("--prompt_mode fixed 需要同时给 --fixed_prompt")
        return [fixed] * n
    if mode == "bare":
        if not base:
            raise ValueError(
                "--prompt_mode bare 需要每个样本有 base prompt（--captions 或同名 .txt）；"
                "如果 LoRA 训练时所有视频共用一条 prompt，请改用 --prompt_mode fixed"
            )
        return [base] * n
    out = []
    for _ in range(n):
        t = rng.choice(MOTION_TEMPLATES)
        out.append(f"{base}, {t}" if base else t)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--videos", help="视频目录（递归），抽首帧")
    src.add_argument("--images", help="图像目录（递归），直接用作条件图")
    ap.add_argument("--out", default="data")
    ap.add_argument("--captions", default=None,
                    help='可选 jsonl: {"video"|"image": "路径", "caption": "..."}')
    ap.add_argument("--prompt_mode", choices=["motion", "bare", "fixed"], default="motion")
    ap.add_argument("--fixed_prompt", default=None, help="--prompt_mode fixed 时的统一 prompt")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--resize_mode", choices=["resize", "center_crop", "none"], default="resize",
                    help="resize 会拉伸变形；比例已一致时用 none")
    ap.add_argument("--per_item", type=int, default=1,
                    help="每个图像源配几个 prompt 变体（motion 模式下才需要 >1）")
    ap.add_argument("--max_items", type=int, default=0, help="0=全部")
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.prompt_mode in ("bare", "fixed") and args.per_item > 1:
        print(f"[提醒] --prompt_mode {args.prompt_mode} 下每个图像源的 prompt 相同，"
              f"--per_item {args.per_item} 只会产生重复样本，已按 1 处理。")
        args.per_item = 1

    rng = random.Random(args.seed)
    exts = VIDEO_EXT if args.videos else IMAGE_EXT
    root = args.videos or args.images
    paths: list[str] = []
    for ext in exts:
        paths += glob.glob(os.path.join(root, f"**/*.{ext}"), recursive=True)
        paths += glob.glob(os.path.join(root, f"**/*.{ext.upper()}"), recursive=True)
    paths = sorted(set(paths))
    if args.max_items:
        paths = paths[: args.max_items]
    if not paths:
        print(f"在 {root} 里没找到 {'视频' if args.videos else '图像'}")
        sys.exit(1)
    print(f"找到 {len(paths)} 个{'视频' if args.videos else '图像'}  "
          f"(prompt_mode={args.prompt_mode})")

    captions: dict[str, str] = {}
    if args.captions:
        with open(args.captions, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                d = json.loads(s)
                key = d.get("video") or d.get("image") or ""
                captions[os.path.basename(key)] = d.get("caption", "")
        print(f"读到 {len(captions)} 条 caption")

    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    records: list[dict] = []
    n_fail = n_nobase = 0

    for i, p in enumerate(paths):
        fr = read_first_frame(p) if args.videos else read_image(p)
        if fr is None:
            n_fail += 1
            continue
        name = f"{i:05d}.jpg"
        save_resized(fr, os.path.join(img_dir, name), args.height, args.width, args.resize_mode)

        base = captions.get(os.path.basename(p)) or sidecar_text(p)
        if not base and args.prompt_mode == "bare":
            n_nobase += 1
            continue
        try:
            prompts = build_prompts(base, args.prompt_mode, args.fixed_prompt,
                                    args.per_item, rng)
        except ValueError as e:
            print(f"\n错误: {e}")
            sys.exit(1)
        for pr in prompts:
            records.append({"image": f"images/{name}", "prompt": pr, "_src": os.path.basename(p)})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(paths)}")

    if n_nobase:
        print(f"[提醒] {n_nobase} 个样本没有 base prompt，已跳过（bare 模式需要）")
    if not records:
        print("\n没有成功处理任何样本。")
        if n_nobase:
            print(f"全部 {n_nobase} 个样本都缺 base prompt。--prompt_mode bare 需要每个样本有 prompt，来源：")
            print("  --captions captions.jsonl   （{\"image\": \"xxx.jpg\", \"caption\": \"...\"}）")
            print("  或图像旁的同名 .txt        （0001.jpg -> 0001.txt）")
            print("如果 LoRA 训练时所有视频共用一条 prompt，请改用：")
            print("  --prompt_mode fixed --fixed_prompt \"...\"")
        sys.exit(1)

    # 按**图像源**划分 train/val，避免同一张条件图同时出现在两边
    srcs = sorted({r["_src"] for r in records})
    rng.shuffle(srcs)
    n_val = 0
    if args.val_ratio > 0 and len(srcs) > 1:
        n_val = min(max(1, int(len(srcs) * args.val_ratio)), len(srcs) - 1)
    val_srcs = set(srcs[:n_val])

    for split, rows in (("train", [r for r in records if r["_src"] not in val_srcs]),
                        ("val", [r for r in records if r["_src"] in val_srcs])):
        path = os.path.join(args.out, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"image": r["image"], "prompt": r["prompt"]},
                                   ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} 条 -> {path}")

    print(f"\n条件图 {len({r['_src'] for r in records})} 张 -> {img_dir}  "
          f"({args.width}x{args.height}, {args.resize_mode})")
    if n_fail:
        print(f"读取失败 {n_fail} 个")
    if n_val == 0:
        if len(srcs) == 1:
            print("[警告] 只有 1 个图像源，无法划分验证集 —— 训练将跳过验证环节。")
            print("       至少准备 2 张条件图（建议 val_ratio=0.1 时 ≥10 张）。")
        else:
            print("[提醒] val_ratio=0，验证集为空 —— 训练将跳过验证环节。")
    print("\n注意：")
    print("  1. prompt 分布要匹配 LoRA 训练时的分布 —— RL 只在训练分布附近有效")
    print("  2. 样本数建议 200~500 条；太少 advantage 会过拟合到少数 prompt")
    print("  3. 抽查几张条件图，确认 resize 没有引入变形或裁掉主体")
    print("  4. 条件图分布若与 LoRA 训练时差异大（如用真实照片而 LoRA 训自合成数据），")
    print("     属于分布外输入 —— 先小规模跑，看奖励是否稳定")


if __name__ == "__main__":
    main()
