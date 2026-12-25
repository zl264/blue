"""用 Qwen-VL 给条件图生成 prompt，复现你推理时的 caption 流程。

为什么必须这样做
----------------
RL 的条件分布必须和你实际推理时一致。如果你推理时用 Qwen 生成 prompt，
而 RL 训练用模板或手写 prompt，那么训练时模型见到的 prompt 分布和部署时不同 ——
RL 优化的方向可能对不上真实使用场景。**用同一个模型、同一套 system prompt、
同样的解码参数。**

用法::

    # 1) 预览 system prompt 效果（先看几条再全量跑）
    python scripts/caption_with_qwen.py --images /data/photos \\
        --model /data/models/Qwen2.5-VL-7B-Instruct --out caps.jsonl --limit 5

    # 2) 全量生成
    python scripts/caption_with_qwen.py --images /data/photos \\
        --model /data/models/Qwen2.5-VL-7B-Instruct --out caps.jsonl

    # 3) 接上数据准备（--prompt_mode bare：不再加运动描述，轨迹交给 LoRA）
    python scripts/prepare_i2v_data.py --images /data/photos --out data \\
        --captions caps.jsonl --prompt_mode bare

关键参数
--------
``--system_prompt`` 必须和你推理时用的**逐字一致**。默认给了一份 Wan 风格的，
但你的实际配置才是权威 —— 从推理代码里抄出来。

``--temperature 0.0`` 建议关掉采样：训练数据要可复现。

``--multi_frame``  如果推理时是「图 + 一段视频」给 Qwen，训练时也该给视频的抽帧；
                   纯图像推理就别开。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

IMAGE_EXT = ("jpg", "jpeg", "png", "webp", "bmp")

# 默认 system prompt —— **换成你推理时实际用的那份**
DEFAULT_SYSTEM = (
    "You are a prompt engineer for a video generation model. Given an image, write a "
    "single detailed English prompt describing the scene and the camera movement. "
    "Describe what the camera does (pan, tilt, dolly, orbit, crane, zoom) and keep "
    "the subject and scene static. Output only the prompt, no explanation, no quotes."
)


def collect(root: str, limit: int = 0) -> list[str]:
    out: list[str] = []
    for ext in IMAGE_EXT:
        out += glob.glob(os.path.join(root, f"**/*.{ext}"), recursive=True)
        out += glob.glob(os.path.join(root, f"**/*.{ext.upper()}"), recursive=True)
    out = sorted(set(out))
    return out[:limit] if limit else out


def load_done(path: str) -> dict[str, str]:
    """断点续跑：已生成的跳过。"""
    done: dict[str, str] = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    d = json.loads(s)
                    done[d.get("image", "")] = d.get("caption", "")
                except json.JSONDecodeError:
                    continue
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="条件图目录（递归）")
    ap.add_argument("--out", required=True, help="输出 jsonl（可被 prepare_i2v_data.py --captions 读取）")
    ap.add_argument("--model", required=True, help="Qwen-VL 模型路径（本地目录或 HF id）")
    ap.add_argument("--system_prompt", default=DEFAULT_SYSTEM,
                    help="**必须与你推理时用的逐字一致**")
    ap.add_argument("--system_prompt_file", default=None,
                    help="从文件读 system prompt（优先于 --system_prompt）")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = 贪婪解码，可复现；与推理时保持一致")
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 张（预览用）")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = ap.parse_args()

    system = args.system_prompt
    if args.system_prompt_file:
        with open(args.system_prompt_file, "r", encoding="utf-8") as f:
            system = f.read().strip()
    print(f"[caption] system prompt ({len(system)} 字符):\n  {system[:160]}{'...' if len(system) > 160 else ''}")

    paths = collect(args.images, args.limit)
    if not paths:
        print(f"在 {args.images} 里没找到图像")
        sys.exit(1)
    done = load_done(args.out)
    todo = [p for p in paths if os.path.basename(p) not in done]
    print(f"[caption] {len(paths)} 张图，已完成 {len(done)}，待处理 {len(todo)}")
    if not todo:
        print("[caption] 全部已完成，无需重跑")
        return

    import torch
    from PIL import Image
    from transformers import AutoProcessor

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]

    # Qwen2.5-VL 和 Qwen2-VL 的类名不同，按模型路径自动选
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as VLModel
        print("[caption] 使用 Qwen2.5-VL")
    except ImportError:
        try:
            from transformers import Qwen2VLForConditionalGeneration as VLModel
            print("[caption] 使用 Qwen2-VL")
        except ImportError:
            print("错误：transformers 版本太旧，没有 Qwen-VL 类。"
                  "请 pip install -U 'transformers>=4.45'")
            sys.exit(1)

    print(f"[caption] 加载 {args.model}")
    proc = AutoProcessor.from_pretrained(args.model)
    model = VLModel.from_pretrained(args.model, torch_dtype=dtype, device_map=args.device).eval()
    model.requires_grad_(False)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    n_ok = n_fail = 0
    with open(args.out, "a", encoding="utf-8") as fout:
        for i, p in enumerate(todo):
            try:
                img = Image.open(p).convert("RGB")
                messages = [
                    {"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ""}]},
                ]
                text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = proc(text=[text], images=[img], return_tensors="pt").to(model.device)
                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=args.temperature > 0,
                        temperature=args.temperature if args.temperature > 0 else None,
                        top_p=args.top_p if args.temperature > 0 else None,
                    )
                gen = out[0][inputs["input_ids"].shape[1]:]
                caption = proc.decode(gen, skip_special_tokens=True).strip()
                if not caption:
                    n_fail += 1
                    continue
                fout.write(json.dumps({"image": p, "caption": caption}, ensure_ascii=False) + "\n")
                fout.flush()
                n_ok += 1
                if (i + 1) % 20 == 0 or i < 3:
                    print(f"  [{i + 1}/{len(todo)}] {os.path.basename(p)} -> {caption[:90]}")
            except Exception as e:
                n_fail += 1
                print(f"  失败 {os.path.basename(p)}: {type(e).__name__}: {e}")

    print(f"\n[caption] 完成 {n_ok} 条，失败 {n_fail} 条 -> {args.out}")
    print("\n下一步：")
    print(f"  python scripts/prepare_i2v_data.py --images {args.images} --out data \\")
    print(f"      --captions {args.out} --prompt_mode bare")
    print("\n提醒：")
    print("  1. 抽查几条 caption，确认与推理时的风格、长度、运动描述一致")
    print("  2. 确认 caption 长度不超过 sampling.max_sequence_length 能覆盖的范围")
    print("  3. 训练/推理的 prompt 分布不一致，RL 优化的方向就会偏")


if __name__ == "__main__":
    main()
