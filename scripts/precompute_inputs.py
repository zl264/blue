"""预编码文本 embedding 和首帧条件 latent。

训练时不用再放 umT5（约省 11GB/卡），也不用重复 VAE 编码首帧。

    python scripts/precompute_inputs.py --config configs/wan22_5b_nft.yaml
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from videorl.config import load_config
from videorl.data import ImageConditionCache, PromptEmbeddingCache, load_samples
from videorl.models import DTYPES
from videorl.sampler import encode_first_frame, encode_prompts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = DTYPES[cfg.model.get("dtype", "bfloat16")]

    samples = load_samples(cfg.data.train_samples) + load_samples(cfg.data.val_samples)
    # prompt 去重（同一条 prompt 可能配多张首帧图）
    prompts = list(dict.fromkeys(s.prompt for s in samples))
    images = list(dict.fromkeys(s.image for s in samples if s.is_i2v))
    print(f"[precompute] {len(samples)} 个样本 -> {len(prompts)} 个不同 prompt，{len(images)} 张首帧图")

    text_cache = PromptEmbeddingCache(cfg.data.embedding_cache, cfg)
    img_cache = ImageConditionCache(cfg.data.condition_cache, cfg)
    todo_p = prompts if args.overwrite else text_cache.missing(prompts)
    todo_i = images if args.overwrite else img_cache.missing(images)
    print(f"[precompute] 待编码: {len(todo_p)} prompt, {len(todo_i)} 图")

    if not todo_p and not todo_i:
        print("[precompute] 缓存已完整，无需重跑")
        return

    from diffusers import WanImageToVideoPipeline

    print(f"[precompute] 加载底模 {cfg.model.base_model}")
    pipe = WanImageToVideoPipeline.from_pretrained(cfg.model.base_model, torch_dtype=dtype)
    pipe.transformer.to("cpu")           # 腾显存，编码阶段用不到
    pipe.set_progress_bar_config(disable=True)

    # ---- 文本 ----
    if todo_p:
        pipe.text_encoder.to(device)
        for i in range(0, len(todo_p), args.batch_size):
            batch = todo_p[i: i + args.batch_size]
            with torch.no_grad():
                pe, ne = encode_prompts(pipe, batch, cfg, device)
            for j, p in enumerate(batch):
                text_cache.put(p, pe[j], None if ne is None else ne[j])
            if (i // args.batch_size) % 10 == 0:
                print(f"  text {min(i + args.batch_size, len(todo_p))}/{len(todo_p)}")
        pipe.text_encoder.to("cpu")
        torch.cuda.empty_cache()

    # ---- 首帧 ----
    if todo_i:
        pipe.vae.to(device)
        h, w = int(cfg.data.height), int(cfg.data.width)
        for i, img in enumerate(todo_i):
            with torch.no_grad():
                cond = encode_first_frame(pipe, img, h, w, device, dtype)
            img_cache.put(img, cond)
            if (i + 1) % 20 == 0:
                print(f"  image {i + 1}/{len(todo_i)}  cond={tuple(cond.shape)}")
        pipe.vae.to("cpu")

    print(f"[precompute] 完成\n  text -> {cfg.data.embedding_cache}\n  cond -> {cfg.data.condition_cache}")


if __name__ == "__main__":
    main()
