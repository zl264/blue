"""DiffusionNFT 训练主循环（I2V）。

一轮迭代（outer step）:

1. **采样**：用 ``old`` 适配器按 8 步跑 N 个视频（每个样本采 group_size 个）
2. **打分**：奖励函数逐个打分（I2V 会跳过首帧）
3. **算优势**：组内标准化（GRPO 式），得到每个样本的 advantage
4. **训练**：对每个样本在**推理时的那 8 个 timestep** 上加噪，
   student / old / reference 前向一次，算 NFT 损失（**只在非首帧位置**），梯度累积后更新
5. **同步**：把 student 拷到 old（按 ``old_sync_every``）

I2V 的关键点
------------
- 首帧 latent 是固定的 ``condition``，第 0 个 latent 帧恒等于它，不参与损失。
  损失只在 ``first_frame_mask == 1`` 的位置计算。
- timestep 是逐 token 的 ``(batch, seq_len)``，首帧 token 恒为 0。
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist

from .data import ImageConditionCache, PromptEmbeddingCache, Sample, SampleSampler, load_samples
from .models import (LoRAEMA, add_rl_adapters, load_pipeline, mark_trainable, save_lora,
                     sync_old_from_student)
from .nft import advantage_to_weight, nft_loss
from .rewards import build_reward
from .sampler import (encode_first_frame, encode_prompts, euler_sample, latent_shape,
                      make_first_frame_mask)
from .timesteps import build_schedule, training_timestep_indices
from .utils import (barrier, enable_tf32, init_distributed, is_main_process, mean_scalar,
                    save_video, set_seed, setup_logger, video_to_uint8)


# --------------------------------------------------------------------------- #
# 显存
# --------------------------------------------------------------------------- #
def vram_report(device: torch.device, logger, tag: str) -> None:
    if device.type != "cuda":
        return
    alloc = torch.cuda.memory_allocated(device) / 2**30
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    total = torch.cuda.get_device_properties(device).total_memory / 2**30
    logger.info(f"[{tag}] 显存 已分配={alloc:.2f}G 峰值={peak:.2f}G / 总={total:.1f}G")


# --------------------------------------------------------------------------- #
# 采样 + 打分
# --------------------------------------------------------------------------- #
@torch.no_grad()
def sample_group(pipe, sched, cfg, sample: Sample, caches, device, dtype,
                 group_size: int | None = None, seed: int | None = None):
    """用 old 适配器采 group_size 个视频。

    返回 dict: latents / prompt_embeds / neg_embeds / cond / mask。
    I2V 样本会带 cond + mask；T2V 样本两者为 None。
    """
    g = int(group_size if group_size is not None else cfg.rl.group_size)
    text_cache, img_cache = caches
    pe, ne = text_cache.get(sample.prompt, device, dtype)
    pe = pe.unsqueeze(0).expand(g, *pe.shape)
    ne = None if ne is None else ne.unsqueeze(0).expand(g, *ne.shape)

    shape = latent_shape(pipe, g, int(cfg.data.height), int(cfg.data.width), int(cfg.data.num_frames))
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) if seed is not None else int(torch.randint(0, 2**31 - 1, (1,)).item()))
    lat = torch.randn(shape, device=device, dtype=dtype, generator=gen)

    cond = mask = None
    if sample.is_i2v:
        cond = img_cache.get(sample.image, device, dtype).expand(g, -1, -1, -1, -1)
        mask = make_first_frame_mask(pipe, int(cfg.data.num_frames), int(cfg.data.height),
                                     int(cfg.data.width), device, dtype)

    pipe.transformer.set_adapter("old")
    out = euler_sample(pipe, lat, pe, sched,
                       guidance_scale=float(cfg.sampling.get("guidance_scale", 1.0)),
                       negative_prompt_embeds=ne, condition=cond, first_frame_mask=mask)
    return {"latents": out, "prompt_embeds": pe, "neg_embeds": ne, "cond": cond, "mask": mask}


@torch.no_grad()
def decode_to_video(pipe, latents, vae_dtype):
    """latents (1,z,f,h,w) -> 视频 (C,F,H,W) float[0,1]。"""
    vid = pipe.decode_latents(latents.to(vae_dtype))
    if vid.ndim != 5:
        raise ValueError(f"decode_latents 返回了意外形状 {tuple(vid.shape)}")
    if vid.shape[1] not in (1, 3):          # (B,F,C,H,W) -> (B,C,F,H,W)
        vid = vid.permute(0, 2, 1, 3, 4)
    return vid[0].clamp(0, 1).float()


def score_group(pipe, latents, prompt, reward_fn, vae_dtype):
    """逐个解码打分（省显存）。"""
    return [reward_fn(decode_to_video(pipe, latents[i: i + 1], vae_dtype), prompt)
            for i in range(latents.shape[0])]


def compute_advantages(rewards: list[float], mode: str, std_floor: float) -> np.ndarray:
    """组内标准化优势。"""
    r = np.asarray(rewards, dtype=np.float64)
    if mode == "none":
        return r
    mu = r.mean()
    if mode == "mean_only":
        return r - mu
    return (r - mu) / max(r.std(), std_floor)


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def main(cfg) -> None:
    rank, world_size, local_rank, device = init_distributed()
    out_dir = cfg.output.dir
    logger = setup_logger(rank, out_dir)
    set_seed(int(cfg.seed) + rank)
    enable_tf32()

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[cfg.model.get("dtype", "bfloat16")]
    vae_dtype = torch.float32 if cfg.model.get("vae_dtype", "float32") == "float32" else dtype

    if is_main_process():
        os.makedirs(out_dir, exist_ok=True)
        from .config import dump_config
        dump_config(cfg, os.path.join(out_dir, "config.resolved.yaml"))
        logger.info(f"输出目录: {out_dir}  world_size={world_size}")

    # ---------------- 模型 ----------------
    pipe = load_pipeline(cfg, device)
    pipe.vae.to(vae_dtype)
    add_rl_adapters(pipe.transformer, cfg)
    params = mark_trainable(pipe.transformer)
    if cfg.train.gradient_checkpointing:
        pipe.transformer.enable_gradient_checkpointing()
        logger.info("gradient checkpointing 已开启")
    pipe.text_encoder.eval()
    pipe.vae.eval()

    # ---------------- 调度 ----------------
    sched = build_schedule(pipe.scheduler, cfg, device)
    logger.info(sched.describe())
    t_indices = training_timestep_indices(cfg, len(sched))
    logger.info(f"[timesteps] 训练使用 {len(t_indices)}/{len(sched)} 个下标: {t_indices}")
    if cfg.sampling.get("flow_shift") == "auto" and not cfg.sampling.get("explicit_timesteps"):
        logger.warning("flow_shift=auto 且未给 explicit_timesteps：调度是按底模 scheduler 推的，"
                       "未必等于你 TDM 蒸馏时用的那个。请跑 scripts/check_setup.py 核对。")

    # ---------------- 数据 ----------------
    train_samples = load_samples(cfg.data.train_samples)
    val_samples = load_samples(cfg.data.val_samples)
    text_cache = PromptEmbeddingCache(cfg.data.embedding_cache, cfg)
    img_cache = ImageConditionCache(cfg.data.condition_cache, cfg)

    n_i2v = sum(1 for s in train_samples + val_samples if s.is_i2v)
    n_tot = len(train_samples) + len(val_samples)
    logger.info(f"样本: train={len(train_samples)} val={len(val_samples)}  其中 I2V {n_i2v}/{n_tot}")

    miss_p = text_cache.missing([s.prompt for s in train_samples + val_samples])
    miss_i = img_cache.missing([s.image for s in train_samples + val_samples if s.is_i2v])
    if miss_p or miss_i:
        raise RuntimeError(
            f"缓存不完整：{len(miss_p)} 个 prompt、{len(miss_i)} 张首帧图未预编码。\n"
            f"先跑: python scripts/precompute_inputs.py --config <cfg>"
        )

    # ---------------- 奖励 ----------------
    reward_fn = build_reward(cfg, device)
    logger.info("奖励: " + ", ".join(f"{s.name}×{s.weight}" for s in reward_fn.specs))

    sampler = SampleSampler(train_samples, rank, world_size, seed=int(cfg.seed))
    ema = LoRAEMA(params, decay=float(cfg.train.get("ema_decay", 0.99))) if cfg.train.get("use_ema", True) else None

    opt = torch.optim.AdamW(params, lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay))
    total_steps = int(cfg.train.max_steps)
    warmup = int(cfg.train.get("warmup_steps", 0))
    sched_lr = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if warmup and s < warmup else 1.0)

    if is_main_process():
        logger.info(f"可训练参数 {sum(p.numel() for p in params) / 1e6:.2f}M  lr={cfg.train.lr}  "
                    f"max_steps={total_steps}  group_size={cfg.rl.group_size}  "
                    f"samples/step={cfg.rl.samples_per_step}")
    vram_report(device, logger, "启动后")

    metrics_path = os.path.join(out_dir, "metrics.jsonl")

    # ================= 训练循环 =================
    for step in range(total_steps):
        t0 = time.time()
        pipe.transformer.set_adapter("old")
        pipe.transformer.eval()

        # ---- 1. 采样 + 打分 ----
        samples = sampler.sample(int(cfg.rl.samples_per_step))
        groups = []
        step_rewards: dict[str, list[float]] = {}

        for s in samples:
            grp = sample_group(pipe, sched, cfg, s, (text_cache, img_cache), device, dtype)
            res = score_group(pipe, grp["latents"], s.prompt, reward_fn, vae_dtype)
            total = [r["reward_total"] for r in res]
            grp["adv"] = torch.tensor(
                compute_advantages(total, cfg.rl.get("adv_mode", "std"),
                                   float(cfg.rl.get("adv_std_floor", 1e-3))),
                device=device, dtype=torch.float32)
            for k in res[0]:
                step_rewards.setdefault(k, []).extend([r[k] for r in res])
            groups.append(grp)

            if cfg.rl.get("keep_samples", False) and is_main_process() \
                    and step % int(cfg.rl.get("keep_every", 10)) == 0:
                vid = decode_to_video(pipe, grp["latents"][0:1], vae_dtype)
                tag = s.prompt[:40].replace(" ", "_").replace("/", "_")
                save_video(video_to_uint8(vid),
                           os.path.join(out_dir, "samples", f"step{step:05d}_{tag}.mp4"),
                           fps=int(cfg.data.fps))
                del vid

        # ---- 2. 梯度累积训练 ----
        pipe.transformer.set_adapter("student")
        pipe.transformer.train()
        params = mark_trainable(pipe.transformer)
        opt.zero_grad(set_to_none=True)

        n_micro = len(groups) * int(cfg.rl.group_size) * len(t_indices)
        loss_logs: dict[str, list[float]] = {}

        for grp in groups:
            lat, pe = grp["latents"], grp["prompt_embeds"]
            cond, mask = grp["cond"], grp["mask"]
            r_w = advantage_to_weight(grp["adv"], float(cfg.rl.adv_clip_max)).to(dtype)

            for ti in t_indices:
                t = sched.timesteps[ti]
                sigma = sched.sigmas[ti]
                s = sigma.to(lat.dtype)
                noise = torch.randn_like(lat)
                xt = (1.0 - s) * lat + s * noise

                if mask is None:
                    model_in = xt
                    ts = t.expand(lat.shape[0]).to(dtype)
                else:
                    # 首帧位置写回 condition（干净），与推理时一致
                    model_in = (1.0 - mask) * cond + mask * xt
                    from .sampler import token_timestep
                    ts = token_timestep(mask, t, pipe, lat.shape[0]).to(dtype)

                with torch.no_grad():
                    pipe.transformer.disable_adapters()      # reference = 融合后的原始模型
                    v_ref = pipe.transformer(hidden_states=model_in, timestep=ts,
                                             encoder_hidden_states=pe, return_dict=False)[0].detach()
                    pipe.transformer.set_adapter("old")
                    v_old = pipe.transformer(hidden_states=model_in, timestep=ts,
                                             encoder_hidden_states=pe, return_dict=False)[0].detach()
                    pipe.transformer.set_adapter("student")

                v_stu = pipe.transformer(hidden_states=model_in, timestep=ts,
                                         encoder_hidden_states=pe, return_dict=False)[0]

                loss, logs = nft_loss(v_stu, v_old, v_ref, lat, xt, sigma, r_w,
                                      float(cfg.rl.beta), float(cfg.rl.adv_clip_max),
                                      float(cfg.rl.kl_beta), valid_mask=mask)
                (loss / n_micro).backward()
                for k, v in logs.items():
                    loss_logs.setdefault(k, []).append(v)

        gn = float(torch.nn.utils.clip_grad_norm_(params, float(cfg.train.max_grad_norm)))
        opt.step()
        sched_lr.step()
        if ema is not None:
            ema.update()

        # ---- 3. 同步 old ----
        if (step + 1) % int(cfg.rl.get("old_sync_every", 1)) == 0:
            sync_old_from_student(pipe.transformer)

        # ---- 4. 日志 ----
        dt = time.time() - t0
        row: dict = {"step": step, "lr": sched_lr.get_last_lr()[0], "grad_norm": gn, "sec": dt}
        for k, v in step_rewards.items():
            row[f"rew_{k}"] = float(np.mean(v))
        for k, v in loss_logs.items():
            row[k] = float(np.mean(v))

        if is_main_process():
            logger.info(
                f"step {step:4d}/{total_steps} | rew {row.get('rew_reward_total', 0):.4f} "
                f"(geo {row.get('rew_geometry', 0):.3f} sharp {row.get('rew_sharpness', 0):.3f} "
                f"guard {row.get('rew_motion_guard', 0):.3f}) | loss {row.get('policy_loss', 0):.4f} "
                f"kl {row.get('kl', 0):.5f} | gn {gn:.2f} | {dt:.1f}s"
            )
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        # ---- 5. 验证 + 存档 ----
        if (step + 1) % int(cfg.train.val_every) == 0 or step == total_steps - 1:
            run_validation(pipe, sched, cfg, val_samples, (text_cache, img_cache), reward_fn,
                           device, dtype, vae_dtype, out_dir, step, logger, ema)
            vram_report(device, logger, f"step{step} 验证后")

        if is_main_process() and ((step + 1) % int(cfg.train.save_every) == 0 or step == total_steps - 1):
            sd = os.path.join(out_dir, "checkpoints", f"step{step + 1:05d}")
            how = save_lora(pipe.transformer, "student", sd)
            if ema is not None:
                torch.save(ema.state_dict(), os.path.join(sd, "ema.pt"))
            logger.info(f"已保存 LoRA -> {sd} ({how})")

        barrier()

    if is_main_process():
        logger.info("训练结束。")
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# --------------------------------------------------------------------------- #
# 验证
# --------------------------------------------------------------------------- #
@torch.no_grad()
def run_validation(pipe, sched, cfg, val_samples, caches, reward_fn, device, dtype, vae_dtype,
                   out_dir, step, logger, ema=None) -> dict:
    """固定种子验证（每步每个样本只采 1 个视频），可选 EMA 权重。"""
    pipe.transformer.set_adapter("old")
    pipe.transformer.eval()

    backup = None
    if ema is not None and cfg.train.get("val_use_ema", True):
        backup = ema.backup()
        ema.copy_to()

    n = int(cfg.train.val_num)
    agg: dict[str, list[float]] = {}
    for i, s in enumerate(val_samples[:n]):
        grp = sample_group(pipe, sched, cfg, s, caches, device, dtype, group_size=1,
                           seed=int(cfg.seed) + 1000 + i)   # 固定种子，跨步可比
        vid = decode_to_video(pipe, grp["latents"], vae_dtype)
        for k, v in reward_fn(vid, s.prompt).items():
            agg.setdefault(k, []).append(v)
        if is_main_process():
            save_video(video_to_uint8(vid),
                       os.path.join(out_dir, "val", f"step{step + 1:05d}_{i:02d}.mp4"),
                       fps=int(cfg.data.fps))
        del vid, grp

    if backup is not None:
        ema.restore(backup)

    out = {k: mean_scalar(float(np.mean(v)), device) for k, v in agg.items()}
    if is_main_process():
        logger.info(f"[验证 step{step + 1}] " + " ".join(f"{k}={v:.4f}" for k, v in out.items()))
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_args(argv: list[str] | None = None):
    import argparse

    ap = argparse.ArgumentParser(description="Wan2.2-5B 少步模型的 DiffusionNFT 后训练（I2V）")
    ap.add_argument("--config", required=True, help="YAML 配置文件路径")
    ap.add_argument("overrides", nargs="*", help="可选覆盖，如 train.lr=5e-6 rl.group_size=2")
    return ap.parse_args(argv)


if __name__ == "__main__":
    from .config import load_config

    args = _parse_args()
    main(load_config(args.config, args.overrides))
