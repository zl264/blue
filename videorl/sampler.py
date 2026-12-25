"""少步 Euler 采样器（flow matching），支持 Wan2.2-TI2V-5B 的 I2V 条件注入。

I2V 的实现细节（对照 diffusers ``pipeline_wan_i2v.py`` 的 ``expand_timesteps`` 路径）
------------------------------------------------------------------------------
TI2V-5B **不用 CLIP image encoder**，而是：

1. 首帧图经 VAE 编码成 ``condition``，形状 ``(1, z, 1, lh, lw)``（只有 1 个 latent 帧）
2. ``first_frame_mask`` 形状 ``(1, 1, nf, lh, lw)``，**第 0 个 latent 帧为 0，其余为 1**
3. 模型输入 ``= (1 - mask) * condition + mask * latents``
   → 首帧位置永远是 condition（干净的），其余位置是待去噪的 latents
4. **timestep 是逐 token 的**：``(mask[0][0][:, ::2, ::2] * t).flatten()``，
   首帧 token 的 timestep 恒为 0，其余 token 才是当前 t

第 4 点是最容易漏掉的 —— 传标量 timestep 给 TI2V-5B 会得到完全错误的输出。
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .timesteps import StepSchedule


# --------------------------------------------------------------------------- #
# VAE / 模型形状
# --------------------------------------------------------------------------- #
def vae_compression(pipe) -> tuple[int, int]:
    """返回 (temporal, spatial) 压缩率。

    **Wan2.2-TI2V-5B 的 VAE 是 16×16×4（高压缩），和 Wan2.1 的 8×8×4 不同。**
    优先读 VAE config 的真实值，读不到再退回 pipeline 属性。
    """
    cfg = getattr(pipe.vae, "config", None)
    t = s = None
    for name in ("temporal_compression_ratio", "temperal_compression_ratio"):
        if cfg is not None and getattr(cfg, name, None):
            t = int(getattr(cfg, name))
            break
    for name in ("spatial_compression_ratio",):
        if cfg is not None and getattr(cfg, name, None):
            s = int(getattr(cfg, name))
            break
    if t is None:
        t = int(getattr(pipe, "vae_scale_factor_temporal", 4))
    if s is None:
        s = int(getattr(pipe, "vae_scale_factor_spatial", 16))
    return t, s


def patch_size_hw(pipe) -> tuple[int, int]:
    """patchify 的空间倍率（决定逐 token timestep 的下采样步长）。"""
    ps = getattr(pipe.transformer.config, "patch_size", (1, 2, 2))
    if isinstance(ps, (list, tuple)) and len(ps) == 3:
        return int(ps[1]), int(ps[2])
    return 2, 2


def latent_shape(pipe, batch: int, height: int, width: int, num_frames: int) -> tuple[int, ...]:
    """按 VAE 的真实压缩率推 latent 形状，不写死 5B 的 16x16x4。"""
    vt, vs = vae_compression(pipe)
    if height % vs or width % vs:
        raise ValueError(f"height/width 必须能被空间压缩率 {vs} 整除，收到 {height}x{width}")
    f_lat = (num_frames - 1) // vt + 1
    ch = int(pipe.transformer.config.in_channels)
    return (batch, ch, f_lat, height // vs, width // vs)


# --------------------------------------------------------------------------- #
# I2V 条件
# --------------------------------------------------------------------------- #
def _retrieve_latents(encoder_output):
    """取 VAE encode 的确定性 latent（对应 sample_mode='argmax'）。"""
    if hasattr(encoder_output, "latent_dist"):
        return encoder_output.latent_dist.mode()
    if hasattr(encoder_output, "latents"):
        return encoder_output.latents
    raise AttributeError("无法从 VAE encode 输出里取 latent")


@torch.no_grad()
def encode_first_frame(pipe, image, height: int, width: int, device: torch.device,
                       dtype: torch.dtype) -> torch.Tensor:
    """首帧图 -> condition latent ``(1, z, 1, lh, lw)``，已做 mean/std 归一化。"""
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    img = pipe.video_processor.preprocess(image, height=height, width=width).to(device, torch.float32)
    img = img.unsqueeze(2)                                    # (1, C, 1, H, W)
    cond = _retrieve_latents(pipe.vae.encode(img.to(pipe.vae.dtype))).to(device, torch.float32)

    mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1).to(device, torch.float32)
    std = (1.0 / torch.tensor(pipe.vae.config.latents_std)).view(1, -1, 1, 1, 1).to(device, torch.float32)
    cond = (cond - mean) * std
    return cond.to(dtype)


def make_first_frame_mask(pipe, num_frames: int, height: int, width: int,
                          device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """``(1, 1, nf, lh, lw)``，第 0 个 latent 帧为 0（=固定为首帧条件），其余为 1。"""
    vt, vs = vae_compression(pipe)
    nf = (num_frames - 1) // vt + 1
    mask = torch.ones(1, 1, nf, height // vs, width // vs, dtype=dtype, device=device)
    mask[:, :, 0] = 0
    return mask


def token_timestep(first_frame_mask: torch.Tensor, t: torch.Tensor, pipe,
                   batch: int) -> torch.Tensor:
    """逐 token timestep ``(batch, seq_len)``，首帧 token 恒为 0。

    复现 diffusers 的 ``(first_frame_mask[0][0][:, ::2, ::2] * t).flatten()``。
    """
    ph, pw = patch_size_hw(pipe)
    ts = (first_frame_mask[0][0][:, ::ph, ::pw] * t).flatten()
    return ts.unsqueeze(0).expand(batch, -1)


# --------------------------------------------------------------------------- #
# 采样
# --------------------------------------------------------------------------- #
@torch.no_grad()
def euler_sample(
    pipe,
    latents: torch.Tensor,
    prompt_embeds: torch.Tensor,
    sched: StepSchedule,
    guidance_scale: float = 1.0,
    negative_prompt_embeds: torch.Tensor | None = None,
    condition: torch.Tensor | None = None,
    first_frame_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """x_{i+1} = x_i + (sigma_{i+1} - sigma_i) * v(x_i, t_i)。

    传了 ``condition`` + ``first_frame_mask`` 就走 I2V，否则走 T2V。
    """
    transformer = pipe.transformer
    i2v = condition is not None and first_frame_mask is not None
    n = len(sched)
    b = latents.shape[0]

    for i in range(n):
        t = sched.timesteps[i]
        if i2v:
            model_in = (1.0 - first_frame_mask) * condition + first_frame_mask * latents
            timestep = token_timestep(first_frame_mask, t, pipe, b).to(latents.dtype)
        else:
            model_in = latents
            timestep = t.expand(b).to(latents.dtype)

        v = transformer(hidden_states=model_in, timestep=timestep,
                        encoder_hidden_states=prompt_embeds, return_dict=False)[0]
        if guidance_scale > 1.0:
            if negative_prompt_embeds is None:
                raise ValueError("guidance_scale > 1 时必须提供 negative_prompt_embeds")
            v_u = transformer(hidden_states=model_in, timestep=timestep,
                              encoder_hidden_states=negative_prompt_embeds, return_dict=False)[0]
            v = v_u + guidance_scale * (v - v_u)

        latents = latents + (sched.sigmas[i + 1] - sched.sigmas[i]) * v

    if i2v:
        # 首帧位置写回 condition，保证输出首帧严格等于条件图
        latents = (1.0 - first_frame_mask) * condition + first_frame_mask * latents
    return latents


@torch.no_grad()
def encode_prompts(pipe, prompts: list[str], cfg, device: torch.device):
    """返回 (prompt_embeds, negative_prompt_embeds or None)。"""
    gs = float(cfg.sampling.get("guidance_scale", 1.0))
    kwargs = dict(prompt=prompts, device=device, do_classifier_free_guidance=gs > 1.0)
    if gs > 1.0:
        kwargs["negative_prompt"] = [cfg.sampling.negative_prompt] * len(prompts)
    msl = cfg.sampling.get("max_sequence_length")
    if msl:
        kwargs["max_sequence_length"] = int(msl)
    pe, ne = pipe.encode_prompt(**kwargs)
    return pe, ne
