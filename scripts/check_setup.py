"""首次运行自检：在花几小时训练之前，把所有「装上才会发现」的问题一次查完。

用法::

    python scripts/check_setup.py --config configs/wan22_5b_nft.yaml

检查项：
  1. 依赖版本
  2. 底模 / LoRA 路径、LoRA 键名与底模是否对得上
  3. LoRA 目标正则能匹配到多少层（打不出来就说明正则错了）
  4. 8 步 timestep 调度（打出来和你的蒸馏脚本对一遍）
  5. latent 形状与显存估算
  6. 奖励函数跑通
  7. 一次完整的「采样 -> 打分 -> 反传」dry run
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from videorl.config import load_config

OK, WARN, BAD = "  [OK]  ", "  [警告]", "  [失败]"
_issues: list[str] = []


def check(cond: bool, msg: str, fatal: bool = True) -> bool:
    print((OK if cond else (BAD if fatal else WARN)) + " " + msg)
    if not cond:
        _issues.append(("致命" if fatal else "警告") + f": {msg}")
    return cond


# --------------------------------------------------------------------------- #
def check_env() -> None:
    print("\n=== 1. 依赖 ===")
    import importlib.metadata as md

    for pkg, want in [("torch", "2.5"), ("diffusers", "0.32"), ("peft", "0.13"),
                      ("transformers", "4.44"), ("opencv-python", "4.8"), ("imageio", "2.34")]:
        try:
            v = md.version(pkg)
            check(True, f"{pkg}=={v}（建议 >= {want}）", fatal=False)
        except Exception:
            check(False, f"{pkg} 未安装", fatal=False)

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  [GPU{i}] {p.name}  {p.total_memory / 2**30:.1f}GB")
        check(torch.cuda.device_count() >= 1, "CUDA 可用")
    else:
        check(False, "CUDA 不可用 —— 训练跑不了")


def check_paths(cfg) -> None:
    print("\n=== 2. 路径与 LoRA 键名 ===")
    check(os.path.exists(cfg.model.base_model), f"底模: {cfg.model.base_model}")
    for key in ("train_samples", "val_samples"):
        p = cfg.data.get(key)
        if not check(bool(p) and os.path.exists(p), f"{key}: {p}"):
            continue
        from videorl.data import load_samples
        try:
            rows = load_samples(p)
            n_i2v = sum(1 for r in rows if r.is_i2v)
            check(True, f"  {len(rows)} 条样本，其中 I2V {n_i2v} 条")
            if n_i2v == 0:
                check(False, "  没有任何 I2V 样本（所有样本都缺 image 字段）", fatal=False)
            if len(rows) < 50:
                check(False, f"  只有 {len(rows)} 条样本，建议 200~500 条", fatal=False)
        except Exception as e:
            check(False, f"  样本文件有问题: {e}")
    for key in ("scene_lora", "tdm_lora"):
        p = cfg.model.get(key)
        if not p:
            check(False, f"{key} 未配置", fatal=False)
            continue
        check(os.path.exists(p), f"{key}: {p}")

    # LoRA 键名和底模对不上是最常见的搬运后报错
    for key in ("scene_lora", "tdm_lora"):
        p = cfg.model.get(key)
        if not p or not os.path.exists(p):
            continue
        f = p if os.path.isfile(p) else None
        if f is None:
            cands = [x for x in os.listdir(p) if x.endswith(".safetensors")]
            if not cands:
                check(False, f"{key} 目录里没有 .safetensors: {p}", fatal=False)
                continue
            f = os.path.join(p, cands[0])
        try:
            from safetensors import safe_open

            with safe_open(f, framework="pt") as fh:
                keys = list(fh.keys())
            print(f"  {key}: {os.path.basename(f)}  {len(keys)} 个张量")
            print(f"    示例键: {keys[0]}")
            low = [k.lower() for k in keys]
            if not any("lora" in k for k in low):
                check(False, f"{key} 里没看到 lora 字样的键，可能不是 LoRA 权重", fatal=False)
            else:
                check(True, f"{key} 看起来是 LoRA 权重")
        except Exception as e:
            check(False, f"读取 {key} 失败: {e}", fatal=False)


def check_model(cfg, device) -> None:
    print("\n=== 3. 模型加载 + LoRA 目标模块 ===")
    from videorl.models import add_rl_adapters, load_pipeline

    pipe = load_pipeline(cfg, device)
    tr = pipe.transformer
    n_lin = sum(1 for _, m in tr.named_modules() if isinstance(m, torch.nn.Linear))
    print(f"  transformer: {type(tr).__name__}  Linear 层 {n_lin} 个")
    print(f"  in_channels={tr.config.in_channels}  "
          f"expand_timesteps={getattr(pipe.config, 'expand_timesteps', '?')}")
    check(getattr(pipe.config, "expand_timesteps", False) is True,
          "expand_timesteps=True（TI2V-5B 的 I2V 路径；否则首帧条件注入方式不同）")
    img_dim = getattr(tr.config, "image_dim", None)
    check(img_dim is None, f"image_dim={img_dim}（TI2V-5B 应为 None，不走 CLIP image encoder）",
          fatal=False)

    try:
        targets = add_rl_adapters(tr, cfg)
        check(True, f"LoRA 正则匹配到 {len(targets)} 个模块")
        if len(targets) < 8:
            check(False, f"只匹配到 {len(targets)} 个模块，太少了 —— 检查 lora.target_regex", fatal=False)
    except RuntimeError as e:
        check(False, str(e))
        return None

    print("  前 12 个 Linear 全名（用来调 target_regex）:")
    shown = 0
    for n, m in tr.named_modules():
        if isinstance(m, torch.nn.Linear):
            print(f"    {n}")
            shown += 1
            if shown >= 12:
                break
    return pipe


def check_schedule(cfg, pipe, device) -> None:
    print("\n=== 4. 8 步 timestep 调度 ===")
    from videorl.timesteps import build_schedule, training_timestep_indices

    try:
        sched = build_schedule(pipe.scheduler, cfg, device)
        print(sched.describe())
        print(f"           sigmas    = [{', '.join(f'{float(s):.4f}' for s in sched.sigmas)}]")
        check(len(sched) == int(cfg.sampling.num_inference_steps),
              f"步数 {len(sched)} == 配置 {cfg.sampling.num_inference_steps}")
        mono = bool(torch.all(sched.timesteps[:-1] > sched.timesteps[1:]))
        check(mono, "timestep 严格递减")
        idx = training_timestep_indices(cfg, len(sched))
        check(True, f"训练将使用 {len(idx)} 个 timestep 下标: {idx}")

        if not cfg.sampling.get("explicit_timesteps"):
            print("  [提醒] 现在用的是推导出来的调度。请把它和 TDM 蒸馏时用的 timestep 对一遍；"
                  "不一致就填 explicit_timesteps。")
    except Exception as e:
        check(False, f"调度构建失败: {e}")


def check_shape_and_memory(cfg, pipe, device) -> None:
    print("\n=== 5. latent 形状与显存 ===")
    from videorl.sampler import latent_shape, vae_compression

    g = int(cfg.rl.group_size)
    vt, vs = vae_compression(pipe)
    shape = latent_shape(pipe, g, int(cfg.data.height), int(cfg.data.width), int(cfg.data.num_frames))
    n = 1
    for s in shape:
        n *= s
    print(f"  VAE 压缩率: temporal={vt} spatial={vs}"
          f"{'  ← Wan2.2-5B 应为 4/16' if (vt, vs) == (4, 16) else '  ← 注意：不是 5B 预期的 4/16'}")
    print(f"  latent shape = {shape}  ({n / 1e6:.2f}M 元素)")
    f_lat = (int(cfg.data.num_frames) - 1) // vt + 1
    print(f"  num_frames={cfg.data.num_frames} -> latent 帧 {f_lat}  (temporal 压缩 {vt})")
    print(f"  每步采样 {g} 个视频 × {cfg.rl.samples_per_step} 样本 = {g * cfg.rl.samples_per_step} 个/卡")

    n_train_tok = int(cfg.rl.group_size) * f_lat * (int(cfg.data.height) // vs) * (int(cfg.data.width) // vs)
    print(f"  单次前向 token 数约 {n_train_tok / 1e3:.1f}K")
    if device.type == "cuda":
        tot = torch.cuda.get_device_properties(device).total_memory / 2**30
        if tot < 40 and int(cfg.data.num_frames) > 33:
            print(f"  [提醒] 单卡 {tot:.0f}GB，num_frames={cfg.data.num_frames} 可能吃紧，"
                  f"建议降到 33。")


def check_rewards(cfg, device) -> None:
    print("\n=== 6. 奖励函数 ===")
    from videorl.rewards import build_reward

    try:
        rf = build_reward(cfg, device)
        check(True, "奖励构建成功: " + ", ".join(f"{s.name}×{s.weight}" for s in rf.specs))
    except Exception as e:
        check(False, f"奖励构建失败: {e}")
        return

    # 合成三段视频，确认奖励有区分度
    import numpy as np

    f, h, w = 25, 160, 288
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    cases = {}
    # (a) 平移的纹理：模拟相机横移
    tex = (np.sin(xx * 60) * np.cos(yy * 40) * 0.4 + 0.5).astype(np.float32)
    pan = np.stack([np.roll(tex, s * 3, axis=1) for s in range(f)])
    cases["相机平移(合成)"] = np.repeat(pan[:, None], 3, 1)
    # (b) 静止
    cases["完全静止"] = np.repeat(np.repeat(tex[None, None], f, 0), 3, 1)
    # (c) 随机噪声：逐帧独立 = 最差时序一致性
    rng = np.random.default_rng(0)
    cases["逐帧噪声"] = np.repeat(rng.random((f, 1, h, w)).astype(np.float32), 3, 1)
    # (d) 模糊的平移：清晰度应该低
    import cv2

    blur = np.stack([cv2.GaussianBlur(p, (0, 0), 4) for p in pan])
    cases["相机平移+模糊"] = np.repeat(blur[:, None], 3, 1)

    prompt = "a person standing in a room, camera pans right"
    print(f"  {'样本':<18} " + "  ".join(f"{n:>11}" for n in rf.names) + "    total")
    for name, arr in cases.items():
        vid = torch.from_numpy(arr).permute(1, 0, 2, 3).to(device)
        r = rf(vid, prompt)
        cells = "  ".join(f"{r.get(n, float('nan')):>11.3f}" for n in rf.names)
        print(f"  {name:<18} {cells}  {r['reward_total']:>7.3f}")

    print("  预期：平移 > 静止/噪声；模糊的 sharpness 更低；静止的 motion_guard ≈ 0")


def check_dry_run(cfg, pipe, device) -> None:
    print("\n=== 7. Dry run（采样 -> 打分 -> 反传，含 I2V 条件）===")
    from videorl.models import mark_trainable, sync_old_from_student
    from videorl.nft import advantage_to_weight, nft_loss
    from videorl.rewards import build_reward
    from videorl.sampler import (euler_sample, latent_shape, make_first_frame_mask,
                                 token_timestep, vae_compression)
    from videorl.timesteps import build_schedule

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[cfg.model.get("dtype", "bfloat16")]
    try:
        sched = build_schedule(pipe.scheduler, cfg, device)
        rf = build_reward(cfg, device)
        tr = pipe.transformer
        params = mark_trainable(tr)
        opt = torch.optim.AdamW(params, lr=1e-6)

        g = 2
        shape = latent_shape(pipe, g, int(cfg.data.height), int(cfg.data.width), int(cfg.data.num_frames))
        lat = torch.randn(shape, device=device, dtype=dtype)

        # 用随机 embedding 代替真实 prompt（只验证通路，不验证效果）
        pe = torch.randn(g, 512, int(tr.config.text_dim), device=device, dtype=dtype)
        # I2V 条件：随机首帧 latent + mask
        vt, vs = vae_compression(pipe)
        cond = torch.randn(g, shape[1], 1, shape[3], shape[4], device=device, dtype=dtype)
        mask = make_first_frame_mask(pipe, int(cfg.data.num_frames), int(cfg.data.height),
                                     int(cfg.data.width), device, dtype)
        print(f"  I2V mask shape={tuple(mask.shape)}  第0帧均值={float(mask[:,:,0].mean()):.1f} "
              f"其余帧均值={float(mask[:,:,1:].mean()):.1f}（应为 0.0 / 1.0）")
        check(float(mask[:, :, 0].mean()) == 0.0 and float(mask[:, :, 1:].mean()) == 1.0,
              "first_frame_mask 首帧为 0、其余为 1")

        ts0 = token_timestep(mask, sched.timesteps[0], pipe, g)
        print(f"  逐 token timestep shape={tuple(ts0.shape)}  "
              f"首帧 token={float(ts0[0,0]):.1f}  最小={float(ts0.min()):.1f}  最大={float(ts0.max()):.1f}")
        check(float(ts0[0, 0]) == 0.0, "首帧 token 的 timestep 恒为 0")
        check(ts0.shape[1] == mask.shape[2] * (mask.shape[3] // 2) * (mask.shape[4] // 2),
              "token 数 = latent 网格按 patch_size 下采样", fatal=False)

        tr.set_adapter("old")
        with torch.no_grad():
            out = euler_sample(pipe, lat, pe, sched, guidance_scale=1.0,
                               condition=cond, first_frame_mask=mask)
        check(torch.isfinite(out).all().item(), "采样输出有限（无 NaN/Inf）")
        first_ok = torch.allclose(out[:, :, 0], cond[:, :, 0], atol=1e-3)
        check(first_ok.item(), "输出首帧严格等于条件 latent")

        vid = pipe.decode_latents(out[:1].float())
        vid = vid[0] if vid.shape[1] in (1, 3) else vid.permute(0, 2, 1, 3, 4)[0]
        r = rf(vid.clamp(0, 1).float(), "dry run")
        check(True, f"打分通路正常: " + ", ".join(f"{k}={v:.3f}" for k, v in r.items()))

        tr.set_adapter("student")
        tr.train()
        if cfg.train.gradient_checkpointing:
            tr.enable_gradient_checkpointing()
        adv = torch.tensor([-1.0, 1.0], device=device)
        r_w = advantage_to_weight(adv, float(cfg.rl.adv_clip_max)).to(dtype)
        t = sched.timesteps[0]
        sigma = sched.sigmas[0]
        noise = torch.randn_like(out)
        xt = (1.0 - sigma.to(dtype)) * out + sigma.to(dtype) * noise

        # 与训练时一致：首帧写回 condition + 逐 token timestep
        model_in = (1.0 - mask) * cond + mask * xt
        ts = token_timestep(mask, t, pipe, g).to(dtype)

        with torch.no_grad():
            tr.disable_adapters()
            v_ref = tr(hidden_states=model_in, timestep=ts,
                       encoder_hidden_states=pe, return_dict=False)[0].detach()
            tr.set_adapter("old")
            v_old = tr(hidden_states=model_in, timestep=ts,
                       encoder_hidden_states=pe, return_dict=False)[0].detach()
            tr.set_adapter("student")
        v_stu = tr(hidden_states=model_in, timestep=ts,
                   encoder_hidden_states=pe, return_dict=False)[0]

        check(torch.allclose(v_stu, v_old, atol=1e-4).item(),
              "student 初始 == old（LoRA 零初始化生效，训练起点无偏移）")
        check(torch.allclose(v_ref, v_old, atol=1e-4).item(),
              "reference 初始 == old（KL 起点为 0）")

        loss, logs = nft_loss(v_stu, v_old, v_ref, out, xt, sigma, r_w,
                              float(cfg.rl.beta), float(cfg.rl.adv_clip_max),
                              float(cfg.rl.kl_beta), valid_mask=mask)
        check(torch.isfinite(loss).item(), "损失有限")
        loss.backward()
        gs = [p.grad for p in params if p.grad is not None]
        check(len(gs) > 0, f"梯度已回传到 {len(gs)}/{len(params)} 个参数")
        check(all(torch.isfinite(x).all().item() for x in gs), "梯度有限")
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step()
        sync_old_from_student(tr)
        check(True, f"优化器步进 + old 同步正常  (grad_norm={gn:.3f})")
        check(True, f"损失项: " + ", ".join(f"{k}={v:.4f}" for k, v in logs.items()))

        if device.type == "cuda":
            print(f"  dry run 峰值显存 {torch.cuda.max_memory_allocated(device) / 2**30:.2f}GB")
    except Exception as e:
        check(False, f"dry run 异常: {e}")
        traceback.print_exc()


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--skip_model", action="store_true", help="只查环境和路径，不加载模型")
    ap.add_argument("--skip_dry_run", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    print("=" * 70)
    print("Video-RL 首次运行自检")
    print("=" * 70)

    check_env()
    check_paths(cfg)
    if args.skip_model:
        print("\n（跳过模型加载）")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pipe = check_model(cfg, device)
        if pipe is not None:
            check_schedule(cfg, pipe, device)
            check_shape_and_memory(cfg, pipe, device)
            check_rewards(cfg, device)
            if not args.skip_dry_run:
                check_dry_run(cfg, pipe, device)

    print("\n" + "=" * 70)
    if _issues:
        fatal = [i for i in _issues if i.startswith("致命")]
        print(f"发现 {len(_issues)} 个问题（致命 {len(fatal)} 个）:")
        for i in _issues:
            print("  - " + i)
        sys.exit(1 if fatal else 0)
    print("全部通过，可以开始训练。")


if __name__ == "__main__":
    main()
