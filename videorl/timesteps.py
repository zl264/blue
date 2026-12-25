"""少步 timestep 调度。

**这里是最容易出错的地方。** 你的 8 步模型只在推理时的那 8 个 timestep 上有定义；
RL 训练时加噪必须落在同一批 timestep 上，否则 old/reference 的预测是垃圾值，训练直接崩。

调度来源（按优先级）：
1. ``sampling.explicit_timesteps`` —— 你从蒸馏脚本里抄出来的确切 timestep 列表（最稳）
2. ``sampling.flow_shift`` + ``sampling.num_inference_steps`` —— 用 scheduler 重新算
3. ``flow_shift: auto`` —— 直接用底模 scheduler 自带的 shift
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class StepSchedule:
    timesteps: torch.Tensor  # (S,)   模型输入的 timestep（0~1000）
    sigmas: torch.Tensor     # (S+1,) 噪声水平，最后一个是 0
    source: str

    def __len__(self) -> int:
        return int(self.timesteps.shape[0])

    @property
    def device(self) -> torch.device:
        return self.timesteps.device

    def describe(self) -> str:
        ts = ", ".join(f"{float(t):.1f}" for t in self.timesteps)
        return f"[timesteps] {len(self)} 步, 来源={self.source}\n           timesteps = [{ts}]"


def build_schedule(scheduler, cfg, device: torch.device) -> StepSchedule:
    n_steps = int(cfg.sampling.num_inference_steps)
    explicit = cfg.sampling.get("explicit_timesteps")

    if explicit:
        t = torch.tensor([float(x) for x in explicit], device=device, dtype=torch.float32)
        if len(t) != n_steps:
            raise ValueError(
                f"explicit_timesteps 有 {len(t)} 个，但 num_inference_steps={n_steps}，对不上"
            )
        # scheduler 里 timesteps = sigma * num_train_timesteps，所以 sigma 直接由 t 反推
        ntt = float(scheduler.config.num_train_timesteps)
        sig = torch.cat([t / ntt, torch.zeros(1, device=device, dtype=torch.float32)])
        return StepSchedule(t, sig, source="explicit_timesteps")

    shift = cfg.sampling.get("flow_shift", "auto")
    if shift in (None, "auto"):
        sched = scheduler
        src = f"底模 scheduler (shift={getattr(scheduler.config, 'shift', '?')})"
    else:
        from diffusers import FlowMatchEulerDiscreteScheduler

        sched = FlowMatchEulerDiscreteScheduler.from_config(scheduler.config, shift=float(shift))
        src = f"flow_shift={float(shift)}"

    if getattr(sched.config, "use_dynamic_shifting", False):
        raise RuntimeError(
            "底模 scheduler 开了 use_dynamic_shifting，需要额外提供 mu；"
            "请改用 explicit_timesteps 或指定 flow_shift。"
        )

    sched.set_timesteps(n_steps, device=device)
    return StepSchedule(
        sched.timesteps.to(device).float(),
        sched.sigmas.to(device).float(),
        source=src,
    )


def training_timestep_indices(cfg, n_steps: int) -> list[int]:
    """训练时允许使用的 timestep 下标。默认全用；可用 rl.timestep_indices 收窄。"""
    idx = cfg.rl.get("timestep_indices")
    if not idx:
        return list(range(n_steps))
    idx = [int(i) for i in idx]
    bad = [i for i in idx if not (0 <= i < n_steps)]
    if bad:
        raise ValueError(f"rl.timestep_indices 越界: {bad}（共 {n_steps} 步）")
    return idx
