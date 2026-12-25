"""模型加载：Wan2.2-TI2V-5B + 你的两个 LoRA（融合进底模）+ RL 用的可训练 LoRA 适配器。

设计要点
--------
1. **你的两个 LoRA 融合进底模**（scene LoRA + TDM 少步 LoRA）。融合后它们成为模型的一部分，
   永远不变。这样 RL 的 reference（KL 锚点）就是「底模 + 两个 LoRA」本身，语义正确且省显存。
2. **RL 只训一个新 LoRA**，分成三个命名适配器共享同一份底模权重：
   - ``student``：可训练，策略本身
   - ``old``    ：冻结，采样时用的策略副本（定期从 student 同步）
   - reference  ：不建适配器，用 ``disable_adapters()`` 表示（即融合后的原始模型）
   三个副本只差几十 MB 的 LoRA 权重，5B 底模只存一份。
3. 目标模块用正则从模型里**实扫**出来，不写死模块名，这样换 diffusers 版本或你魔改过结构也能用。
"""

from __future__ import annotations

import os
import re
from typing import Iterable

import torch
import torch.nn as nn

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def load_pipeline(cfg, device: torch.device):
    """加载 Wan2.2-TI2V-5B（I2V pipeline），并把 scene / TDM 两个 LoRA 融合进 transformer。

    TI2V-5B 的 I2V 走 ``expand_timesteps``（首帧 latent 注入 + 逐 token timestep），
    所以用 ``WanImageToVideoPipeline`` 而不是 ``WanPipeline``。
    """
    from diffusers import WanImageToVideoPipeline

    dtype = DTYPES[cfg.model.get("dtype", "bfloat16")]
    path = cfg.model.base_model
    print(f"[model] 加载底模 {path} (dtype={dtype})")
    pipe = WanImageToVideoPipeline.from_pretrained(path, torch_dtype=dtype)

    # ---- 融合你的两个 LoRA ----
    names: list[str] = []
    scales: list[float] = []
    for key, adapter in (("scene_lora", "scene"), ("tdm_lora", "tdm")):
        p = cfg.model.get(key)
        if not p:
            print(f"[model] 未配置 {key}，跳过")
            continue
        weight_name = None
        if os.path.isfile(p):
            weight_name, p = os.path.basename(p), os.path.dirname(p)
        print(f"[model] 加载 LoRA {adapter}: {os.path.join(p, weight_name or '')}")
        pipe.load_lora_weights(p, weight_name=weight_name, adapter_name=adapter)
        names.append(adapter)
        scales.append(float(cfg.model.get(f"{key}_scale", 1.0)))

    if names:
        pipe.set_adapters(names, scales)
        pipe.fuse_lora()
        pipe.unload_lora_weights()
        print(f"[model] 已融合 {len(names)} 个 LoRA 进底模（scale={scales}）")
    else:
        print("[model] 警告：没有融合任何 LoRA，RL 将在原始底模上进行")

    if cfg.model.get("vae_tiling", True):
        pipe.vae.enable_tiling()
        print("[model] VAE tiling 已开启（省显存）")

    pipe.set_progress_bar_config(disable=True)
    pipe.to(device)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.transformer.requires_grad_(False)
    pipe.vae.eval()
    pipe.text_encoder.eval()
    return pipe


# --------------------------------------------------------------------------- #
# RL LoRA 适配器
# --------------------------------------------------------------------------- #
def find_target_modules(transformer: nn.Module, pattern: str) -> list[str]:
    """按正则扫出要挂 LoRA 的 nn.Linear 的全名。"""
    rx = re.compile(pattern)
    targets = [n for n, m in transformer.named_modules() if isinstance(m, nn.Linear) and rx.search(n)]
    if not targets:
        linears = [n for n, m in transformer.named_modules() if isinstance(m, nn.Linear)]
        raise RuntimeError(
            f"没有 Linear 匹配到正则 {pattern!r}。\n"
            f"模型里的 Linear（前 40 个）:\n  " + "\n  ".join(linears[:40])
        )
    return targets


def add_rl_adapters(transformer: nn.Module, cfg) -> list[str]:
    """给 transformer 挂 student / old 两个命名 LoRA 适配器。返回目标模块名。"""
    from peft import LoraConfig

    targets = find_target_modules(transformer, cfg.lora.target_regex)
    print(f"[lora] 目标模块 {len(targets)} 个，示例: {targets[:3]}")

    lcfg = LoraConfig(
        r=int(cfg.lora.rank),
        lora_alpha=int(cfg.lora.alpha),
        lora_dropout=float(cfg.lora.get("dropout", 0.0)),
        init_lora_weights="gaussian",  # B=0 -> 初始为恒等，old/reference/student 起点一致
        target_modules=targets,
    )
    for name in ("student", "old"):
        transformer.add_adapter(lcfg, adapter_name=name)

    transformer.set_adapter("student")
    transformer.enable_adapters()
    n_params = sum(p.numel() for n, p in transformer.named_parameters() if "student" in n)
    print(f"[lora] student 可训练参数 {n_params / 1e6:.2f}M")
    return targets


def student_params(transformer: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in transformer.named_parameters() if ".student." in n or n.endswith(".student")]


def mark_trainable(transformer: nn.Module) -> list[nn.Parameter]:
    """强制只有 student 适配器 requires_grad=True（PEFT 切适配器时会改这个，要显式复位）。"""
    ps = student_params(transformer)
    for n, p in transformer.named_parameters():
        p.requires_grad_(".student." in n or n.endswith(".student"))
    return ps


def sync_old_from_student(transformer: nn.Module) -> None:
    """把 student 的 LoRA 权重硬拷贝到 old。"""
    old = {n: p for n, p in transformer.named_parameters() if ".old." in n or n.endswith(".old")}
    stu = {n: p for n, p in transformer.named_parameters() if ".student." in n or n.endswith(".student")}
    if len(old) != len(stu):
        raise RuntimeError(f"student/old 参数量不一致: {len(stu)} vs {len(old)}")
    with torch.no_grad():
        for (on, op), (sn, sp) in zip(sorted(old.items()), sorted(stu.items())):
            if on.replace(".old.", ".student.") != sn:
                raise RuntimeError(f"student/old 名称对不上: {sn} vs {on}")
            op.copy_(sp)


def save_lora(transformer: nn.Module, adapter_name: str, save_dir: str) -> str:
    """保存单个适配器为 diffusers 布局（pytorch_lora_weights.safetensors）。"""
    os.makedirs(save_dir, exist_ok=True)
    if hasattr(transformer, "save_lora_adapter"):
        transformer.save_lora_adapter(save_dir, adapter_name=adapter_name)
        return "diffusers"

    # 回退：手动剥掉 PEFT 前缀
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file

    sd = get_peft_model_state_dict(transformer, adapter_name=adapter_name)
    sd = {k.replace("base_model.model.", "transformer."): v.detach().cpu().float().contiguous()
          for k, v in sd.items()}
    save_file(sd, os.path.join(save_dir, "pytorch_lora_weights.safetensors"))
    return "peft-raw"


class LoRAEMA:
    """student LoRA 参数的 EMA，验证和最终导出用。"""

    def __init__(self, params: Iterable[nn.Parameter], decay: float = 0.99):
        self.decay = decay
        self.shadow = [p.detach().float().clone() for p in params]
        self._params = list(params)

    @torch.no_grad()
    def update(self) -> None:
        for s, p in zip(self.shadow, self._params):
            s.mul_(self.decay).add_(p.detach().float(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, params: Iterable[nn.Parameter] | None = None) -> None:
        for s, p in zip(self.shadow, params or self._params):
            p.copy_(s.to(p.dtype))

    @torch.no_grad()
    def backup(self) -> list[torch.Tensor]:
        return [p.detach().clone() for p in self._params]

    @torch.no_grad()
    def restore(self, backup: list[torch.Tensor]) -> None:
        for b, p in zip(backup, self._params):
            p.copy_(b)

    def state_dict(self) -> list[torch.Tensor]:
        return [s.cpu() for s in self.shadow]
