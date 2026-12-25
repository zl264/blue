"""DiffusionNFT 损失。

移植自 NVlabs/DiffusionNFT 的 ``scripts/train_nft_sd3.py`` 与 FastVideo 的
``fastvideo/train/methods/rl/diffusion_nft.py``，改成只依赖「干净样本 + 奖励」的形式。

约定（flow matching）：x_t = (1 - t) * x_0 + t * noise，模型预测速度 v = noise - x_0，
所以 x_0 = x_t - t * v。

核心：用优势值 r∈[0,1] 在「隐式正样本」和「隐式负样本」之间加权，两者都由
student 和 old 的预测外推得到 —— 不需要额外训一个负模型，也不需要 log-prob。
"""

from __future__ import annotations

import torch


def advantage_to_weight(adv: torch.Tensor, adv_clip_max: float) -> torch.Tensor:
    """优势 -> [0,1] 的混合权重 r。"""
    a = torch.clamp(adv, -adv_clip_max, adv_clip_max)
    return torch.clamp(a / adv_clip_max / 2.0 + 0.5, 0.0, 1.0)


def nft_loss(
    v_student: torch.Tensor,
    v_old: torch.Tensor,
    v_ref: torch.Tensor,
    x0: torch.Tensor,
    xt: torch.Tensor,
    sigma: torch.Tensor,
    r: torch.Tensor,
    beta: float,
    adv_clip_max: float,
    kl_beta: float,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """返回 (标量损失, 监控项)。

    v_*: (B, C, F, H, W) 速度预测；sigma: 标量或 (B,)；r: (B,) 混合权重。

    ``valid_mask``: (1,1,F,H,W)，1=计入损失，0=忽略。I2V 时首帧位置传 0 ——
    那里恒等于给定的 condition，不是模型生成的内容，计入损失会稀释信号。
    """
    dims = tuple(range(1, x0.ndim))
    s = sigma.view(-1, *([1] * (x0.ndim - 1))).to(x0.dtype)

    v_old = v_old.detach()
    pos_v = beta * v_student + (1.0 - beta) * v_old
    neg_v = (1.0 + beta) * v_old - beta * v_student

    x0_pos = xt - s * pos_v
    x0_neg = xt - s * neg_v

    if valid_mask is None:
        w = None
        w_denom = None                       # (B,)
        w_denom_kd = None                    # (B,1,1,1,1) 广播用
    else:
        w = valid_mask.to(x0.dtype).expand_as(x0)
        # 注意：flat 版 (B,) 用于除损失；keepdim 版用于广播权重因子。
        # 混用会导致 (B,)/(B,1,1) 广播成 (B,B)。
        w_denom = w.sum(dim=dims).clamp_min(1.0)
        w_denom_kd = w_denom.view(-1, *([1] * (x0.ndim - 1)))

    with torch.no_grad():
        d_pos = (x0_pos.double() - x0.double()).abs()
        d_neg = (x0_neg.double() - x0.double()).abs()
        if w is None:
            w_pos = d_pos.mean(dim=dims, keepdim=True).clamp_min(1e-5)
            w_neg = d_neg.mean(dim=dims, keepdim=True).clamp_min(1e-5)
        else:
            wd = w.double()
            w_pos = ((d_pos * wd).sum(dim=dims, keepdim=True) / w_denom_kd.double()).clamp_min(1e-5)
            w_neg = ((d_neg * wd).sum(dim=dims, keepdim=True) / w_denom_kd.double()).clamp_min(1e-5)
    w_pos = w_pos.to(x0.dtype)
    w_neg = w_neg.to(x0.dtype)

    sq_pos = (x0_pos - x0) ** 2 / w_pos
    sq_neg = (x0_neg - x0) ** 2 / w_neg
    if w is None:
        pos_loss = sq_pos.mean(dim=dims)
        neg_loss = sq_neg.mean(dim=dims)
    else:
        pos_loss = (sq_pos * w).sum(dim=dims) / w_denom
        neg_loss = (sq_neg * w).sum(dim=dims) / w_denom

    policy = (r * pos_loss / beta + (1.0 - r) * neg_loss / beta) * adv_clip_max
    policy_loss = policy.mean()

    kl_sq = (v_student - v_ref.detach()) ** 2
    if w is None:
        kl = kl_sq.mean(dim=dims).mean()
    else:
        kl = ((kl_sq * w).sum(dim=dims) / w_denom).mean()
    loss = policy_loss + kl_beta * kl

    return loss, {
        "policy_loss": float(policy_loss.detach()),
        "kl": float(kl.detach()),
        "pos_loss": float(pos_loss.mean().detach()),
        "neg_loss": float(neg_loss.mean().detach()),
        "r_mean": float(r.mean().detach()),
    }
