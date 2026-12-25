"""I2V 条件注入与损失屏蔽的逻辑验证（纯 numpy/cv2，不需要 torch）。

验证三件事：
  1. first_frame_mask 的构造（第 0 latent 帧为 0，其余为 1）
  2. 逐 token timestep（首帧 token 恒为 0）
  3. 损失只对非首帧位置计算（首帧被屏蔽后不影响结果）

    python tests/test_i2v_logic.py
"""

from __future__ import annotations

import sys

import numpy as np

fails: list[str] = []


def case(name: str, cond: bool, detail: str = "") -> None:
    print(("PASS  " if cond else "FAIL  ") + name + ("  " + detail if detail else ""))
    if not cond:
        fails.append(name)


# --------------------------------------------------------------------------- #
# 1. first_frame_mask
# --------------------------------------------------------------------------- #
def make_first_frame_mask(num_frames: int, vt: int, vs: int, h: int, w: int) -> np.ndarray:
    nf = (num_frames - 1) // vt + 1
    mask = np.ones((1, 1, nf, h // vs, w // vs), dtype=np.float32)
    mask[:, :, 0] = 0
    return mask


def token_timestep(mask: np.ndarray, t: float, patch: int = 2) -> np.ndarray:
    """复现 (mask[0][0][:, ::patch, ::patch] * t).flatten()。"""
    return (mask[0][0][:, ::patch, ::patch] * t).flatten()


print("=" * 72)
print("1. first_frame_mask 与逐 token timestep")
print("=" * 72)

NF, H, W, VT, VS = 49, 480, 832, 4, 16
mask = make_first_frame_mask(NF, VT, VS, H, W)
nf_lat = (NF - 1) // VT + 1
print(f"  num_frames={NF} -> latent 帧 {nf_lat}；mask shape={mask.shape}")
case("mask 第 0 latent 帧为 0", float(mask[:, :, 0].mean()) == 0.0)
case("mask 其余帧为 1", float(mask[:, :, 1:].mean()) == 1.0)
case("latent 帧数正确", mask.shape[2] == nf_lat, f"{mask.shape[2]} == {nf_lat}")

# 条件注入：model_in = (1-mask)*cond + mask*latents
cond = np.full((1, 16, 1, H // VS, W // VS), 7.0, dtype=np.float32)
lat = np.full((1, 16, nf_lat, H // VS, W // VS), -3.0, dtype=np.float32)
model_in = (1.0 - mask) * cond + mask * lat
print(f"  model_in 首帧={model_in[0,0,0,0,0]:.1f} (应为 7.0)  其余={model_in[0,0,1,0,0]:.1f} (应为 -3.0)")
case("首帧位置 = condition", float(model_in[0, 0, 0, 0, 0]) == 7.0)
case("非首帧位置 = 待去噪 latents", float(model_in[0, 0, 1, 0, 0]) == -3.0)

# 采样结束写回
out = (1.0 - mask) * cond + mask * lat
case("采样后首帧严格等于条件", float(np.abs(out[:, :, 0] - cond[:, :, 0]).max()) == 0.0)

# 逐 token timestep
t = 875.0
ts = token_timestep(mask, t, patch=2)
n_tok = nf_lat * (H // VS // 2) * (W // VS // 2)
print(f"  token timestep: shape={ts.shape}  期望长度={n_tok}")
print(f"  首帧 token = {ts[0]:.1f}  其余 token = {ts[n_tok // nf_lat]:.1f}  (t={t})")
case("token 数正确", ts.shape[0] == n_tok, f"{ts.shape[0]} == {n_tok}")
case("首帧 token 的 timestep 恒为 0", float(ts[0]) == 0.0)
case("非首帧 token 的 timestep = t", float(ts[n_tok // nf_lat]) == t)
n_zero = int((ts == 0).sum())
case("零 timestep 的 token 数 = 首帧 token 数", n_zero == (H // VS // 2) * (W // VS // 2),
     f"{n_zero} == {(H // VS // 2) * (W // VS // 2)}")

# --------------------------------------------------------------------------- #
# 2. 损失屏蔽
# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("2. 损失只对非首帧位置计算")
print("=" * 72)


def masked_mean(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """按 (1,1,F,H,W) 的 w 对 (B,...) 做加权平均，返回 (B,)。

    镜像 videorl/nft.py 的实现：w 先广播到 x 的形状，再对非首维求和。
    分母必须包含通道维 —— 只按 w 自身形状求和会少乘通道数（差 C 倍）。
    """
    dims = tuple(range(1, x.ndim))
    w_exp = np.broadcast_to(w, x.shape)
    return (x * w_exp).sum(axis=dims) / np.maximum(w_exp.sum(axis=dims), 1.0)


B = 2
x0 = np.random.default_rng(0).standard_normal((B, 16, nf_lat, H // VS, W // VS)).astype(np.float32)
x0[:, :, 0] = 999.0          # 首帧放一个极端值 —— 正确屏蔽时它不该影响损失
w_full = np.ones_like(mask)
w_masked = mask

# 无屏蔽：首帧的 999 会拉爆均值
m_none = float(np.mean((x0 ** 2).mean(axis=(1, 2, 3, 4))))
m_masked = float(np.mean(masked_mean(x0 ** 2, w_masked)))
m_expected = float(np.mean((x0[:, :, 1:] ** 2).mean(axis=(1, 2, 3, 4))))
print(f"  不屏蔽: {m_none:12.2f}   屏蔽首帧: {m_masked:10.4f}   只看非首帧: {m_expected:10.4f}")
case("屏蔽后损失不受首帧极端值影响", abs(m_masked - m_expected) < 1e-2,
     f"{m_masked:.4f} vs {m_expected:.4f}")
case("不屏蔽会被首帧污染", m_none > 100 * m_expected, f"{m_none:.1f} >> {m_expected:.4f}")

# 权重分母
denom = float(np.broadcast_to(w_masked, x0.shape).sum(axis=(1, 2, 3, 4))[0])
case("权重分母 = 非首帧元素数（含通道维）",
     denom == float(nf_lat - 1) * 16 * (H // VS) * (W // VS),
     f"{denom:.0f}")

# 广播形状回归：分母必须是 (B,) 而不是 (B,1,1)
num = (x0 ** 2 * np.broadcast_to(w_masked, x0.shape)).sum(axis=(1, 2, 3, 4))
case("损失形状为 (B,) 而非 (B,B)", num.shape == (B,), f"{num.shape}")

# --------------------------------------------------------------------------- #
# 3. 奖励跳过首帧
# --------------------------------------------------------------------------- #
print()
print("=" * 72)
print("3. 奖励跳过首帧（给定图不参与评估）")
print("=" * 72)
import cv2

sys.path.insert(0, "tests")
from test_rewards_numpy import (F, H as TH, W as TW, geometry_score, sharpness_score,
                                shift, tex, to_rgb)

cv2.setNumThreads(4)
s = tex()
frames = np.stack([shift(s, i * 3.0, 0.0) for i in range(F)])
vid = to_rgb(frames)

# 人为破坏首帧（模拟「给定图是干净的，模型生成的部分才是评分对象」）
vid_bad_first = vid.copy()
vid_bad_first[0] = np.random.default_rng(1).random((TH, TW, 3)).astype(np.float32)

# 跳过首帧：两者得分应几乎一致
g_skip, g_skip_bad = geometry_score(vid[1:]), geometry_score(vid_bad_first[1:])
s_skip, s_skip_bad = sharpness_score(vid[1:]), sharpness_score(vid_bad_first[1:])
print(f"  跳过首帧  geometry: 干净={g_skip['geometry']:.4f}  首帧被破坏={g_skip_bad['geometry']:.4f}")
print(f"  跳过首帧  sharpness: 干净={s_skip['sharpness']:.4f}  首帧被破坏={s_skip_bad['sharpness']:.4f}")
case("跳过首帧后，破坏首帧不影响几何得分",
     abs(g_skip["geometry"] - g_skip_bad["geometry"]) < 1e-6)
case("跳过首帧后，破坏首帧不影响清晰度得分",
     abs(s_skip["sharpness"] - s_skip_bad["sharpness"]) < 1e-6)

# 不跳过：首帧会污染得分
g_full, g_full_bad = geometry_score(vid), geometry_score(vid_bad_first)
print(f"  不跳过    geometry: 干净={g_full['geometry']:.4f}  首帧被破坏={g_full_bad['geometry']:.4f}")
case("不跳过时首帧会污染得分（说明跳过是必要的）",
     abs(g_full["geometry"] - g_full_bad["geometry"]) > 0.01)

print()
print("=" * 72)
if fails:
    print(f"{len(fails)} 项失败: {', '.join(fails)}")
    sys.exit(1)
print("全部通过 —— I2V 条件注入与损失屏蔽逻辑正确")
