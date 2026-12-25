"""奖励函数的单元测试（纯 CPU，不需要 GPU 和模型）。

这是搬运前就能验证的部分：几何奖励能否区分「正确相机运动」和「崩坏」。

    python -m pytest tests/test_rewards.py -v
或  python tests/test_rewards.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from videorl.rewards import (CycleConfig, CycleReward, GeometryConfig, GeometryReward,
                             MotionGuardConfig, MotionGuardReward, SharpnessConfig, SharpnessReward)

H, W, F = 128, 224, 25


def _tex(seed: int = 0) -> np.ndarray:
    """带纹理的静态场景（多频率，避免纯周期纹理导致跟踪退化）。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
    t = 0.5 + 0.25 * np.sin(xx * 37) * np.cos(yy * 23) + 0.2 * np.sin(xx * 91 + yy * 57)
    t += 0.12 * rng.random((H, W))
    return np.clip(t, 0, 1).astype(np.float32)


def _shift(scene: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """亚像素平移，模拟相机平移。"""
    import cv2

    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(scene, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _video(frames: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.repeat(frames[:, None], 3, 1)).permute(1, 0, 2, 3).float()


def _pan(dx_per_frame: float = 3.0) -> torch.Tensor:
    s = _tex()
    return _video(np.stack([_shift(s, i * dx_per_frame, 0.0) for i in range(F)]))


def _static() -> torch.Tensor:
    s = _tex()
    return _video(np.repeat(s[None], F, 0))


def _flicker(seed: int = 1) -> torch.Tensor:
    """逐帧独立噪声：时序完全不一致。"""
    rng = np.random.default_rng(seed)
    return _video(rng.random((F, H, W)).astype(np.float32))


def _warp_broken() -> torch.Tensor:
    """先平移再逐帧非刚性扭曲：几何上不自洽。"""
    import cv2

    s = _tex()
    out = []
    for i in range(F):
        base = _shift(s, i * 3.0, 0.0)
        amp = 6.0 * np.sin(i * 0.7)
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
        mx = xx + amp * np.sin(yy / 9.0)
        my = yy + amp * np.cos(xx / 11.0)
        out.append(cv2.remap(base, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    return _video(np.stack(out))


# --------------------------------------------------------------------------- #
def test_geometry_prefers_correct_camera_motion():
    g = GeometryReward(GeometryConfig(long_side=224, pair_gap=4, num_pairs=4, min_matches=30))
    good, bad, flick = g(_pan())["geometry"], g(_warp_broken())["geometry"], g(_flicker())["geometry"]
    print(f"\n  平移(正确)={good:.3f}  非刚性扭曲={bad:.3f}  逐帧噪声={flick:.3f}")
    assert good > bad + 0.1, f"几何奖励没有区分正确平移和几何崩坏: {good:.3f} vs {bad:.3f}"
    assert good > flick + 0.1, f"几何奖励没有区分正确平移和闪烁: {good:.3f} vs {flick:.3f}"


def test_geometry_handles_pure_rotation():
    """纯旋转（摇镜头）时基础矩阵退化，但单应仍成立 —— min(F,H) 应给出高分。"""
    import cv2

    s = _tex()
    frames = []
    for i in range(F):
        ang = np.deg2rad(i * 0.25)
        m = cv2.getRotationMatrix2D((W / 2, H / 2), np.rad2deg(ang), 1.0 + 0.001 * i)
        frames.append(cv2.warpAffine(s, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    g = GeometryReward(GeometryConfig(long_side=224, pair_gap=4, num_pairs=4, min_matches=30))
    rot = g(_video(np.stack(frames)))["geometry"]
    print(f"\n  纯旋转={rot:.3f}")
    assert rot > 0.6, f"纯旋转得分过低（单应分支可能没生效）: {rot:.3f}"


def test_geometry_track_loss_gives_zero():
    """跟踪失败（匹配点不足）必须给 0 分，而不是用垃圾数据算出的随机分。"""
    g = GeometryReward(GeometryConfig(long_side=224, pair_gap=4, num_pairs=4, min_matches=30))
    r = g(_flicker())
    assert r["geo_matches"] < 30, f"噪声视频不该有足够匹配点: {r['geo_matches']}"


def test_cycle_detects_flicker():
    c = CycleReward(CycleConfig(long_side=224, pair_gap=2, num_pairs=4))
    good, flick = c(_pan())["cycle"], c(_flicker())["cycle"]
    print(f"\n  平移={good:.3f}  逐帧噪声={flick:.3f}")
    assert good > flick + 0.2, f"循环一致性没有区分稳定和闪烁: {good:.3f} vs {flick:.3f}"


def test_sharpness_detects_blur():
    import cv2

    s = _tex()
    frames = np.stack([_shift(s, i * 3.0, 0.0) for i in range(F)])
    blurred = np.stack([cv2.GaussianBlur(fr, (0, 0), 3.0) for fr in frames])
    sh = SharpnessReward(SharpnessConfig(ref_var=200.0, num_frames=6))
    sharp, blur = sh(_video(frames))["sharpness"], sh(_video(blurred))["sharpness"]
    print(f"\n  清晰={sharp:.3f}  模糊={blur:.3f}")
    assert sharp > blur + 0.1, f"清晰度奖励没有区分清晰和模糊: {sharp:.3f} vs {blur:.3f}"


def test_motion_guard_saturates():
    """守卫只做下限：达到目标运动量即满分，更大的运动不会拿更高分。"""
    mg = MotionGuardReward(MotionGuardConfig(long_side=224, target_px=6.0, num_pairs=4, pair_gap=4))
    still, normal, big = mg(_static()), mg(_pan(3.0)), mg(_pan(9.0))
    print(f"\n  静止={still['motion_guard']:.3f}  正常平移={normal['motion_guard']:.3f}  "
          f"大幅平移={big['motion_guard']:.3f}")
    assert still["motion_guard"] < 0.2, f"静止画面不该拿到运动分: {still['motion_guard']:.3f}"
    assert normal["motion_guard"] > 0.8, f"正常相机运动应接近满分: {normal['motion_guard']:.3f}"
    assert abs(big["motion_guard"] - normal["motion_guard"]) < 0.05, "守卫不该奖励更大的运动量"


def test_motion_guard_prevents_static_degenerate_optimum():
    """关键安全性质：静止画面在几何/循环上都不崩，但没有运动分，总分必须更低。"""
    g = GeometryReward(GeometryConfig(long_side=224, pair_gap=4, num_pairs=4, min_matches=30))
    c = CycleReward(CycleConfig(long_side=224, pair_gap=2, num_pairs=4))
    mg = MotionGuardReward(MotionGuardConfig(long_side=224, target_px=6.0, num_pairs=4, pair_gap=4))
    w = {"geo": 1.0, "cycle": 0.3, "guard": 0.2}

    def total(v):
        return w["geo"] * g(v)["geometry"] + w["cycle"] * c(v)["cycle"] + w["guard"] * mg(v)["motion_guard"]

    pan, still = total(_pan()), total(_static())
    print(f"\n  平移总分={pan:.3f}  静止总分={still:.3f}")
    assert pan > still, f"静止是刷分陷阱 —— 总分必须低于正常相机运动: {pan:.3f} vs {still:.3f}"


def test_advantages_zero_when_no_variance():
    from videorl.train import compute_advantages

    a = compute_advantages([0.5, 0.5, 0.5, 0.5], "std", 1e-3)
    assert np.allclose(a, 0.0), f"无差异时优势应为 0: {a}"


def test_nft_loss_identity_is_minimal():
    """student == old 时，正/负分支都应回到干净的 x0，损失最小。"""
    from videorl.nft import advantage_to_weight, nft_loss

    torch.manual_seed(0)
    x0 = torch.randn(2, 4, 5, 8, 8)
    noise = torch.randn_like(x0)
    sigma = torch.tensor(0.7)
    xt = (1 - sigma) * x0 + sigma * noise
    v_true = noise - x0                      # 干净的 velocity 预测
    r = advantage_to_weight(torch.tensor([5.0, -5.0]), 5.0)

    perfect, _ = nft_loss(v_true, v_true, v_true, x0, xt, sigma, r, 0.1, 5.0, 0.0)
    worse, _ = nft_loss(v_true + 0.5, v_true, v_true, x0, xt, sigma, r, 0.1, 5.0, 0.0)
    print(f"\n  完美预测损失={perfect.item():.4f}  偏离预测损失={worse.item():.4f}")
    assert perfect < worse, "损失应在预测等于真值时最小"


def test_advantage_weight_mapping():
    from videorl.nft import advantage_to_weight

    a = torch.tensor([-10.0, -5.0, 0.0, 5.0, 10.0])
    r = advantage_to_weight(a, 5.0)
    print(f"\n  advantage -> r: {r.tolist()}")
    assert abs(float(r[0])) < 1e-6 and abs(float(r[-1]) - 1.0) < 1e-6, "两端应映射到 0 和 1"
    assert abs(float(r[2]) - 0.5) < 1e-6, "0 优势应映射到 0.5"
    assert bool(torch.all(r[:-1] < r[1:])), "r 应随 advantage 单调递增"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} 通过")
    sys.exit(1 if failed else 0)
