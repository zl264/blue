"""纯 numpy/cv2 的奖励核心验证（不需要 torch）。

本机没有 torch，但几何奖励的算法逻辑与框架无关。这里把它剥出来单独验证，
确认「正确相机运动」确实比「几何崩坏」得分高。

    python tests/test_rewards_numpy.py
"""

from __future__ import annotations

import sys

import cv2
import numpy as np

H, W, F = 128, 224, 25


# ---------------- 从 videorl/rewards.py 抄出的核心逻辑（去 torch 化） ---------------- #
def to_gray_frames(video, long_side=None):
    """video: (F,H,W,3) float[0,1] -> list of (h,w) uint8 gray."""
    v = np.clip(video, 0, 1).astype(np.float32)
    f, h, w, _ = v.shape
    if long_side and max(h, w) > long_side:
        s = long_side / max(h, w)
        nh, nw = max(8, int(round(h * s / 8)) * 8), max(8, int(round(w * s / 8)) * 8)
        v = np.stack([cv2.resize(x, (nw, nh), interpolation=cv2.INTER_AREA) for x in v])
    g = (0.299 * v[..., 0] + 0.587 * v[..., 1] + 0.114 * v[..., 2]) * 255.0
    arr = np.round(g).astype(np.uint8)
    return [arr[i] for i in range(f)]


LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def track(a, b, max_corners=1500, min_matches=40, fb_thresh=1.0):
    pts = cv2.goodFeaturesToTrack(a, maxCorners=max_corners, qualityLevel=0.01, minDistance=7, blockSize=7)
    if pts is None or len(pts) < min_matches:
        return None
    nxt, st1, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **LK)
    if nxt is None:
        return None
    back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, **LK)
    if back is None:
        return None
    fb = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
    keep = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_thresh)
    if keep.sum() < min_matches:
        return None
    return pts.reshape(-1, 2)[keep], nxt.reshape(-1, 2)[keep]


def pair_error(pa, pb, ransac_px=1.0, clip_px=4.0):
    """返回 (得分, F误差, H误差, 内点率)。得分 = 误差分数 x 内点率。"""
    best, best_inl, f_err, h_err = np.inf, 0.0, np.inf, np.inf
    Fm, inl_f = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, ransac_px, 0.999)
    if Fm is not None and Fm.shape == (3, 3):
        xa = np.concatenate([pa, np.ones((len(pa), 1))], 1)
        xb = np.concatenate([pb, np.ones((len(pb), 1))], 1)
        Fx = xa @ Fm.T
        Ftx = xb @ Fm
        num = np.sum(xb * Fx, axis=1) ** 2
        den = Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Ftx[:, 0] ** 2 + Ftx[:, 1] ** 2
        f_err = float(np.sqrt(np.clip(num / np.maximum(den, 1e-12), 0, None)).mean())
        if f_err < best:
            best, best_inl = f_err, (float(np.mean(inl_f)) if inl_f is not None else 0.0)
    Hm, inl_h = cv2.findHomography(pa, pb, cv2.RANSAC, max(ransac_px * 3.0, 3.0))
    if Hm is not None and Hm.shape == (3, 3):
        xa = np.concatenate([pa, np.ones((len(pa), 1))], 1)
        proj = xa @ Hm.T
        proj = proj[:, :2] / np.maximum(proj[:, 2:3], 1e-9)
        h_err = float(np.linalg.norm(proj - pb, axis=1).mean())
        if h_err < best:
            best, best_inl = h_err, (float(np.mean(inl_h)) if inl_h is not None else 0.0)
    if not np.isfinite(best):
        return 0.0, clip_px, clip_px, 0.0
    return (1.0 - min(best, clip_px) / clip_px) * best_inl, f_err, h_err, best_inl


def robust_score(err, clip_px):
    err = np.atleast_1d(err)
    return float(1.0 - np.clip(err, 0, clip_px).mean() / clip_px)


def geometry_score(video, long_side=224, pair_gap=4, num_pairs=4, min_matches=30, clip_px=4.0):
    frames = to_gray_frames(video, long_side)
    n = len(frames)
    starts = np.linspace(0, n - 1 - pair_gap, num=min(num_pairs, n - pair_gap)).astype(int)
    scores, ferr, herr, inl, nm = [], [], [], [], []
    for s in starts:
        tr = track(frames[s], frames[s + pair_gap], min_matches=min_matches)
        if tr is None:
            scores.append(0.0)
            inl.append(0.0)
            nm.append(0.0)
            continue
        sc, fe, he, il = pair_error(tr[0], tr[1], clip_px=clip_px)
        scores.append(sc)
        ferr.append(fe)
        herr.append(he)
        inl.append(il)
        nm.append(float(len(tr[0])))
    return dict(geometry=float(np.mean(scores)), f_err=float(np.mean(ferr)) if ferr else 0.0,
                h_err=float(np.mean(herr)) if herr else 0.0, inlier=float(np.mean(inl)),
                matches=float(np.mean(nm)))


def cycle_score(video, long_side=224, pair_gap=2, num_pairs=4, clip_px=2.0):
    frames = to_gray_frames(video, long_side)
    n = len(frames)
    starts = np.linspace(0, n - 1 - pair_gap, num=min(num_pairs, n - pair_gap)).astype(int)
    errs = []
    for s in starts:
        a, b = frames[s], frames[s + pair_gap]
        ff = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 7, 1.5, 0)
        bw = cv2.calcOpticalFlowFarneback(b, a, None, 0.5, 4, 21, 3, 7, 1.5, 0)
        h, w = a.shape
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mx = (gx + ff[..., 0]).astype(np.float32)
        my = (gy + ff[..., 1]).astype(np.float32)
        bwd = cv2.remap(bw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        errs.append(float(np.clip(np.linalg.norm(bwd + ff, axis=-1), 0, clip_px).mean()))
    e = float(np.mean(errs))
    return dict(cycle=float(1.0 - e / clip_px), err_px=e)


def sharpness_score(video, ref_var=1700.0, width=1.5, num_frames=8):
    v = np.clip(video, 0, 1).astype(np.float32) * 255.0   # 0-255 尺度
    f = v.shape[0]
    idx = np.linspace(0, f - 1, num=min(num_frames, f)).astype(int)
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    var = float(np.mean([cv2.filter2D(v[i], -1, k).var() for i in idx]))
    return dict(sharpness=float(np.clip(np.log(max(var, 1e-6) / ref_var) / width, -1, 1) * 0.5 + 0.5),
                lap_var=var)


def median_disp(a, b, max_corners=1000, min_matches=20, fb_thresh=1.0):
    """稀疏 KLT 中位位移；跟踪失败回退到稠密光流。"""
    pts = cv2.goodFeaturesToTrack(a, maxCorners=max_corners, qualityLevel=0.01, minDistance=7, blockSize=7)
    if pts is not None and len(pts) >= min_matches:
        nxt, st1, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **LK)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, **LK)
        if nxt is not None and back is not None:
            fb = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
            keep = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_thresh)
            if keep.sum() >= min_matches:
                return float(np.median(np.linalg.norm((nxt - pts).reshape(-1, 2)[keep], axis=1)))
    ff = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 7, 1.5, 0)
    return float(np.median(np.linalg.norm(ff, axis=-1)))


def motion_score(video, long_side=224, target_px=6.0, num_pairs=4, pair_gap=1):
    frames = to_gray_frames(video, long_side)
    n = len(frames)
    starts = np.linspace(0, n - 1 - pair_gap, num=min(num_pairs, n - pair_gap)).astype(int)
    mags = [median_disp(frames[s], frames[s + pair_gap]) for s in starts]
    m = float(np.mean(mags))
    frac = m / max(target_px, 1e-6)
    return dict(motion_guard=float(np.clip(frac * frac, 0, 1)), flow_px=m)


# ---------------- 合成测试视频 ---------------- #
def tex(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")
    t = 0.5 + 0.25 * np.sin(xx * 37) * np.cos(yy * 23) + 0.2 * np.sin(xx * 91 + yy * 57)
    t += 0.12 * rng.random((H, W))
    return np.clip(t, 0, 1).astype(np.float32)


def to_rgb(frames):
    return np.repeat(frames[..., None], 3, axis=-1)


def shift(scene, dx, dy):
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(scene, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def v_pan(dx=3.0):
    s = tex()
    return to_rgb(np.stack([shift(s, i * dx, 0.0) for i in range(F)]))


def v_static():
    return to_rgb(np.repeat(tex()[None], F, 0))


def v_flicker(seed=1):
    return to_rgb(np.random.default_rng(seed).random((F, H, W)).astype(np.float32))


def v_warp_broken():
    s = tex()
    out = []
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    for i in range(F):
        base = shift(s, i * 3.0, 0.0)
        amp = np.float32(6.0 * np.sin(i * 0.7))
        mx = (xx + amp * np.sin(yy / 9.0)).astype(np.float32)
        my = (yy + amp * np.cos(xx / 11.0)).astype(np.float32)
        out.append(cv2.remap(base, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    return to_rgb(np.stack(out))


def v_rotation():
    s = tex()
    frames = []
    for i in range(F):
        m = cv2.getRotationMatrix2D((W / 2, H / 2), i * 0.25, 1.0 + 0.001 * i)
        frames.append(cv2.warpAffine(s, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    return to_rgb(np.stack(frames))


def v_dolly():
    """推镜头：有平移分量，只有对极几何成立（单应不成立）。"""
    s = tex()
    frames = []
    for i in range(F):
        z = 1.0 + 0.012 * i
        m = np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2]])
        frames.append(cv2.warpAffine(s, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    return to_rgb(np.stack(frames))


def v_pan_blur():
    s = tex()
    return to_rgb(np.stack([cv2.GaussianBlur(shift(s, i * 3.0, 0.0), (0, 0), 3.0) for i in range(F)]))


# ---------------- 测试 ---------------- #
def main():
    cv2.setNumThreads(4)
    fails = []

    def case(name, cond, detail=""):
        print(("PASS  " if cond else "FAIL  ") + name + ("  " + detail if detail else ""))
        if not cond:
            fails.append(name)

    print("=" * 74)
    print("几何一致性奖励（对应「补全合理性」）")
    print("=" * 74)
    g_pan = geometry_score(v_pan())
    g_rot = geometry_score(v_rotation())
    g_dol = geometry_score(v_dolly())
    g_bad = geometry_score(v_warp_broken())
    g_flk = geometry_score(v_flicker())
    g_stl = geometry_score(v_static())

    print(f"  {'样本':<16}{'geometry':>10}{'F误差':>9}{'H误差':>9}{'匹配点':>8}")
    for n, r in [("相机平移", g_pan), ("纯旋转", g_rot), ("推镜头", g_dol),
                 ("非刚性扭曲", g_bad), ("逐帧噪声", g_flk), ("完全静止", g_stl)]:
        print(f"  {n:<16}{r['geometry']:>10.3f}{r['f_err']:>9.2f}{r['h_err']:>9.2f}{r['matches']:>8.0f}")

    case("正确相机运动得分高", g_pan["geometry"] > 0.75, f"{g_pan['geometry']:.3f}")
    case("纯旋转不退化（单应分支生效）", g_rot["geometry"] > 0.6, f"{g_rot['geometry']:.3f}")
    case("推镜头不退化（对极分支生效）", g_dol["geometry"] > 0.6, f"{g_dol['geometry']:.3f}")
    case("几何崩坏被扣分", g_bad["geometry"] < g_pan["geometry"] - 0.1,
         f"{g_bad['geometry']:.3f} vs {g_pan['geometry']:.3f}")
    case("闪烁被扣分", g_flk["geometry"] < g_pan["geometry"] - 0.1,
         f"{g_flk['geometry']:.3f} vs {g_pan['geometry']:.3f}")
    # 噪声视频的匹配点数(56)其实高于阈值(30) —— KLT 在噪声上也能凑出点。
    # 真正把关的是内点率：0.515 的内点率把得分压到 0.23。
    case("垃圾跟踪不会变成高分", g_flk["geometry"] < 0.35,
         f"得分={g_flk['geometry']:.3f} 匹配点={g_flk['matches']:.0f} 内点率={g_flk['inlier']:.3f}")

    print()
    print("=" * 74)
    print("时序稳定性（循环一致性）")
    print("=" * 74)
    c_pan, c_flk = cycle_score(v_pan()), cycle_score(v_flicker())
    print(f"  平移 cycle={c_pan['cycle']:.3f} (err={c_pan['err_px']:.2f}px)   "
          f"噪声 cycle={c_flk['cycle']:.3f} (err={c_flk['err_px']:.2f}px)")
    case("循环一致性区分稳定与闪烁", c_pan["cycle"] > c_flk["cycle"] + 0.2)

    print()
    print("=" * 74)
    print("清晰度")
    print("=" * 74)
    s_ok, s_blur = sharpness_score(v_pan()), sharpness_score(v_pan_blur())
    print(f"  清晰={s_ok['sharpness']:.3f} (var={s_ok['lap_var']:.1f})   "
          f"模糊={s_blur['sharpness']:.3f} (var={s_blur['lap_var']:.1f})")
    case("清晰度区分清晰与模糊", s_ok["sharpness"] > s_blur["sharpness"] + 0.1)

    print()
    print("=" * 74)
    print("相机运动守卫（防刷分）")
    print("=" * 74)
    # target_px=3.0 对应 v_pan(3.0) 的真实位移，这样才有饱和区可比
    m_stl = motion_score(v_static(), target_px=3.0)
    m_nrm = motion_score(v_pan(3.0), target_px=3.0)
    m_big = motion_score(v_pan(9.0), target_px=3.0)
    m_half = motion_score(v_pan(1.5), target_px=3.0)
    print(f"  静止={m_stl['motion_guard']:.3f} (flow={m_stl['flow_px']:.2f}px)   "
          f"半速={m_half['motion_guard']:.3f} (flow={m_half['flow_px']:.2f}px)   "
          f"正常={m_nrm['motion_guard']:.3f} (flow={m_nrm['flow_px']:.2f}px)   "
          f"大幅={m_big['motion_guard']:.3f} (flow={m_big['flow_px']:.2f}px)")
    case("静止拿不到运动分", m_stl["motion_guard"] < 0.05)
    case("达标即满分", m_nrm["motion_guard"] > 0.95)
    case("守卫不奖励更大运动量", abs(m_big["motion_guard"] - m_nrm["motion_guard"]) < 0.05)
    case("减速一半被明显惩罚(二次斜率)", m_half["motion_guard"] < 0.35,
         f"半速={m_half['motion_guard']:.3f} (线性会是 0.500)")

    print()
    print("=" * 74)
    print("组合总分：静止刷分陷阱")
    print("=" * 74)
    W_GEO, W_CYC, W_SHP, W_MOT = 1.0, 0.3, 0.3, 0.5

    TARGET_PX = 3.0   # 与 v_pan(3.0) 的真实位移一致，才能测到饱和区

    def total(v):
        g = geometry_score(v)["geometry"]
        c = cycle_score(v)["cycle"]
        s = sharpness_score(v)["sharpness"]
        m = motion_score(v, target_px=TARGET_PX)["motion_guard"]
        return W_GEO * g + W_CYC * c + W_SHP * s + W_MOT * m, (g, c, s, m)

    t_pan, p_pan = total(v_pan(3.0))
    t_stl, p_stl = total(v_static())
    t_bad, p_bad = total(v_warp_broken())
    print(f"  {'样本':<12}{'geo':>8}{'cycle':>8}{'sharp':>8}{'guard':>8}{'总分':>9}")
    for n, (t, p) in [("相机平移", (t_pan, p_pan)), ("完全静止", (t_stl, p_stl)), ("几何崩坏", (t_bad, p_bad))]:
        print(f"  {n:<12}{p[0]:>8.3f}{p[1]:>8.3f}{p[2]:>8.3f}{p[3]:>8.3f}{t:>9.3f}")
    margin = (t_pan - t_stl) / t_pan * 100
    case("静止不是更优解（刷分陷阱已堵）", t_pan > t_stl, f"{t_pan:.3f} > {t_stl:.3f}")
    case("安全边际 >= 20%", margin >= 20.0, f"{margin:.1f}%")
    case("崩坏画面总分低于正常画面", t_bad < t_pan, f"{t_bad:.3f} < {t_pan:.3f}")

    print("\n" + "=" * 74)
    if fails:
        print(f"{len(fails)} 项失败: {', '.join(fails)}")
        sys.exit(1)
    print("全部通过 —— 奖励设计在合成数据上行为正确")


if __name__ == "__main__":
    main()
