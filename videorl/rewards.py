"""奖励函数。

你的场景是**人物和场景静止、只有相机运动**，所以：

- **不能用**「运动量 / 动态程度」类奖励（VideoReward 的 MQ、VBench 的 dynamic_degree），
  它们偏好主体运动，会把模型推向给你的 LoRA 加戏。
- 「补全合理性」= 相机移动时新露出的区域要满足**刚性场景的投影约束**，
  所以主奖励是**可验证的几何一致性**（对极 + 单应），不依赖人类偏好标注，不易被刷爆。
- 清晰度用无参考的拉普拉斯方差。
- 额外加一个**相机运动存在性**守卫：防止模型发现「相机不动」时一致性误差恒为 0。

所有奖励都归一化到 [0, 1]，越高越好。

实现说明
--------
``tests/test_rewards_numpy.py`` 里有一份去掉 torch 的**等价实现**，两者算法必须保持一致；
改动这里时请同步改那里并跑一遍测试（纯 CPU，不需要 GPU）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _to_gray_frames(video: torch.Tensor, long_side: int | None) -> list[np.ndarray]:
    """(C,F,H,W) float[0,1] RGB -> 一组 (H,W) uint8 灰度图。"""
    v = video.detach().float().clamp(0, 1).cpu()
    c, f, h, w = v.shape
    if long_side and max(h, w) > long_side:
        s = long_side / max(h, w)
        nh, nw = max(8, int(round(h * s / 8)) * 8), max(8, int(round(w * s / 8)) * 8)
        v = F.interpolate(v.permute(1, 0, 2, 3), size=(nh, nw), mode="area").permute(1, 0, 2, 3)
    g = (0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2]) * 255.0
    arr = g.round().to(torch.uint8).numpy()
    return [arr[i] for i in range(f)]


def _pair_starts(n: int, gap: int, num_pairs: int) -> np.ndarray:
    return np.linspace(0, n - 1 - gap, num=min(num_pairs, n - gap)).astype(int)


# --------------------------------------------------------------------------- #
# 1. 几何一致性（对极 + 单应）—— 对应「补全合理性」
# --------------------------------------------------------------------------- #
@dataclass
class GeometryConfig:
    long_side: int = 512        # 计算用的长边分辨率
    pair_gap: int = 4           # 帧对间隔（帧）
    num_pairs: int = 6          # 抽多少个帧对
    max_corners: int = 1500
    min_matches: int = 40       # 低于此值视为「跟丢」，直接 0 分
    fb_thresh: float = 1.0      # 前后向一致性阈值(像素)
    ransac_px: float = 1.0
    clip_px: float = 4.0        # 误差截断(像素，工作分辨率下)  [标定: calibrate_reward.py]
    skip_first: int = 1         # I2V 跳过前 N 帧（给定条件，不是模型生成的）
    cv_threads: int = 4


class GeometryReward:
    """刚性场景一致性。

    对每个帧对 (a, b)：
      1. KLT 稀疏跟踪 + 前后向一致性筛掉坏点
      2. RANSAC 估基础矩阵 F 和单应 H
      3. 取误差更小的那个模型，算 ``误差分数 × 内点率``

    两个设计点，都是在合成数据上实测后定下来的：

    * **为什么取 min(F, H)**：相机**纯旋转**（摇镜头）时 F 退化、只有 H 成立；
      **有平移**时只有 F 成立。几何真正崩坏时两者都大，所以 min 不会削弱信号。
    * **为什么乘内点率**：只用误差的话，RANSAC 在垃圾匹配点上总能凑出一个模型，
      纯噪声视频能拿到 0.45 分（实测）。乘上内点率后降到 0.23 —— 正确运动内点率
      ≈1.0，崩坏时 0.37~0.52，这个门控把「凑出来的模型」和「真的刚性」区分开。

    注意：刚露出的区域在当前帧对里没有对应点，但错误的几何会**延续**到后续帧，
    在 (t+1, t+2) 这类帧对上暴露出来，所以逐对一致性已覆盖补全合理性。
    """

    name = "geometry"

    def __init__(self, cfg: GeometryConfig):
        import cv2

        self.cfg = cfg
        cv2.setNumThreads(int(cfg.cv_threads))
        self._lk = dict(winSize=(21, 21), maxLevel=3,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def _track(self, a: np.ndarray, b: np.ndarray):
        import cv2

        cfg = self.cfg
        pts = cv2.goodFeaturesToTrack(a, maxCorners=cfg.max_corners, qualityLevel=0.01,
                                      minDistance=7, blockSize=7)
        if pts is None or len(pts) < cfg.min_matches:
            return None
        nxt, st1, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **self._lk)
        if nxt is None:
            return None
        back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, **self._lk)
        if back is None:
            return None
        fb = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
        keep = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < cfg.fb_thresh)
        if keep.sum() < cfg.min_matches:
            return None
        return pts.reshape(-1, 2)[keep], nxt.reshape(-1, 2)[keep]

    def _pair_score(self, pa: np.ndarray, pb: np.ndarray) -> tuple[float, float, float, float]:
        """返回 (得分, F误差, H误差, 内点率)。"""
        import cv2

        cfg = self.cfg
        best_err, best_inl = np.inf, 0.0
        f_err = h_err = np.inf

        Fm, inl_f = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, cfg.ransac_px, 0.999)
        if Fm is not None and Fm.shape == (3, 3):
            xa = np.concatenate([pa, np.ones((len(pa), 1))], 1)
            xb = np.concatenate([pb, np.ones((len(pb), 1))], 1)
            Fx = xa @ Fm.T
            Ftx = xb @ Fm
            num = np.sum(xb * Fx, axis=1) ** 2
            den = Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Ftx[:, 0] ** 2 + Ftx[:, 1] ** 2
            f_err = float(np.sqrt(np.clip(num / np.maximum(den, 1e-12), 0, None)).mean())
            if f_err < best_err:
                best_err, best_inl = f_err, (float(np.mean(inl_f)) if inl_f is not None else 0.0)

        Hm, inl_h = cv2.findHomography(pa, pb, cv2.RANSAC, max(cfg.ransac_px * 3.0, 3.0))
        if Hm is not None and Hm.shape == (3, 3):
            xa = np.concatenate([pa, np.ones((len(pa), 1))], 1)
            proj = xa @ Hm.T
            proj = proj[:, :2] / np.maximum(proj[:, 2:3], 1e-9)
            h_err = float(np.linalg.norm(proj - pb, axis=1).mean())
            if h_err < best_err:
                best_err, best_inl = h_err, (float(np.mean(inl_h)) if inl_h is not None else 0.0)

        if not np.isfinite(best_err):
            return 0.0, cfg.clip_px, cfg.clip_px, 0.0
        err_score = 1.0 - min(best_err, cfg.clip_px) / cfg.clip_px
        return err_score * best_inl, f_err, h_err, best_inl

    def __call__(self, video: torch.Tensor, prompt: str) -> dict[str, float]:
        cfg = self.cfg
        frames = _to_gray_frames(video, cfg.long_side)
        # I2V：首帧是给定条件，不参与一致性评估（它恒为 0 误差，会稀释信号）
        if cfg.skip_first > 0 and len(frames) > cfg.skip_first + cfg.pair_gap:
            frames = frames[cfg.skip_first:]
        n = len(frames)
        if n <= cfg.pair_gap:
            return {"geometry": 0.0, "geo_f_err": 0.0, "geo_h_err": 0.0,
                    "geo_inlier": 0.0, "geo_matches": 0.0}

        scores, ferr, herr, inl, nm = [], [], [], [], []
        for s in _pair_starts(n, cfg.pair_gap, cfg.num_pairs):
            tr = self._track(frames[s], frames[s + cfg.pair_gap])
            if tr is None:
                scores.append(0.0)   # 跟丢 = 画面在闪/崩，直接 0 分
                inl.append(0.0)
                nm.append(0.0)
                continue
            sc, fe, he, il = self._pair_score(tr[0], tr[1])
            scores.append(sc)
            ferr.append(fe)
            herr.append(he)
            inl.append(il)
            nm.append(float(len(tr[0])))

        return {
            "geometry": float(np.mean(scores)),
            "geo_f_err": float(np.mean(ferr)) if ferr else 0.0,
            "geo_h_err": float(np.mean(herr)) if herr else 0.0,
            "geo_inlier": float(np.mean(inl)),
            "geo_matches": float(np.mean(nm)),
        }


# --------------------------------------------------------------------------- #
# 2. 时序稳定性（前后向光流循环一致性）
# --------------------------------------------------------------------------- #
@dataclass
class CycleConfig:
    long_side: int = 384
    pair_gap: int = 2
    num_pairs: int = 6
    clip_px: float = 2.0        # [标定] 正确视频的循环误差实测 ~0.06px，崩坏 ~0.6-0.9px；
    cv_threads: int = 4         #          3.0 会把两者压到只差 0.19 分，2.0 更能区分
    skip_first: int = 1         # I2V 跳过前 N 帧


class CycleReward:
    """稠密光流前后向循环误差。

    捕捉闪烁和非刚性形变（几何奖励对这两者不敏感）。它不奖励运动量本身，
    所以不会把模型推向「加主体运动」。

    局限：Farneback 在**大位移**下会失效（实测 20px/帧的平移被测成 58px）。
    相机运动很快时这个奖励会变噪声 —— 请用 ``pair_gap`` 控制帧间位移在工作分辨率下
    不超过 ~12px。
    """

    name = "cycle"

    def __init__(self, cfg: CycleConfig):
        import cv2

        self.cfg = cfg
        cv2.setNumThreads(int(cfg.cv_threads))

    def __call__(self, video: torch.Tensor, prompt: str) -> dict[str, float]:
        import cv2

        cfg = self.cfg
        frames = _to_gray_frames(video, cfg.long_side)
        if cfg.skip_first > 0 and len(frames) > cfg.skip_first + cfg.pair_gap:
            frames = frames[cfg.skip_first:]
        n = len(frames)
        if n <= cfg.pair_gap:
            return {"cycle": 0.0, "cycle_err_px": 0.0}

        errs = []
        for s in _pair_starts(n, cfg.pair_gap, cfg.num_pairs):
            a, b = frames[s], frames[s + cfg.pair_gap]
            ff = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 7, 1.5, 0)
            bw = cv2.calcOpticalFlowFarneback(b, a, None, 0.5, 4, 21, 3, 7, 1.5, 0)
            h, w = a.shape
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            # 在 x + f_f(x) 处采后向流，应等于 -f_f(x)
            mx = (gx + ff[..., 0]).astype(np.float32)
            my = (gy + ff[..., 1]).astype(np.float32)
            bwd = cv2.remap(bw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            errs.append(float(np.clip(np.linalg.norm(bwd + ff, axis=-1), 0, cfg.clip_px).mean()))

        e = float(np.mean(errs))
        return {"cycle": float(1.0 - e / cfg.clip_px), "cycle_err_px": e}


# --------------------------------------------------------------------------- #
# 3. 清晰度
# --------------------------------------------------------------------------- #
@dataclass
class SharpnessConfig:
    ref_var: float = 1700.0  # [标定] 拉普拉斯方差中位数，**0-255 灰度尺度**
    width: float = 1.5       # 对数域宽度：方差差 4.5 倍 ≈ 1 个宽度单位
    num_frames: int = 8
    skip_first: int = 1      # I2V 跳过首帧：给定图的清晰度不该算模型的功


class SharpnessReward:
    """拉普拉斯方差（无参考清晰度）。在**原生分辨率、0-255 尺度**上算，不缩放。

    ``ref_var`` 必须在 0-255 灰度尺度上标定 —— 这是最容易搞错的地方：
    同一段视频在 [0,1] 浮点尺度上方差只有 0.027，在 0-255 上是 1764，差 65025 倍。

    **已知风险**：高频噪声会把这个指标顶到天花板（实测纯噪声视频的方差是正常画面的
    60 倍）。所以权重不宜超过几何奖励的 1/3，且必须与几何奖励同时使用 ——
    噪声会被几何奖励（内点率骤降）惩罚掉。
    """

    name = "sharpness"

    def __init__(self, cfg: SharpnessConfig):
        self.cfg = cfg
        self._k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)

    def __call__(self, video: torch.Tensor, prompt: str) -> dict[str, float]:
        cfg = self.cfg
        v = video.detach().float().clamp(0, 1) * 255.0          # -> 0-255 尺度
        c, f, h, w = v.shape
        start = cfg.skip_first if f > cfg.skip_first + 1 else 0
        idx = np.linspace(start, f - 1, num=min(cfg.num_frames, f - start)).astype(int)
        g = (0.299 * v[0] + 0.587 * v[1] + 0.114 * v[2])[idx].unsqueeze(1)
        lap = F.conv2d(g, self._k.to(g.device, g.dtype), padding=1)
        var = float(lap.var(dim=(1, 2, 3)).mean())
        score = float(np.clip(np.log(max(var, 1e-6) / cfg.ref_var) / cfg.width, -1, 1) * 0.5 + 0.5)
        return {"sharpness": score, "lap_var": var}


# --------------------------------------------------------------------------- #
# 4. 相机运动存在性（防刷分守卫）
# --------------------------------------------------------------------------- #
@dataclass
class MotionGuardConfig:
    long_side: int = 384
    target_px: float = 6.0    # [标定] 训练数据的中位光流幅度（像素/帧，工作分辨率下）
    num_pairs: int = 6
    pair_gap: int = 1         # 相邻帧：位移小，稀疏跟踪最稳
    max_corners: int = 1000
    min_matches: int = 20
    fb_thresh: float = 1.0
    cv_threads: int = 4


class MotionGuardReward:
    """相机运动存在性守卫。

    **这个奖励是必需的，不是可选的。** 相机不动时对极误差和循环误差都恒为 0，
    不加约束的话 RL 会迅速把模型推到「忽略相机运动」。

    只做下限：运动幅度达到 ``target_px`` 就给满分，**更大的运动不会拿更高分** ——
    否则它就变成了「奖励动得多」，与你「主体静止」的数据意图冲突。

    **用二次而非线性斜率**：合成数据实测，相机减速一半时线性只扣 0.5×权重，
    二次扣 0.75×权重 —— 对「悄悄减速」这个最可能的退化方向惩罚更重。

    **权重建议 ≥0.5**：实测在默认的 geometry=1.0 / cycle=0.3 / sharpness=0.3 下，
    权重 0.2 时「完全静止」只比「正常相机运动」低 11.6%，安全边际太薄；
    权重 0.5 时是 25%。几何/循环奖励在静止画面上并不掉分（甚至略高），
    所以这个边际**完全**来自守卫。

    用稀疏 KLT 而非稠密光流：实测 20px/帧的平移，稠密 Farneback 测出 58px（失效），
    稀疏 KLT 测出 18px（接近真值）。稀疏跟踪失败时回退到稠密光流。
    """

    name = "motion_guard"

    def __init__(self, cfg: MotionGuardConfig):
        import cv2

        self.cfg = cfg
        cv2.setNumThreads(int(cfg.cv_threads))
        self._lk = dict(winSize=(21, 21), maxLevel=3,
                        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def _median_disp(self, a: np.ndarray, b: np.ndarray) -> float:
        import cv2

        cfg = self.cfg
        pts = cv2.goodFeaturesToTrack(a, maxCorners=cfg.max_corners, qualityLevel=0.01,
                                      minDistance=7, blockSize=7)
        if pts is not None and len(pts) >= cfg.min_matches:
            nxt, st1, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **self._lk)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, nxt, None, **self._lk)
            if nxt is not None and back is not None:
                fb = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
                keep = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < cfg.fb_thresh)
                if keep.sum() >= cfg.min_matches:
                    d = np.linalg.norm((nxt - pts).reshape(-1, 2)[keep], axis=1)
                    return float(np.median(d))
        # 回退：稠密光流（纹理不足时）
        ff = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 3, 7, 1.5, 0)
        return float(np.median(np.linalg.norm(ff, axis=-1)))

    def __call__(self, video: torch.Tensor, prompt: str) -> dict[str, float]:
        cfg = self.cfg
        frames = _to_gray_frames(video, cfg.long_side)
        n = len(frames)
        if n <= cfg.pair_gap:
            return {"motion_guard": 0.0, "flow_median_px": 0.0}

        mags = [self._median_disp(frames[s], frames[s + cfg.pair_gap])
                for s in _pair_starts(n, cfg.pair_gap, cfg.num_pairs)]
        m = float(np.mean(mags))
        frac = m / max(cfg.target_px, 1e-6)
        return {"motion_guard": float(np.clip(frac * frac, 0.0, 1.0)),
                "flow_median_px": m}


# --------------------------------------------------------------------------- #
# 5. 可选：PickScore（感知质量）
# --------------------------------------------------------------------------- #
class PickScoreReward:
    """PickScore，抽帧后与 prompt 的图文匹配度。需要联网下载权重。"""

    name = "pickscore"

    def __init__(self, device: torch.device, num_frames: int = 4, dtype=torch.float32):
        from transformers import AutoModel, AutoProcessor

        self.device, self.dtype, self.num_frames = device, dtype, num_frames
        self.processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
        self.model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(device, dtype)
        self.model.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, video: torch.Tensor, prompt: str) -> dict[str, float]:
        from PIL import Image

        v = video.detach().float().clamp(0, 1)
        f = v.shape[1]
        idx = np.linspace(0, f - 1, num=min(self.num_frames, f)).astype(int)
        imgs = [Image.fromarray((v[:, i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
                for i in idx]
        ii = self.processor(images=imgs, return_tensors="pt").to(self.device)
        ti = self.processor(text=[prompt], padding=True, truncation=True, max_length=77,
                            return_tensors="pt").to(self.device)
        te = self.model.get_text_features(**ti)
        ie = self.model.get_image_features(**ii)
        te = te / te.norm(dim=-1, keepdim=True)
        ie = ie / ie.norm(dim=-1, keepdim=True)
        s = (self.model.logit_scale.exp() * (ie @ te.T)).mean().item() / 26.0
        return {"pickscore": float(np.clip(s, 0.0, 1.0))}


# --------------------------------------------------------------------------- #
# 组合
# --------------------------------------------------------------------------- #
@dataclass
class RewardSpec:
    name: str
    weight: float
    params: dict = field(default_factory=dict)


class CompositeReward:
    """按配置组装奖励，逐视频打分，返回各分量和加权总分。"""

    def __init__(self, specs: list[RewardSpec], device: torch.device):
        self.specs = specs
        self.components: dict[str, object] = {}
        self.weights: dict[str, float] = {}

        for s in specs:
            p = s.params or {}
            if s.name == "geometry":
                self.components[s.name] = GeometryReward(GeometryConfig(**p))
            elif s.name == "cycle":
                self.components[s.name] = CycleReward(CycleConfig(**p))
            elif s.name == "sharpness":
                self.components[s.name] = SharpnessReward(SharpnessConfig(**p))
            elif s.name == "motion_guard":
                self.components[s.name] = MotionGuardReward(MotionGuardConfig(**p))
            elif s.name == "pickscore":
                self.components[s.name] = PickScoreReward(device, **p)
            else:
                raise ValueError(f"未知奖励: {s.name}（可选: geometry/cycle/sharpness/motion_guard/pickscore）")
            self.weights[s.name] = float(s.weight)

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.specs]

    @torch.no_grad()
    def __call__(self, video: torch.Tensor, prompt: str) -> dict[str, float]:
        out: dict[str, float] = {}
        total = 0.0
        for name, comp in self.components.items():
            r = comp(video, prompt)
            out.update(r)
            if name in r:
                total += self.weights[name] * r[name]
        out["reward_total"] = total
        return out


def build_reward(cfg, device: torch.device) -> CompositeReward:
    specs = [RewardSpec(name=k, weight=v["weight"], params=v.get("params", {}))
             for k, v in cfg.rewards.items()]
    return CompositeReward(specs, device)
