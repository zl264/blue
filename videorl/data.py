"""数据：I2V 样本（首帧图 + prompt）、embedding 缓存。

样本格式（jsonl，一行一条）::

    {"image": "images/0001.jpg", "prompt": "the camera slowly pans right"}
    {"prompt": "a man standing in a library, the camera pans right"}   # 无 image = T2V

``image`` 是**首帧图**，路径相对于 jsonl 所在目录。分辨率需与训练分辨率一致
（``data.height`` x ``data.width``），不一致会被 ``video_processor.preprocess`` 缩放。
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass

import torch


# --------------------------------------------------------------------------- #
# 样本
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    prompt: str
    image: str | None = None      # 相对 jsonl 所在目录的路径

    @property
    def is_i2v(self) -> bool:
        return self.image is not None


def load_samples(path: str) -> list[Sample]:
    """读 jsonl。空行和 # 开头行跳过。"""
    base = os.path.dirname(os.path.abspath(path))
    out: list[Sample] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            try:
                d = json.loads(s)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln} 不是合法 JSON: {e}") from e
            if "prompt" not in d or not str(d["prompt"]).strip():
                raise ValueError(f"{path}:{ln} 缺少 prompt 字段")
            img = d.get("image")
            if img:
                full = img if os.path.isabs(img) else os.path.join(base, img)
                if not os.path.exists(full):
                    raise FileNotFoundError(f"{path}:{ln} 首帧图不存在: {full}")
                img = full
            out.append(Sample(prompt=str(d["prompt"]).strip(), image=img))
    if not out:
        raise ValueError(f"样本文件是空的: {path}")
    return out


def load_prompts(path: str) -> list[str]:
    """纯文本 prompt（一行一个，支持 # 注释）。"""
    out: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(s)
    if not out:
        raise ValueError(f"prompt 文件是空的: {path}")
    return out


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# 文本 embedding 缓存
# --------------------------------------------------------------------------- #
class PromptEmbeddingCache:
    """把 umT5 编码结果存盘，训练时不用再放文本编码器（约省 11GB/卡）。

    布局::

        <dir>/index.json          # {prompt: key}
        <dir>/<key>.pt            # {"embeds": (L,D), "neg": (L,D) | None}
    """

    def __init__(self, cache_dir: str, cfg):
        self.dir = cache_dir
        self.cfg = cfg
        self.index_path = os.path.join(cache_dir, "index.json")
        self.index: dict[str, str] = {}
        if os.path.exists(self.index_path):
            with open(self.index_path, "r", encoding="utf-8") as f:
                self.index = json.load(f)

    def _key(self, prompt: str) -> str:
        gs = float(self.cfg.sampling.get("guidance_scale", 1.0))
        msl = self.cfg.sampling.get("max_sequence_length")
        return f"{_sha1(prompt)}_cfg{int(gs > 1.0)}_msl{msl}"

    def has(self, prompt: str) -> bool:
        return prompt in self.index and os.path.exists(os.path.join(self.dir, self.index[prompt] + ".pt"))

    def put(self, prompt: str, embeds: torch.Tensor, neg: torch.Tensor | None) -> None:
        os.makedirs(self.dir, exist_ok=True)
        key = self._key(prompt)
        torch.save({"embeds": embeds.detach().cpu(),
                    "neg": None if neg is None else neg.detach().cpu()},
                   os.path.join(self.dir, key + ".pt"))
        self.index[prompt] = key
        self._flush()

    def _flush(self) -> None:
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(self.index, f, ensure_ascii=False, indent=1)

    def get(self, prompt: str, device: torch.device, dtype: torch.dtype):
        if not self.has(prompt):
            raise KeyError(f"缓存里没有这个 prompt，请先跑 scripts/precompute_inputs.py: {prompt[:60]}...")
        d = torch.load(os.path.join(self.dir, self.index[prompt] + ".pt"), map_location="cpu")
        return d["embeds"].to(device, dtype), (None if d["neg"] is None else d["neg"].to(device, dtype))

    def missing(self, prompts: list[str]) -> list[str]:
        return [p for p in prompts if not self.has(p)]


# --------------------------------------------------------------------------- #
# 首帧条件缓存
# --------------------------------------------------------------------------- #
class ImageConditionCache:
    """首帧图的 VAE 编码结果。key 含分辨率 —— 换了 height/width 必须重新编码。

    布局::

        <dir>/index.json          # {image_path: key}
        <dir>/<key>.pt            # {"cond": (1,z,1,lh,lw)}
    """

    def __init__(self, cache_dir: str, cfg):
        self.dir = cache_dir
        self.cfg = cfg
        self.h = int(cfg.data.height)
        self.w = int(cfg.data.width)
        self.index_path = os.path.join(cache_dir, "index.json")
        self.index: dict[str, str] = {}
        if os.path.exists(self.index_path):
            with open(self.index_path, "r", encoding="utf-8") as f:
                self.index = json.load(f)

    def _key(self, image_path: str) -> str:
        return f"{_sha1(os.path.abspath(image_path))}_{self.h}x{self.w}"

    def has(self, image_path: str) -> bool:
        return image_path in self.index and os.path.exists(os.path.join(self.dir, self.index[image_path] + ".pt"))

    def put(self, image_path: str, cond: torch.Tensor) -> None:
        os.makedirs(self.dir, exist_ok=True)
        key = self._key(image_path)
        torch.save({"cond": cond.detach().cpu()}, os.path.join(self.dir, key + ".pt"))
        self.index[image_path] = key
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(self.index, f, ensure_ascii=False, indent=1)

    def get(self, image_path: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if not self.has(image_path):
            raise KeyError(f"缓存里没有这张首帧图，请先跑 scripts/precompute_inputs.py: {image_path}")
        d = torch.load(os.path.join(self.dir, self.index[image_path] + ".pt"), map_location="cpu")
        return d["cond"].to(device, dtype)

    def missing(self, images: list[str]) -> list[str]:
        return [p for p in images if not self.has(p)]


# --------------------------------------------------------------------------- #
# 采样器
# --------------------------------------------------------------------------- #
class SampleSampler:
    """按 rank 切分样本，保证各卡拿到不重叠的样本。"""

    def __init__(self, samples: list[Sample], rank: int, world_size: int, seed: int = 0):
        self.rng = random.Random(seed + rank * 7919)
        self.samples = list(samples)
        self.rank, self.world_size = rank, world_size
        self._order: list[int] = []
        self._pos = 0

    def _refill(self) -> None:
        self._order = list(range(len(self.samples)))
        self.rng.shuffle(self._order)
        self._pos = 0

    def sample(self, n: int) -> list[Sample]:
        if n > len(self.samples):
            raise ValueError(f"一个 batch 要 {n} 个样本，但总共只有 {len(self.samples)} 个")
        if self._pos + n > len(self._order):
            self._refill()
        idx = self._order[self._pos:self._pos + n]
        self._pos += n
        return [self.samples[i] for i in idx]
