"""通用工具：分布式、随机种子、日志、视频读写。"""

from __future__ import annotations

import logging
import os
import random
import sys
from typing import Any

import numpy as np
import torch
import torch.distributed as dist


# --------------------------------------------------------------------------- #
# 分布式
# --------------------------------------------------------------------------- #
def init_distributed() -> tuple[int, int, int, torch.device]:
    """初始化 NCCL 进程组。返回 (rank, world_size, local_rank, device)。"""
    if "RANK" not in os.environ:
        # 单进程调试模式
        local_rank = 0
        torch.cuda.set_device(local_rank)
        return 0, 1, local_rank, torch.device("cuda", local_rank)

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank, torch.device("cuda", local_rank)


def is_main_process() -> bool:
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def all_gather_object(obj: Any) -> list[Any]:
    if not (dist.is_available() and dist.is_initialized()):
        return [obj]
    out: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def mean_scalar(x: float, device: torch.device) -> float:
    """跨 rank 求平均标量（用于日志）。"""
    if not (dist.is_available() and dist.is_initialized()):
        return float(x)
    t = torch.tensor([float(x)], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item() / dist.get_world_size())


# --------------------------------------------------------------------------- #
# 随机种子 / 性能
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def enable_tf32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# --------------------------------------------------------------------------- #
# 日志
# --------------------------------------------------------------------------- #
def setup_logger(rank: int, output_dir: str | None = None, name: str = "videorl") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO if rank == 0 else logging.WARNING)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter(f"[rank{rank}][%(asctime)s][%(levelname)s] %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if rank == 0 and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(output_dir, "train.log"), encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


# --------------------------------------------------------------------------- #
# 视频读写
# --------------------------------------------------------------------------- #
def save_video(frames: np.ndarray, path: str, fps: int = 24) -> None:
    """frames: (F, H, W, 3) uint8 RGB。"""
    import imageio.v3 as iio

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    iio.imwrite(path, frames, fps=fps, codec="libx264", quality=8)


def video_to_uint8(video: torch.Tensor) -> np.ndarray:
    """(C, F, H, W) float in [0,1] -> (F, H, W, 3) uint8。"""
    v = video.detach().float().clamp(0, 1) * 255.0
    return v.round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()


def human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024.0  # type: ignore[assignment]
    return f"{n:.1f}PB"
