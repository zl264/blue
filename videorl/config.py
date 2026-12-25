"""配置加载：YAML -> 支持点号访问的字典，支持命令行覆盖。

用法::

    cfg = load_config("configs/wan22_5b_nft.yaml", ["train.lr=1e-5", "rl.group_size=4"])
    cfg.sampling.num_inference_steps   # -> 8
"""

from __future__ import annotations

import copy
from typing import Any, Iterable

import yaml


class Cfg(dict):
    """字典，但支持 cfg.a.b 访问；缺失键抛 AttributeError 而不是静默返回 None。"""

    def _wrap(self, v: Any) -> Any:
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __getattr__(self, k: str) -> Any:
        try:
            return self._wrap(self[k])
        except KeyError as e:
            raise AttributeError(f"配置里没有这个键: {k}") from e

    def __getitem__(self, k: str) -> Any:
        return self._wrap(dict.__getitem__(self, k))

    def get(self, k: str, default: Any = None) -> Any:
        return self._wrap(dict.get(self, k, default))

    def to_dict(self) -> dict:
        out: dict = {}
        for k, v in self.items():
            out[k] = v.to_dict() if isinstance(v, Cfg) else v
        return out


def _set_nested(d: dict, path: str, value: Any) -> None:
    keys = path.split(".")
    node = d
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def load_config(path: str, overrides: Iterable[str] | None = None) -> Cfg:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"配置文件顶层必须是映射: {path}")

    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"覆盖项格式应为 key.path=value，收到: {item!r}")
        k, v = item.split("=", 1)
        _set_nested(raw, k.strip(), yaml.safe_load(v))

    return Cfg(copy.deepcopy(raw))


def dump_config(cfg: Cfg, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, allow_unicode=True, sort_keys=False)
