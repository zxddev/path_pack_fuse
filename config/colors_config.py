"""
颜色配置加载器：从 config/colors.yaml 读取颜色调色板。
要求：返回一个非空的颜色列表；否则由调用方决定是否抛错。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List
import yaml


def load_colors_palette(path: str = "config/colors.yaml") -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    palette = data.get("palette") or []
    if not isinstance(palette, list) or not palette:
        raise RuntimeError("colors.yaml: 缺少非空的 palette 配置")
    # 规范化为字符串
    out: List[str] = [str(c) for c in palette]
    return out

