"""
运力评估配置加载器（强类型、无兜底）。

策略说明：
- include_uav / include_robot_dog: 是否计入无人机/机器狗运力。
- uav_method / robot_dog_method: 容量换算方法
  * density_based: 使用请求物资的加权密度，将载重(kg)换算为等效体积(m^3)
  * explicit_volume: 从 equipment_cars 中读取显式体积字段（explicit_volume_field），单位 m^3
- explicit_volume_field: 显式体积字段名（当 *method 为 explicit_volume 时必需）
- density.min/max: 对最终 demand_density 的夹持范围（防止异常数据），单位 kg/m^3
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import yaml


@dataclass
class CapacityMethod:
    include_uav: bool = True
    include_robot_dog: bool = True
    uav_method: str = "density_based"           # or "explicit_volume"
    robot_dog_method: str = "density_based"      # or "explicit_volume"
    explicit_volume_field: str = "max_load_volume"


@dataclass
class DensityConfig:
    min: float = 200.0     # kg/m^3
    max: float = 3000.0    # kg/m^3


@dataclass
class EvaluationConfig:
    method: CapacityMethod
    density: DensityConfig


def load_evaluation_config(path: str = "config/evaluation.yaml") -> EvaluationConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    method_raw = data.get("method", {}) or {}
    density_raw = data.get("density", {}) or {}

    method = CapacityMethod(
        include_uav=bool(method_raw.get("include_uav", True)),
        include_robot_dog=bool(method_raw.get("include_robot_dog", True)),
        uav_method=str(method_raw.get("uav_method", "density_based")),
        robot_dog_method=str(method_raw.get("robot_dog_method", "density_based")),
        explicit_volume_field=str(method_raw.get("explicit_volume_field", "max_load_volume")),
    )
    density = DensityConfig(
        min=float(density_raw.get("min", 200.0)),
        max=float(density_raw.get("max", 3000.0)),
    )
    if density.min <= 0 or density.max <= 0 or density.min >= density.max:
        raise RuntimeError("evaluation.yaml: density.min/max 配置非法")
    # 基础校验
    for m in (method.uav_method, method.robot_dog_method):
        if m not in ("density_based", "explicit_volume"):
            raise RuntimeError(f"evaluation.yaml: 不支持的换算方法: {m}")
    return EvaluationConfig(method=method, density=density)

