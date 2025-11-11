"""
A*配置加载模块

严格约束：
- 强类型：使用dataclass进行结构化类型约束。
- 无兜底：配置缺失/解析失败直接抛出异常。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
import yaml


@dataclass
class MapData:
    dem_file: str
    osm_file: str
    bounds: List[float]
    resolution: int

    def bounds_tuple(self) -> Tuple[float, float, float, float]:
        b = self.bounds
        if len(b) != 4:
            raise ValueError("config.map_data.bounds 必须是长度为4的列表 [min_lon, min_lat, max_lon, max_lat]")
        return float(b[0]), float(b[1]), float(b[2]), float(b[3])


@dataclass
class Algorithm:
    search_resolution: float
    max_nodes: int
    heuristic_weight: float
    smoothness: int


@dataclass
class VehicleCost:
    road_types: Dict[str, float]
    slope_penalty: float
    max_slope: float


@dataclass
class UavCost:
    elevation_penalty: float
    elevation_base: float
    restricted_airspace_penalty: float


@dataclass
class RobotDogCost:
    slope_threshold: float
    low_slope_penalty: float
    high_slope_penalty: float


@dataclass
class Cache:
    enabled: bool
    cache_dir: str
    ttl: int


@dataclass
class AStarConfig:
    map_data: MapData
    algorithm: Algorithm
    vehicle_cost: VehicleCost
    uav_cost: UavCost
    robot_dog_cost: RobotDogCost
    cache: Cache


def load_astar_config(path: str) -> AStarConfig:
    """
    加载A*配置文件（YAML）。

    Args:
        path: 配置文件路径

    Returns:
        AStarConfig
    """
    with open(path, "r", encoding="utf-8") as f:
        raw: Any = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError("配置文件格式错误：顶层应为字典")

    def get_section(name: str) -> Dict[str, Any]:
        sec: Any = raw.get(name)
        if not isinstance(sec, dict):
            raise ValueError(f"配置文件缺少或格式错误: {name}")
        return sec

    def _get_str(d: Dict[str, Any], key: str) -> str:
        v = d.get(key)
        if not isinstance(v, str):
            raise ValueError(f"配置项 {key} 应为字符串")
        return v

    def _get_int(d: Dict[str, Any], key: str) -> int:
        v = d.get(key)
        if isinstance(v, bool):  # 防止布尔被当作int
            raise ValueError(f"配置项 {key} 不应为布尔")
        if not isinstance(v, (int, float)):
            raise ValueError(f"配置项 {key} 应为数字")
        return int(v)

    def _get_float(d: Dict[str, Any], key: str) -> float:
        v = d.get(key)
        if not isinstance(v, (int, float)):
            raise ValueError(f"配置项 {key} 应为数字")
        return float(v)

    def _get_list_float(d: Dict[str, Any], key: str) -> List[float]:
        v = d.get(key)
        if not isinstance(v, list):
            raise ValueError(f"配置项 {key} 应为列表")
        out: List[float] = []
        for i, item in enumerate(v):
            if not isinstance(item, (int, float)):
                raise ValueError(f"配置项 {key}[{i}] 应为数字")
            out.append(float(item))
        return out

    def _get_dict_str_float(d: Dict[str, Any], key: str) -> Dict[str, float]:
        v = d.get(key)
        if not isinstance(v, dict):
            raise ValueError(f"配置项 {key} 应为字典")
        out: Dict[str, float] = {}
        for k, val in v.items():
            if not isinstance(k, str) or not isinstance(val, (int, float)):
                raise ValueError(f"配置项 {key} 的键应为字符串、值应为数字")
            out[k] = float(val)
        return out

    m = get_section("map_data")
    a = get_section("algorithm")
    vc = get_section("vehicle_cost")
    uc = get_section("uav_cost")
    rc = get_section("robot_dog_cost")
    c = get_section("cache")

    map_data = MapData(
        dem_file=_get_str(m, "dem_file"),
        osm_file=_get_str(m, "osm_file"),
        bounds=_get_list_float(m, "bounds"),
        resolution=_get_int(m, "resolution"),
    )
    algorithm = Algorithm(
        search_resolution=_get_float(a, "search_resolution"),
        max_nodes=_get_int(a, "max_nodes"),
        heuristic_weight=_get_float(a, "heuristic_weight"),
        smoothness=_get_int(a, "smoothness"),
    )
    vehicle_cost = VehicleCost(
        road_types=_get_dict_str_float(vc, "road_types"),
        slope_penalty=_get_float(vc, "slope_penalty"),
        max_slope=_get_float(vc, "max_slope"),
    )
    uav_cost = UavCost(
        elevation_penalty=_get_float(uc, "elevation_penalty"),
        elevation_base=_get_float(uc, "elevation_base"),
        restricted_airspace_penalty=_get_float(uc, "restricted_airspace_penalty"),
    )
    robot_dog_cost = RobotDogCost(
        slope_threshold=_get_float(rc, "slope_threshold"),
        low_slope_penalty=_get_float(rc, "low_slope_penalty"),
        high_slope_penalty=_get_float(rc, "high_slope_penalty"),
    )
    cache = Cache(
        enabled=bool(c.get("enabled")),
        cache_dir=_get_str(c, "cache_dir"),
        ttl=_get_int(c, "ttl"),
    )

    return AStarConfig(
        map_data=map_data,
        algorithm=algorithm,
        vehicle_cost=vehicle_cost,
        uav_cost=uav_cost,
        robot_dog_cost=robot_dog_cost,
        cache=cache,
    )
