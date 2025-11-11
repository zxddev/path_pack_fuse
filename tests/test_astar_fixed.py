from __future__ import annotations

from typing import Tuple, List, Optional

from astar.astar_fixed import FixedAStarPathfinder
from astar.astar_pathfinding import TerrainData, RoadNetwork
from astar.vehicle_capability import get_vehicle_capability, VehicleCapability
import numpy as np
from typing import cast, Dict
import numpy.typing as npt


class SyntheticTerrainFlat:
    """合成地形：平坦地形，坡度为0，海拔为0。"""

    def __init__(self) -> None:
        # 提供最小dem数据以满足初始化日志读取形状
        self.dem_data: npt.NDArray[np.float_] = np.zeros((2, 2), dtype=float)

    def get_elevation(self, lon: float, lat: float) -> float:
        return 0.0

    def get_slope(self, lon: float, lat: float) -> float:
        return 0.0


class SyntheticTerrainSteep:
    """合成地形：极陡地形，坡度超限。"""

    def __init__(self) -> None:
        self.dem_data: npt.NDArray[np.float_] = np.zeros((2, 2), dtype=float)

    def get_elevation(self, lon: float, lat: float) -> float:
        return 0.0

    def get_slope(self, lon: float, lat: float) -> float:
        return 80.0


class SyntheticRoadEmpty:
    """合成道路网络：无道路，使用 off-road 成本。"""

    def load_osm_data(self, file_path: str, bounds: Optional[Tuple[float, float, float, float]] = None) -> None:
        # 不加载任何实际数据（测试中不需要），继承的 find_nearest_road_node 将返回 None
        self.nodes: Dict[int, Tuple[float, float]] = {}
        self.edges: Dict[int, List[Tuple[int, float, str]]] = {}


def test_fixed_astar_success_returns_path() -> None:
    terrain = cast(TerrainData, SyntheticTerrainFlat())
    roads = cast(RoadNetwork, SyntheticRoadEmpty())
    roads.load_osm_data("", None)
    pathfinder = FixedAStarPathfinder(terrain, roads)

    start: Tuple[float, float] = (0.0, 0.0)
    goal: Tuple[float, float] = (0.01, 0.0)  # 约1.11km
    vehicle: VehicleCapability = get_vehicle_capability("light_vehicle")

    path: List[Tuple[float, float]] = pathfinder.find_path(
        start, goal, vehicle=vehicle, resolution=0.002
    )

    assert isinstance(path, list)
    assert len(path) >= 2
    assert path[0] == start
    assert path[-1][0] == goal[0] or abs(path[-1][0] - goal[0]) < 0.002


def test_fixed_astar_failure_raises_on_untraversable() -> None:
    terrain = cast(TerrainData, SyntheticTerrainSteep())
    roads = cast(RoadNetwork, SyntheticRoadEmpty())
    roads.load_osm_data("", None)
    pathfinder = FixedAStarPathfinder(terrain, roads)

    start: Tuple[float, float] = (0.0, 0.0)
    goal: Tuple[float, float] = (0.01, 0.0)
    vehicle: VehicleCapability = get_vehicle_capability("light_vehicle")

    raised = False
    try:
        _ = pathfinder.find_path(start, goal, vehicle=vehicle, resolution=0.002)
    except RuntimeError:
        raised = True

    assert raised, "应当在不可通行坡度情况下抛出 RuntimeError"
