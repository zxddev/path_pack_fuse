"""
A*路径规划算法模块

包含：
- astar_pathfinding: 基础模块（TerrainData, RoadNetwork, Node）
- astar_fixed: 修复版A*算法
- vehicle_capability: 车辆能力建模
- terrain_classification: 地形分类器
"""

from .astar_pathfinding import TerrainData, RoadNetwork, Node
from .astar_fixed import FixedAStarPathfinder
from .vehicle_capability import VehicleCapability, get_vehicle_capability

__all__ = [
    'TerrainData',
    'RoadNetwork', 
    'Node',
    'FixedAStarPathfinder',
    'VehicleCapability',
    'get_vehicle_capability'
]
