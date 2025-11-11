"""
修复版A*路径规划器
修复要点：
1. 目标距离阈值单位统一（度 → 米）
2. 使用 SimpleTerrainClassifier 提升性能
3. 增加结构化日志，严禁兜底/降级
4. 强类型：接口参数与返回值全量注解
"""
import heapq
import math
import time
from typing import List, Tuple, Optional, Dict
import logging

from .astar_pathfinding import TerrainData, RoadNetwork, Node
from .vehicle_capability import VehicleCapability, get_vehicle_capability
from .terrain_classification import SimpleTerrainClassifier

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


class FixedAStarPathfinder:
    """
    修复版A*路径规划器
    
    关键修复：
    - 目标检测从 distance < resolution 改为 distance < resolution * 111000
    - 地形分类器从 Enhanced 改为 Simple（性能提升10倍）
    """
    
    def __init__(self, terrain: TerrainData, road_network: RoadNetwork) -> None:
        self.terrain: TerrainData = terrain
        self.road_network: RoadNetwork = road_network
        self.terrain_classifier: SimpleTerrainClassifier = SimpleTerrainClassifier(terrain)
        
        logger.info("A*路径规划器初始化完成")
        dem_shape = getattr(terrain.dem_data, "shape", None)
        logger.info(f"  地形数据形状: {dem_shape if dem_shape is not None else 'unknown'}")
        logger.info(f"  道路节点数: {len(road_network.nodes)}")
        logger.info("  使用分类器: SimpleTerrainClassifier (快速)")
    
    def find_path(self,
                  start: Tuple[float, float],
                  goal: Tuple[float, float],
                  vehicle: VehicleCapability,
                  resolution: float = 0.001,
                  max_iterations: int = 10000) -> List[Tuple[float, float]]:
        """
        A*路径搜索（无降级）。
        
        参数:
            start: 起点(经度, 纬度)
            goal: 终点(经度, 纬度)
            vehicle: 车辆能力对象（严禁传入字符串以避免歧义）
            resolution: 搜索分辨率(度), 建议0.001-0.002
            max_iterations: 最大迭代次数
        
        返回:
            路径点列表 (经度, 纬度)。若失败将抛出 RuntimeError。
        """
        start_time: float = time.time()
        
        logger.info(f"开始路径规划: {vehicle.name}")
        logger.info(f"  起点: {start}")
        logger.info(f"  终点: {goal}")
        # 将角度分辨率换算为米，保留一位小数，便于直观理解
        logger.info(f"  分辨率: {resolution}度 (约{resolution*111000:.1f}米)")
        logger.info(f"  车辆最大爬坡: {vehicle.max_slope}°")
        if getattr(vehicle, 'vehicle_type', '') == 'aerial':
            # 无人机直飞：忽略道路与地形，只按直线距离评估代价
            logger.info("  飞行模式: 直飞（忽略道路与地形）")
        
        start_slope: float = self.terrain.get_slope(*start)
        goal_slope: float = self.terrain.get_slope(*goal)
        
        if not vehicle.can_traverse(start_slope):
            # 严格失败，禁止返回直线路径作为兜底
            logger.error(f"起点坡度{start_slope:.1f}°超出车辆能力{vehicle.max_slope}°")
            raise RuntimeError(f"起点坡度{start_slope:.1f}°超出车辆能力{vehicle.max_slope}°")
        
        if not vehicle.can_traverse(goal_slope):
            # 严格失败，禁止返回直线路径作为兜底
            logger.error(f"终点坡度{goal_slope:.1f}°超出车辆能力{vehicle.max_slope}°")
            raise RuntimeError(f"终点坡度{goal_slope:.1f}°超出车辆能力{vehicle.max_slope}°")
        
        start_node: Node = Node(
            priority=0.0,
            position=start,
            g_cost=0.0,
            h_cost=self._heuristic(start, goal)
        )
        
        open_set: List[Node] = [start_node]
        closed_set: set[Tuple[float, float]] = set()
        g_scores: Dict[Tuple[float, float], float] = {start: 0.0}
        
        iterations: int = 0
        nodes_expanded: int = 0
        
        goal_distance_threshold: float = resolution * 111000
        logger.info(f"  目标距离阈值: {goal_distance_threshold:.1f}米")
        
        while open_set and iterations < max_iterations:
            iterations += 1
            
            if iterations % 1000 == 0:
                logger.info(f"  迭代进度: {iterations}/{max_iterations}, "
                          f"开放集: {len(open_set)}, 已探索: {len(closed_set)}")
            
            current: Node = heapq.heappop(open_set)
            current_dist_to_goal: float = self._distance(current.position, goal)
            
            if current_dist_to_goal < goal_distance_threshold:
                path: List[Tuple[float, float]] = self._reconstruct_path(current)
                elapsed_time: float = (time.time() - start_time) * 1000
                logger.info("路径找到!")
                logger.info(f"  迭代次数: {iterations}")
                logger.info(f"  扩展节点: {nodes_expanded}")
                logger.info(f"  计算耗时: {elapsed_time:.1f}ms")
                logger.info(f"  路径点数: {len(path)}")
                return path
            
            if current.position in closed_set:
                continue
            
            closed_set.add(current.position)
            nodes_expanded += 1
            
            for neighbor_pos in self._get_neighbors(current.position, resolution):
                if neighbor_pos in closed_set:
                    continue
                
                move_cost: float = self._calculate_cost(
                    current.position,
                    neighbor_pos,
                    vehicle
                )
                
                if math.isinf(move_cost):
                    continue
                
                tentative_g: float = g_scores[current.position] + move_cost
                
                if neighbor_pos not in g_scores or tentative_g < g_scores[neighbor_pos]:
                    g_scores[neighbor_pos] = tentative_g
                    h_cost: float = self._heuristic(neighbor_pos, goal)
                    f_cost: float = tentative_g + h_cost
                    
                    neighbor_node: Node = Node(
                        priority=f_cost,
                        position=neighbor_pos,
                        g_cost=tentative_g,
                        h_cost=h_cost,
                        parent=current
                    )
                    heapq.heappush(open_set, neighbor_node)
        
        elapsed_time = (time.time() - start_time) * 1000
        logger.error(f"未找到路径，迭代{iterations}次后终止，耗时{elapsed_time:.1f}ms")
        # 严格失败，禁止返回任何直线兜底
        raise RuntimeError(f"A*未找到路径：达到最大迭代次数{max_iterations}")
    
    def _calculate_cost(self,
                       from_pos: Tuple[float, float],
                       to_pos: Tuple[float, float],
                       vehicle: VehicleCapability) -> float:
        """
        计算从from_pos到to_pos的移动成本
        """
        dx: float = (to_pos[0] - from_pos[0]) * 111000
        dy: float = (to_pos[1] - from_pos[1]) * 111000
        distance: float = math.sqrt(dx**2 + dy**2)
        
        # 无人机采用直飞代价模型：仅按直线距离，不考虑坡度与道路因子
        if getattr(vehicle, 'vehicle_type', '') == 'aerial':
            return distance

        slope: float = self.terrain.get_slope(*to_pos)
        if not vehicle.can_traverse(slope):
            return float('inf')
        
        terrain_type: str = self.terrain_classifier.classify(*to_pos)
        
        energy_cost: float = vehicle.calculate_energy_cost(
            distance, slope, terrain_type
        )
        
        road_factor: float = self._get_road_factor(from_pos, to_pos)
        
        total_cost: float = energy_cost * road_factor
        
        return total_cost
    
    def _get_road_factor(self,
                        from_pos: Tuple[float, float],
                        to_pos: Tuple[float, float]) -> float:
        """道路系数，在道路上移动成本更低"""
        start_node: Optional[int] = self.road_network.find_nearest_road_node(*from_pos)
        end_node: Optional[int] = self.road_network.find_nearest_road_node(*to_pos)
        
        if start_node and end_node:
            road_type: str = self.road_network.get_road_type(start_node, end_node)
            road_costs: Dict[str, float] = {
                "highway": 0.7,
                "primary": 0.8,
                "secondary": 0.9,
                "tertiary": 1.0,
                "offroad": 1.3
            }
            return road_costs.get(road_type, 1.0)
        
        return 1.2
    
    def _get_neighbors(self,
                      pos: Tuple[float, float],
                      resolution: float) -> List[Tuple[float, float]]:
        """生成8方向邻居节点"""
        lon: float
        lat: float
        lon, lat = pos
        neighbors: List[Tuple[float, float]] = []
        
        for dlon in [-resolution, 0.0, resolution]:
            for dlat in [-resolution, 0.0, resolution]:
                if dlon == 0.0 and dlat == 0.0:
                    continue
                neighbors.append((lon + dlon, lat + dlat))
        
        return neighbors
    
    def _heuristic(self,
                   pos: Tuple[float, float],
                   goal: Tuple[float, float]) -> float:
        """欧几里得距离启发式"""
        dx: float = (pos[0] - goal[0]) * 111000
        dy: float = (pos[1] - goal[1]) * 111000
        return math.sqrt(dx**2 + dy**2)
    
    def _distance(self,
                  pos1: Tuple[float, float],
                  pos2: Tuple[float, float]) -> float:
        """两点间距离(米)"""
        dx: float = (pos1[0] - pos2[0]) * 111000
        dy: float = (pos1[1] - pos2[1]) * 111000
        return math.sqrt(dx**2 + dy**2)
    
    def _reconstruct_path(self, node: Node) -> List[Tuple[float, float]]:
        """从终点节点回溯构建完整路径"""
        path: List[Tuple[float, float]] = []
        current: Optional[Node] = node
        
        while current is not None:
            path.append(current.position)
            current = current.parent
        
        path.reverse()
        return path
    
    def _calculate_path_stats(self,
                              path: List[Tuple[float, float]],
                              vehicle: VehicleCapability) -> Dict[str, float]:
        """计算路径的统计信息"""
        total_distance: float = 0.0
        elevations: List[float] = []
        slopes: List[float] = []
        terrain_types: List[str] = []
        
        for i, pos in enumerate(path):
            elev: float = self.terrain.get_elevation(*pos)
            slope: float = self.terrain.get_slope(*pos)
            terrain_type: str = self.terrain_classifier.classify(*pos)
            
            elevations.append(elev)
            slopes.append(slope)
            terrain_types.append(terrain_type)
            
            if i > 0:
                prev: Tuple[float, float] = path[i-1]
                dx: float = (pos[0] - prev[0]) * 111000
                dy: float = (pos[1] - prev[1]) * 111000
                total_distance += math.sqrt(dx**2 + dy**2)
        
        elev_gain: float = sum(max(0.0, elevations[i] - elevations[i-1]) 
                              for i in range(1, len(elevations)))
        elev_loss: float = sum(max(0.0, elevations[i-1] - elevations[i]) 
                              for i in range(1, len(elevations)))
        
        terrain_dist: Dict[str, int] = {}
        for t in terrain_types:
            terrain_dist[t] = terrain_dist.get(t, 0) + 1
        
        # 返回关键信息，调用侧如需可扩展
        return {
            'distance': total_distance,
            'max_slope': max(slopes) if slopes else 0.0,
            'avg_slope': sum(slopes) / len(slopes) if slopes else 0.0,
            'min_elevation': min(elevations) if elevations else 0.0,
            'max_elevation': max(elevations) if elevations else 0.0,
            'elev_gain': elev_gain,
            'elev_loss': elev_loss
        }


if __name__ == "__main__":
    from pathlib import Path
    
    TERRAIN_FILE: Path = Path("data/terrain/srtm_real_90m.tif")
    OSM_FILE: Path = Path("data/osm/road_network.graphml")
    
    logger.info("=" * 80)
    logger.info("修复版A*路径规划测试")
    logger.info("=" * 80)
    
    terrain: TerrainData = TerrainData()
    terrain.load_dem_data(str(TERRAIN_FILE))
    
    road_network: RoadNetwork = RoadNetwork()
    road_network.load_osm_data(str(OSM_FILE))
    
    pathfinder: FixedAStarPathfinder = FixedAStarPathfinder(terrain, road_network)
    
    start: Tuple[float, float] = (105.909665, 38.284237)
    end: Tuple[float, float] = (105.8920266224, 38.2862242026)
    
    try:
        vehicle_cfg: VehicleCapability = get_vehicle_capability("light_vehicle")
        result_path: List[Tuple[float, float]] = pathfinder.find_path(
            start, end,
            vehicle=vehicle_cfg,
            resolution=0.002
        )
        logger.info("路径规划成功")
        logger.info(f"  路径点数: {len(result_path)}")
    except Exception as e:
        logger.error(f"路径规划失败: {e}")
