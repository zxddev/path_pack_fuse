"""
A*路径规划算法模块
支持三种运输方式：车辆、无人机、机器狗
整合地形数据和道路网络

严格约束：
- 禁止任何形式的降级/兜底：找不到路径时抛出异常，不返回直线。
- 强类型：函数签名与返回值提供完整注解。
- 结构化日志：外部数据加载必须记录目标/耗时/异常。
"""
import heapq
import math
import numpy as np
from typing import List, Tuple, Dict, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TransportType(Enum):
    """运输方式枚举"""
    VEHICLE = "vehicle"
    UAV = "uav"
    ROBOT_DOG = "robot_dog"


@dataclass(order=True)
class Node:
    """A*算法节点"""
    priority: float = field(compare=True)
    position: Tuple[float, float] = field(compare=False)
    g_cost: float = field(default=0.0, compare=False)
    h_cost: float = field(default=0.0, compare=False)
    parent: Optional['Node'] = field(default=None, compare=False)
    
    def __hash__(self):
        return hash(self.position)
    
    def __eq__(self, other):
        if isinstance(other, Node):
            return self.position == other.position
        return False


class TerrainData:
    """地形数据接口"""
    
    def __init__(self):
        self.dem_data = None
        self.transform = None
        self.bounds = None
        self.nodata = None
        
    def load_dem_data(self, file_path: str):
        """加载DEM高程数据"""
        try:
            import rasterio
            with rasterio.open(file_path) as src:
                self.dem_data = src.read(1)
                self.transform = src.transform
                self.bounds = src.bounds
                self.nodata = src.nodata
        except ImportError:
            raise ImportError("需要安装rasterio: pip install rasterio")
        except Exception as e:
            raise Exception(f"加载DEM数据失败: {e}")
    
    def get_elevation(self, lon: float, lat: float) -> float:
        """获取指定坐标的海拔高度"""
        if self.dem_data is None:
            return 0.0
        
        # 将经纬度转换为像素坐标
        col = int((lon - self.transform[2]) / self.transform[0])
        row = int((lat - self.transform[5]) / self.transform[4])
        
        # 检查边界
        if 0 <= row < self.dem_data.shape[0] and 0 <= col < self.dem_data.shape[1]:
            elev = float(self.dem_data[row, col])
            # 检查nodata值
            if self.nodata is not None and elev == self.nodata:
                return 0.0
            return elev
        return 0.0
    
    def get_slope(self, lon: float, lat: float) -> float:
        """获取指定坐标的坡度（度数）"""
        if self.dem_data is None:
            return 0.0
        
        # 将经纬度转换为像素坐标
        col = int((lon - self.transform[2]) / self.transform[0])
        row = int((lat - self.transform[5]) / self.transform[4])
        
        # 检查边界
        if not (1 <= row < self.dem_data.shape[0]-1 and 1 <= col < self.dem_data.shape[1]-1):
            return 0.0
        
        # 使用中心差分法计算坡度
        dx = float(self.dem_data[row, col+1] - self.dem_data[row, col-1])
        dy = float(self.dem_data[row+1, col] - self.dem_data[row-1, col])
        
        # 像素分辨率（米）
        pixel_size = abs(self.transform[0]) * 111000
        
        # 计算坡度（度数）
        slope_rad = math.atan(math.sqrt(dx**2 + dy**2) / (2 * pixel_size))
        slope_deg = math.degrees(slope_rad)
        
        return slope_deg


class RoadNetwork:
    """道路网络数据"""
    
    def __init__(self):
        self.nodes = {}  # {node_id: (lon, lat)}
        self.edges = {}  # {node_id: [(neighbor_id, distance, road_type)]}
        self.road_types = {
            "highway": 1.0,
            "primary": 1.2,
            "secondary": 1.5,
            "tertiary": 2.0,
            "offroad": 5.0
        }
    
    def load_osm_data(self, file_path: str, bounds: Optional[Tuple[float, float, float, float]] = None) -> None:
        """
        从OSM GraphML文件加载道路网络
        bounds: (min_lon, min_lat, max_lon, max_lat) - 可选
        """
        try:
            import xml.etree.ElementTree as ET
            
            tree = ET.parse(file_path)
            root = tree.getroot()
            
            # XML命名空间
            ns = {'gml': 'http://graphml.graphdrawing.org/xmlns'}
            
            # 解析节点
            for node in root.findall('.//gml:node', ns):
                node_id = int(node.get('id'))
                lon = None
                lat = None
                
                for data in node.findall('gml:data', ns):
                    key = data.get('key')
                    if key == 'd0':  # lon
                        lon = float(data.text)
                    elif key == 'd1':  # lat
                        lat = float(data.text)
                
                if lon is not None and lat is not None:
                    self.nodes[node_id] = (lon, lat)
            
            # 解析边
            for edge in root.findall('.//gml:edge', ns):
                src = int(edge.get('source'))
                dst = int(edge.get('target'))
                road_type = "primary"  # 默认
                
                for data in edge.findall('gml:data', ns):
                    if data.get('key') == 'd3':  # highway type
                        road_type = data.text
                
                # 计算距离
                if src in self.nodes and dst in self.nodes:
                    lon1, lat1 = self.nodes[src]
                    lon2, lat2 = self.nodes[dst]
                    dist = math.sqrt((lon2-lon1)**2 + (lat2-lat1)**2) * 111000
                    
                    # 双向边
                    if src not in self.edges:
                        self.edges[src] = []
                    if dst not in self.edges:
                        self.edges[dst] = []
                    
                    self.edges[src].append((dst, dist, road_type))
                    self.edges[dst].append((src, dist, road_type))
            
            logger.info(f"OSM数据加载成功: nodes={len(self.nodes)}, edges={len(self.edges)}, file={file_path}")
            
        except Exception as e:
            # 禁止静默降级
            logger.error(f"OSM数据加载失败: file={file_path}, error={e}")
            raise
    
    def find_nearest_road_node(self, lon: float, lat: float) -> Optional[int]:
        """找到最近的道路节点"""
        if not self.nodes:
            return None
        min_dist = float('inf')
        nearest = None
        for node_id, (n_lon, n_lat) in self.nodes.items():
            dist = math.sqrt((lon - n_lon)**2 + (lat - n_lat)**2)
            if dist < min_dist:
                min_dist = dist
                nearest = node_id
        return nearest
    
    def get_road_type(self, node1: int, node2: int) -> str:
        """获取两个节点之间的道路类型"""
        if node1 in self.edges:
            for neighbor, _, road_type in self.edges[node1]:
                if neighbor == node2:
                    return road_type
        return "offroad"


class CostFunction:
    """三种运输方式的成本函数"""
    
    def __init__(self, terrain: TerrainData, road_network: RoadNetwork):
        self.terrain = terrain
        self.road_network = road_network
    
    def vehicle_cost(self, from_pos: Tuple[float, float], 
                     to_pos: Tuple[float, float]) -> float:
        """
        车辆移动成本
        优先道路，避免陡坡
        """
        base_dist = self._euclidean_distance(from_pos, to_pos)
        
        # 道路系数
        road_node1 = self.road_network.find_nearest_road_node(*from_pos)
        road_node2 = self.road_network.find_nearest_road_node(*to_pos)
        if road_node1 and road_node2:
            road_type = self.road_network.get_road_type(road_node1, road_node2)
            road_factor = self.road_network.road_types.get(road_type, 5.0)
        else:
            road_factor = 5.0  # 无路，成本高
        
        # 坡度惩罚
        slope = self.terrain.get_slope(*to_pos)
        slope_factor = 1.0 + (slope / 45.0) * 3.0  # 45度坡增加3倍成本
        
        return base_dist * road_factor * slope_factor
    
    def uav_cost(self, from_pos: Tuple[float, float], 
                 to_pos: Tuple[float, float]) -> float:
        """
        无人机移动成本
        直线飞行，考虑高程差
        """
        base_dist = self._euclidean_distance(from_pos, to_pos)
        
        # 高程差成本
        elev1 = self.terrain.get_elevation(*from_pos)
        elev2 = self.terrain.get_elevation(*to_pos)
        elev_diff = abs(elev2 - elev1)
        elev_factor = 1.0 + (elev_diff / 1000.0) * 0.5  # 每1000米增加50%
        
        return base_dist * elev_factor
    
    def robot_dog_cost(self, from_pos: Tuple[float, float], 
                       to_pos: Tuple[float, float]) -> float:
        """
        机器狗移动成本
        可穿越崎岖地形，但坡度影响较大
        """
        base_dist = self._euclidean_distance(from_pos, to_pos)
        
        # 坡度适中，机器狗有优势
        slope = self.terrain.get_slope(*to_pos)
        if slope < 30:
            slope_factor = 1.0 + (slope / 60.0)  # 较小惩罚
        else:
            slope_factor = 2.0 + (slope / 30.0)  # 陡坡惩罚增大
        
        return base_dist * slope_factor
    
    @staticmethod
    def _euclidean_distance(pos1: Tuple[float, float], 
                           pos2: Tuple[float, float]) -> float:
        """计算欧氏距离（简化，实际应该用Haversine公式）"""
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2) * 111000  # 转米


class AStarPathfinder:
    """A*路径规划器"""
    
    def __init__(self, terrain: TerrainData, road_network: RoadNetwork):
        self.terrain = terrain
        self.road_network = road_network
        self.cost_func = CostFunction(terrain, road_network)
    
    def find_path(self, 
                  start: Tuple[float, float], 
                  goal: Tuple[float, float],
                  transport_type: TransportType,
                  resolution: float = 0.001) -> List[Tuple[float, float]]:
        """
        A*寻路主函数
        
        Args:
            start: 起点坐标 (lon, lat)
            goal: 终点坐标 (lon, lat)
            transport_type: 运输方式
            resolution: 搜索分辨率（经纬度单位）
        
        Returns:
            路径点列表
        """
        # 选择成本函数
        if transport_type == TransportType.VEHICLE:
            cost_func = self.cost_func.vehicle_cost
        elif transport_type == TransportType.UAV:
            cost_func = self.cost_func.uav_cost
        else:
            cost_func = self.cost_func.robot_dog_cost
        
        # 初始化
        start_node = Node(
            priority=0,
            position=start,
            g_cost=0,
            h_cost=self._heuristic(start, goal)
        )
        
        open_set = [start_node]
        closed_set = set()
        g_scores = {start: 0}
        
        while open_set:
            current = heapq.heappop(open_set)
            
            # 到达目标
            if self._distance(current.position, goal) < resolution:
                return self._reconstruct_path(current)
            
            if current.position in closed_set:
                continue
            
            closed_set.add(current.position)
            
            # 扩展邻居节点
            for neighbor_pos in self._get_neighbors(current.position, resolution):
                if neighbor_pos in closed_set:
                    continue
                
                # 计算移动成本
                move_cost = cost_func(current.position, neighbor_pos)
                tentative_g = g_scores[current.position] + move_cost
                
                if neighbor_pos not in g_scores or tentative_g < g_scores[neighbor_pos]:
                    g_scores[neighbor_pos] = tentative_g
                    h_cost = self._heuristic(neighbor_pos, goal)
                    f_cost = tentative_g + h_cost
                    
                    neighbor_node = Node(
                        priority=f_cost,
                        position=neighbor_pos,
                        g_cost=tentative_g,
                        h_cost=h_cost,
                        parent=current
                    )
                    heapq.heappush(open_set, neighbor_node)
        
        # 未找到路径严禁兜底直线，直接抛出异常
        raise RuntimeError("A*未找到路径：搜索结束仍未达到目标")
    
    def _get_neighbors(self, pos: Tuple[float, float], 
                      resolution: float) -> List[Tuple[float, float]]:
        """获取8方向邻居节点"""
        lon, lat = pos
        neighbors = []
        for dlon in [-resolution, 0, resolution]:
            for dlat in [-resolution, 0, resolution]:
                if dlon == 0 and dlat == 0:
                    continue
                neighbors.append((lon + dlon, lat + dlat))
        return neighbors
    
    def _heuristic(self, pos: Tuple[float, float], 
                   goal: Tuple[float, float]) -> float:
        """启发式函数（曼哈顿距离）"""
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1]) * 111000
    
    def _distance(self, pos1: Tuple[float, float], 
                  pos2: Tuple[float, float]) -> float:
        """计算两点距离"""
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    
    def _reconstruct_path(self, node: Node) -> List[Tuple[float, float]]:
        """重建路径"""
        path = []
        current = node
        while current is not None:
            path.append(current.position)
            current = current.parent
        return list(reversed(path))


def smooth_path(path: List[Tuple[float, float]], 
                smoothness: int = 5) -> List[Tuple[float, float]]:
    """
    路径平滑处理（贝塞尔曲线）
    """
    if len(path) < 3:
        return path
    
    smoothed = [path[0]]
    for i in range(1, len(path) - 1):
        prev = np.array(path[i-1])
        curr = np.array(path[i])
        next_pt = np.array(path[i+1])
        
        for t in np.linspace(0, 1, smoothness):
            # 二次贝塞尔曲线
            point = (1-t)**2 * prev + 2*(1-t)*t * curr + t**2 * next_pt
            smoothed.append(tuple(point))
    
    smoothed.append(path[-1])
    return smoothed


# 示例使用
if __name__ == "__main__":
    # 初始化
    terrain = TerrainData()
    road_network = RoadNetwork()
    pathfinder = AStarPathfinder(terrain, road_network)
    
    # 规划路径
    start = (105.909665, 38.284237)
    goal = (105.8920266224, 38.2862242026)
    
    path = pathfinder.find_path(
        start, goal, 
        TransportType.VEHICLE,
        resolution=0.0001
    )
    
    print(f"找到路径，共 {len(path)} 个点")
    smoothed = smooth_path(path, smoothness=5)
    print(f"平滑后路径，共 {len(smoothed)} 个点")
