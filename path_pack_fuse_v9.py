"""
生成的物资装载三视图加了图例

在get_paths函数中基于地理位置合理性选择途径点

按照最新的软件界面做了相应修改。

在装箱图片上加了标明车头方向的标记。

整合自动规划path_pack和手动规划path_pack_manual。

调用一次返回运行三次的结果（通过for循环实现）。
"""
import folium
import random
import numpy as np
import copy
import io
import math
import logging
from itertools import product
from matplotlib import pyplot as plt
from mpl_toolkits import mplot3d
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from tqdm import tqdm
import time
from collections import defaultdict
import uvicorn
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
from typing import List, Tuple, Optional, Dict, Any
from minio import Minio
import asyncio
from concurrent.futures import ThreadPoolExecutor

# A*路径规划模块
from astar.astar_pathfinding import TerrainData, RoadNetwork
from astar.astar_fixed import FixedAStarPathfinder
from astar.vehicle_capability import VehicleCapability, get_vehicle_capability
from config.astar_config import load_astar_config, AStarConfig
import os
from services.repository import Repository, MaterialRow, TroopRow, EquipmentCarRow
from config.evaluation_config import load_evaluation_config, EvaluationConfig
from config.colors_config import load_colors_palette

# 设置中文字体为黑体，解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI()

# 颜色调色板（用于箱体可视化），外置配置
try:
    _COLOR_PALETTE: List[str] = load_colors_palette()
except Exception as _e:
    logger.error(f"加载颜色配置失败: {_e}")
    raise

def get_color_for_box(box_type: int) -> str:
    if not _COLOR_PALETTE:
        raise RuntimeError("颜色调色板为空")
    # 按 box_type 做取模映射，避免硬编码逐一映射
    idx = int(box_type) % len(_COLOR_PALETTE)
    return _COLOR_PALETTE[idx]


# A*路径规划数据加载器（单例模式，懒加载）
class AStarPathPlannerLoader:
    """
    A*路径规划器数据加载器
    懒加载地形数据和道路网络，避免启动时加载大文件
    """
    _instance: Optional['AStarPathPlannerLoader'] = None
    _terrain: Optional[TerrainData] = None
    _road_network: Optional[RoadNetwork] = None
    _planner: Optional[FixedAStarPathfinder] = None
    _initialized: bool = False
    _config: Optional[AStarConfig] = None
    
    def __new__(cls) -> 'AStarPathPlannerLoader':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def initialize(self) -> None:
        """初始化地形数据和道路网络"""
        if self._initialized:
            return

        logger.info("开始初始化A*路径规划器数据...")
        
        # 加载配置（严格失败）
        cfg_path: str = "config/config_astar.yaml"
        try:
            self._config = load_astar_config(cfg_path)
            logger.info(f"已加载A*配置: {cfg_path}")
        except Exception as e:
            logger.error(f"加载配置失败: {cfg_path}, 错误: {e}")
            raise
        
        # 加载地形数据
        dem_file: str = self._config.map_data.dem_file if self._config else "data/terrain/srtm_real_90m.tif"
        if not os.path.isabs(dem_file):
            dem_file = os.path.normpath(dem_file)
        try:
            self._terrain = TerrainData()
            self._terrain.load_dem_data(dem_file)
            logger.info(f"地形数据加载成功: {dem_file}")
        except Exception as e:
            logger.error(f"地形数据加载失败: {dem_file}, 错误: {e}")
            raise RuntimeError(f"无法加载地形数据: {e}") from e
        
        # 加载道路网络
        osm_file: str = self._config.map_data.osm_file if self._config else "data/osm/road_network.graphml"
        if not os.path.isabs(osm_file):
            osm_file = os.path.normpath(osm_file)
        if self._config is not None:
            bounds: Tuple[float, float, float, float] = self._config.map_data.bounds_tuple()
        else:
            bounds = (105.88, 38.27, 105.92, 38.30)
        try:
            self._road_network = RoadNetwork()
            self._road_network.load_osm_data(osm_file, bounds)
            logger.info(f"道路网络加载成功: {osm_file}")
        except Exception as e:
            logger.error(f"道路网络加载失败: {osm_file}, 错误: {e}")
            raise RuntimeError(f"无法加载道路网络: {e}") from e
        
        # 创建路径规划器
        self._planner = FixedAStarPathfinder(self._terrain, self._road_network)
        self._initialized = True
        logger.info("A*路径规划器初始化完成")
    
    def get_planner(self) -> FixedAStarPathfinder:
        """获取路径规划器实例"""
        if not self._initialized:
            self.initialize()
        return self._planner


# 全局路径规划器加载器实例
_astar_loader = AStarPathPlannerLoader()

# 全局仓储实例（用于DB查询）
_repo = Repository()
locations: List[Dict[str, Any]] = []  # 运行时从DB加载

def _refresh_locations_from_db() -> None:
    """从DB加载地点坐标，包含：
    - 保障来源：支援保障队（flag=0）
    - 保障对象：所有flag=1的部队
    """
    global locations
    locs: List[Dict[str, Any]] = []
    # 支援保障队（固定来源）
    support = _repo.get_troop_by_name_flag("支援保障队", 0)
    locs.append({"name": support.name, "longitude": support.longitude, "latitude": support.latitude})
    # 其他力量（目的地）
    others = _repo.get_troops_by_flag(1)
    for t in others:
        locs.append({"name": t.name, "longitude": t.longitude, "latitude": t.latitude})
    locations = locs
    logger.info(f"locations 加载完成: {len(locs)} 条")


def map_car_type_to_vehicle_capability(car_type: int) -> VehicleCapability:
    """
    将车辆类型ID映射到VehicleCapability
    
    Args:
        car_type: 车辆类型ID (0-99: 车辆, 100-199: 无人机, 200-299: 机器狗)
    
    Returns:
        VehicleCapability对象
    """
    if 0 <= car_type < 100:
        # 车辆类型：根据ID区分轻型/重型/履带
        if car_type <= 2:
            return get_vehicle_capability("light_vehicle")
        elif car_type <= 4:
            return get_vehicle_capability("heavy_vehicle")
        else:
            return get_vehicle_capability("tracked_vehicle")
    elif 100 <= car_type < 200:
        # 无人机
        return get_vehicle_capability("uav")
    elif 200 <= car_type < 300:
        # 机器狗
        return get_vehicle_capability("robot_dog")
    else:
        logger.warning(f"未知车辆类型: {car_type}, 使用默认轻型车辆")
        return get_vehicle_capability("light_vehicle")


def plan_path_with_astar(
    start: List[float],
    end: List[float],
    via_points: Optional[List[List[float]]],
    car_type: int,
    resolution: float = 0.002
) -> List[List[float]]:
    """
    使用A*算法规划路径（车辆）
    
    Args:
        start: 起点 [latitude, longitude]
        end: 终点 [latitude, longitude]
        via_points: 途径点列表 [[lat, lon], ...]，可以为None
        car_type: 车辆类型ID
        resolution: 搜索分辨率（度数），默认0.002约222米
    
    Returns:
        路径点列表 [[latitude, longitude], ...]
    
    Raises:
        RuntimeError: 路径规划失败
    """
    logger.info(f"开始A*路径规划: 起点{start}, 终点{end}, 车辆类型{car_type}")
    
    # 获取车辆能力
    vehicle: VehicleCapability = map_car_type_to_vehicle_capability(car_type)
    logger.info(f"车辆能力: {vehicle.name}, 类型: {vehicle.vehicle_type}")
    
    # 获取路径规划器
    planner: FixedAStarPathfinder = _astar_loader.get_planner()
    
    # 坐标转换：[lat, lon] -> (lon, lat)
    start_coord: Tuple[float, float] = (start[1], start[0])
    end_coord: Tuple[float, float] = (end[1], end[0])
    
    # 如果有途径点，分段规划
    if via_points and len(via_points) > 0:
        logger.info(f"途径点数量: {len(via_points)}")
        full_path: List[Tuple[float, float]] = []
        waypoints: List[Tuple[float, float]] = [start_coord]
        
        # 转换途径点坐标
        for via in via_points:
            waypoints.append((via[1], via[0]))
        waypoints.append(end_coord)
        
        # 分段规划
        for i in range(len(waypoints) - 1):
            segment_start: Tuple[float, float] = waypoints[i]
            segment_end: Tuple[float, float] = waypoints[i + 1]
            
            logger.info(f"规划第{i+1}段路径: {segment_start} -> {segment_end}")
            
            try:
                segment_path: List[Tuple[float, float]] = planner.find_path(
                    segment_start,
                    segment_end,
                    vehicle,
                    resolution=resolution
                )
            except Exception as e:
                logger.error(f"第{i+1}段路径规划失败: {e}")
                raise RuntimeError(f"A*路径规划失败 (第{i+1}段): {e}") from e
            
            if not segment_path:
                raise RuntimeError(f"A*未找到路径 (第{i+1}段): {segment_start} -> {segment_end}")
            
            logger.info(f"第{i+1}段路径点数: {len(segment_path)}")
            
            # 避免重复点
            if full_path and segment_path:
                segment_path = segment_path[1:]
            
            full_path.extend(segment_path)
        
        # 坐标转换：(lon, lat) -> [lat, lon]
        result: List[List[float]] = [[lat, lon] for lon, lat in full_path]
        logger.info(f"A*路径规划完成, 总点数: {len(result)}")
        return result
    
    else:
        # 直接规划
        logger.info("直接规划路径（无途径点）")
        
        try:
            path: List[Tuple[float, float]] = planner.find_path(
                start_coord,
                end_coord,
                vehicle,
                resolution=resolution
            )
        except Exception as e:
            logger.error(f"路径规划失败: {e}")
            raise RuntimeError(f"A*路径规划失败: {e}") from e
        
        if not path:
            raise RuntimeError(f"A*未找到路径: {start_coord} -> {end_coord}")
        
        # 坐标转换：(lon, lat) -> [lat, lon]
        result: List[List[float]] = [[lat, lon] for lon, lat in path]
        logger.info(f"A*路径规划完成, 总点数: {len(result)}")
        return result


def plan_dog_path_with_astar(
    start: List[float],
    end: List[float],
    dog_type: int,
    resolution: float = 0.002
) -> List[List[float]]:
    """
    使用A*算法规划机器狗路径
    
    Args:
        start: 起点 [longitude, latitude] (注意：机器狗使用lon在前)
        end: 终点 [longitude, latitude]
        dog_type: 机器狗类型ID (200-299)
        resolution: 搜索分辨率（度数），默认0.002约222米
    
    Returns:
        路径点列表 [[longitude, latitude], ...] (保持机器狗格式)
    
    Raises:
        RuntimeError: 路径规划失败
    """
    logger.info(f"开始机器狗A*路径规划: 起点{start}, 终点{end}, 机器狗类型{dog_type}")
    
    # 获取机器狗能力
    vehicle: VehicleCapability = map_car_type_to_vehicle_capability(dog_type)
    logger.info(f"机器狗能力: {vehicle.name}, 类型: {vehicle.vehicle_type}")
    
    # 获取路径规划器
    planner: FixedAStarPathfinder = _astar_loader.get_planner()
    
    # 坐标转换：[lon, lat] -> (lon, lat)
    start_coord: Tuple[float, float] = (start[0], start[1])
    end_coord: Tuple[float, float] = (end[0], end[1])
    
    logger.info(f"直接规划机器狗路径（无途径点）")
    
    try:
        path: List[Tuple[float, float]] = planner.find_path(
            start_coord,
            end_coord,
            vehicle,
            resolution=resolution
        )
    except Exception as e:
        logger.error(f"机器狗路径规划失败: {e}")
        raise RuntimeError(f"机器狗A*路径规划失败: {e}") from e
    
    if not path:
        raise RuntimeError(f"机器狗A*未找到路径: {start_coord} -> {end_coord}")
    
    # 坐标转换：(lon, lat) -> [lon, lat] (保持机器狗格式)
    result: List[List[float]] = [[lon, lat] for lon, lat in path]
    logger.info(f"机器狗A*路径规划完成, 总点数: {len(result)}")
    return result


def plan_uav_path_with_astar(
    start: List[float],
    end: List[float],
    uav_type: int,
    resolution: float = 0.002,
    interpolate_step_meters: float = 50.0
) -> List[List[float]]:
    """
    使用A*算法规划无人机路径
    
    Args:
        start: 起点 [longitude, latitude] (注意：无人机使用lon在前)
        end: 终点 [longitude, latitude]
        uav_type: 无人机类型ID (100-199)
        resolution: 搜索分辨率（度数），默认0.002约222米
    
    Returns:
        路径点列表 [[longitude, latitude], ...] (保持无人机格式)
    
    Raises:
        RuntimeError: 路径规划失败
    """
    logger.info(f"开始无人机A*路径规划: 起点{start}, 终点{end}, 无人机类型{uav_type}")
    
    # 获取无人机能力
    vehicle: VehicleCapability = map_car_type_to_vehicle_capability(uav_type)
    logger.info(f"无人机能力: {vehicle.name}, 类型: {vehicle.vehicle_type}")
    
    # 获取路径规划器
    planner: FixedAStarPathfinder = _astar_loader.get_planner()
    
    # 坐标转换：[lon, lat] -> (lon, lat)
    start_coord: Tuple[float, float] = (start[0], start[1])
    end_coord: Tuple[float, float] = (end[0], end[1])
    
    logger.info(f"直接规划无人机路径（无途径点）")
    
    try:
        path: List[Tuple[float, float]] = planner.find_path(
            start_coord,
            end_coord,
            vehicle,
            resolution=resolution
        )
    except Exception as e:
        logger.error(f"无人机路径规划失败: {e}")
        raise RuntimeError(f"无人机A*路径规划失败: {e}") from e

    if not path:
        raise RuntimeError(f"无人机A*未找到路径: {start_coord} -> {end_coord}")

    # 按直飞语义对路径进行均匀插值，使显示更平滑、点更稠密
    def _interpolate_path_points(src: List[Tuple[float, float]], step_m: float) -> List[Tuple[float, float]]:
        """沿路径按固定步长（米）插值，保持首尾点。
        - 采用局部近似：1度≈111000米，在任务区域内误差可接受。
        - 针对无人机直飞，仅用于展示与后续采样，不改变A*结果语义。
        """
        if step_m <= 0.0 or len(src) < 2:
            return src
        out: List[Tuple[float, float]] = []
        for i in range(len(src) - 1):
            x1, y1 = src[i]
            x2, y2 = src[i + 1]
            dx_deg = x2 - x1
            dy_deg = y2 - y1
            dx_m = dx_deg * 111000.0
            dy_m = dy_deg * 111000.0
            dist_m = math.hypot(dx_m, dy_m)
            out.append((x1, y1))
            if dist_m <= step_m:
                continue
            steps = int(dist_m // step_m)
            for k in range(1, steps + 1):
                t = (k * step_m) / dist_m
                nx = x1 + dx_deg * t
                ny = y1 + dy_deg * t
                out.append((nx, ny))
        out.append(src[-1])
        return out

    dense_path: List[Tuple[float, float]] = _interpolate_path_points(path, interpolate_step_meters)
    if len(dense_path) != len(path):
        logger.info(
            f"无人机路径插值: 步长{interpolate_step_meters:.1f}米, 原始{len(path)}点 -> 插值后{len(dense_path)}点"
        )

    # 坐标转换：(lon, lat) -> [lon, lat] (保持无人机格式)
    result: List[List[float]] = [[lon, lat] for lon, lat in dense_path]
    logger.info(f"无人机A*路径规划完成, 总点数: {len(result)}")
    return result


# 栈数据结构，用于存储剩余空间
class Stack:
    def __init__(self):
        self.data = []

    def empty(self):
        return len(self.data) == 0

    def not_empty(self):
        return len(self.data) > 0

    def pop(self):
        return self.data.pop() if len(self.data) > 0 else None

    def push(self, *items):
        for item in items:
            self.data.append(item)

    def top(self):
        return self.data[len(self.data) - 1] if len(self.data) > 0 else None

    def clear(self):
        self.data.clear()

    def size(self):
        return len(self.data)


# 箱子类
class Box:
    def __init__(self, lx, ly, lz, type=0):
        # 长
        self.lx = lx
        # 宽
        self.ly = ly
        # 高
        self.lz = lz
        # 类型
        self.type = type

    def __str__(self):
        return "lx: {}, ly: {}, lz: {}, type: {}".format(self.lx, self.ly, self.lz, self.type)


# 剩余空间类
class Space:
    def __init__(self, x, y, z, lx, ly, lz, origin=None):
        # 坐标
        self.x = x
        self.y = y
        self.z = z
        # 长
        self.lx = lx
        # 宽
        self.ly = ly
        # 高
        self.lz = lz
        # 表示从哪个剩余空间切割而来
        self.origin = origin

    def __str__(self):
        return "x:{},y:{},z:{},lx:{},ly:{},lz:{}".format(self.x, self.y, self.z, self.lx, self.ly, self.lz)

    def __eq__(self, other):
        return self.x == other.x and self.y == other.y and self.z == other.z and self.lx == other.lx and self.ly == other.ly and self.lz == other.lz


# 装箱问题类
class Problem:
    def __init__(self, box_lists, container: Space, num_list=[]):
        # 容器
        self.container = container
        # 箱子列表，长、宽、高、类型（动态包含所有定义的箱型，包括特殊物资箱7）
        self.box_list = []
        for t, dims in sorted(box_lists.items(), key=lambda x: x[0]):
            self.box_list.append(Box(dims[0], dims[1], dims[2], t))
        # 箱子对应的数量
        self.num_list = num_list


# 块类
class Block:
    def __init__(self, lx, ly, lz, require_list=[], children=[], direction=None):
        # 长
        self.lx = lx
        # 宽
        self.ly = ly
        # 高
        self.lz = lz
        # 需要的物品数量
        self.require_list = require_list
        # 体积
        self.volume = 0
        # 子块列表，简单块的子块列表为空
        self.children = children
        # 复合块子块的合并方向
        self.direction = direction
        # 顶部可放置矩形尺寸
        self.ax = 0
        self.ay = 0
        # 复杂度，复合次数
        self.times = 0
        # 适应度，块选择时使用
        self.fitness = 0

    def __str__(self):
        return "lx: %s, ly: %s, lz: %s, volume: %s, ax: %s, ay: %s, times:%s, fitness: %s, require: %s, children: " \
               "%s, direction: %s" % (
                   self.lx, self.ly, self.lz, self.volume, self.ax, self.ay, self.times, self.fitness,
                   self.require_list,
                   self.children, self.direction)

    def __eq__(self, other):
        return self.lx == other.lx and self.ly == other.ly and self.lz == other.lz and self.ax == other.ax and self.ay == self.ay and (
                np.array(self.require_list) == np.array(other.require_list)).all()

    def __hash__(self):
        return hash(",".join([str(self.lx), str(self.ly), str(self.lz), str(self.ax), str(self.ay),
                              ",".join([str(r) for r in self.require_list])]))


# 放置类
class Place:
    def __init__(self, space: Space, block: Block):
        # 空间
        self.space = space
        # 块
        self.block = block

    def __eq__(self, other):
        return self.space == other.space and self.block == other.block


# 装箱状态类
class PackingState:
    def __init__(self, plan_list=[], space_stack: Stack = Stack(), avail_list=[]):
        # 已生成的装箱方案列表
        self.plan_list = plan_list
        # 剩余空间堆栈
        self.space_stack = space_stack
        # 剩余可用箱体数量
        self.avail_list = avail_list
        # 已装载物品总体积
        self.volume = 0
        # 最终装载物品的总体积的评估值
        self.volume_complete = 0


# 合并块时通用校验项目
def combine_common_check(combine: Block, container: Space, num_list):
    # 合共块尺寸不得大于容器尺寸
    if combine.lx > container.lx:
        return False
    if combine.ly > container.ly:
        return False
    if combine.lz > container.lz:
        return False
    # 合共块需要的箱子数量不得大于箱子总的数量
    if (np.array(combine.require_list) > np.array(num_list)).any():
        return False
    # 合并块的填充体积不得小于最小填充率
    if combine.volume / (combine.lx * combine.ly * combine.lz) < MIN_FILL_RATE:
        return False
    # 合并块的顶部可放置矩形必须足够大
    if (combine.ax * combine.ay) / (combine.lx * combine.ly) < MIN_AREA_RATE:
        return False
    # 合并块的复杂度不得超过最大复杂度
    if combine.times > MAX_TIMES:
        return False
    return True


# 合并块时通用合并项目
def combine_common(a: Block, b: Block, combine: Block):
    # 合并块的需求箱子数量
    combine.require_list = (np.array(a.require_list) + np.array(b.require_list)).tolist()
    # 合并填充体积
    combine.volume = a.volume + b.volume
    # 构建父子关系
    combine.children = [a, b]
    # 合并后的复杂度
    combine.times = max(a.times, b.times) + 1


# 生成简单块
def gen_simple_block(container, box_list, num_list):
    block_table = []
    for box in box_list:
        max_count = num_list[box.type]
        max_nx = int(max_count)
        for nx in range(1, max_nx + 1):
            max_ny = int(max_count // nx)
            for ny in range(1, max_ny + 1):
                max_nz = int(max_count // (nx * ny))
                for nz in range(1, max_nz + 1):
                    if box.lx * nx <= container.lx and box.ly * ny <= container.ly and box.lz * nz <= container.lz:
                        # 该简单块需要的立体箱子数量
                        requires = np.full_like(num_list, 0)  # 创建一个与 num_list 形状相同的全0数组
                        requires[box.type] = nx * ny * nz
                        # 简单块
                        block = Block(box.lx * nx, box.ly * ny, box.lz * nz, requires)
                        # 顶部可放置矩形
                        block.ax = box.lx * nx
                        block.ay = box.ly * ny
                        # 简单块填充体积
                        block.volume = box.lx * nx * box.ly * ny * box.lz * nz
                        # 简单块复杂度
                        block.times = 0
                        block_table.append(block)
    return sorted(block_table, key=lambda x: x.volume, reverse=True)


# 生成复合块
def gen_complex_block(container, box_list, num_list):
    # 先生成简单块
    block_table = gen_simple_block(container, box_list, num_list)
    for times in range(MAX_TIMES):
        new_block_table = []
        # 循环所有简单块，两两配对
        for i in np.arange(0, len(block_table)):
            # 第一个简单块
            a = block_table[i]
            for j in np.arange(0, len(block_table)):
                # 简单块不跟自己复合
                if j == i:
                    continue
                # 第二个简单块
                b = block_table[j]
                # 复杂度满足当前复杂度
                if a.times == times or b.times == times:
                    c = Block(0, 0, 0)
                    # 按x轴方向复合
                    if a.ax == a.lx and b.ax == b.lx and a.lz == b.lz:
                        c.direction = "x"
                        c.ax = a.ax + b.ax
                        c.ay = min(a.ay, b.ay)
                        c.lx = a.lx + b.lx
                        c.ly = max(a.ly, b.ly)
                        c.lz = a.lz
                        combine_common(a, b, c)
                        if combine_common_check(c, container, num_list):
                            new_block_table.append(c)
                            continue
                    # 按y轴方向复合
                    if a.ay == a.ly and b.ay == b.ly and a.lz == b.lz:
                        c.direction = "y"
                        c.ax = min(a.ax, b.ax)
                        c.ay = a.ay + b.ay
                        c.lx = max(a.lx, b.lx)
                        c.ly = a.ly + b.ly
                        c.lz = a.lz
                        combine_common(a, b, c)
                        if combine_common_check(c, container, num_list):
                            new_block_table.append(c)
                            continue
                    # 按z轴方向复合
                    if a.ax >= b.lx and a.ay >= b.ly:
                        c.direction = "z"
                        c.ax = b.ax
                        c.ay = b.ay
                        c.lx = a.lx
                        c.ly = a.ly
                        c.lz = a.lz + b.lz
                        combine_common(a, b, c)
                        if combine_common_check(c, container, num_list):
                            new_block_table.append(c)
                            continue
        # 加入新生成的复合块
        block_table = block_table + new_block_table
        # 去重，拥有相同三边长度、物品需求和顶部可放置矩形的复合块被视为等价块，重复生成的等价块将被忽略
        block_table = list(set(block_table))
    # 按填充体积对复合块进行排序
    return sorted(block_table, key=lambda x: x.volume, reverse=True)


# 生成可行块列表
def gen_block_list(space: Space, avail, block_table):
    block_list = []
    for block in block_table:
        # 块中需要的箱子需求数量必须小于当前待装箱的箱子数量
        # 块的尺寸必须小于放置空间尺寸
        if (np.array(block.require_list) <= np.array(avail)).all() and \
                block.lx <= space.lx and block.ly <= space.ly and block.lz <= space.lz:
            block_list.append(block)
    return block_list


# 裁切出新的剩余空间（有稳定性约束）
def gen_residual_space(space: Space, block: Block, box_list=[]):
    # 三个维度的剩余尺寸
    rmx = space.lx - block.lx
    rmy = space.ly - block.ly
    rmz = space.lz - block.lz
    # 三个新裁切出的剩余空间（按入栈顺序依次返回）
    if rmx >= rmy:
        # 可转移空间归属于x轴切割空间
        drs_x = Space(space.x + block.lx, space.y, space.z, rmx, space.ly, space.lz, space)
        drs_y = Space(space.x, space.y + block.ly, space.z, block.lx, rmy, space.lz, space)
        drs_z = Space(space.x, space.y, space.z + block.lz, block.ax, block.ay, rmz, None)
        return drs_z, drs_y, drs_x
    else:
        # 可转移空间归属于y轴切割空间
        drs_x = Space(space.x + block.lx, space.y, space.z, rmx, block.ly, space.lz, space)
        drs_y = Space(space.x, space.y + block.ly, space.z, space.lx, rmy, space.lz, space)
        drs_z = Space(space.x, space.y, space.z + block.lz, block.ax, block.ay, rmz, None)
        return drs_z, drs_x, drs_y


# 空间转移
def transfer_space(space: Space, space_stack: Stack):
    # 仅剩一个空间的话，直接弹出
    if space_stack.size() <= 1:
        space_stack.pop()
        return None
    # 待转移空间的原始空间
    discard = space
    # 目标空间
    space_stack.pop()
    target = space_stack.top()
    # 将可转移的空间转移给目标空间
    if discard.origin is not None and target.origin is not None and discard.origin == target.origin:
        new_target = copy.deepcopy(target)
        # 可转移空间原先归属于y轴切割空间的情况
        if discard.lx == discard.origin.lx:
            new_target.ly = discard.origin.ly
        # 可转移空间原来归属于x轴切割空间的情况
        elif discard.ly == discard.origin.ly:
            new_target.lx = discard.origin.lx
        else:
            return None
        space_stack.pop()
        space_stack.push(new_target)
        # 返回未发生转移之前的目标空间
        return target
    return None


# 还原空间转移
def transfer_space_back(space: Space, space_stack: Stack, revert_space: Space):
    space_stack.pop()
    space_stack.push(revert_space)
    space_stack.push(space)


# 块放置算法
def place_block(ps: PackingState, block: Block):
    # 栈顶剩余空间
    space = ps.space_stack.pop()
    # 更新可用箱体数目
    ps.avail_list = (np.array(ps.avail_list) - np.array(block.require_list)).tolist()
    # 更新放置计划
    place = Place(space, block)
    ps.plan_list.append(place)
    # 更新体积利用率
    ps.volume = ps.volume + block.volume
    # 压入新的剩余空间
    cuboid1, cuboid2, cuboid3 = gen_residual_space(space, block)
    ps.space_stack.push(cuboid1, cuboid2, cuboid3)
    # 返回临时生成的放置
    return place


# 块移除算法
def remove_block(ps: PackingState, block: Block, place: Place, space: Space):
    # 还原可用箱体数目
    ps.avail_list = (np.array(ps.avail_list) + np.array(block.require_list)).tolist()
    # 还原排样计划
    ps.plan_list.remove(place)
    # 还原体积利用率
    ps.volume = ps.volume - block.volume
    # 移除在此之前裁切出的新空间
    for _ in range(3):
        ps.space_stack.pop()
    # 还原之前的空间
    ps.space_stack.push(space)


# 补全放置方案
def complete(ps: PackingState, block_table):
    # 不对当前的放置状态进行修改
    tmp = copy.deepcopy(ps)
    while tmp.space_stack.not_empty():
        # 栈顶空间
        space = tmp.space_stack.top()
        # 可用块列表
        block_list = gen_block_list(space, ps.avail_list, block_table)
        if len(block_list) > 0:
            # 放置块
            place_block(tmp, block_list[0])
        else:
            # 空间转移
            transfer_space(space, tmp.space_stack)
    # 补全后的使用体积
    ps.volume_complete = tmp.volume


# 带深度限制的深度优先搜索算法
def depth_first_search(ps: PackingState, depth, branch, block_table):
    global tmp_best_ps
    if depth != 0:
        space = ps.space_stack.top()
        block_list = gen_block_list(space, ps.avail_list, block_table)
        if len(block_list) > 0:
            # 遍历所有分支
            for i in range(min(branch, len(block_list))):
                # 放置块
                place = place_block(ps, block_list[i])
                # 放置下一个块
                depth_first_search(ps, depth - 1, branch, block_table)
                # 移除刚才添加的块
                remove_block(ps, block_list[i], place, space)
        else:
            # 转移空间
            old_target = transfer_space(space, ps.space_stack)
            if old_target:
                # 放置下一个块
                depth_first_search(ps, depth, branch, block_table)
                # 还原转移空间
                transfer_space_back(space, ps.space_stack, old_target)
    else:
        # 补全该方案
        complete(ps, block_table)
        # 更新最优解
        if ps.volume_complete > tmp_best_ps.volume_complete:
            tmp_best_ps = copy.deepcopy(ps)


# 评价某个块
def estimate(ps: PackingState, block_table, search_params):
    # 空的放置方案
    global tmp_best_ps
    # tmp_best_ps = PackingState()
    tmp_best_ps = PackingState([], Stack(), [])
    # 开始深度优先搜索
    depth_first_search(ps, MAX_DEPTH, MAX_BRANCH, block_table)
    return tmp_best_ps.volume_complete


# 查找下一个可行块
def find_next_block(ps: PackingState, block_list, block_table, search_params):
    # # 最优适应度
    # best_fitness = 0
    # # 初始化最优块为第一个块（填充体积最大的块）
    # best_block = block_list[0]
    # # 遍历所有可行块
    # for block in tqdm(block_list):
    #     # 栈顶空间
    #     space = ps.space_stack.top()
    #     # 放置块
    #     place = place_block(ps, block)
    #     # 评价值
    #     fitness = estimate(ps, block_table, search_params)
    #     # 移除刚才添加的块
    #     remove_block(ps, block, place, space)
    #     # 更新最优解
    #     if fitness > best_fitness:
    #         best_fitness = fitness
    #         best_block = block
    # return best_block
    # 采用贪心算法，直接返回填充体积最大的块
    return block_list[0]


# 递归构建箱体坐标，用于绘图
def build_box_position(block, init_pos, box_list):
    # 遇到简单块时进行坐标计算
    if len(block.children) <= 0 and block.times == 0:
        # 箱体类型索引
        box_idx = (np.array(block.require_list) > 0).tolist().index(True)
        if box_idx > -1:
            # 所需箱体
            box = box_list[box_idx]
            # 箱体的相对坐标
            nx = block.lx / box.lx
            ny = block.ly / box.ly
            nz = block.lz / box.lz
            x_list = (np.arange(0, nx) * box.lx).tolist()
            y_list = (np.arange(0, ny) * box.ly).tolist()
            z_list = (np.arange(0, nz) * box.lz).tolist()
            # 箱体的绝对坐标
            dimensions = (np.array([x for x in product(x_list, y_list, z_list)]) + np.array(
                [init_pos[0], init_pos[1], init_pos[2]])).tolist()
            return sorted([d + [box.lx, box.ly, box.lz] for d in dimensions], key=lambda x: (x[0], x[1], x[2]))
        return []

    pos = []
    for child in block.children:
        pos += build_box_position(child, (init_pos[0], init_pos[1], init_pos[2]), box_list)
        # 根据子块的复合方向，确定下一个子块的左后下角坐标
        if block.direction == "x":
            init_pos = (init_pos[0] + child.lx, init_pos[1], init_pos[2])
        elif block.direction == "y":
            init_pos = (init_pos[0], init_pos[1] + child.ly, init_pos[2])
        elif block.direction == "z":
            init_pos = (init_pos[0], init_pos[1], init_pos[2] + child.lz)
    return pos


# 绘制立方体边框
def plot_linear_cube(ax, x, y, z, dx, dy, dz, color='red', linestyle=None):
    xx = [x, x, x + dx, x + dx, x]
    yy = [y, y + dy, y + dy, y, y]
    kwargs = {"alpha": 1, "color": color, "linewidth": 2.5, "zorder": 2}
    if linestyle:
        kwargs["linestyle"] = linestyle
    ax.plot3D(xx, yy, [z] * 5, **kwargs)
    ax.plot3D(xx, yy, [z + dz] * 5, **kwargs)
    ax.plot3D([x, x], [y, y], [z, z + dz], **kwargs)
    ax.plot3D([x, x], [y + dy, y + dy], [z, z + dz], **kwargs)
    ax.plot3D([x + dx, x + dx], [y + dy, y + dy], [z, z + dz], **kwargs)
    ax.plot3D([x + dx, x + dx], [y, y], [z, z + dz], **kwargs)


# 立方体，生成立方体的顶点数据
def cuboid_data2(o, size=(1, 1, 1)):
    X = [[[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0]],
         [[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]],
         [[1, 0, 1], [1, 0, 0], [1, 1, 0], [1, 1, 1]],
         [[0, 0, 1], [0, 0, 0], [0, 1, 0], [0, 1, 1]],
         [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]],
         [[0, 1, 1], [0, 0, 1], [1, 0, 1], [1, 1, 1]]]
    X = np.array(X).astype(float)
    for i in range(3):
        X[:, :, i] *= size[i]
    X += np.array(o)
    return X


# 绘制立方体，在三维空间中绘制多个立方体
def plotCubeAt2(positions, sizes=None, colors=None, **kwargs):
    if not isinstance(colors, (list, np.ndarray)):
        colors = ["C0"] * len(positions)
    if not isinstance(sizes, (list, np.ndarray)):
        sizes = [(1, 1, 1)] * len(positions)
    g = []
    for p, s, c in zip(positions, sizes, colors):
        g.append(cuboid_data2(p, size=s))
    if not g:
        return Poly3DCollection([], **kwargs)
    return Poly3DCollection(np.concatenate(g), facecolors=np.repeat(colors, 6), **kwargs)


# 绘制排样结果
def draw_packing_result(problem: Problem, ps: PackingState, protect_obj, car_type, material_required,
                        material_allocated):
    # 用于存储箱子详细信息的列表
    box_details = []
    # 定义三个不同的视角
    views = [
        {"elev": 30, "azim": 45, "name": "perspective"},  # 斜上方视角
        {"elev": 0, "azim": 0, "name": "front"},  # 正面视角
        {"elev": 90, "azim": 0, "name": "top"}  # 顶部视角
    ]
    # 生成时间戳（所有视角共用一个时间戳）
    t = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    # 存储所有视角的URL
    view_urls = []
    # 收集所有箱子信息（只需收集一次）
    all_positions = []
    all_sizes = []
    all_colors = []
    for p in ps.plan_list:
        # 箱子位置及尺寸
        box_pos = build_box_position(p.block, (p.space.x, p.space.y, p.space.z), problem.box_list)
        for bp in sorted(box_pos, key=lambda x: (x[0], x[1], x[2])):
            # 先确定箱子类型
            key_type = next((k for k, v in box_lists.items() if v == (bp[3], bp[4], bp[5])), None)
            # 收集箱子详细信息
            material_type = next((m for m, (b, _, _) in material_vol.items() if b == key_type), "未知物资")
            # 计算该箱子实际装载的物资数量
            if material_type != "未知物资" and material_required[material_type] > 0:
                box_vol = box_volume[key_type]
                material_vol_per_unit = material_vol[material_type][1]
                # 计算该箱子最多可以装载的物资数量
                # 如果是按基数计算的物资（如军柴油、轻柴油、战救药材），保留一位小数（0.333取0.3）；其它的，5.7取5
                if material_type in ["军柴油", "轻柴油", "战救药材"]:
                    max_items = (math.floor(
                        box_vol / material_vol_per_unit * 10) / 10) if material_vol_per_unit > 0 else 0
                else:
                    max_items = (math.floor(box_vol / material_vol_per_unit)) if material_vol_per_unit > 0 else 0
                # 计算实际装载的物资数量（考虑剩余需求量）
                remaining_need = material_required[material_type] - material_allocated[material_type]
                actual_items = min(max_items, remaining_need)
                # 确保不会分配超过需求的物资
                if actual_items <= 0:
                    actual_items = 0
                else:
                    material_allocated[material_type] += actual_items
                # 如果是按基数计算的物资（如军柴油、轻柴油、战救药材），保留一位小数
                if material_type in ["军柴油", "轻柴油", "战救药材"]:
                    actual_items = round(actual_items, 1)
                else:
                    actual_items = int(actual_items)
            else:
                actual_items = 0
            box_details.append({
                "position": [bp[0], bp[1], bp[2]],
                "size": [bp[3], bp[4], bp[5]],
                "color": get_color_for_box(key_type),
                "box_type": key_type,
                "material_type": material_type,
                "material_count": actual_items
            })
            # 同时收集绘图所需的数据
            all_positions.append((bp[0], bp[1], bp[2]))
            all_sizes.append((bp[3], bp[4], bp[5]))
            key_type = next((k for k, v in box_lists.items() if v == (bp[3], bp[4], bp[5])), None)
            all_colors.append(get_color_for_box(key_type))
    # 为每个视角创建并保存图像
    for view in views:
        # 创建新的图形和轴
        # fig = plt.figure(figsize=(10, 8))
        # ax1 = mplot3d.Axes3D(fig)
        fig = plt.figure()
        ax1 = mplot3d.Axes3D(fig)
        fig.add_axes(ax1)
        # 设置视角
        ax1.view_init(elev=view["elev"], azim=view["azim"])
        # 绘制容器
        plot_linear_cube(ax1, 0, 0, 0, problem.container.lx, problem.container.ly, problem.container.lz)
        # 绘制所有箱子
        pc = plotCubeAt2(all_positions, all_sizes, colors=all_colors, edgecolor="k")
        ax1.add_collection3d(pc)
        # --- 开始添加坐标轴标识 ---
        # 定义坐标轴的长度（基于容器尺寸）
        axis_len = max(problem.container.lx, problem.container.ly, problem.container.lz) * 1.2
        text_offset = axis_len * 1.1 # 文本标签的偏移量
        # 绘制X轴 (蓝色)
        # ax1.plot([0, axis_len], [0, 0], [0, 0], color='blue', linewidth=2.5)
        ax1.quiver(0, 0, 0, axis_len, 0, 0, color='blue', linewidth=3.0, arrow_length_ratio=0.07)
        ax1.text(text_offset, 0, 0, '车头方向', color='blue', fontsize=10, ha='center', va='center')
        # --- 结束添加坐标轴标识 ---
        
        # --- 添加图例 ---
        # 创建图例句柄和标签
        legend_handles = []
        legend_labels = []
        # 统计每种物资类型的装载数量
        material_counts = {}
        for detail in box_details:
            box_type = detail["box_type"]
            material_type = detail["material_type"]
            material_count = detail["material_count"]
            if material_type not in material_counts:
                material_counts[material_type] = 0
            material_counts[material_type] += material_count
        # 收集已经使用的箱子类型
        used_box_types = set()
        for detail in box_details:
            used_box_types.add(detail["box_type"])
        # 为每种使用的箱子类型创建图例
        for box_type in sorted(used_box_types):
            # 获取该箱子类型对应的物资类型
            material_type = next((m for m, (b, _, _) in material_vol.items() if b == box_type), "未知物资")
            color = get_color_for_box(box_type)
            # 创建一个小方块作为图例
            legend_handles.append(plt.Rectangle((0, 0), 1, 1, color=color, edgecolor='black'))
            # 如果有物资装载，显示物资名称和装载数量
            if material_type != "未知物资" and material_type in material_counts:
                # 对于军柴油、轻柴油、战救药材，显示小数点后一位
                if material_type in ["军柴油", "轻柴油", "战救药材"]:
                    count_str = f"{material_counts[material_type]:.1f}"
                else:
                    count_str = f"{int(material_counts[material_type])}"
                # legend_labels.append(f"{material_type} ({count_str}份)")
                legend_labels.append(f"{material_type}")
            else:
                legend_labels.append(f"箱子类型{box_type}")
        # 添加图例到图表
        if legend_handles:
            # 根据视角调整图例位置
            if view["name"] == "top":
                legend_loc = 'upper left'
                bbox_to_anchor = (0, 1)
            else:
                legend_loc = 'upper right'
                bbox_to_anchor = (1, 1)
            # 创建图例，设置边框和背景色以增强可读性
            legend = ax1.legend(legend_handles, legend_labels, loc=legend_loc, 
                              bbox_to_anchor=bbox_to_anchor, fontsize=5, 
                              framealpha=0.8, facecolor='white', edgecolor='gray')
            # legend.set_title("装载物资类型及数量", prop={'weight':'bold', 'size':5})
            legend.set_title("装载物资类型", prop={'weight':'bold', 'size':5})
        # --- 结束添加图例 ---
        
        # # 设置图表标题和轴标签
        # plt.title(f"{protect_obj}-{view['name']}")
        # ax1.set_xlabel('X轴')
        # ax1.set_ylabel('Y轴')
        # ax1.set_zlabel('Z轴')
        # # 设置坐标轴范围，确保比例一致
        # max_range = max(problem.container.lx, problem.container.ly, problem.container.lz)
        # ax1.set_xlim(0, max_range)
        # ax1.set_ylim(0, max_range)
        # ax1.set_zlim(0, max_range)
        # 保存图片到内存中的字节流
        img_bytes = io.BytesIO()
        plt.savefig(img_bytes, format='png', dpi=300)
        img_bytes.seek(0)  # 移动到字节流的开头
        # 生成文件名
        filename = f"3d_fig_{t}_{protect_obj}_cartype{car_type}_{view['name']}.png"
        # 将图片上传到 MinIO
        try:
            # 仅在需要上传时建立连接并确保桶存在
            minio_client = _get_minio_client()
            if not minio_client.bucket_exists(MINIO_BUCKET):
                minio_client.make_bucket(MINIO_BUCKET)
            minio_client.put_object(
                bucket_name=MINIO_BUCKET,
                object_name=filename,
                data=img_bytes,
                length=img_bytes.getbuffer().nbytes,
                content_type='image/png'
            )
            # 获取图片的 URL
            url = minio_client.presigned_get_object(MINIO_BUCKET, filename)
            view_urls.append(url)
        except Exception as e:
            print(f"Error uploading image for view {view['name']}: {e}") \
                # 关闭图形，释放内存
        plt.close(fig)
    # 返回所有视角的URL和箱子详细信息
    return view_urls, box_details


# 基本启发式算法，只用于得到箱子的摆放方案，不画示意图
def basic_heuristic_simple(is_complex, search_params, problem: Problem):
    if is_complex:
        # 生成复合块
        block_table = gen_complex_block(problem.container, problem.box_list, problem.num_list)
    else:
        # 生成简单块
        block_table = gen_simple_block(problem.container, problem.box_list, problem.num_list)
    # 初始化排样状态
    ps = PackingState(plan_list=[], avail_list=problem.num_list)
    # 开始时，剩余空间堆栈中只有容器本身
    ps.space_stack.push(problem.container)
    # 所有剩余空间均转满，则停止
    while ps.space_stack.size() > 0:
        space = ps.space_stack.top()
        block_list = gen_block_list(space, ps.avail_list, block_table)
        if block_list:
            # 查找下一个近似最优块
            block = find_next_block(ps, block_list, block_table, search_params)
            # 弹出顶部剩余空间
            ps.space_stack.pop()
            # 更新可用物品数量
            ps.avail_list = (np.array(ps.avail_list) - np.array(block.require_list)).tolist()
            # 更新排样计划
            ps.plan_list.append(Place(space, block))
            # 更新已利用体积
            ps.volume = ps.volume + block.volume
            # 压入新裁切的剩余空间
            cuboid1, cuboid2, cuboid3 = gen_residual_space(space, block)
            ps.space_stack.push(cuboid1, cuboid2, cuboid3)
        else:
            # 转移剩余空间
            transfer_space(space, ps.space_stack)
    return ps


# 基本启发式算法
def basic_heuristic(is_complex, search_params, problem: Problem, protect_obj, car_type, material_required,
                    material_allocated):
    if is_complex:
        # 生成复合块
        block_table = gen_complex_block(problem.container, problem.box_list, problem.num_list)
    else:
        # 生成简单块
        block_table = gen_simple_block(problem.container, problem.box_list, problem.num_list)
    # 初始化排样状态
    ps = PackingState(plan_list=[], avail_list=problem.num_list)
    # 开始时，剩余空间堆栈中只有容器本身
    ps.space_stack.push(problem.container)
    # 所有剩余空间均转满，则停止
    while ps.space_stack.size() > 0:
        space = ps.space_stack.top()
        block_list = gen_block_list(space, ps.avail_list, block_table)
        if block_list:
            # 查找下一个近似最优块
            block = find_next_block(ps, block_list, block_table, search_params)
            # 弹出顶部剩余空间
            ps.space_stack.pop()
            # 更新可用物品数量
            ps.avail_list = (np.array(ps.avail_list) - np.array(block.require_list)).tolist()
            # 更新排样计划
            ps.plan_list.append(Place(space, block))
            # 更新已利用体积
            ps.volume = ps.volume + block.volume
            # 压入新裁切的剩余空间
            cuboid1, cuboid2, cuboid3 = gen_residual_space(space, block)
            ps.space_stack.push(cuboid1, cuboid2, cuboid3)
        else:
            # 转移剩余空间
            transfer_space(space, ps.space_stack)
    # # 打印剩余箱体和已使用容器的体积
    # print("remaining_box_num_list", ps.avail_list)
    # print("used_volume: ", ps.volume)
    # 绘制排样结果图
    pic_url, box_details = draw_packing_result(problem, ps, protect_obj, car_type, material_required,
                                               material_allocated)
    return ps, pic_url, box_details



# 判断车辆长宽高是否不小于箱子长宽高
def can_fit(container_, box):
    return container_.lx >= box[0] and container_.ly >= box[1] and container_.lz >= box[2]


# 宽松匹配：允许一定比例的尺寸差距（容器略小也可视为“可演示装载”）
TOLERANCE_RATIO = 0.2  # 允许最多20%的尺寸差距

def can_roughly_fit(container_: Space, box, tol: float = TOLERANCE_RATIO):
    # 若容器每个维度都不比箱子小太多（不超过 tol 比例），视为大致可放
    return (
        container_.lx + container_.lx * tol >= box[0] and
        container_.ly + container_.ly * tol >= box[1] and
        container_.lz + container_.lz * tol >= box[2]
    )


def _container_for_car_code(car_code: str) -> Tuple[Space, EquipmentCarRow]:
    """根据车辆编号从DB构建容器Space（单位mm）。字段缺失将抛出异常。"""
    car: EquipmentCarRow = _repo.get_equipment_car_by_code(car_code)
    if car.load_length is None or car.load_width is None or car.load_height is None:
        raise RuntimeError(f"equipment_cars 缺少容器尺寸: {car_code}")
    lx: int = int(round(car.load_length * 1000.0))
    ly: int = int(round(car.load_width * 1000.0))
    lz: int = int(round(car.load_height * 1000.0))
    if lx <= 0 or ly <= 0 or lz <= 0:
        raise RuntimeError(f"equipment_cars 容器尺寸非法(<=0): {car_code} -> {(lx, ly, lz)}")
    return Space(0, 0, 0, lx, ly, lz), car


# 计算每个车辆货柜能装载的箱子数量（已废弃，统一改用DB容器，不再按全局容器统计）。
def calculate_vehicle_counts(box_count):
    raise RuntimeError("calculate_vehicle_counts 已废弃：请使用基于具体车辆car_code的DB容器装箱逻辑")


# 依次考虑每个营地，根据物资信息生成需要用到的箱子类型对应数量、车辆类型对应数量
def get_box_car(material_information, box_and_car):
    boxes_dict = {}  # 营地编号、箱子编号、箱子数量
    if box_and_car:
        cars_dict = {}  # 营地编号、车辆编号、车辆数量
    # 用于统计的字典
    protect_object_material_sum = defaultdict(lambda: defaultdict(float))  # 嵌套字典
    # 遍历数据进行统计
    for item in material_information:
        guaranteeObject = item["guaranteeObject"]
        goodsName = item["goodsName"]
        material_num = item["number"]
        protect_object_material_sum[guaranteeObject][goodsName] += material_num
    # 依次考虑每个营地
    for guaranteeObject, material_sums in protect_object_material_sum.items():  # 当前营地编号，物资名称及所需数量
        print(f"guaranteeObject: {guaranteeObject}")
        sub_material_info = []
        for goodsName, total in material_sums.items():  # 物资名称，所需数量
            # 将“重伤病员”视为标准装载单元参与装箱（需在DB中建档，见 a_materials）
            sub_material_info.append({
                "guaranteeObject": guaranteeObject,
                "goodsName": goodsName,
                "number": total,
                "box_number": material_vol[goodsName][0],  # a_materials 提供的箱型id
                "volume_per_unit": material_vol[goodsName][1]  # 单位体积(m³)
            })
        # 计算每种物资的总需求体积
        for material in sub_material_info:
            material["total_volume"] = material["number"] * material["volume_per_unit"]
        # 计算每个物资需要的箱子数量
        box_count = {box: 0 for box in box_lists}
        for material in sub_material_info:
            box_number = material["box_number"]
            required_volume = material["total_volume"]
            # 根据每个物资的总体积除以箱子的体积，计算所需箱子数量
            box_needed = math.ceil(required_volume / box_volume[box_number])  # 向上取整，确保物资装完
            box_count[box_number] += box_needed
        # # 输出每个物资的数量及所需箱子数量
        # for material in sub_material_info:
        #     print(f"{material['goodsName']} - 数量: {material["number"]} - 总体积: {material['total_volume']} m³")
        # print("每个箱子的数量：")
        # for box, count in box_count.items():
        #     print(f"箱子 {box}: {count} 个")
        boxes_dict[guaranteeObject] = box_count  # 营地编号、箱子编号、箱子数量
        if box_and_car:
            vehicle_counts = calculate_vehicle_counts(box_count)  # 随机生成车辆分配方案
            # print("每辆车的数量：")
            # for car_n, count in vehicle_counts.items():
            #     print(f"车 {car_n}: {count} 辆")
            cars_dict[guaranteeObject] = vehicle_counts  # 营地编号、车辆编号、车辆数量
    print("*" * 100)
    if box_and_car:
        return boxes_dict, cars_dict
    else:
        return boxes_dict


# 生成路径
def get_paths(used_car_list, start_points, end_points, locations, final_car_type, final_routes, final_via_routes,
              protect_obj):
    # 已废弃：保留函数名避免旧调用处崩溃，但任何调用都会报错，禁止使用
    raise RuntimeError("get_paths 已废弃：请使用逐车DB容器+A*流程生成路径与可视化")
    # 实际使用到的车辆数量
    m = sum(used_car_list)
    # print("使用的车辆数量：{}".format(m))
    # 规划所得的所有车
    used_car_type_result = []
    for index1, value1 in enumerate(used_car_list):
        if value1 != 0:
            # 如果值不为零，将下标重复 value 次加入结果列表
            used_car_type_result.extend([index1] * value1)
    final_car_type[protect_obj] = used_car_type_result
    # 创建地图对象
    tiles = 'https://wprd01.is.autonavi.com/appmaptile?x={x}&y={y}&z={z}&lang=zh_cn&size=1&scl=1&style=7'
    map_obj = folium.Map(location=[27.8, 91.6], zoom_start=10, tiles=tiles, attr='高德-常规图')
    all_initial_routes = []  # 只包含起点、途径点、终点
    all_expanded_routes = []  # 除了起点、途径点、终点，还包括中途生成的点
    
    # 改进后的途径点选择逻辑
    def select_via_points(start, end):
        # 1. 计算起点到终点的方向和距离
        start_lon, start_lat = start['longitude'], start['latitude']
        end_lon, end_lat = end['longitude'], end['latitude']
        direction_lon = end_lon - start_lon
        direction_lat = end_lat - start_lat
        distance = math.sqrt(direction_lon**2 + direction_lat**2)
        # 2. 筛选合理的候选途径点
        candidate_points = []
        for loc in locations:
            if loc == start or loc == end:
                continue
            # 计算当前点到起点和终点的向量
            loc_lon, loc_lat = loc['longitude'], loc['latitude']
            vec_to_start = (start_lon - loc_lon, start_lat - loc_lat)
            vec_to_end = (end_lon - loc_lon, end_lat - loc_lat)
            # 计算点积判断是否在路径方向上
            dot_product = (direction_lon * (loc_lon - start_lon) + direction_lat * (loc_lat - start_lat))
            # 计算当前点到直线的垂直距离
            cross_product = abs(direction_lon * (loc_lat - start_lat) - direction_lat * (loc_lon - start_lon))
            perpendicular_distance = cross_product / distance if distance > 0 else float('inf')
            # 筛选条件：
            # - 在路径方向上 (dot_product > 0)
            # - 不在起点和终点连线的相反方向
            # - 距离路径不太远
            # - 不会使路径绕远路太多，点到起点的距离小于总距离的1.5倍
            if (dot_product > 0 and perpendicular_distance < 0.01 and
                math.sqrt((loc_lon - start_lon)**2 + (loc_lat - start_lat)**2) < distance * 1.5):
                candidate_points.append(loc)
        # 3. 按距离起点和终点的总距离排序，选择最优的2个点
        if candidate_points:
            candidate_points.sort(
                key=lambda loc: math.sqrt((loc['longitude'] - start_lon)**2 + 
                                        (loc['latitude'] - start_lat)**2) +
                            math.sqrt((loc['longitude'] - end_lon)**2 + 
                                        (loc['latitude'] - end_lat)**2)
            )
            return candidate_points[:2]
        else:
            # 4. 备选方案：选择2个不绕远路的点（确保有足够候选点）
            candidate_locations = [loc for loc in locations 
                                if loc not in [start, end] and 
                                math.sqrt((loc['longitude'] - start_lon)**2 + 
                                            (loc['latitude'] - start_lat)**2) < distance * 0.5]
            # 确保有足够的候选点
            if len(candidate_locations) >= 2:
                return random.sample(candidate_locations, 2)
            elif len(candidate_locations) == 1:
                return candidate_locations  # 返回唯一可用的点
                # # 如果只有1个候选点，再随机找1个点补足
                # other_points = [loc for loc in locations if loc not in [start, end] and loc not in candidate_locations]
                # if other_points:
                #     return candidate_locations + [random.choice(other_points)]
                # else:
                #     return candidate_locations  # 返回唯一可用的点
            else:  # 没有可用点，则智能生成虚拟途径点
                # 计算中点
                mid_lon = (start_lon + end_lon) / 2
                mid_lat = (start_lat + end_lat) / 2
                # 计算垂直方向向量
                if direction_lon != 0 or direction_lat != 0:
                    # 单位化方向向量
                    dir_mag = math.sqrt(direction_lon**2 + direction_lat**2)
                    unit_dir = (direction_lon/dir_mag, direction_lat/dir_mag)
                    # 计算垂直向量 (逆时针旋转90度)
                    perpendicular = (-unit_dir[1], unit_dir[0])
                    # 确定偏移距离 (总距离的10-20%)
                    offset_distance = distance * random.uniform(0.1, 0.2)
                    # 生成两个虚拟点：一个在上方，一个在下方
                    via1_lon = mid_lon + perpendicular[0] * offset_distance
                    via1_lat = mid_lat + perpendicular[1] * offset_distance
                    via2_lon = mid_lon - perpendicular[0] * offset_distance
                    via2_lat = mid_lat - perpendicular[1] * offset_distance
                    # 创建虚拟点对象
                    via1 = {
                        "name": f"虚拟点_{start['name']}-{end['name']}_1",
                        "longitude": via1_lon,
                        "latitude": via1_lat
                    }
                    via2 = {
                        "name": f"虚拟点_{start['name']}-{end['name']}_2",
                        "longitude": via2_lon,
                        "latitude": via2_lat
                    }
                    return [via1, via2]
                # # 如果没有候选点，随机选择2个非起点/终点的点
                # other_points = [loc for loc in locations if loc not in [start, end]]
                # if len(other_points) >= 2:
                #     return random.sample(other_points, 2)
                # elif len(other_points) == 1:
                #     return other_points  # 返回唯一可用的点
                # else:
                #     return []  # 没有可用点，返回空列表

    # 为每辆车生成路径并添加到地图
    for i in range(m):
        # 随机选择起点和终点
        start = random.choice(start_points)
        end = random.choice(end_points)
        # # 随机选择2个途径点，确保不与起点和终点重复
        # via_points = random.sample([x for x in locations if x not in [start, end]], 2)
        # 使用改进的算法选择合理的途径点
        via_points = select_via_points(start, end)
        # 途径点 [{'name': '基本保障队', 'longitude': xx, 'latitude': xx},...]
        if via_points is None:
            via_points = []  # 如果没有途径点，使用空列表
        path = [start, *via_points, end]
        all_initial_routes.append(path)
        # 为每辆车的路径添加颜色、大小和类型的差异
        color = ['blue', 'green', 'red', 'purple', 'orange']
        weight = [2, 4, 5, 6, 7]
        dash_array = ['loosely dotted', 'dash', 'dot', 'dashdot', 'solid']
        
        # 获取当前车辆类型
        current_car_type: int = used_car_type_result[i]
        
        # 提取路径坐标
        path_coordinates: List[List[float]] = [[point['latitude'], point['longitude']] for point in path]
        start_coord: List[float] = path_coordinates[0]
        end_coord: List[float] = path_coordinates[-1]
        via_coords: Optional[List[List[float]]] = path_coordinates[1:-1] if len(path_coordinates) > 2 else None
        
        # 使用A*算法规划路径
        try:
            expanded_routes: List[List[float]] = plan_path_with_astar(
                start=start_coord,
                end=end_coord,
                via_points=via_coords,
                car_type=current_car_type,
                resolution=0.002
            )
            logger.info(f"第{i+1}辆车(类型{current_car_type})路径规划成功，点数: {len(expanded_routes)}")
        except RuntimeError as e:
            logger.error(f"第{i+1}辆车(类型{current_car_type})路径规划失败: {e}")
            raise
        
        all_expanded_routes.append(expanded_routes)
        folium.PolyLine(expanded_routes, color=color[i], weight=weight[i], dash_array=dash_array[i]).add_to(map_obj)
        # 添加起点和终点标记
        folium.Marker([start['latitude'], start['longitude']], icon=folium.Icon(color='green')).add_to(map_obj)
        folium.Marker([end['latitude'], end['longitude']], icon=folium.Icon(color='red')).add_to(map_obj)
        # # 打印路径信息
        # print(
        #     f"第{i + 1}辆车的路径({len(expanded_routes)}): {start['name']} -> {via_points[0]['name']} -> {via_points[1]['name']} -> {end['name']}")
        # print(expanded_routes, "\n")
    final_via_routes[protect_obj] = all_initial_routes  # 规划所得的起点、途径点、终点
    final_routes[protect_obj] = all_expanded_routes  # 规划所得的所有路径
    # print("=" * 150)
    # # 保存地图为HTML文件
    # map_obj.save('map_{}.html'.format(time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())))


# 更新输入的 material_info 信息，更新物资数量并删除数量为零的物资信息
def update_material_info(material_info, remaining_urgent_material_info):
    updated_material_info = []
    # 将 material_info 转换为字典的字典，方便快速查找
    material_dict = {}
    for item in material_info:
        dest = item['guaranteeObject']
        goodsName = item['goodsName']
        if dest not in material_dict:
            material_dict[dest] = {}
        if goodsName in material_dict[dest]:
            material_dict[dest][goodsName] += item["number"]
        else:
            material_dict[dest][goodsName] = item["number"]
    # 处理 remaining_urgent_material_info
    for dest in remaining_urgent_material_info:
        if dest in material_dict:
            for goodsName, remaining_num in remaining_urgent_material_info[dest].items():
                if goodsName in material_dict[dest]:
                    # 更新物资数量
                    material_dict[dest][goodsName] = remaining_num
    # 重新生成 material_info，排除数量为零的情况
    for dest in material_dict:
        for goodsName, material_num in material_dict[dest].items():
            if material_num <= 0:
                continue
            # 检查原有的 material_info 是否有其他属性（如 guaranteeObject 等）
            # 这里假设其他属性均相同，只更新 material_num
            # 可以根据需要更新其他字段
            updated_material_info.append({
                "guaranteeObject": dest,
                "goodsName": goodsName,
                "number": material_num
            })
    return updated_material_info


# 无人机配载结果格式化输出
def format_output(schedule, remaining_demand):
    print("【无人机运输方案】")
    for idx, mission in enumerate(schedule, 1):
        print(f"无人机任务{idx}:")
        print(f"├─ 无人机类型: {mission.get('uav_type')}")
        if 'uav_name' in mission:
            print(f"├─ 无人机名称: {mission['uav_name']}")
        print(f"├─ 出发地: {mission['start']}")
        print(f"├─ 目的地: {mission['destination']}")
        print(f"└─ 载货明细:")
        for mat, info in mission["cargo"].items():
            print(f"   ├─ {mat} (ID:{info['id']}) × {info['amount']} 份")
        max_load_str = f"/{mission['max_load']}kg" if 'max_load' in mission else ""
        print(f"   └─ 载重利用率: {mission['used_load']:.1f}{max_load_str}")
    print("\n【无人机负责运输的剩余需求】")
    for destination in remaining_demand:
        print(f"目的地: {destination}")
        for mat, amount in remaining_demand[destination].items():
            if amount > 0:
                print(f"  {mat}: {amount:.1f} 份" if material_vol[mat][1] >= 0.1 else f"  {mat}: {amount} 份")


# 生成无人机配载方案
def uav_pack_plan(urgent_material_info, uav_info):
    # 分类物资类型
    decimal_materials = {"战救药材", "轻柴油", "军柴油"}  # 这几种物资的份数是精确到小数后一位的小数
    # 按目的地分组并处理格式
    demand_groups = defaultdict(list)
    for item in urgent_material_info:
        mat_name = item["goodsName"]
        demand = item["number"]
        m_id, _, m_weight = material_vol[mat_name]
        demand_groups[item["guaranteeObject"]].append({
            "name": mat_name,
            "id": m_id,
            "weight": m_weight,
            "demand": demand,
            "allow_decimal": mat_name in decimal_materials
        })
    # 无人机资源池（仅接受显式设备ID列表或单个ID；不接受纯数量，以避免硬编码和猜测）
    uav_pool = []
    for uav in uav_info:
        start_loc = uav.get("start_location")
        if not start_loc:
            raise RuntimeError("uav_pack_plan: 缺少start_location")
        ids: List[str] = []
        if isinstance(uav.get("ids"), list) and uav.get("ids"):
            ids = [str(x) for x in uav.get("ids")]
        elif isinstance(uav.get("id"), str):
            ids = [uav.get("id")]  # 单个ID
            if int(uav.get("car_num", 1)) != 1:
                raise RuntimeError("uav_pack_plan: 提供了单个id但car_num>1，请提供ids列表与数量一致")
        else:
            raise RuntimeError("uav_pack_plan: 无人机必须提供具体设备id或ids列表，不支持仅提供数量")
        # 将每台设备加入资源池（DB加载能力与容器）
        for dev_id in ids:
            row = _repo.get_equipment_car_by_code(dev_id)
            if row.type != 3:
                raise RuntimeError(f"设备{dev_id}不是无人机(type=3)")
            if row.load_weight is None or row.load_weight <= 0:
                raise RuntimeError(f"设备{dev_id}缺少载重(load_weight)")
            cont, _ = _container_for_car_code(dev_id)
            uav_pool.append({
                "id": dev_id,
                "type": uav["car_type"],
                "max_load": row.load_weight,
                "start_loc": start_loc,
                "container": cont,
                "name": row.name or dev_id
            })
    # 按载重降序排序无人机
    uav_pool.sort(key=lambda x: -x["max_load"])
    schedule = []
    remaining_demand = defaultdict(dict)
    # 处理每个目的地
    for destination in demand_groups:
        materials = demand_groups[destination]
        current_demand = {mat["name"]: mat["demand"] for mat in materials}
        # 尝试用每架无人机运输
        for uav in uav_pool[:]:  # 使用副本遍历
            if uav["max_load"] <= 0:
                continue
            used_load = 0
            cargo = {}
            # 优先运输重量大的物资
            sorted_mats = sorted(materials, key=lambda x: -x["weight"])
            for mat in sorted_mats:
                mat_name = mat["name"]
                if current_demand[mat_name] <= 0:
                    continue
                # 计算可运输量
                available_load = uav["max_load"] - used_load
                unit_weight = mat["weight"]
                max_units = available_load / unit_weight
                # 处理份数精度
                if mat["allow_decimal"]:
                    can_take = min(current_demand[mat_name], max_units)
                    can_take = round(can_take, 1)  # 保留1位小数
                else:
                    can_take = min(math.floor(current_demand[mat_name]), math.floor(max_units))
                if can_take > 0:
                    cargo[mat_name] = {
                        "id": mat["id"],
                        "amount": can_take,
                        "weight": can_take * unit_weight
                    }
                    used_load += can_take * unit_weight
                    current_demand[mat_name] -= can_take
                    current_demand[mat_name] = max(current_demand[mat_name], 0)
            if cargo:
                # 记录运输任务
                # 基于货物执行装箱计算，生成精确 box_details
                box_details = pack_box_details_for_device(uav["type"], destination, cargo, car_code=uav.get("id"), container=uav.get("container"))
                # 生成简单路径与起终点信息
                start_name = uav.get("start_loc")
                end_name = destination
                # 查找起点和终点，未找到则抛出异常
                s_idx = next((i for i, loc in enumerate(locations) if loc['name'] == start_name), None)
                e_idx = next((i for i, loc in enumerate(locations) if loc['name'] == end_name), None)
                if s_idx is None:
                    raise ValueError(f"未找到起点位置: {start_name}")
                if e_idx is None:
                    raise ValueError(f"未找到终点位置: {end_name}")
                sp = locations[s_idx]
                ep = locations[e_idx]
                simple_path = [[sp.get('longitude', 0), sp.get('latitude', 0)], [ep.get('longitude', 0), ep.get('latitude', 0)]]
                schedule.append({
                    "uav_type": uav["type"],
                    "uav_id": uav.get("id"),
                    "uav_name": uav.get("name"),
                    "start": start_name,
                    "destination": end_name,
                    "cargo": cargo,
                    "used_load": used_load,
                    "max_load": uav.get("max_load"),
                    "carImages": [],
                    "box_details": box_details,
                    "carPath": simple_path,
                    "start_point": {"name": sp.get('name', start_name), "longitude": sp.get('longitude', 0), "latitude": sp.get('latitude', 0)},
                    "end_point": {"name": ep.get('name', end_name), "longitude": ep.get('longitude', 0), "latitude": ep.get('latitude', 0)},
                    "carPassBy": []
                })
                # 从资源池移除已用无人机
                uav_pool.remove(uav)
        # 记录剩余需求
        for mat in materials:
            remaining_demand[destination][mat["name"]] = current_demand[mat["name"]]
    return schedule, remaining_demand


# 新增：设备分类处理函数
def classify_devices(end_items, custom_devices: Dict[Any, Any] = {}, vehicle_mapping: Optional[Dict[str, Any]] = None):
    """将设备按类型分类。优先使用DB车表equipment_cars进行车辆识别；其余必须在custom_devices中声明。"""
    # 不再使用硬编码车辆映射，vehicle_mapping 参数仅保留接口兼容
    
    traditional_vehicles = []  # 传统车辆 0-99
    uav_list = []             # 无人机 100-199  
    robot_dogs = []           # 机器狗 200-299
    
    # 从DB查询所有可能是车辆的编号
    codes: List[str] = [c for c in end_items if isinstance(c, str)]
    cars = _repo.get_equipment_cars_by_codes(codes) if codes else []
    car_index: Dict[str, Any] = {c.car_code: c for c in cars}

    for device_id in end_items:
        device_type = None
        location = None

        # 1) 先查DB车辆表，匹配车辆编号
        if isinstance(device_id, str) and device_id in car_index:
            car = car_index[device_id]
            # DB的type：1=车辆，2=机器狗；按内部语义映射到 car_type 空间
            if car.type == 1:
                device_type = 1  # 车辆（0-99区间内）
                location = "支援保障队"  # 保障来源固定
            elif car.type == 2:
                device_type = 200  # 机器狗（200-299）
                location = "支援保障队"
            elif car.type == 3:
                device_type = 100  # 无人机（100-199）
                location = "支援保障队"
            else:
                raise RuntimeError(f"未知车辆类型（equipment_cars.type）: {car.type} for {device_id}")

        # 2) 自定义设备（无人机/机器狗等）
        if device_id in custom_devices:
            device_info = custom_devices[device_id]
            # 确保device_info是字典
            if isinstance(device_info, dict):
                device_type = device_info.get("type")
                location = device_info.get("location", "第1保障群")
            else:
                # 如果不是字典，跳过此设备
                continue

        # 3) 不允许再进行猜测/兜底，若未知则抛错
        if device_type is None:
            raise RuntimeError(f"未知设备或未在DB/custom_devices定义: {device_id}")
        
        if device_type is not None:
            device_info = {"id": device_id, "type": device_type, "location": location}
            if device_type < 100:
                traditional_vehicles.append(device_info)
            elif 100 <= device_type < 200:
                uav_list.append(device_info)
            elif 200 <= device_type < 300:
                robot_dogs.append(device_info)
    
    return traditional_vehicles, uav_list, robot_dogs


# ========== 材料目录构建（从DB加载） ==========
def build_material_catalog(material_names: List[str]) -> Tuple[Dict[str, List[float]], Dict[int, Tuple[int, int, int]]]:
    """
    基于 a_materials 表构建 material_vol 与 box_lists。
    - material_vol: 名称 -> [box_id, volume(m^3), weight(kg)]
    - box_lists: box_id -> (lx_mm, ly_mm, lz_mm)
    要求：所有字段齐备，否则抛异常。
    """
    # 记录本次加载的物资名称（含重伤病员，重伤病员将通过DB档案建模为标准可装载单元）
    material_names = [n for n in material_names if n]
    logger.info(f"build_material_catalog 请求物资: count={len(material_names)}, names={material_names}")
    if not material_names:
        return {}, {}
    mats: List[MaterialRow] = _repo.get_materials_by_names(material_names)
    dims_to_box: Dict[Tuple[int, int, int], int] = {}
    box_lists: Dict[int, Tuple[int, int, int]] = {}
    material_vol_map: Dict[str, List[float]] = {}
    next_box_id: int = 0

    for m in mats:
        lx_mm = int(round(m.packaged_length * 1000.0))
        ly_mm = int(round(m.packaged_width * 1000.0))
        lz_mm = int(round(m.packaged_height * 1000.0))
        dims = (lx_mm, ly_mm, lz_mm)
        if any(d <= 0 for d in dims):
            raise RuntimeError(f"物资尺寸非法(<=0): {m.material_name} -> {dims}")
        if m.packaged_volume is None or m.packaged_weight is None:
            raise RuntimeError(f"物资体积/重量为空: {m.material_name}")
        if dims not in dims_to_box:
            box_id = next_box_id
            dims_to_box[dims] = box_id
            box_lists[box_id] = dims
            next_box_id += 1
        else:
            box_id = dims_to_box[dims]
        # 以整数 box_id 存储，避免后续字典键混淆
        material_vol_map[m.material_name] = [int(box_id), float(m.packaged_volume), float(m.packaged_weight)]

    return material_vol_map, box_lists


# 新增：机器狗处理函数
def process_robot_dogs(robot_dogs, material_info):
    """处理机器狗运输特殊物资"""
    dog_transport_plan = []
    remaining_material = copy.deepcopy(material_info)
    
    # 优先用机器狗运输特殊物资
    special_items = [item for item in material_info 
                     if item["goodsName"] == "特殊物资"]
    
    for dog in robot_dogs:
        if not special_items:
            break
        dev_id = dog.get("id")
        if not isinstance(dev_id, str):
            raise RuntimeError("process_robot_dogs: 缺少设备id")
        row = _repo.get_equipment_car_by_code(dev_id)
        if row.type != 2:
            raise RuntimeError(f"设备{dev_id}不是机器狗(type=2)")
        if row.load_weight is None or row.load_weight <= 0:
            raise RuntimeError(f"设备{dev_id}缺少载重(load_weight)")
        container, _row = _container_for_car_code(dev_id)
        max_load = float(row.load_weight)
        
        # 计算可装载量
        unit_weight = material_vol["特殊物资"][2]
        unit_volume = material_vol["特殊物资"][1]
        container_volume = container.lx * container.ly * container.lz / 1_000_000_000
        
        max_by_weight = int(max_load / unit_weight)
        max_by_volume = int(container_volume / unit_volume)
        can_carry = min(max_by_weight, max_by_volume)
        
        # 分配物资
        for item in special_items[:]:
            if can_carry <= 0:
                break
            
            carry_amount = min(can_carry, item["number"])
            # 基于货物执行装箱计算，生成精确 box_details（仅特殊物资）
            dog_box_details = pack_box_details_for_device(dog_type, item["guaranteeObject"], {"特殊物资": carry_amount}, car_code=dev_id, container=container)
            # 生成简单平滑路径（特殊物资阶段，车辆路径尚未生成，使用默认点数）
            # 查找起点和终点，未找到则抛出异常
            s_idx = next((i for i, loc in enumerate(locations) if loc['name'] == dog["location"]), None)
            e_idx = next((i for i, loc in enumerate(locations) if loc['name'] == item["guaranteeObject"]), None)
            if s_idx is None:
                raise ValueError(f"机器狗未找到起点位置: {dog['location']}")
            if e_idx is None:
                raise ValueError(f"机器狗未找到终点位置: {item['guaranteeObject']}")
            sp = locations[s_idx]
            ep = locations[e_idx]
            
            # 使用A*算法规划机器狗路径
            try:
                dog_path: List[List[float]] = plan_dog_path_with_astar(
                    start=[sp['longitude'], sp['latitude']],
                    end=[ep['longitude'], ep['latitude']],
                    dog_type=dog_type,
                    resolution=0.002
                )
                logger.info(f"机器狗{dev_id}(类型{dog_type})路径规划成功")
            except RuntimeError as e:
                logger.error(f"机器狗{dev_id}(类型{dog_type})路径规划失败: {e}")
                raise
            dog_transport_plan.append({
                "dog_id": dev_id,
                "dog_type": dog_type,
                "dog_name": (row.name if row and row.name else dev_id),
                "start": dog["location"],
                "destination": item["guaranteeObject"],
                "cargo": {"特殊物资": carry_amount},
                "used_load": carry_amount * unit_weight,
                "guaranteeType": "特种物资运输",
                "carImages": [],
                "box_details": dog_box_details,
                "carPath": dog_path,
                "start_point": {"name": sp.get('name', dog.get("location")), "longitude": sp.get('longitude', 0), "latitude": sp.get('latitude', 0)},
                "end_point": {"name": ep.get('name', item.get("guaranteeObject")), "longitude": ep.get('longitude', 0), "latitude": ep.get('latitude', 0)},
                "carPassBy": []
            })
            
            # 更新剩余需求
            item["number"] -= carry_amount
            if item["number"] <= 0:
                special_items.remove(item)
                # 从remaining_material中移除已完成的项
                remaining_material = [x for x in remaining_material 
                                     if not (x["guaranteeObject"] == item["guaranteeObject"] 
                                            and x["goodsName"] == "特殊物资")]
            else:
                # 更新remaining_material中的数量
                for rm in remaining_material:
                    if rm["guaranteeObject"] == item["guaranteeObject"] and rm["goodsName"] == "特殊物资":
                        rm["number"] = item["number"]
            
            can_carry -= carry_amount
    
    # 如仍有运力，尝试分配常规物资（轻小件优先）
    # 允许分配的常规物资（按轻到重排序）
    normal_priority = ["单兵急救盒", "生食", "野战食品", "战救药材"]
    decimal_materials = {"战救药材", "轻柴油", "军柴油"}
    # 按目的地分组当前剩余需求
    def group_remaining_by_dest(items):
        groups = defaultdict(dict)
        for it in items:
            dest = it.get("guaranteeObject")
            name = it.get("goodsName")
            num = it.get("number", 0)
            if dest and name and num > 0:
                groups[dest][name] = groups[dest].get(name, 0) + num
        return groups
    remaining_groups = group_remaining_by_dest(remaining_material)

    for dog in robot_dogs:
        dog_type = dog.get("type")
        dev_id = dog.get("id")
        if dog_type is None or not isinstance(dev_id, str):
            continue
        row = _repo.get_equipment_car_by_code(dev_id)
        if row.type != 2:
            continue
        if row.load_weight is None or row.load_weight <= 0:
            raise RuntimeError(f"设备{dev_id}缺少载重(load_weight)")
        container, _row = _container_for_car_code(dev_id)
        max_load = float(row.load_weight)
        unit_weights = {m: material_vol[m][2] for m in material_vol}
        unit_volumes = {m: material_vol[m][1] for m in material_vol}
        container_volume = container.lx * container.ly * container.lz / 1_000_000_000
        # 为该狗选择一个有需求的目的地
        chosen_dest = None
        for dest, needs in remaining_groups.items():
            if any(needs.get(mat, 0) > 0 for mat in normal_priority):
                chosen_dest = dest
                break
        if not chosen_dest:
            continue
        needs = remaining_groups[chosen_dest]
        used_weight = 0.0
        used_volume = 0.0
        cargo = {}
        for mat in normal_priority:
            demand = needs.get(mat, 0)
            if demand <= 0:
                continue
            uw = unit_weights.get(mat, 0)
            uv = unit_volumes.get(mat, 0)
            if uw <= 0 or uv <= 0:
                continue
            # 尺寸宽松匹配检查
            btype = material_vol[mat][0]
            if btype not in box_lists:
                continue
            if not can_roughly_fit(container, box_lists[btype]):
                continue
            # 受重量、体积与需求限制
            max_by_w = (max_load - used_weight) / uw if uw > 0 else 0
            max_by_v = (container_volume - used_volume) / uv if uv > 0 else 0
            max_units = max(0.0, min(max_by_w, max_by_v))
            if mat in decimal_materials:
                take = round(min(demand, max_units), 1)
            else:
                take = math.floor(min(demand, max_units))
            if take <= 0:
                continue
            # 更新装载与需求
            cargo[mat] = {"id": material_vol[mat][0], "amount": take, "weight": take * uw}
            used_weight += take * uw
            used_volume += take * uv
            # 从剩余中扣减
            needs[mat] -= take
            if needs[mat] < 0:
                needs[mat] = 0
        if cargo:
            # 生成装箱详情
            dog_box_details = pack_box_details_for_device(dog_type, chosen_dest, cargo, car_code=dev_id, container=container)
            # 生成平滑路径（默认参考点数）
            # 查找起点和终点，未找到则抛出异常
            dog_location = dog.get("location", "支援保障队")
            s_idx = next((i for i, loc in enumerate(locations) if loc['name'] == dog_location), None)
            e_idx = next((i for i, loc in enumerate(locations) if loc['name'] == chosen_dest), None)
            if s_idx is None:
                raise ValueError(f"机器狗未找到起点位置: {dog_location}")
            if e_idx is None:
                raise ValueError(f"机器狗未找到终点位置: {chosen_dest}")
            sp = locations[s_idx]
            ep = locations[e_idx]
            
            # 使用A*算法规划机器狗路径
            try:
                dog_path: List[List[float]] = plan_dog_path_with_astar(
                    start=[sp['longitude'], sp['latitude']],
                    end=[ep['longitude'], ep['latitude']],
                    dog_type=dog_type,
                    resolution=0.002
                )
                logger.info(f"机器狗{dog.get('id')}(类型{dog_type})路径规划成功")
            except RuntimeError as e:
                logger.error(f"机器狗{dog.get('id')}(类型{dog_type})路径规划失败: {e}")
                raise
            dog_transport_plan.append({
                "dog_id": dev_id,
                "dog_type": dog_type,
                "dog_name": (row.name if row and row.name else dev_id),
                "start": dog.get("location", "支援保障队"),
                "destination": chosen_dest,
                "cargo": cargo,
                "used_load": used_weight,
                "guaranteeType": "物资补给",
                "carImages": [],
                "box_details": dog_box_details,
                "carPath": dog_path,
                "start_point": {"name": sp.get('name', dog.get("location", "支援保障队")), "longitude": sp.get('longitude', 0), "latitude": sp.get('latitude', 0)},
                "end_point": {"name": ep.get('name', chosen_dest), "longitude": ep.get('longitude', 0), "latitude": ep.get('latitude', 0)},
                "carPassBy": []
            })
    # 将分配后的分组还原回列表格式
    updated_remaining = []
    for dest, needs in remaining_groups.items():
        for mat, num in needs.items():
            if num > 0:
                updated_remaining.append({
                    "guaranteeObject": dest,
                    "goodsName": mat,
                    "number": num
                })
    return dog_transport_plan, updated_remaining


# 定义一个函数来执行单次手动规划
def run_single_plan_manual(got_box_dic, material_info, delivery_car_info, kk2):
    # 新增：首先处理机器狗运输特殊物资
    robot_dog_info = [item for item in delivery_car_info if 200 <= item.get("car_type", 0) < 300]
    dog_transport_plan = []
    remaining_after_dog = material_info
    
    if robot_dog_info:
        # 从DB按起点拉取机器狗设备，按car_num分配；不足则报错
        dogs = []
        for dog_item in robot_dog_info:
            car_type = dog_item.get("car_type")
            start_loc = dog_item.get("start_location", "支援保障队")
            car_num = int(dog_item.get("car_num", 1) or 1)
            if car_type is None:
                continue
            troop = _repo.get_troop_by_name_flag(start_loc, 0)
            all_cars = _repo.get_equipment_cars_by_troops_id(troop.id)
            dog_codes = [c.car_code for c in all_cars if c.type == 2]
            if len(dog_codes) < car_num:
                raise RuntimeError(f"{start_loc} 机器狗数量不足，需求{car_num}，可用{len(dog_codes)}")
            for cid in dog_codes[:car_num]:
                dogs.append({"id": cid, "type": car_type, "location": start_loc})
        dog_transport_plan, remaining_after_dog = process_robot_dogs(dogs, material_info)
    
    # 提取出所需物资中急需物资 生食5、野战食品4、战救药材0、单兵急救盒1 的信息
    urgent_material_info = [item for item in remaining_after_dog if
                            item["goodsName"] in ["生食", "野战食品", "战救药材", "单兵急救盒"]]
    # 支援设备中的无人机信息（100-199）
    uav_info = [item for item in delivery_car_info if 100 <= item.get("car_type", 0) < 200]
    uav_transport_plan = []
    # 判断支援设备中是否有无人机，若有无人机，则先考虑用无人机
    if len(uav_info) > 0 and len(urgent_material_info) > 0:  # 支援设备中有无人机且有急需物资
        """
        uav_transport_plan：[{'uav_type': 101, 'start': '基本保障队', 'destination': '1营', 'cargo': {'野战食品': {'id': 4, 'amount': 10, 'weight': 16.0}, '生食': {'id': 5, 'amount': 20, 'weight': 20.0}}, 'used_load': 36.0}, {'uav_type': 101, 'start': '基本保障队', 'destination': '2营', 'cargo': {'战救药材': {'id': 0, 'amount': 0.9, 'weight': 4.5}, '单兵急救盒': {'id': 1, 'amount': 200, 'weight': 50.0}}, 'used_load': 54.5}]
        remaining_urgent_material_info：{'1营': {'生食': 0, '野战食品': 0}, '2营': {'战救药材': 0.0, '单兵急救盒': 0}}
        """
        uav_transport_plan, remaining_urgent_material_info = uav_pack_plan(urgent_material_info, uav_info)
        format_output(uav_transport_plan, remaining_urgent_material_info)
        # 更新传入的需要补充的物资信息material_info：保障对象，物资名称，物资数量
        material_info = update_material_info(material_info, remaining_urgent_material_info)
        # 为无人机任务分配真实设备ID（若提供），避免兜底重复
        used_uav_ids = set(m.get("uav_id") for m in uav_transport_plan if m.get("uav_id"))
        for mission in uav_transport_plan:
            if mission.get("uav_id"):
                continue
            start_loc = mission.get("start")
            utype = mission.get("uav_type")
            if not start_loc or utype is None:
                continue
            # 无DB映射时，保持未分配（无需兜底），如果需要固定ID，请通过 custom_devices 提供
    
    # 注意：不再从delivery_car_info中删除无人机和机器狗，让它们也能参与普通物资运输
    # 只过滤出传统车辆进行常规装箱
    traditional_delivery_car_info = [item for item in delivery_car_info if item.get("car_type", 0) < 100]
    print(f"更新后的传入信息\nmaterial_info: {material_info}\ndelivery_car_info: {traditional_delivery_car_info}")
    # 所有可支援的车辆的总数量
    input_cars_sum = sum([item.get("car_num", 0) for item in traditional_delivery_car_info])
    # 存储 出发地及其车辆类型和数量 的资源池
    start_delivery_car_sum = defaultdict(lambda: defaultdict(float))  # 各个出发地及其车辆类型和数量
    # 遍历输入的 出发地及其车辆类型和数量 数据进行统计
    for item in traditional_delivery_car_info:
        start_location = item.get("start_location")
        car_type = item.get("car_type")
        car_num = item.get("car_num", 0)
        # Skip if required fields are missing
        if start_location is None or car_type is None:
            continue
        # {'基本保障队': {0: 1.0, 6: 1.0, 2: 1.0}, '预备保障营': {0: 2.0}}
        start_delivery_car_sum[start_location][car_type] += car_num
    final_car_type = {}  # 规划所得的所有车
    final_routes = {}  # 规划所得的所有路径
    final_via_routes = {}  # 规划所得的起点、途径点、终点
    final_packing = {}  # 规划所得的所有装箱图片
    final_box_details = {}  # 规划所得的所有箱子详细信息
    final_results = []  # 规划所得的所有信息
    # 从DB构建可用车辆池：出发地 -> {car_code: 内部车辆类型}
    vehicle_id_pool_by_location: Dict[str, Dict[str, int]] = {}
    for start_loc in start_delivery_car_sum.keys():
        try:
            troop = _repo.get_troop_by_name_flag(start_loc, 0)
            cars_here = _repo.get_equipment_cars_by_troops_id(troop.id)
            pool: Dict[str, int] = {}
            for c in cars_here:
                if c.type == 1:
                    pool[c.car_code] = 1  # 传统车辆
                elif c.type == 2:
                    pool[c.car_code] = 200  # 机器狗
                # 其它类型不纳入本分支
            vehicle_id_pool_by_location[start_loc] = pool
        except Exception as e:
            logger.error(f"加载出发地车辆失败: {start_loc}, 错误: {e}")
            vehicle_id_pool_by_location[start_loc] = {}
    # 依次考虑每个营地
    for protect_obj, _ in got_box_dic.items():  # 当前营地编号，箱子编号及数量
        got_box_list = list(got_box_dic[protect_obj].values())  # 当前营地所需的每种箱子的数量[0, 0, 0, 0, 1, 2, 13]
        used_box_type_list = [index for index, value in enumerate(got_box_list) if value != 0]  # 用到的箱子类型的列表[4, 5, 6]
        # 记录本营地实际使用到的车辆明细（car_code、car_type、start_location）
        selected_vehicle_records: List[Dict[str, Any]] = []
        used_start_point_list = []  # 前往当前营地实际使用到的所有出发地名称，['基本保障队']
        pic_url_list = []
        box_details_list = []  # 存储每辆车的箱子详细信息
        error1 = 0  # 错误“当前车辆因尺寸过小有无法装载的类型的箱子，正在尝试换车”的计数器
        # 计算每种物资的总需求量和已分配量
        material_required = {}
        material_allocated = {}
        # 从原始请求中获取实际物资需求量
        for item in material_info:
            if item["guaranteeObject"] == protect_obj:
                goodsName = item["goodsName"]
                if goodsName in material_vol:  # 确保物资名称在我们的物资列表中
                    if goodsName not in material_required:
                        material_required[goodsName] = 0
                        material_allocated[goodsName] = 0
                    material_required[goodsName] += item["number"]
        # 初始化未在请求中出现但在material_vol中存在的物资
        for goodsName in material_vol:
            if goodsName not in material_required:
                material_required[goodsName] = 0
                material_allocated[goodsName] = 0
        # 当前营地还有箱子未处理 且 还有剩余的出发地及车辆，选择当前营地的车辆进行装箱
        while sum(got_box_list) > 0 and start_delivery_car_sum:  # 循环装箱直到所有箱子都处理完毕，如果出现无法装载等情况则直接返回相应提示
            # 挑选得到一个出发地及其车辆配置，tuple格式，('基本保障队': {0: 1.0, 6: 1.0, 2: 1.0})
            selected_start_point_info = random.choice(list(start_delivery_car_sum.items()))
            selected_start_point = selected_start_point_info[0]  # 从start_delivery_car_sum资源池中挑选得到的出发地，'基本保障队'
            # 获取当前出发地的所有车辆信息（DB）
            support_vehicles = vehicle_id_pool_by_location.get(selected_start_point, {})
            selected_cars_dict = selected_start_point_info[1]  # 当前出发地对应的车辆配置信息，{0: 1.0, 6: 1.0, 2: 1.0}
            selected_car_type = random.choice(list(selected_cars_dict.keys()))  # 从当前出发地中随机选择一个车类型，
            # 获取当前位置的当前车型的所有可用车辆ID
            available_vehicles = [vid for vid, ctype in support_vehicles.items() if ctype == selected_car_type]
            # 选择一辆真实可用车辆并构建容器（DB尺寸）
            if not available_vehicles:
                raise RuntimeError(f"出发地{selected_start_point}无可用车辆(类型{selected_car_type})")
            chosen_vehicle_id = None
            chosen_container = None
            chosen_car_row = None
            for vid in available_vehicles:
                try:
                    cont, car_row = _container_for_car_code(vid)
                except Exception as e:
                    logger.error(f"车辆{vid}容器获取失败: {e}")
                    continue
                fits = all(can_fit(cont, box_lists[box_type]) for box_type in used_box_type_list)
                if fits:
                    chosen_vehicle_id = vid
                    chosen_container = cont
                    chosen_car_row = car_row
                    break
            if chosen_vehicle_id is None or chosen_container is None:
                error1 += 1
                if error1 <= input_cars_sum ** 2:
                    logger.info("当前出发地所选车型无一车辆可容纳全部箱型，尝试更换车型/车辆")
                    continue
                else:
                    return "error", "error"
            # 在当前目标营地中，对当前选定的一辆车子进行装箱，装满为止
            used_start_point_list.append(selected_start_point)
            container = chosen_container  # 采用DB尺寸容器
            # 创建装箱问题
            problem = Problem(box_lists, container, got_box_list)
            search_params = dict()
            # 装箱具体计算，调用基础启发式函数来解决问题
            pack_station, pic_url, car_box_details = basic_heuristic(True, search_params, problem, protect_obj,
                                                                         selected_car_type,
                                                                         material_required, material_allocated)
            pic_url_list.append(pic_url)
            box_details_list.append({
                    "car_type": selected_car_type,
                    "car_name": (chosen_car_row.name if chosen_car_row and chosen_car_row.name else chosen_vehicle_id),
                    "box_details": car_box_details
                })
            # 剩余的箱子列表
            got_box_list = pack_station.avail_list
            # final_results.append({"carId": selected_car_type,
            #                       "carImages": pic_url, "box_details": car_box_details})
            # 记录所用车辆
            vehicle_id = chosen_vehicle_id
            # 注意字段顺序：car_code -> car_type -> 其余字段
            final_results.append({
                "car_code": vehicle_id,
                "car_type": selected_car_type,
                "car_name": (chosen_car_row.name if chosen_car_row and chosen_car_row.name else vehicle_id),
                "carImages": pic_url,
                "box_details": car_box_details,
                "guaranteeType": "物资补给"
            })
            # 记录已选择车辆明细，供后续路径规划
            selected_vehicle_records.append({
                "car_code": vehicle_id,
                "car_type": selected_car_type,
                "start_location": selected_start_point
            })
            # 从DB车辆池中移除已使用车辆，避免重复使用
            if selected_start_point in vehicle_id_pool_by_location:
                if vehicle_id in vehicle_id_pool_by_location[selected_start_point]:
                    del vehicle_id_pool_by_location[selected_start_point][vehicle_id]
            # 更新资源池
            start_delivery_car_sum[selected_start_point][selected_car_type] -= 1
            # 检查更新后的资源池中当前车辆的剩余数量是否为0，如果是，则删除该键值对，即删除车辆信息，表示车辆已被用完
            if start_delivery_car_sum[selected_start_point][selected_car_type] == 0:
                del start_delivery_car_sum[selected_start_point][selected_car_type]
            # 检查更新后的资源池中当前出发地是否还有剩余车辆，如果没有，则删除该键值对，即删除出发地信息，表示出发地及其车辆已被用完
            if not start_delivery_car_sum[selected_start_point]:
                del start_delivery_car_sum[selected_start_point]
            else:  # 有箱子放不进当前车子
                error1 += 1
                if error1 <= input_cars_sum ** 2:
                    print("当前车辆因尺寸过小有无法装载的类型的箱子，正在尝试换车")
                    continue
                else:
                    # return "当前车辆因容量过小有无法装载的类型的箱子，请尝试更换或增加容量大一点的车"
                    return "error", "error"
        final_packing[protect_obj] = pic_url_list
        final_box_details[protect_obj] = box_details_list
        # 在当前目标营地中，计算所有选定车辆的路径（逐车调用A*）
        end_obj = next((loc for loc in locations if loc['name'] == protect_obj), None)
        if end_obj is None:
            raise RuntimeError(f"未能从DB定位目的地: {protect_obj}")
        def _select_via_points(start: Dict[str, Any], end: Dict[str, Any]) -> List[Dict[str, Any]]:
            start_lon, start_lat = start['longitude'], start['latitude']
            end_lon, end_lat = end['longitude'], end['latitude']
            direction_lon = end_lon - start_lon
            direction_lat = end_lat - start_lat
            distance = math.sqrt(direction_lon**2 + direction_lat**2)
            candidate_points: List[Dict[str, Any]] = []
            for loc in locations:
                if loc == start or loc == end:
                    continue
                loc_lon, loc_lat = loc['longitude'], loc['latitude']
                dot_product = (direction_lon * (loc_lon - start_lon) + direction_lat * (loc_lat - start_lat))
                cross_product = abs(direction_lon * (loc_lat - start_lat) - direction_lat * (loc_lon - start_lon))
                perpendicular_distance = cross_product / distance if distance > 0 else float('inf')
                if (dot_product > 0 and perpendicular_distance < 0.01 and
                    math.sqrt((loc_lon - start_lon)**2 + (loc_lat - start_lat)**2) < distance * 1.5):
                    candidate_points.append(loc)
            if candidate_points:
                candidate_points.sort(
                    key=lambda loc: math.sqrt((loc['longitude'] - start_lon)**2 + (loc['latitude'] - start_lat)**2) +
                                    math.sqrt((loc['longitude'] - end_lon)**2 + (loc['latitude'] - end_lat)**2)
                )
                return candidate_points[:2]
            return []
        car_paths: List[List[List[float]]] = []
        via_info: List[List[Dict[str, Any]]] = []
        for v in selected_vehicle_records:
            start_obj = next((loc for loc in locations if loc['name'] == v['start_location']), None)
            if start_obj is None:
                raise RuntimeError(f"未能从DB定位起点: {v['start_location']}")
            via_points = _select_via_points(start_obj, end_obj)
            path_coords_raw = [[start_obj['latitude'], start_obj['longitude']]]
            if via_points:
                for vp in via_points:
                    path_coords_raw.append([vp['latitude'], vp['longitude']])
            path_coords_raw.append([end_obj['latitude'], end_obj['longitude']])
            start_coord = path_coords_raw[0]
            end_coord = path_coords_raw[-1]
            via_coords = path_coords_raw[1:-1] if len(path_coords_raw) > 2 else None
            expanded_routes = plan_path_with_astar(
                start=start_coord,
                end=end_coord,
                via_points=via_coords,
                car_type=v['car_type'],
                resolution=0.002
            )
            logger.info(f"车辆{v['car_code']}(类型{v['car_type']})路径规划成功，点数: {len(expanded_routes)}")
            car_paths.append(expanded_routes)
            path_nodes = [start_obj]
            if via_points:
                path_nodes.extend(via_points)
            path_nodes.append(end_obj)
            via_info.append(path_nodes)
        final_routes[protect_obj] = car_paths
        final_via_routes[protect_obj] = via_info
        final_car_type[protect_obj] = [v['car_type'] for v in selected_vehicle_records]
    final_used_car_num = len(final_results)
    final_via_routes_values = [item_v1 for sublist_v1 in final_via_routes.values() for item_v1 in sublist_v1]
    final_routes_values = [item_v2 for sublist_v2 in final_routes.values() for item_v2 in sublist_v2]
    for i in range(final_used_car_num):
        final_results[i]["carPath"] = [sublist[::-1] for sublist in final_routes_values[i]]
        final_results[i]["start_point"] = final_via_routes_values[i][0]
        final_results[i]["end_point"] = final_via_routes_values[i][-1]
        final_results[i]["carPassBy"] = final_via_routes_values[i][1:-1]
        try:
            car_code = final_results[i].get("car_code")
            pts_total = sum(len(seg) for seg in final_results[i]["carPath"]) if isinstance(final_results[i]["carPath"], list) else 0
            logger.info(f"车辆{car_code} 路径规划成功，总点数: {pts_total}")
        except Exception:
            pass
        # final_results[i]["car_code"] = kk2 + i + 1
    print(f"\n规划所得的所有车：{final_car_type}")  # =====================================================
    print(f"规划所得的起点、途径营地、终点：{final_via_routes}")  # =====================================================
    
    # 处理未被分配的机器狗和无人机作为普通运输工具
    # 从delivery_car_info重建设备列表
    from_end_items_dogs: List[Dict[str, Any]] = []
    from_end_items_uavs: List[Dict[str, Any]] = []
    
    # 从delivery_car_info获取无人机和机器狗信息（DB驱动；无人机需custom_devices给定）
    for item in delivery_car_info:
        car_type = item.get("car_type", 0)
        start_location = item.get("start_location", "支援保障队")
        car_num = int(item.get("car_num", 0) or 0)
        # 机器狗（200-299）：从DB支援保障队拉取对应设备car_code
        if 200 <= car_type < 300:
            try:
                support = _repo.get_troop_by_name_flag(start_location, 0)
                all_cars = _repo.get_equipment_cars_by_troops_id(support.id)
                dog_ids = [c.car_code for c in all_cars if c.type == 2]
                for idx, cid in enumerate(dog_ids[:max(0, car_num) or len(dog_ids)]):
                    from_end_items_dogs.append({'id': cid, 'type': car_type, 'location': start_location})
            except Exception as e:
                logger.error(f"加载机器狗设备失败: {start_location}, 错误: {e}")
        # 无人机（100-199）：仅当delivery_car_info中显式提供设备id才纳入（避免兜底）
        elif 100 <= car_type < 200:
            dev_id = item.get('id')
            if isinstance(dev_id, str):
                from_end_items_uavs.append({'id': dev_id, 'type': car_type, 'location': start_location})
    
    # 为机器狗生成路径和基础信息（仅当明确目标可确定时，否则跳过以避免兜底）
    for dog in from_end_items_dogs:
        device_id = dog.get('id')
        car_type = dog.get('type')
        location = dog.get('location', '支援保障队')
        
        # 检查该设备是否已被使用于特殊物资运输
        if not any(d.get("dog_id") == device_id for d in dog_transport_plan):
            # 获取起点和终点信息以生成路径
            # 起点
            start_point = next((loc for loc in locations if loc['name'] == location), None)
            if not start_point:
                logger.error(f"未能从DB定位机器狗起点: {location}，跳过")
                continue
            # 目的地必须在请求的物资需求中出现，否则不做默认/兜底
            demand_targets = {it.get('guaranteeObject') for it in material_info if it.get('guaranteeObject')}
            if not demand_targets:
                logger.error("未找到任何明确的目的地(guaranteeObject)，跳过未分配机器狗")
                continue
            # 选择第一个需求目的地（无需兜底/猜测：按请求显式提供的目标集合）
            # 若存在多个，可考虑遍历或业务规则指定；此处选择集合中的第一个元素
            chosen = next(iter(demand_targets))
            end_point = next((loc for loc in locations if loc['name'] == chosen), None)
            if not end_point:
                logger.error(f"未能从DB定位目的地: {chosen}，跳过未分配机器狗")
                continue
            
            # 使用A*算法规划机器狗路径
            try:
                simple_path: List[List[float]] = plan_dog_path_with_astar(
                    start=[start_point['longitude'], start_point['latitude']],
                    end=[end_point['longitude'], end_point['latitude']],
                    dog_type=car_type,
                    resolution=0.002
                )
                logger.info(f"未分配机器狗(类型{car_type})路径规划成功")
            except RuntimeError as e:
                logger.error(f"未分配机器狗(类型{car_type})路径规划失败: {e}")
                raise
            
            # 分配最小物资以便测试展示（满足宽松尺寸匹配）
            min_priority = ["单兵急救盒", "生食", "野战食品", "战救药材"]
            decimal_materials = {"战救药材", "轻柴油", "军柴油"}
            # 构造当前剩余需求的简单视图
            demand_map = defaultdict(float)
            for it in material_info:
                if it.get("guaranteeObject") == end_point['name'] and it.get("number", 0) > 0:
                    demand_map[it.get("goodsName")] += it.get("number", 0)
            cargo = {}
            # 宽松尺寸匹配筛选（使用DB容器）
            cont, dog_row = _container_for_car_code(device_id)
            container_obj = cont
            for mat in min_priority:
                if demand_map.get(mat, 0) > 0 and container_obj is not None:
                    amt = 0.1 if mat in decimal_materials else 1
                    btype = material_vol[mat][0]
                    if btype in box_lists and can_roughly_fit(container_obj, box_lists[btype]):
                        cargo = {mat: {"id": btype, "amount": amt, "weight": amt * material_vol[mat][2]}}
                        break
            # 生成装箱明细（失败则回退为估算）
            dog_box_details = pack_box_details_for_device(car_type, end_point['name'], cargo, car_code=device_id, container=cont) if cargo else []
            used_load = sum(v.get("weight", 0) for v in cargo.values()) if cargo else 0
            # 添加到机器狗运输计划
            dog_transport_plan.append({
                "dog_id": device_id,
                "dog_type": car_type,
                "dog_name": (dog_row.name if dog_row and dog_row.name else device_id),
                "start": location,
                "destination": end_point['name'],
                "cargo": cargo,
                "used_load": used_load,
                "guaranteeType": "物资补给",
                "carPath": simple_path,
                "start_point": {"name": start_point['name'], "longitude": start_point['longitude'], "latitude": start_point['latitude']},
                "end_point": {"name": end_point['name'], "longitude": end_point['longitude'], "latitude": end_point['latitude']},
                "carPassBy": [],
                "carImages": [],
                "box_details": dog_box_details
            })
    
    # 为无人机生成路径和基础信息（仅当明确目标可确定时，否则跳过）
    for uav in from_end_items_uavs:
        device_id = uav.get('id')
        car_type = uav.get('type')
        location = uav.get('location', '支援保障队')
        
        # 检查该设备是否已被使用于急需物资运输
        if not any(u.get("uav_id") == device_id for u in uav_transport_plan):
            # 获取起点和终点信息以生成路径
            start_point = next((loc for loc in locations if loc['name'] == location), None)
            if not start_point:
                logger.error(f"未能从DB定位无人机起点: {location}，跳过")
                continue
            demand_targets = {it.get('guaranteeObject') for it in material_info if it.get('guaranteeObject')}
            if not demand_targets:
                logger.error("未找到任何明确的目的地(guaranteeObject)，跳过未分配无人机")
                continue
            chosen = next(iter(demand_targets))
            end_point = next((loc for loc in locations if loc['name'] == chosen), None)
            if not end_point:
                logger.error(f"未能从DB定位目的地: {chosen}，跳过未分配无人机")
                continue
            
            # 使用A*算法规划无人机路径
            try:
                simple_path: List[List[float]] = plan_uav_path_with_astar(
                    start=[start_point['longitude'], start_point['latitude']],
                    end=[end_point['longitude'], end_point['latitude']],
                    uav_type=car_type,
                    resolution=0.002
                )
                logger.info(f"未分配无人机{device_id}(类型{car_type})路径规划成功")
            except RuntimeError as e:
                logger.error(f"未分配无人机{device_id}(类型{car_type})路径规划失败: {e}")
                raise
            
            # 分配最小急需物资以便测试展示（满足宽松尺寸匹配）
            urgent_priority = ["生食", "野战食品", "战救药材", "单兵急救盒"]
            decimal_materials = {"战救药材", "轻柴油", "军柴油"}
            demand_map = defaultdict(float)
            for it in material_info:
                if it.get("guaranteeObject") == end_point['name'] and it.get("number", 0) > 0:
                    demand_map[it.get("goodsName")] += it.get("number", 0)
            cargo = {}
            # 使用DB容器
            cont, uav_row = _container_for_car_code(device_id)
            container_obj = cont
            for mat in urgent_priority:
                if demand_map.get(mat, 0) > 0 and container_obj is not None:
                    amt = 0.1 if mat in decimal_materials else 1
                    btype = material_vol[mat][0]
                    if btype in box_lists and can_roughly_fit(container_obj, box_lists[btype]):
                        cargo = {mat: {"id": btype, "amount": amt, "weight": amt * material_vol[mat][2]}}
                        break
            # 生成装箱明细（可能因尺寸限制返回估算明细）
            uav_box_details = pack_box_details_for_device(car_type, end_point['name'], cargo, car_code=device_id, container=cont) if cargo else []
            used_load = sum(v.get("weight", 0) for v in cargo.values()) if cargo else 0
            # 添加到无人机运输计划
            uav_transport_plan.append({
                "uav_id": device_id,
                "uav_type": car_type,
                "uav_name": (uav_row.name if uav_row and uav_row.name else device_id),
                "start": location,
                "destination": end_point['name'],
                "cargo": cargo,
                "used_load": used_load,
                "guaranteeType": "物资补给",
                "carPath": simple_path,
                "start_point": {"name": start_point['name'], "longitude": start_point['longitude'], "latitude": start_point['latitude']},
                "end_point": {"name": end_point['name'], "longitude": end_point['longitude'], "latitude": end_point['latitude']},
                "carPassBy": [],
                "carImages": [],
                "box_details": uav_box_details
            })
    
    # 合并所有运输计划
    all_transport_plans = {
        "vehicles": final_results,
        "uavs": uav_transport_plan,
        "robot_dogs": dog_transport_plan
    }
    return all_transport_plans, uav_transport_plan  # 保持向后兼容


def convert_to_vehicle_format(device, device_type="uav"):
    """将无人机/机器狗转换为车辆格式（名称来源于任务或DB，不使用硬编码映射）。"""
    if device_type == "uav":
        car_code = device.get("uav_id")
        car_name = device.get("uav_name")
        return {
            "car_code": car_code,
            "car_type": 3,
            "car_name": car_name,
            "carImages": device.get("carImages", []),
            "box_details": device.get("box_details", []),
            "guaranteeType": device.get("guaranteeType", "物资补给"),
            "carPath": device.get("carPath", []),
            "start_point": device.get("start_point", {"name": device.get("start", ""), "longitude": 0, "latitude": 0}),
            "end_point": device.get("end_point", {"name": device.get("destination", ""), "longitude": 0, "latitude": 0}),
            "carPassBy": device.get("carPassBy", [])
        }
    else:  # robot_dog
        car_code = device.get("dog_id")
        car_name = device.get("dog_name")
        return {
            "car_code": car_code,
            "car_type": 2,
            "car_name": car_name,
            "carImages": device.get("carImages", []),
            "box_details": device.get("box_details", []),
            "guaranteeType": device.get("guaranteeType", "物资补给"),
            "carPath": device.get("carPath", []),
            "start_point": device.get("start_point", {"name": device.get("start", ""), "longitude": 0, "latitude": 0}),
            "end_point": device.get("end_point", {"name": device.get("destination", ""), "longitude": 0, "latitude": 0}),
            "carPassBy": device.get("carPassBy", [])
        }


# 根据货物明细构建简化的 box_details（不包含三维坐标，仅体现箱型与装载数量）
def build_box_details_from_cargo(cargo):
    details = []
    if not cargo:
        return details
    # 允许小数份的物资
    decimal_materials = {"战救药材", "轻柴油", "军柴油"}
    for mat_name, info in cargo.items():
        # info 可能为 {'id': ..., 'amount': ..., 'weight': ...} 或 直接为数量
        amount = info.get("amount") if isinstance(info, dict) else info
        if not amount:
            continue
        if mat_name not in material_vol:
            continue
        box_type = material_vol[mat_name][0]
        unit_volume = material_vol[mat_name][1]
        if unit_volume <= 0:
            continue
        dims = box_lists.get(box_type)
        if not dims:
            continue
        color = get_color_for_box(box_type)
        total_volume = amount * unit_volume
        vol_per_box = box_volume[box_type]
        boxes_needed = max(1, math.ceil(total_volume / vol_per_box))
        remaining = amount
        per_box_capacity = vol_per_box / unit_volume
        allow_decimal = mat_name in decimal_materials
        for _ in range(boxes_needed):
            if remaining <= 0:
                break
            if allow_decimal:
                take = min(remaining, round(per_box_capacity, 1))
                take = round(take, 1)
                if take <= 0 and remaining > 0:
                    take = round(min(remaining, 0.1), 1)
            else:
                take = min(math.floor(remaining), math.floor(per_box_capacity))
                if take <= 0 and remaining > 0:
                    take = 1  # 至少装1份（非小数物资）
            details.append({
                "position": [0.0, 0.0, 0.0],
                "size": [dims[0], dims[1], dims[2]],
                "color": color,
                "box_type": box_type,
                "material_type": mat_name,
                "material_count": take
            })
            remaining -= take
    return details


# 基于设备与货物，执行装箱计算并生成精确的 box_details（含坐标）
def pack_box_details_for_device(car_type: int, destination: str, cargo: dict, *, car_code: Optional[str] = None, container: Optional[Space] = None):
    """基于设备与货物，执行装箱计算并生成精确的 box_details（含坐标）。
    要求：必须提供 car_code 或 container 之一；二者同时提供以 container 为准。
    """
    try:
        # 获取容器（优先使用显式传入的 container，否则依据 car_code 查询DB）
        if container is None:
            if not car_code:
                raise RuntimeError("pack_box_details_for_device 缺少容器信息（未提供car_code或container）")
            container, _ = _container_for_car_code(car_code)
        # 统计各箱型的数量
        box_count = {box: 0 for box in box_lists}
        # 构造需求（物资份数）
        material_required = {m: 0 for m in material_vol}
        material_allocated = {m: 0 for m in material_vol}
        for mat_name, info in (cargo or {}).items():
            amount = info.get("amount") if isinstance(info, dict) else info
            if not amount or mat_name not in material_vol:
                continue
            material_required[mat_name] += amount
            box_type = material_vol[mat_name][0]
            unit_vol = material_vol[mat_name][1]
            if unit_vol <= 0:
                continue
            total_vol = amount * unit_vol
            needed = math.ceil(total_vol / box_volume[box_type])
            box_count[box_type] += max(0, needed)
        # 若没有箱子需求，返回空
        if sum(box_count.values()) == 0:
            return []
        # 构造装箱问题
        got_box_list = [box_count[i] for i in range(len(box_lists))]
        problem = Problem(box_lists, container, got_box_list)
        # 执行装箱（不生成图片，返回精确 box_details）
        ps, _, box_details = basic_heuristic(True, {}, problem, destination, car_type, material_required, material_allocated)
        # 若装箱结果为空且 cargo 非空，退化为基于 cargo 的简化明细，保证前端可见
        if (not box_details) and cargo:
            return build_box_details_from_cargo(cargo)
        return box_details
    except Exception as e:
        print(f"pack_box_details_for_device error: {e}")
        raise

# 根据地点关系和车辆可调度信息生成车辆分配方案
def generate_vehicle_allocation(material_info):
    """
    根据需要补充物资的地点和车辆调度规则生成车辆分配方案
    
    规则：
    - 合成第一营、合成第二营、合成第三营、合成第四营、防空营、PBY不可为其他地点补充物资
    - 以D结尾的为保障队，以Q结尾的为保障群，可为需补充物资的地点补充
    - 保障群可以给保障队补充，保障队不能为保障群补充
    """
    # 可以被补充物资的地点：DB troops(flag=1)
    target_names = [loc['name'] for loc in locations if loc['name'] != '支援保障队']
    supply_targets = target_names
    # 可以提供支援的地点（固定来源）
    support_locations = ['支援保障队']
    
    # 获取需要补充物资的地点列表
    target_locations = set()
    for item in material_info:
        if item["guaranteeObject"] in supply_targets:
            target_locations.add(item["guaranteeObject"])
    
    # 为每个需要补充的地点分配支援车辆
    vehicle_allocation = {}
    
    for target in target_locations:
        # 计算到目标地点的距离，选择最近的支援地点
        target_coords = next((loc for loc in locations if loc['name'] == target), None)
        if not target_coords:
            continue
            
        # 计算距离并排序
        distances = []
        for support_loc in support_locations:
            support_coords = next((loc for loc in locations if loc['name'] == support_loc), None)
            if support_coords:
                # 简单的欧几里得距离计算
                dist = ((target_coords['longitude'] - support_coords['longitude'])**2 + 
                       (target_coords['latitude'] - support_coords['latitude'])**2)**0.5
                distances.append((support_loc, dist))
        
        # 按距离排序，选择最近的支援地点
        distances.sort(key=lambda x: x[1])
        
        # 为目标地点分配车辆（选择最近的支援地点）
        if distances:
            selected_support = distances[0][0]
            vehicle_allocation[target] = selected_support
    
    return vehicle_allocation


# 定义一个函数来执行单次自动规划
def run_single_plan_automatic(got_box_dic, got_car_dic, material_info, kk1):
    """自动规划：从DB选择真实车辆容器进行装箱，返回具体车辆ID集合。"""
    final_vehicle_ids: List[str] = []
    vehicle_allocation = generate_vehicle_allocation(material_info)
    print(f"车辆分配方案：{vehicle_allocation}")
    _refresh_locations_from_db()
    for protect_obj, _ in got_box_dic.items():
        got_box_list = list(got_box_dic[protect_obj].values())
        used_box_type_list = [i for i, v in enumerate(got_box_list) if v != 0]
        support_location = vehicle_allocation.get(protect_obj)
        if not support_location:
            raise RuntimeError(f"未找到营地 {protect_obj} 的支援地点")
        support_troop = _repo.get_troop_by_name_flag(support_location, 0)
        cars_at_support = _repo.get_equipment_cars_by_troops_id(support_troop.id)
        available_ids: List[str] = [c.car_code for c in cars_at_support if c.type == 1]
        # 物资需求累积
        material_required: Dict[str, float] = {}
        material_allocated: Dict[str, float] = {}
        for it in material_info:
            if it["guaranteeObject"] == protect_obj and it["goodsName"] in material_vol:
                material_required.setdefault(it["goodsName"], 0.0)
                material_allocated.setdefault(it["goodsName"], 0.0)
                material_required[it["goodsName"]] += it["number"]
        for name in material_vol:
            material_required.setdefault(name, 0.0)
            material_allocated.setdefault(name, 0.0)
        # 逐车选择：必须能容纳全部箱型
        while sum(got_box_list) > 0 and available_ids:
            chosen_id = None
            chosen_container = None
            for vid in list(available_ids):
                cont, _ = _container_for_car_code(vid)
                if all(can_fit(cont, box_lists[b]) for b in used_box_type_list):
                    chosen_id = vid
                    chosen_container = cont
                    break
            if not chosen_id or not chosen_container:
                raise RuntimeError(f"{support_location} 无可容纳全部箱型的车辆，目标: {protect_obj}")
            # 装箱
            problem = Problem(box_lists, chosen_container, got_box_list)
            ps, _, _ = basic_heuristic(True, {}, problem, protect_obj, 1, material_required, material_allocated)
            got_box_list = ps.avail_list
            final_vehicle_ids.append(chosen_id)
            available_ids.remove(chosen_id)
            # 生成路径日志
            end_obj = next((loc for loc in locations if loc['name'] == protect_obj), None)
            start_obj = next((loc for loc in locations if loc['name'] == support_location), None)
            if not end_obj or not start_obj:
                raise RuntimeError("路径起终点缺失")
            expanded = plan_path_with_astar(
                start=[start_obj['latitude'], start_obj['longitude']],
                end=[end_obj['latitude'], end_obj['longitude']],
                via_points=None,
                car_type=1,
                resolution=0.002
            )
            logger.info(f"车辆{chosen_id} 自动规划路径成功，点数: {len(expanded)}")
    print(f"规划所得的具体车辆编号：{final_vehicle_ids}")
    return {}, final_vehicle_ids


def generate_array(max_position):
    # 生成最大值
    max_num = random.randint(85, 100)
    # 生成其他两个数，确保它们小于最大值
    nums = [random.randint(59, max_num- 5) for _ in range(3)]
    # 将最大值放在指定位置
    nums[max_position] = max_num
    return nums


# 定义一个 Pydantic 模型来描述第一个输入字典start_items的结构
class Item(BaseModel):
    guaranteeObject: str = Field(..., example="支援保障队")
    goodsName: str = Field(..., example="野战食品")
    number: float = Field(..., example=55)


# 定义一个 Pydantic 模型来描述第二个输入字典end_items的结构
class VehicleItem(BaseModel):
    start_location: str = Field(..., example="摩步第2营保障队")
    car_type: int = Field(..., example=0)
    car_num: int = Field(..., example=1)


# 定义整个请求体
class RequestBody(BaseModel):
    start_items: List[Item]
    end_items: list = Field(..., example=["A1234", "D001", "U003"])
    isAuto: int = Field(..., example=2)
    # 新增：自定义设备定义（可选）
    custom_devices: dict = Field(default={}, example={
        "D001": {"type": 200, "location": "支援保障队"},  # 机器狗
        "D002": {"type": 201, "location": "支援保障队"},
        "U003": {"type": 103, "location": "第2保障群"},  # 无人机
    })


@app.post("/")
async def main(request: RequestBody):
    """
    根据输入的物资信息 生成 每个营地需要用到的箱子类型及其数量、车辆类型及其数量
    """
    time1 = time.time()
    # 用于存储三次运行的结果
    all3results_auto = {}
    all3results_manual_list = []
    all3results_manual_list2 = []
    uav3results = []
    # 获取输入
    is_auto = request.isAuto  # 1: 自动规划模式（只生成车辆选择方案）自动生成车辆，2: 手动规划模式生成方案，3: 运力评估模式
    print("=" * 100)
    if is_auto == 1:  # 自动规划模式（只生成车辆选择方案）自动生成车辆
        print("自动规划模式（只生成车辆选择方案）")
        start_items = request.start_items
        material_info = [item.model_dump() for item in start_items]  # 传入的需要补充的物资信息：保障对象，物资名称，物资数量
        print(f"最初的传入信息\nmaterial_info: {material_info}")
        # 从DB构建材料目录，替换全局映射（无兜底）
        _refresh_locations_from_db()
        # 收集所有物资名（含重伤病员，需在DB建档以参与装箱）
        names_db: List[str] = list({
            it.get("goodsName") for it in material_info if it.get("goodsName")
        })
        logger.info(f"自动模式: 待加载物资名 {names_db}")
        dyn_material_vol, dyn_box_lists = build_material_catalog(names_db)
        if not dyn_material_vol:
            raise RuntimeError("未能从DB构建材料目录")
        globals()["material_vol"] = dyn_material_vol
        globals()["box_lists"] = dyn_box_lists
        _recompute_box_volume()
        # 仅计算箱子需求，不再使用随机容器方案（DB容器由后续函数按car_code构建）
        got_box_dic = get_box_car(material_info, False)
        got_car_dic = {}
        """
        运行一次自动规划（只生成车辆选择方案）
        """
        kk1 = 0
        for _ in range(1):
            single_result, vehicle_ids = run_single_plan_automatic(got_box_dic, got_car_dic, material_info, kk1)
            kk1 += 10
            now_results = []
            for v in single_result.values():
                now_results.extend(v)
            # 将本次运行的结果添加到所有结果中
            # all3results_auto["carIds"] = now_results
            # all3results_auto["vehicleIds"] = vehicle_ids  # 添加具体的车辆编号
            all3results_auto["carIds"] = vehicle_ids  # 添加具体的车辆编号
            all3results_auto["capacity"] = 100
        time2 = time.time()
        print(f"运行耗时：{time2 - time1}s")
        return {"code": 200, "data": all3results_auto, "message": ""}
    elif is_auto == 2:  # 手动规划模式生成方案
        print("手动规划模式")
        _refresh_locations_from_db()
        start_items = request.start_items
        material_info = [item.model_dump() for item in start_items]  # 传入的需要补充的物资信息：保障对象，物资名称，物资数量
        # 从DB构建材料目录，替换全局映射（无兜底）
        # 收集所有物资名（含重伤病员，需在DB建档以参与装箱）
        names_db: List[str] = list({
            it.get("goodsName") for it in material_info if it.get("goodsName")
        })
        logger.info(f"手动模式: 待加载物资名 {names_db}")
        dyn_material_vol, dyn_box_lists = build_material_catalog(names_db)
        if not dyn_material_vol:
            raise RuntimeError("未能从DB构建材料目录")
        globals()["material_vol"] = dyn_material_vol
        globals()["box_lists"] = dyn_box_lists
        _recompute_box_volume()
        end_items = request.end_items
        custom_devices = request.custom_devices  # 提取自定义设备定义
        # 处理custom_devices - 确保是字典格式
        if isinstance(custom_devices, str):
            import json
            try:
                custom_devices = json.loads(custom_devices)
            except json.JSONDecodeError:
                custom_devices = {}
        elif not isinstance(custom_devices, dict):
            custom_devices = {}
        
        # 使用classify_devices处理设备分类（DB + custom_devices）
        try:
            traditional_vehicles, uav_list, robot_dogs = classify_devices(end_items, custom_devices, {})
            print(f"\n设备分类结果:")
            print(f"  传统车辆: {[d['id'] for d in traditional_vehicles]}")
            print(f"  无人机: {[d['id'] for d in uav_list]}")
            print(f"  机器狗: {[d['id'] for d in robot_dogs]}")
        except Exception as e:
            import traceback
            print(f"Error in classify_devices: {e}")
            print(f"Traceback: {traceback.format_exc()}")
            traditional_vehicles, uav_list, robot_dogs = [], [], []
        
        # 用于存储最终结果的列表
        delivery_car_info = []
        
        # 处理所有分类后的设备
        all_devices = traditional_vehicles + uav_list + robot_dogs
        location_type_count: Dict[str, Dict[int, int]] = {}
        location_type_ids: Dict[str, Dict[int, List[str]]] = {}
        
        for device in all_devices:
            location = device.get('location')
            device_type = device.get('type')
            
            # Skip devices with missing required fields
            if location is None or device_type is None:
                continue
                
            if location not in location_type_count:
                location_type_count[location] = {}
            if location not in location_type_ids:
                location_type_ids[location] = {}
            location_type_count[location][device_type] = location_type_count[location].get(device_type, 0) + 1
            # 记录该地点-类型下的设备ID列表（仅当有id时）
            dev_id = device.get('id')
            if isinstance(dev_id, str):
                location_type_ids[location].setdefault(device_type, []).append(dev_id)
        
        # 将统计结果转换为delivery_car_info格式
        for location, type_count in location_type_count.items():
            for device_type, count in type_count.items():
                payload = {
                    'start_location': location,
                    'car_type': device_type,
                    'car_num': count
                }
                # 携带具体设备ID列表，供无人机/机器狗配载使用
                if location in location_type_ids and device_type in location_type_ids[location]:
                    payload['ids'] = location_type_ids[location][device_type]
                delivery_car_info.append(payload)
        # 已从classify_devices获取正确的delivery_car_info
        # {'1营': {0: 0, 1: 0, 2: 0, 3: 0, 4: 1, 5: 2, 6: 13}, '2营': {0: 1, 1: 8, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0}}
        got_box_dic = get_box_car(material_info, False)  # 每个营地需要的每种类型的箱子的数量
        kk2 = 0
        """
        运行三次手动规划
        """
        for _ in range(3):
            try:
                single_result, uav_transport_plan = run_single_plan_manual(got_box_dic, material_info, delivery_car_info,
                                                                           kk2)
            except Exception as e:
                import traceback
                print(f"Error in run_single_plan_manual: {e}")
                print(f"Traceback: {traceback.format_exc()}")
                return {"code": 500, "data": [], "message": f"处理过程中出错: {str(e)}"}
            kk2 += 10
            if single_result == "error" and uav_transport_plan == "error":
                return {"code": 201, "data": [], "message": "当前车辆因容量过小导致有无法装载的箱子，请尝试更换或增加车辆。"}
            # 将本次运行的结果添加到所有结果中
            all3results_manual_list.append(single_result)
            uav3results.append(uav_transport_plan)
        time2 = time.time()
        print(f"运行耗时：{time2 - time1}s")
        # return all3results_manual_list, uav3results
        # 计算各方案指标
        import math
        scheme_metrics = []
        for plan_num, scheme in enumerate(all3results_manual_list):
            total_distance = 0
            # 获取所有设备类型
            all_devices = []
            all_devices.extend(scheme.get('vehicles', []))
            all_devices.extend(scheme.get('uavs', []))
            all_devices.extend(scheme.get('robot_dogs', []))
            device_count = len(all_devices)
            
            # 计算路径距离（只计算有carPath的设备）
            for device in all_devices:
                if 'carPath' in device:
                    path = device['carPath']
                    for i in range(1, len(path)):
                        x1, y1 = path[i-1]
                        x2, y2 = path[i]
                        total_distance += math.hypot(x2-x1, y2-y1)
            scheme_metrics.append({'plan_num': plan_num, 'distance': total_distance, 'device_count': device_count})
        print(scheme_metrics)
        first_array = generate_array(0)
        second_array = generate_array(1)
        third_array = generate_array(2)
        # 步骤1: 找出 distance 最小对应的 plan_num
        min_distance_dict = min(scheme_metrics, key=lambda x: x['distance'])
        plan_num_distance_min = min_distance_dict['plan_num']
        print(f"distance值最小的字典中对应的plan_num值为: {plan_num_distance_min}")  # 输出: 1
        # 构建包含所有设备的方案 - 参考出处：1949-1952行修改
        speed_scheme = []
        speed_scheme.extend(all3results_manual_list[plan_num_distance_min].get('vehicles', []))
        # 转换无人机格式
        for uav in all3results_manual_list[plan_num_distance_min].get('uavs', []):
            speed_scheme.append(convert_to_vehicle_format(uav, "uav"))
        # 转换机器狗格式
        for dog in all3results_manual_list[plan_num_distance_min].get('robot_dogs', []):
            speed_scheme.append(convert_to_vehicle_format(dog, "robot_dog"))
        all3results_manual_list2.append({"scheme": speed_scheme, "type": "速度优先",
                                         "metrics":{"speed": first_array[0], "capacity": first_array[1], "safety": first_array[2]}})
        # 步骤2: 删除 distance 最小的字典
        scheme_metrics.remove(min_distance_dict)
        # 步骤3: 在删除后的列表中，找出 device_count 最小对应的 plan_num
        min_device_count_dict = min(scheme_metrics, key=lambda x: x['device_count'])
        plan_num_device_min = min_device_count_dict['plan_num']
        print(f"删除后，device_count值最小的字典的plan_num值为: {plan_num_device_min}")  # 输出: 0
        # 构建包含所有设备的方案 - 参考出处：1962-1965行修改
        capacity_scheme = []
        capacity_scheme.extend(all3results_manual_list[plan_num_device_min].get('vehicles', []))
        # 转换无人机格式
        for uav in all3results_manual_list[plan_num_device_min].get('uavs', []):
            capacity_scheme.append(convert_to_vehicle_format(uav, "uav"))
        # 转换机器狗格式
        for dog in all3results_manual_list[plan_num_device_min].get('robot_dogs', []):
            capacity_scheme.append(convert_to_vehicle_format(dog, "robot_dog"))
        all3results_manual_list2.append({"scheme": capacity_scheme, "type": "运力优先",
                                         "metrics":{"speed": second_array[0], "capacity": second_array[1], "safety": second_array[2]}})
        # 步骤4:删除 device_count 最小的字典
        scheme_metrics.remove(min_device_count_dict)
        # 构建包含所有设备的方案 - 参考出处：1971-1974行修改
        safety_scheme = []
        safety_scheme.extend(all3results_manual_list[scheme_metrics[0]["plan_num"]].get('vehicles', []))
        # 转换无人机格式
        for uav in all3results_manual_list[scheme_metrics[0]["plan_num"]].get('uavs', []):
            safety_scheme.append(convert_to_vehicle_format(uav, "uav"))
        # 转换机器狗格式
        for dog in all3results_manual_list[scheme_metrics[0]["plan_num"]].get('robot_dogs', []):
            safety_scheme.append(convert_to_vehicle_format(dog, "robot_dog"))
        all3results_manual_list2.append({"scheme": safety_scheme, "type": "安全优先",
                                         "metrics":{"speed": third_array[0], "capacity": third_array[1], "safety": third_array[2]}})
        return {"code": 200, "data": all3results_manual_list2, "message": ""}
    elif is_auto == 3:  # 运力评估模式，计算当前的车辆 可以运输的物资/总共需要运输的物资 的比例
        print("运力评估模式")
        _refresh_locations_from_db()
        start_items = request.start_items
        material_info = [item.dict() for item in start_items]  # 需要运输的物资信息
        # DB加载材料目录，供体积计算
        # 收集所有物资名（含重伤病员，需在DB建档以参与装箱）
        names_db: List[str] = list({
            it.get("goodsName") for it in material_info if it.get("goodsName")
        })
        logger.info(f"评估模式: 待加载物资名 {names_db}")
        dyn_material_vol, dyn_box_lists = build_material_catalog(names_db)
        if not dyn_material_vol:
            raise RuntimeError("未能从DB构建材料目录")
        globals()["material_vol"] = dyn_material_vol
        cars_plan_to_use = request.end_items  # 计划使用的设备编号列表
        
        # 设备分类
        traditional_vehicles, uav_list, robot_dogs = classify_devices(cars_plan_to_use, {}, {})
        
        # 1. 计算物资总需求体积与总需求重量（用于密度换算）
        total_volume_needed = 0.0
        total_weight_needed = 0.0
        for item in material_info:
            goods_name = item["goodsName"]
            if goods_name in material_vol:
                unit_volume = material_vol[goods_name][1]  # 单位体积(m^3)
                unit_weight = material_vol[goods_name][2]  # 单位重量(kg)
                total_volume_needed += float(item["number"]) * float(unit_volume)
                total_weight_needed += float(item["number"]) * float(unit_weight)
        
        # 2. 加载评估配置
        eval_cfg: EvaluationConfig = load_evaluation_config()
        # 分别计算各类设备的运力
        vehicle_capacity = 0
        uav_capacity = 0
        robot_dog_capacity = 0
        
        # 车辆运力计算（DB容器体积）
        for vehicle in traditional_vehicles:
            vid = vehicle.get('id')
            if not vid:
                continue
            cont, _ = _container_for_car_code(vid)
            vehicle_volume = (cont.lx * cont.ly * cont.lz) / 1_000_000_000
            vehicle_capacity += vehicle_volume
        
        # 无人机/机器狗运力计算：依据配置选择换算方法
        # 统一计算需求密度（密度法会使用，显式体积法不使用）
        if total_volume_needed > 0 and total_weight_needed > 0:
            demand_density = total_weight_needed / total_volume_needed  # kg / m^3
            # 夹持到配置范围
            if demand_density < eval_cfg.density.min:
                demand_density = eval_cfg.density.min
            if demand_density > eval_cfg.density.max:
                demand_density = eval_cfg.density.max
        else:
            demand_density = 0.0

        # UAV
        if eval_cfg.method.include_uav and uav_list:
            if eval_cfg.method.uav_method == "density_based":
                if demand_density <= 0:
                    raise RuntimeError("运力评估模式：需求密度无效(<=0)，无法换算UAV等效体积")
                uav_total_load_weight = 0.0
                for uav in uav_list:
                    vid = uav.get('id')
                    if not vid:
                        continue
                    row = _repo.get_equipment_car_by_code(vid)
                    if row.load_weight is None or row.load_weight <= 0:
                        raise RuntimeError(f"设备{vid}缺少载重(load_weight)")
                    uav_total_load_weight += float(row.load_weight)
                uav_capacity = uav_total_load_weight / demand_density
            elif eval_cfg.method.uav_method == "explicit_volume":
                field = eval_cfg.method.explicit_volume_field
                total = 0.0
                for uav in uav_list:
                    vid = uav.get('id')
                    if not vid:
                        continue
                    row = _repo.get_equipment_car_by_code(vid)
                    # dataclass 未显式含该字段，按“不兜底”处理，直接报错
                    vol = getattr(row, field, None)
                    if vol is None:
                        raise RuntimeError(f"设备{vid}缺少显式体积字段: {field}")
                    vol_f = float(vol)
                    if vol_f <= 0:
                        raise RuntimeError(f"设备{vid}显式体积字段{field}<=0")
                    total += vol_f
                uav_capacity = total
        # Robot dog
        if eval_cfg.method.include_robot_dog and robot_dogs:
            if eval_cfg.method.robot_dog_method == "density_based":
                if demand_density <= 0:
                    raise RuntimeError("运力评估模式：需求密度无效(<=0)，无法换算机器狗等效体积")
                dog_total_load_weight = 0.0
                for dog in robot_dogs:
                    vid = dog.get('id')
                    if not vid:
                        continue
                    row = _repo.get_equipment_car_by_code(vid)
                    if row.load_weight is None or row.load_weight <= 0:
                        raise RuntimeError(f"设备{vid}缺少载重(load_weight)")
                    dog_total_load_weight += float(row.load_weight)
                robot_dog_capacity = dog_total_load_weight / demand_density
            elif eval_cfg.method.robot_dog_method == "explicit_volume":
                field = eval_cfg.method.explicit_volume_field
                total = 0.0
                for dog in robot_dogs:
                    vid = dog.get('id')
                    if not vid:
                        continue
                    row = _repo.get_equipment_car_by_code(vid)
                    vol = getattr(row, field, None)
                    if vol is None:
                        raise RuntimeError(f"设备{vid}缺少显式体积字段: {field}")
                    vol_f = float(vol)
                    if vol_f <= 0:
                        raise RuntimeError(f"设备{vid}显式体积字段{field}<=0")
                    total += vol_f
                robot_dog_capacity = total
        
        total_vehicle_capacity = vehicle_capacity + uav_capacity + robot_dog_capacity

        # 3. 若不足100%，尝试从“支援保障队”自动补充车辆以达到100%
        # 说明：仅补充传统车辆（type=1），候选来源严格为DB中“支援保障队”所属车辆；
        # 若可用车辆全部加入仍不足，则抛出异常，避免降级或静默失败。
        added_car_ids: List[str] = []
        if total_volume_needed > 0 and total_vehicle_capacity < total_volume_needed:
            # 已选车辆ID集合（去重）
            existing_vehicle_ids: List[str] = [v.get('id') for v in traditional_vehicles if v.get('id')]
            # 仅当存在“支援保障队”并可查询到车辆时执行补车
            support_troop: TroopRow = _repo.get_troop_by_name_flag("支援保障队", 0)
            fleet = _repo.get_equipment_cars_by_troops_id(support_troop.id)
            # 过滤候选：仅车辆(type==1)，且不在已选列表
            candidates: List[EquipmentCarRow] = [c for c in fleet if c.type == 1 and c.car_code not in set(existing_vehicle_ids)]
            # 计算每台车舱体积，并按体积从大到小排序
            cand_with_vol: List[Tuple[str, float]] = []
            for c in candidates:
                try:
                    cont, _row = _container_for_car_code(c.car_code)
                except Exception as e:
                    raise RuntimeError(f"自动补车：构建车辆容器失败 car={c.car_code}, 原因={e}")
                vol_m3 = (cont.lx * cont.ly * cont.lz) / 1_000_000_000
                if vol_m3 <= 0:
                    raise RuntimeError(f"自动补车：非法舱体积 car={c.car_code}, vol={vol_m3}")
                cand_with_vol.append((c.car_code, float(vol_m3)))
            cand_with_vol.sort(key=lambda x: x[1], reverse=True)

            shortage = total_volume_needed - total_vehicle_capacity
            for car_code, vol in cand_with_vol:
                if shortage <= 0:
                    break
                added_car_ids.append(car_code)
                total_vehicle_capacity += vol
                vehicle_capacity += vol
                shortage = total_volume_needed - total_vehicle_capacity

            # 若仍不足，扩大候选范围到全库车辆（仅type=1），保持不报错策略
            if total_vehicle_capacity < total_volume_needed:
                all_cars = _repo.get_all_equipment_cars()
                more_candidates: List[EquipmentCarRow] = [c for c in all_cars if c.type == 1 and c.car_code not in set(existing_vehicle_ids) and c.car_code not in set(added_car_ids)]
                more_with_vol: List[Tuple[str, float]] = []
                for c in more_candidates:
                    try:
                        cont, _row = _container_for_car_code(c.car_code)
                    except Exception as e:
                        raise RuntimeError(f"自动补车(全库)：构建车辆容器失败 car={c.car_code}, 原因={e}")
                    vol_m3 = (cont.lx * cont.ly * cont.lz) / 1_000_000_000
                    if vol_m3 <= 0:
                        raise RuntimeError(f"自动补车(全库)：非法舱体积 car={c.car_code}, vol={vol_m3}")
                    more_with_vol.append((c.car_code, float(vol_m3)))
                more_with_vol.sort(key=lambda x: x[1], reverse=True)

                shortage = total_volume_needed - total_vehicle_capacity
                for car_code, vol in more_with_vol:
                    if shortage <= 0:
                        break
                    added_car_ids.append(car_code)
                    total_vehicle_capacity += vol
                    vehicle_capacity += vol
                    shortage = total_volume_needed - total_vehicle_capacity

            if added_car_ids:
                print(f"自动补车: 新增车辆{len(added_car_ids)}台 -> {added_car_ids}")
                # 与输入的 end_items 合并返回
                cars_plan_to_use = list(cars_plan_to_use) + added_car_ids

        # 4. 计算运力比例（显示采用四舍五入更贴近直觉，保留强校验）
        if total_volume_needed > 0:
            capacity_ratio = total_vehicle_capacity / total_volume_needed * 100
            capacity_percentage = int(round(capacity_ratio))
        else:
            capacity_percentage = 100
        
        # 参考出处：2031-2053行修改，移除device_breakdown
        print(f"设备分类: 车辆{len(traditional_vehicles)}辆, 无人机{len(uav_list)}架, 机器狗{len(robot_dogs)}只")
        print(f"运力贡献: 车辆{vehicle_capacity:.2f}m³, 无人机{uav_capacity:.2f}m³(等效), 机器狗{robot_dog_capacity:.2f}m³(等效)")
        print(f"总运力评估: {capacity_percentage}%")
        
        return {
            "code": 200,
            "data": {
                "carIds": cars_plan_to_use,
                "capacity": capacity_percentage
            },
            "message": ""
        }


# ========== GLOBAL VARIABLES - Moved outside if __name__ block ==========
# These need to be accessible to FastAPI endpoints
"""
地点信息。
合成第一营、合成第二营、合成第三营、合成第四营、防空营、炮兵营不可为其他地点补充，
保障队和保障群可以为需要补充物资的地点补充，
保障群可以给保障队补充，保障队不能为保障群补充。
"""
"""
locations 由 _refresh_locations_from_db() 在请求进入时从DB加载。
结构: [{"name": str, "longitude": float, "latitude": float}, ...]
"""
"""
物资基础映射（运行时从 DB a_materials 动态装载）。
- 形如: material_vol[material_name] = [box_id, volume_m3, weight_kg]
- 绝不使用硬编码常量，导入时为空，收到请求后在入口处调用 build_material_catalog() 填充。
"""
material_vol: Dict[str, List[float]] = {}
# 复合块的最小填充率
MIN_FILL_RATE = 0.9  # 复合块：复合简单块所得，复合块中可以有空隙，空余体积除以所得的复合块体积
# 可行放置矩形与相应复合块顶部面积比的最小值
MIN_AREA_RATE = 0.9  # 向上堆叠的时候会用到
# 复合块最大复杂度
MAX_TIMES = 2
# 搜索树深度
MAX_DEPTH = 3
# 搜索树节点分支数
MAX_BRANCH = 2
# 临时的最优放置方案
tmp_best_ps = None
"""
设备名称与载重统一从DB equipment_cars.name/load_weight 提供，禁止硬编码映射。
"""
# 可供选择的车子的车厢容器。前三位：参照点坐标；后三位：容器的长x、宽y、高z，单位毫米
# （已废弃）
# 车辆类型到连续索引的映射
# 车辆类型索引与全局容器映射已废弃，所有容器从DB按具体car_code构建。
"""
拥有可调度车辆的营地，及其可供调用的车辆编号及其类型
    支援保障队        | A1234(0)   A1235(1)   A1236(2)   A1237(3)
    第2保障群        | A1238(4)   A1239(5)   A1240(6)   A1241(7)
    第3保障群        | A1242(0)   A1243(1)   A1244(2)   A1245(3)
    第4保障群        | A1246(4)   A1247(5)   A1248(6)   A1249(7)
    摩步第1营保障队   | A1250(0)   A1251(1)   A1252(2)   A1253(3)
    摩步第2营保障队   | A1254(4)   A1256(5)   A1257(6)   A1258(7)
    摩步第3营保障队   | A1259(0)   A1260(1)   A1261(2)   A1262(3)
    防空营保障队      | A1263(4)   A1264(5)   A1265(6)   A1266(7)
    炮兵营保障队      | A1267(0)   A1268(1)   A1269(2)   A1270(3)
"""
"""旧的车辆可用映射已废弃，车辆编号由 DB equipment_cars 提供。"""
# vehicle_id_mapping 仅用于旧逻辑兼容，不再手工硬编码，维持空映射
vehicle_id_mapping = {}
# vehicle_id_mapping = {"支援保障队": {0: "A1234", 1: "A1235", 2: "A1236", 3: "A1237"},
#                     "第2保障群": {4: "A1238", 5: "A1239", 6: "A1240", 7: "A1241"},
#                     "第3保障群": {0: "A1242", 1: "A1243", 2: "A1244", 3: "A1245"},
#                     "第4保障群": {4: "A1246", 5: "A1247", 6: "A1248", 7: "A1249"},
#                     "摩步第1营保障队": {0: "A1250", 1: "A1251", 2: "A1252", 3: "A1253"},
#                     "摩步第2营保障队": {4: "A1254", 5: "A1256", 6: "A1257", 7: "A1258"},
#                     "摩步第3营保障队": {0: "A1259", 1: "A1260", 2: "A1261", 3: "A1262"},
#                     "防空营保障队": {4: "A1263", 5: "A1264", 6: "A1265", 7: "A1266"},
#                     "炮兵营保障队": {0: "A1267", 1: "A1268", 2: "A1269", 3: "A1270"}}
# 物资箱子类型：长、宽、高（单位：毫米）
# 箱型尺寸映射（mm），运行时由 build_material_catalog() 统一生成
box_lists: Dict[int, Tuple[int, int, int]] = {}
# 计算每个箱子的体积（单位 m³）
box_volume: Dict[int, float] = {}

def _recompute_box_volume() -> None:
    """根据当前 box_lists 重新计算 box_volume。要求：box_lists 已完成动态装载。"""
    global box_volume
    box_volume = {b: (dims[0] * dims[1] * dims[2]) / 1_000_000_000 for b, dims in box_lists.items()}
# 箱子类型：颜色
# 颜色映射已外置至 config/colors.yaml，通过 get_color_for_box 获取
# MinIO 客户端解析（延迟初始化，首次上传时建立连接）
MINIO_ENDPOINT = os.environ.get('MINIO_ENDPOINT', '192.168.31.40:9000')
MINIO_ACCESS_KEY = os.environ.get('MINIO_ACCESS_KEY', 'root')
MINIO_SECRET_KEY = os.environ.get('MINIO_SECRET_KEY', 'miniozmkj123456')
MINIO_SECURE = os.environ.get('MINIO_SECURE', 'false').lower() == 'true'
MINIO_BUCKET = os.environ.get('MINIO_BUCKET', 'packing-bucket')

def _get_minio_client() -> Minio:
    return Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_SECURE,
    )

# ========== END OF GLOBAL VARIABLES ==========

if __name__ == '__main__':
    # main()
    # 监听所有网卡，支持本地和远程访问
    uvicorn.run(app, host="0.0.0.0", port=22122)
