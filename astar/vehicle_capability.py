"""
车辆能力建模模块
定义不同类型车辆的地形穿越能力
"""
from dataclasses import dataclass
from typing import Dict
from enum import Enum

class TerrainType(Enum):
    """地形类型枚举"""
    ROAD = "road"
    GRASS = "grass"
    SAND = "sand"
    MUD = "mud"
    ROCK = "rock"
    SNOW = "snow"
    WATER = "water"
    UNKNOWN = "unknown"


@dataclass
class VehicleCapability:
    """车辆能力参数"""
    name: str
    vehicle_type: str
    
    # 物理参数
    weight: float              # 重量(kg)
    power: float               # 功率(kW)
    
    # 几何限制
    ground_clearance: float    # 离地间隙(m)
    wheelbase: float           # 轴距(m)
    
    # 性能极限
    max_slope: float           # 最大爬坡角(度)
    max_side_slope: float      # 最大侧倾角(度)
    max_vertical_obstacle: float  # 最大垂直障碍(m)
    max_trench_width: float    # 最大跨沟宽度(m)
    
    # 地面性能
    ground_pressure: float     # 地面压力(kPa)
    power_to_weight: float     # 功重比(kW/ton)
    
    # 地形适应性（0-1，1=最佳）
    terrain_factor: Dict[str, float]
    
    # 速度性能
    max_speed_flat: float      # 平地最大速度(m/s)
    max_speed_offroad: float   # 越野最大速度(m/s)
    
    def can_traverse(self, slope: float, side_slope: float = 0.0) -> bool:
        """
        判断车辆是否能穿越指定坡度的地形
        
        Args:
            slope: 坡度(度)
            side_slope: 侧倾坡度(度)
        
        Returns:
            是否可穿越
        """
        if slope > self.max_slope:
            return False
        if side_slope > self.max_side_slope:
            return False
        return True
    
    def get_terrain_efficiency(self, terrain_type: str) -> float:
        """
        获取在特定地形的效率系数
        
        Args:
            terrain_type: 地形类型
        
        Returns:
            效率系数(0-1)，越高越好
        """
        return self.terrain_factor.get(terrain_type, 0.5)
    
    def estimate_speed(self, slope: float, terrain_type: str) -> float:
        """
        估算在特定地形和坡度下的速度
        
        Args:
            slope: 坡度(度)
            terrain_type: 地形类型
        
        Returns:
            预估速度(m/s)
        """
        if not self.can_traverse(slope):
            return 0.0
        
        # 基础速度（根据地形）
        terrain_eff = self.get_terrain_efficiency(terrain_type)
        base_speed = self.max_speed_flat * terrain_eff
        
        # 坡度惩罚
        slope_factor = max(0.1, 1.0 - (slope / self.max_slope) * 0.7)
        
        estimated_speed = base_speed * slope_factor
        return max(0.5, min(estimated_speed, self.max_speed_offroad))
    
    def calculate_energy_cost(self, distance: float, slope: float, 
                             terrain_type: str) -> float:
        """
        计算能耗成本（相对值）
        
        Args:
            distance: 距离(m)
            slope: 坡度(度)
            terrain_type: 地形类型
        
        Returns:
            能耗成本（越高越费劲）
        """
        if not self.can_traverse(slope):
            return float('inf')
        
        # 基础能耗（与距离成正比）
        base_cost = distance
        
        # 坡度能耗（爬坡耗能）
        slope_cost = 1.0 + (slope / 45.0) ** 2 * 3.0
        
        # 地形阻力
        terrain_efficiency = self.get_terrain_efficiency(terrain_type)
        terrain_cost = 1.0 / max(0.1, terrain_efficiency)
        
        # 功率不足惩罚
        required_power = self.weight * 9.8 * distance * slope / 1000  # 简化
        if required_power > self.power * 0.8:
            power_penalty = 1.5
        else:
            power_penalty = 1.0
        
        total_cost = base_cost * slope_cost * terrain_cost * power_penalty
        return total_cost


# ============================================================================
# 预定义车辆类型
# ============================================================================

LIGHT_VEHICLE = VehicleCapability(
    name="轻型车辆",
    vehicle_type="wheeled",
    weight=2000,
    power=80,
    ground_clearance=0.20,
    wheelbase=2.5,
    max_slope=30,
    max_side_slope=20,
    max_vertical_obstacle=0.3,
    max_trench_width=0.5,
    ground_pressure=80,
    power_to_weight=40,
    terrain_factor={
        "road": 1.0,
        "grass": 0.8,
        "sand": 0.5,
        "mud": 0.3,
        "rock": 0.6,
        "snow": 0.4
    },
    max_speed_flat=20.0,
    max_speed_offroad=10.0
)

HEAVY_VEHICLE = VehicleCapability(
    name="重型车辆",
    vehicle_type="wheeled",
    weight=8000,
    power=200,
    ground_clearance=0.35,
    wheelbase=4.0,
    max_slope=25,
    max_side_slope=15,
    max_vertical_obstacle=0.5,
    max_trench_width=0.8,
    ground_pressure=120,
    power_to_weight=25,
    terrain_factor={
        "road": 1.0,
        "grass": 0.7,
        "sand": 0.4,
        "mud": 0.2,
        "rock": 0.5,
        "snow": 0.3
    },
    max_speed_flat=18.0,
    max_speed_offroad=8.0
)

TRACKED_VEHICLE = VehicleCapability(
    name="履带车辆",
    vehicle_type="tracked",
    weight=25000,
    power=550,
    ground_clearance=0.45,
    wheelbase=3.5,
    max_slope=35,
    max_side_slope=25,
    max_vertical_obstacle=0.8,
    max_trench_width=2.0,
    ground_pressure=60,  # 履带压力小
    power_to_weight=22,
    terrain_factor={
        "road": 0.9,
        "grass": 0.9,
        "sand": 0.7,
        "mud": 0.6,
        "rock": 0.8,
        "snow": 0.7
    },
    max_speed_flat=15.0,
    max_speed_offroad=10.0
)

UAV_CAPABILITY = VehicleCapability(
    name="无人机",
    vehicle_type="aerial",
    weight=10,
    power=5,
    ground_clearance=100,  # 飞行高度
    wheelbase=0.5,
    max_slope=90,  # 无坡度限制
    max_side_slope=90,
    max_vertical_obstacle=1000,
    max_trench_width=1000,
    ground_pressure=0,
    power_to_weight=500,
    terrain_factor={
        "road": 1.0,
        "grass": 1.0,
        "sand": 1.0,
        "mud": 1.0,
        "rock": 1.0,
        "snow": 1.0
    },
    max_speed_flat=25.0,
    max_speed_offroad=25.0
)

ROBOT_DOG = VehicleCapability(
    name="机器狗",
    vehicle_type="legged",
    weight=50,
    power=15,
    ground_clearance=0.30,
    wheelbase=0.8,
    max_slope=45,
    max_side_slope=30,
    max_vertical_obstacle=0.4,
    max_trench_width=0.6,
    ground_pressure=30,  # 四足压力小
    power_to_weight=300,
    terrain_factor={
        "road": 0.9,
        "grass": 1.0,
        "sand": 0.6,
        "mud": 0.7,
        "rock": 0.8,
        "snow": 0.6
    },
    max_speed_flat=3.0,
    max_speed_offroad=2.0
)

# 车辆类型映射
VEHICLE_TYPES = {
    "light_vehicle": LIGHT_VEHICLE,
    "heavy_vehicle": HEAVY_VEHICLE,
    "tracked_vehicle": TRACKED_VEHICLE,
    "uav": UAV_CAPABILITY,
    "robot_dog": ROBOT_DOG,
}


def get_vehicle_capability(vehicle_type: str) -> VehicleCapability:
    """
    获取车辆能力配置
    
    Args:
        vehicle_type: 车辆类型字符串
    
    Returns:
        VehicleCapability对象
    """
    return VEHICLE_TYPES.get(vehicle_type, LIGHT_VEHICLE)


if __name__ == "__main__":
    # 测试示例
    print("=" * 60)
    print("车辆能力测试")
    print("=" * 60)
    
    # 测试不同车辆的坡度限制
    test_slopes = [10, 20, 30, 40, 50]
    
    for vehicle_name, vehicle in VEHICLE_TYPES.items():
        print(f"\n{vehicle.name} ({vehicle_name}):")
        print(f"  最大爬坡角: {vehicle.max_slope}°")
        print(f"  地面压力: {vehicle.ground_pressure} kPa")
        print(f"  功重比: {vehicle.power_to_weight} kW/ton")
        
        print(f"  坡度穿越能力:")
        for slope in test_slopes:
            can_pass = "✓" if vehicle.can_traverse(slope) else "✗"
            print(f"    {slope}°: {can_pass}")
        
        print(f"  地形效率:")
        for terrain in ["road", "grass", "sand", "mud"]:
            eff = vehicle.get_terrain_efficiency(terrain)
            print(f"    {terrain}: {eff:.1f}")
