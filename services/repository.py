"""
领域仓储：封装对业务表的强类型查询。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from infra.mysql_client import MySQLClient


@dataclass
class TroopRow:
    id: int
    name: str
    longitude: float
    latitude: float
    flag: int


@dataclass
class EquipmentCarRow:
    car_code: str
    name: Optional[str]
    type: int
    troops_id: int
    load_length: Optional[float]
    load_width: Optional[float]
    load_height: Optional[float]
    load_weight: Optional[float]

@dataclass
class MaterialRow:
    material_name: str
    unit: Optional[str]
    packaged_height: float
    packaged_length: float
    packaged_width: float
    packaged_weight: float
    packaged_volume: float


class Repository:
    def __init__(self, client: Optional[MySQLClient] = None) -> None:
        self._client = client or MySQLClient()

    def get_troop_by_name_flag(self, name: str, flag: int) -> TroopRow:
        sql = (
            "SELECT id, name, longitude, latitude, flag FROM troops "
            "WHERE name=%s AND flag=%s LIMIT 1"
        )
        res = self._client.query(sql, (name, flag))
        if not res.rows:
            raise RuntimeError(f"未找到部队信息: name={name}, flag={flag}")
        r = res.rows[0]
        return TroopRow(
            id=int(r["id"]),
            name=str(r["name"]),
            longitude=float(r["longitude"]),
            latitude=float(r["latitude"]),
            flag=int(r["flag"]),
        )

    def get_troop_by_id(self, troop_id: int) -> TroopRow:
        sql = (
            "SELECT id, name, longitude, latitude, flag FROM troops "
            "WHERE id=%s LIMIT 1"
        )
        res = self._client.query(sql, (troop_id,))
        if not res.rows:
            raise RuntimeError(f"未找到部队信息: id={troop_id}")
        r = res.rows[0]
        return TroopRow(
            id=int(r["id"]),
            name=str(r["name"]),
            longitude=float(r["longitude"]),
            latitude=float(r["latitude"]),
            flag=int(r["flag"]),
        )

    def get_equipment_cars_by_codes(self, codes: List[str]) -> List[EquipmentCarRow]:
        if not codes:
            return []
        placeholders = ",".join(["%s"] * len(codes))
        sql = (
            f"SELECT car_code, name, `type`, troops_id, load_length, load_width, load_height, load_weight "
            f"FROM equipment_cars WHERE car_code IN ({placeholders})"
        )
        res = self._client.query(sql, codes)
        out: List[EquipmentCarRow] = []
        for r in res.rows:
            out.append(
                EquipmentCarRow(
                    car_code=str(r["car_code"]),
                    name=str(r["name"]) if r.get("name") is not None else None,
                    type=int(r["type"]),
                    troops_id=int(r["troops_id"]) if r["troops_id"] is not None else 0,
                    load_length=float(r["load_length"]) if r["load_length"] is not None else None,
                    load_width=float(r["load_width"]) if r["load_width"] is not None else None,
                    load_height=float(r["load_height"]) if r["load_height"] is not None else None,
                    load_weight=float(r["load_weight"]) if r["load_weight"] is not None else None,
                )
            )
        return out

    def get_materials_by_names(self, names: List[str]) -> List[MaterialRow]:
        """
        按物资名称批量查询 a_materials。
        - 兼容两种字段：material_name 与 goods_name（历史数据存在两种口径）。
        - 所有尺寸/体积/重量字段必须非空，否则直接报错。
        """
        if not names:
            return []
        # 为 IN 子句构造占位符
        placeholders = ",".join(["%s"] * len(names))
        # 同时匹配 material_name 与 goods_name，避免历史导入口径不一致造成的查不到问题
        sql = (
            f"SELECT material_name, goods_name, unit, packaged_height, packaged_length, packaged_width, "
            f"       packaged_weight, packaged_volume "
            f"FROM a_materials WHERE material_name IN ({placeholders}) OR goods_name IN ({placeholders})"
        )
        # 参数是两份 names，分别对应 material_name 与 goods_name 的 IN 列表
        params: List[str] = list(names) + list(names)
        res = self._client.query(sql, params)
        out: List[MaterialRow] = []
        for r in res.rows:
            # 取主显示名：优先 material_name，否则回退 goods_name（保持行为稳定）
            # 注：这里只是读取字段，实际校验严格，不做降级逻辑
            display_name_raw = r.get("material_name") or r.get("goods_name")
            # 严格校验字段存在
            req = [
                r.get("packaged_height"), r.get("packaged_length"), r.get("packaged_width"),
                r.get("packaged_weight"), r.get("packaged_volume"), display_name_raw
            ]
            if any(v is None for v in req):
                raise RuntimeError(
                    f"物资记录字段缺失: {r.get('material_name') or r.get('goods_name')}"
                )
            material_name_val: str = str(display_name_raw)
            out.append(
                MaterialRow(
                    material_name=material_name_val,  # 统一以最终展示名作为 material_name 返回
                    unit=str(r["unit"]) if r.get("unit") is not None else None,
                    packaged_height=float(r["packaged_height"]),
                    packaged_length=float(r["packaged_length"]),
                    packaged_width=float(r["packaged_width"]),
                    packaged_weight=float(r["packaged_weight"]),
                    packaged_volume=float(r["packaged_volume"]),
                )
            )
        # 确保请求的所有名称都能找到记录（按 names 比对）
        found_names = {m.material_name for m in out}
        missing = [n for n in names if n not in found_names]
        if missing:
            raise RuntimeError(f"a_materials 未找到物资: {missing}")
        return out

    def get_troops_by_flag(self, flag: int) -> List[TroopRow]:
        sql = "SELECT id, name, longitude, latitude, flag FROM troops WHERE flag=%s"
        res = self._client.query(sql, (flag,))
        out: List[TroopRow] = []
        for r in res.rows:
            out.append(
                TroopRow(
                    id=int(r["id"]),
                    name=str(r["name"]),
                    longitude=float(r["longitude"]),
                    latitude=float(r["latitude"]),
                    flag=int(r["flag"]) if r.get("flag") is not None else flag,
                )
            )
        return out

    def get_equipment_cars_by_troops_id(self, troops_id: int) -> List[EquipmentCarRow]:
        sql = (
            "SELECT car_code, name, `type`, troops_id, load_length, load_width, load_height, load_weight "
            "FROM equipment_cars WHERE troops_id=%s"
        )
        res = self._client.query(sql, (troops_id,))
        out: List[EquipmentCarRow] = []
        for r in res.rows:
            out.append(
                EquipmentCarRow(
                    car_code=str(r["car_code"]),
                    name=str(r["name"]) if r.get("name") is not None else None,
                    type=int(r["type"]),
                    troops_id=int(r["troops_id"]) if r.get("troops_id") is not None else troops_id,
                    load_length=float(r["load_length"]) if r.get("load_length") is not None else None,
                    load_width=float(r["load_width"]) if r.get("load_width") is not None else None,
                    load_height=float(r["load_height"]) if r.get("load_height") is not None else None,
                    load_weight=float(r["load_weight"]) if r.get("load_weight") is not None else None,
                )
            )
        return out

    def get_equipment_car_by_code(self, car_code: str) -> EquipmentCarRow:
        sql = (
            "SELECT car_code, name, `type`, troops_id, load_length, load_width, load_height, load_weight "
            "FROM equipment_cars WHERE car_code=%s LIMIT 1"
        )
        res = self._client.query(sql, (car_code,))
        if not res.rows:
            raise RuntimeError(f"未找到车辆: car_code={car_code}")
        r = res.rows[0]
        return EquipmentCarRow(
            car_code=str(r["car_code"]),
            name=str(r["name"]) if r.get("name") is not None else None,
            type=int(r["type"]),
            troops_id=int(r["troops_id"]) if r.get("troops_id") is not None else 0,
            load_length=float(r["load_length"]) if r.get("load_length") is not None else None,
            load_width=float(r["load_width"]) if r.get("load_width") is not None else None,
            load_height=float(r["load_height"]) if r.get("load_height") is not None else None,
            load_weight=float(r["load_weight"]) if r.get("load_weight") is not None else None,
        )

    def get_all_equipment_cars(self) -> List[EquipmentCarRow]:
        """查询全库车辆/设备清单（强类型返回）。"""
        sql = (
            "SELECT car_code, name, `type`, troops_id, load_length, load_width, load_height, load_weight "
            "FROM equipment_cars"
        )
        res = self._client.query(sql, ())
        out: List[EquipmentCarRow] = []
        for r in res.rows:
            out.append(
                EquipmentCarRow(
                    car_code=str(r["car_code"]),
                    name=str(r["name"]) if r.get("name") is not None else None,
                    type=int(r["type"]),
                    troops_id=int(r["troops_id"]) if r.get("troops_id") is not None else 0,
                    load_length=float(r["load_length"]) if r.get("load_length") is not None else None,
                    load_width=float(r["load_width"]) if r.get("load_width") is not None else None,
                    load_height=float(r["load_height"]) if r.get("load_height") is not None else None,
                    load_weight=float(r["load_weight"]) if r.get("load_weight") is not None else None,
                )
            )
        return out
