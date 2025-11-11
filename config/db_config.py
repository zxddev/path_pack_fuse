"""
MySQL 配置加载模块（强类型）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict
import yaml


@dataclass(frozen=True)
class MySQLConfig:
    host: str
    port: int
    user: str
    password: str
    database: str
    connect_timeout: int
    read_timeout: int
    write_timeout: int


def load_mysql_config(path: str = "config/db_config.yaml") -> MySQLConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f)

    if not isinstance(raw, dict) or "mysql" not in raw:
        raise ValueError("配置文件格式错误：缺少 mysql 节点")
    d = raw["mysql"]
    if not isinstance(d, dict):
        raise ValueError("配置文件格式错误：mysql 节点应为字典")

    def _get_str(key: str) -> str:
        v = d.get(key)
        if not isinstance(v, str):
            raise ValueError(f"配置项 mysql.{key} 应为字符串")
        return v

    def _get_int(key: str) -> int:
        v = d.get(key)
        if not isinstance(v, int):
            raise ValueError(f"配置项 mysql.{key} 应为整数")
        return v

    return MySQLConfig(
        host=_get_str("host"),
        port=_get_int("port"),
        user=_get_str("user"),
        password=_get_str("password"),
        database=_get_str("database"),
        connect_timeout=_get_int("connect_timeout"),
        read_timeout=_get_int("read_timeout"),
        write_timeout=_get_int("write_timeout"),
    )

