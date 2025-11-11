"""
MySQL 客户端封装（强类型、结构化日志、无降级）。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pymysql

from config.db_config import load_mysql_config, MySQLConfig
import logging

logger = logging.getLogger(__name__)


@dataclass
class SQLResult:
    rows: List[Dict[str, Any]]
    elapsed_ms: float


class MySQLClient:
    def __init__(self, cfg: Optional[MySQLConfig] = None) -> None:
        self._cfg: MySQLConfig = cfg or load_mysql_config()

    def _connect(self) -> pymysql.connections.Connection:
        return pymysql.connect(
            host=self._cfg.host,
            port=self._cfg.port,
            user=self._cfg.user,
            password=self._cfg.password,
            database=self._cfg.database,
            connect_timeout=self._cfg.connect_timeout,
            read_timeout=self._cfg.read_timeout,
            write_timeout=self._cfg.write_timeout,
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
            autocommit=True,
        )

    def query(self, sql: str, params: Optional[Iterable[Any]] = None) -> SQLResult:
        """执行只读查询，返回行列表。失败直接抛异常，不做兜底。"""
        start = time.time()
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, params or ())
                    rows: List[Dict[str, Any]] = list(cur.fetchall())
        except Exception as e:
            elapsed = (time.time() - start) * 1000
            logger.error(
                "mysql.query_failed",
                extra={
                    "host": self._cfg.host,
                    "db": self._cfg.database,
                    "sql": sql,
                    "params": list(params) if params else [],
                    "elapsed_ms": elapsed,
                    "error": str(e),
                },
            )
            raise
        elapsed = (time.time() - start) * 1000
        logger.info(
            "mysql.query_ok",
            extra={
                "host": self._cfg.host,
                "db": self._cfg.database,
                "rows": len(rows),
                "elapsed_ms": elapsed,
            },
        )
        return SQLResult(rows=rows, elapsed_ms=elapsed)

