# -*- coding: utf-8 -*-
"""
SQLite 引擎 — 结构化数据查询

来源: Agentic Search Qwen/engines/database.py, 改为从 config 读 sqlite 目录.
"""
from __future__ import annotations
import os
import sqlite3
import pandas as pd


class DatabaseEngine:
    """SQLite 数据库引擎 (面向结构化数据查询)"""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or os.path.join(
            os.environ.get("SQLITE_DIR", "data/sqlite"), "enterprise.db"
        )
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self._init_schema()
        print(f"[DatabaseEngine] db={self.db_path}")

    def _init_schema(self):
        """自动建表 (如果不存在)"""
        schema_sql = """
        CREATE TABLE IF NOT EXISTS employees (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            department TEXT,
            salary REAL DEFAULT 0,
            hire_date TEXT
        );
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            price REAL DEFAULT 0,
            category TEXT,
            stock INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer TEXT,
            amount REAL DEFAULT 0,
            status TEXT DEFAULT 'pending',
            create_time TEXT
        );
        """
        self.conn.executescript(schema_sql)
        self.conn.commit()

    def execute(self, sql: str, params=None) -> str:
        """执行 SQL, 返回 JSON 格式结果"""
        try:
            df = pd.read_sql(sql, self.conn, params=params)
            if df.empty:
                return "执行成功但无数据"
            return df.to_json(orient="records", force_ascii=False, indent=2)
        except Exception as e:
            return f"SQL 执行失败: {e}"

    def get_schema(self) -> str:
        """获取所有表的 schema, 给 LLM 生成 SQL 用"""
        cursor = self.conn.cursor()
        tables = [r[0] for r in cursor.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()]
        lines = []
        for t in tables:
            schema = cursor.execute(f"PRAGMA table_info({t})").fetchall()
            cols = ", ".join([f"{c[1]} {c[2]}" for c in schema])
            lines.append(f"表 {t}: ({cols})")
        return "\n".join(lines)

    def close(self):
        self.conn.close()
