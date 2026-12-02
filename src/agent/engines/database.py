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

    def __init__(self, db_path: str = None, seed_demo_data: bool = True):
        self.db_path = db_path or os.path.join(
            os.environ.get("SQLITE_DIR", "data/sqlite"), "enterprise.db"
        )
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self._init_schema()
        if seed_demo_data:
            self._seed_demo_data()
        # 写入演示数据后开启只读模式, 禁止后续任何写操作
        self.conn.execute("PRAGMA query_only = ON")
        print(f"[DatabaseEngine] db={self.db_path} (只读)")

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

    def _seed_demo_data(self):
        """表为空时写入演示数据, 让数值类问题有可回答的数据源"""
        cursor = self.conn.cursor()

        if cursor.execute("SELECT COUNT(*) FROM employees").fetchone()[0] == 0:
            cursor.executemany(
                "INSERT INTO employees (name, department, salary, hire_date) VALUES (?, ?, ?, ?)",
                [
                    ("张伟", "个金部", 12000.0, "2020-03-01"),
                    ("李娜", "个金部", 9800.0, "2021-07-15"),
                    ("王强", "风险管理部", 15000.0, "2019-11-20"),
                    ("赵敏", "运营部", 10500.0, "2022-05-10"),
                    ("陈杰", "个金部", 13500.0, "2018-09-01"),
                ],
            )

        if cursor.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 0:
            cursor.executemany(
                "INSERT INTO products (name, price, category, stock) VALUES (?, ?, ?, ?)",
                [
                    ("定期存款", 1000.0, "存款", 500),
                    ("理财产品A", 50000.0, "理财", 120),
                    ("信用卡", 0.0, "信贷", 3000),
                    ("保险产品B", 3000.0, "保险", 80),
                    ("基金C", 1000.0, "基金", 200),
                ],
            )

        if cursor.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0:
            cursor.executemany(
                "INSERT INTO orders (customer, amount, status, create_time) VALUES (?, ?, ?, ?)",
                [
                    ("张伟", 12000.0, "paid", "2026-11-01"),
                    ("李娜", 3500.0, "pending", "2026-11-12"),
                    ("王强", 50000.0, "paid", "2026-11-20"),
                    ("赵敏", 800.0, "pending", "2026-11-25"),
                    ("陈杰", 20000.0, "paid", "2026-12-01"),
                ],
            )

        self.conn.commit()

    @staticmethod
    def _is_readonly_query(sql: str) -> bool:
        """仅允许 SELECT / WITH 查询, 防止通过工具修改或删除数据"""
        sql = sql.strip()
        while True:
            if sql.startswith("--"):
                idx = sql.find("\n")
                if idx == -1:
                    return False
                sql = sql[idx + 1:].lstrip()
                continue
            if sql.startswith("/*"):
                idx = sql.find("*/")
                if idx == -1:
                    return False
                sql = sql[idx + 2:].lstrip()
                continue
            break
        lowered = sql.lower()
        return lowered.startswith("select") or lowered.startswith("with")

    def execute(self, sql: str, params=None) -> str:
        """执行只读 SQL, 返回 JSON 格式结果"""
        if not self._is_readonly_query(sql):
            return "仅支持只读 SELECT 查询"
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
