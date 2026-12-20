"""PostgreSQL connection pool and schema bootstrap."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


class Database:
    def __init__(self, dsn: str) -> None:
        self._pool = ConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=5,
            open=True,
            kwargs={"row_factory": dict_row},
            timeout=15.0,
        )

    @contextmanager
    def connection(self) -> Iterator[Connection]:
        with self._pool.connection() as conn:
            yield conn

    def init_schema(self) -> None:
        sql = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
        with self._pool.connection() as conn:
            conn.execute(sql)

    def ping(self) -> bool:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT 1 AS ok").fetchone()
            return bool(row and row["ok"] == 1)

    def close(self) -> None:
        self._pool.close()
