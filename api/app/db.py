from pathlib import Path

import psycopg
from psycopg import sql
from pgvector.psycopg import register_vector

from app.config import settings

SCHEMA = Path(__file__).with_name("schema.sql")


def _open() -> psycopg.Connection:
    return psycopg.connect(settings.database_url, connect_timeout=3)


def ensure_database(name: str) -> str:
    """Create a sibling database if needed and return its URL (tests and evals)."""
    with psycopg.connect(settings.database_url, autocommit=True, connect_timeout=3) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone():
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    server, _, _ = settings.database_url.rpartition("/")
    return f"{server}/{name}"


def apply_schema() -> None:
    """Safe to run on every start: all statements are IF NOT EXISTS."""
    with _open() as conn:
        conn.execute(SCHEMA.read_text())


def connect() -> psycopg.Connection:
    """A connection that understands vector columns. Needs apply_schema() first."""
    conn = _open()
    register_vector(conn)
    return conn
