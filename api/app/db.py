from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from app.config import settings

SCHEMA = Path(__file__).with_name("schema.sql")


def _open() -> psycopg.Connection:
    return psycopg.connect(settings.database_url, connect_timeout=3)


def apply_schema() -> None:
    """Safe to run on every start: all statements are IF NOT EXISTS."""
    with _open() as conn:
        conn.execute(SCHEMA.read_text())


def connect() -> psycopg.Connection:
    """A connection that understands vector columns. Needs apply_schema() first."""
    conn = _open()
    register_vector(conn)
    return conn
