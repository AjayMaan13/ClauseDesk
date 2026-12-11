import logging
from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.db import apply_schema, connect

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    apply_schema()
    yield


app = FastAPI(title="ClauseDesk", lifespan=lifespan)


@app.get("/health")
def health():
    """Healthy only if the database answers."""
    try:
        with connect() as conn:
            conn.execute("SELECT 1")
    except psycopg.Error:
        logger.exception("health check: database unavailable")
        return JSONResponse({"ok": False}, status_code=503)
    return {"ok": True}
