import logging
from contextlib import asynccontextmanager

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Path
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app import auth
from app.db import apply_schema, connect
from app.retrieval.hybrid import get_chunk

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


class Login(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


@app.post("/api/login")
def login(body: Login):
    token, user = auth.login(body.username, body.password)
    return {"token": token, "role": user.role}


@app.get("/api/chunks/{chunk_id}")
def chunk(
    chunk_id: int = Path(ge=1, le=2**63 - 1),
    user: auth.User = Depends(auth.current_user),
):
    """Open a citation. 404 for forbidden chunks, so their existence is not revealed."""
    with connect() as conn:
        hit = get_chunk(conn, chunk_id, user.role)
    if hit is None:
        raise HTTPException(404, "not found")
    return {
        "id": hit.chunk_id,
        "title": hit.title,
        "section": hit.section,
        "page": hit.page,
        "content": hit.content,
    }
