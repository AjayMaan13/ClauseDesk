import logging
import os
import pathlib
import time
from contextlib import asynccontextmanager

import psycopg
from typing import Annotated, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Path, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool

from app import auth
from app.config import settings
from app.batch import jobs
from app.limits import login_limiter, over_budget
from app.cache.embeddings import CachedEmbedder
from app.db import apply_schema, connect
from app.ingest.parse import IngestError
from app.ingest.upload import MAX_UPLOAD_BYTES, ingest_upload
from app.guardrails.input import MAX_QUESTION_CHARS
from app.retrieval.hybrid import get_chunk
from app.review import service, store
from app.review.graph import setup_checkpointer
from app.review.schemas import Decision, DecisionBody
from app.sse import Models, event_stream, get_models

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    apply_schema()
    setup_checkpointer()  # the tables that hold paused reviews
    with connect() as conn:
        conn.autocommit = True
        if failed := store.fail_interrupted(conn):
            logger.warning("marked %s interrupted review(s) as failed", failed)
    yield


app = FastAPI(title="ClauseDesk", lifespan=lifespan)


# --- health ------------------------------------------------------------------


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


MODEL_CHECK_SECONDS = 60
_model_check: dict = {"at": 0.0, "ok": False}


@app.get("/health/model")
def health_model(models: Models = Depends(get_models)):
    """Healthy only if the model service accepts our key: one tiny embedding request.

    /health cannot tell: a wrong key or an empty OpenRouter balance leaves the
    database fine while every question fails. The answer is remembered for a
    minute, so a monitor (or a stranger) calling this often cannot run up cost.
    """
    now = time.monotonic()
    if now - _model_check["at"] > MODEL_CHECK_SECONDS:
        try:
            models.embedder.embed(["health check"])
            _model_check["ok"] = True
        except Exception:
            logger.exception("health check: model service unavailable")
            _model_check["ok"] = False
        _model_check["at"] = now
    if not _model_check["ok"]:
        return JSONResponse({"ok": False}, status_code=503)
    return {"ok": True}


# --- login and citations -----------------------------------------------------


class Login(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


def client_address(request: Request) -> str:
    """Who is asking, for the login limit. Only believe X-Forwarded-For behind our own proxy."""
    if settings.trust_proxy and (forwarded := request.headers.get("x-forwarded-for")):
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.post("/api/login")
def login(body: Login, request: Request):
    client = client_address(request)
    if login_limiter.blocked(client):
        raise HTTPException(429, "too many wrong passwords; try again in a few minutes")
    try:
        token, user = auth.login(body.username, body.password)
    except HTTPException as error:
        if error.status_code == 401:  # a wrong guess counts; "not configured" does not
            login_limiter.record_failure(client)
        raise
    return {"token": token, "role": user.role}


def require_budget() -> None:
    """Refuse new model work once the daily spend limit is used up (see limits.py)."""
    with connect() as conn:
        if over_budget(conn):
            raise HTTPException(429, "the daily demo budget is used up; try again tomorrow")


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


# --- ask: the streaming endpoint ---------------------------------------------


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


@app.post("/api/ask")
async def ask(
    body: Question,
    user: auth.User = Depends(auth.current_user),
    models: Models = Depends(get_models),
):
    """Stream the agent's work as server-sent events (see sse.py).

    The role comes from the login token, never from the request body.
    """
    require_budget()
    events = event_stream(body.question, user.role, models, user.name)

    async def stream():
        try:
            async for frame in iterate_in_threadpool(events):
                yield frame
        finally:  # also runs if the browser goes away: no further model calls
            events.close()

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --- contract review ----------------------------------------------------------


def require_reviewer(user: auth.User) -> None:
    """Only legal and procurement may upload and review contracts."""
    if user.role not in service.REVIEW_ROLES:
        raise HTTPException(403, "your role cannot review contracts")


@app.post("/api/documents", status_code=201)
def upload_document(
    file: UploadFile = File(...),
    user: auth.User = Depends(auth.current_user),
    models: Models = Depends(get_models),
):
    """Upload a contract (.pdf, .txt or .md, up to 5 MB). Returns its document id."""
    require_reviewer(user)
    data = file.file.read(MAX_UPLOAD_BYTES + 1)  # one byte over the limit is enough to refuse it
    with connect() as conn:
        conn.autocommit = True
        try:
            document_id = ingest_upload(
                conn, file.filename or "contract", data, CachedEmbedder(conn, models.embedder)
            )
        except IngestError as error:
            raise HTTPException(422, str(error)) from None
        store.audit(conn, user.name, "document_uploaded", {"document_id": document_id})
    return {"document_id": document_id}


class StartReview(BaseModel):
    document_id: int = Field(ge=1, le=2**63 - 1)


def run_in_background(review_id: int, role: str, models: Models) -> None:
    """The slow part of a review. It opens its own connection: the request is long over."""
    with connect() as conn:
        conn.autocommit = True
        embedder = CachedEmbedder(conn, models.embedder)
        service.run_review(conn, review_id, role, models.chat, embedder, models.reranker)


@app.post("/api/reviews", status_code=202)
def start_review(
    body: StartReview,
    background: BackgroundTasks,
    user: auth.User = Depends(auth.current_user),
    models: Models = Depends(get_models),
):
    """Start a review. It takes a while, so this returns at once; poll GET /api/reviews/{id}."""
    require_reviewer(user)
    require_budget()
    with connect() as conn:
        conn.autocommit = True
        review_id = service.start_review(conn, body.document_id, user.role, user.name, models.chat)
    if review_id is None:
        raise HTTPException(404, "not found")  # missing and forbidden look the same
    background.add_task(run_in_background, review_id, user.role, models)
    return {"review_id": review_id, "status": "processing"}


# --- bulk review (batch) -----------------------------------------------------


class StartBatch(BaseModel):
    document_ids: list[Annotated[int, Field(ge=1, le=2**63 - 1)]] = Field(
        min_length=1, max_length=jobs.MAX_CONTRACTS
    )


def submit_in_background(job_id: int, models: Models) -> None:
    """Search each contract and send the batch. Opens its own connection: the request is over."""
    with connect() as conn:
        conn.autocommit = True
        embedder = CachedEmbedder(conn, models.embedder)
        jobs.submit(conn, job_id, models.batch, models.chat, embedder, models.reranker)


def refresh_in_background(job_id: int, models: Models) -> None:
    with connect() as conn:
        conn.autocommit = True
        embedder = CachedEmbedder(conn, models.embedder)
        try:
            jobs.refresh(conn, job_id, models.batch, models.chat, embedder, models.reranker)
        except Exception:
            logger.exception("batch %s: refresh failed", job_id)


@app.post("/api/reviews/batch", status_code=202)
def start_batch(
    body: StartBatch,
    background: BackgroundTasks,
    user: auth.User = Depends(auth.current_user),
    models: Models = Depends(get_models),
):
    """Review many contracts in one go, at about half the price. The answers can take
    up to 24 hours; finished reviews then wait in the approval queue like any other.
    Only public or synthetic contracts are accepted."""
    require_reviewer(user)
    require_budget()
    with connect() as conn:
        conn.autocommit = True
        try:
            job_id, review_ids = jobs.prepare(conn, body.document_ids, user.role, user.name, models.chat)
        except service.ReviewNotFound:
            raise HTTPException(404, "not found") from None
        except jobs.BatchRefused as error:
            raise HTTPException(422, str(error)) from None
    background.add_task(submit_in_background, job_id, models)
    return {"batch_id": job_id, "review_ids": review_ids, "status": "preparing"}


@app.get("/api/batches/{batch_id}")
def get_batch(
    batch_id: int = Path(ge=1, le=2**63 - 1),
    user: auth.User = Depends(auth.current_user),
):
    require_reviewer(user)
    with connect() as conn:
        batch = jobs.describe(conn, batch_id)
    if batch is None:
        raise HTTPException(404, "not found")
    return batch


@app.post("/api/batches/{batch_id}/refresh", status_code=202)
def refresh_batch(
    background: BackgroundTasks,
    batch_id: int = Path(ge=1, le=2**63 - 1),
    user: auth.User = Depends(auth.current_user),
    models: Models = Depends(get_models),
):
    """Ask OpenRouter whether the batch is done and, if so, finish its reviews
    (in the background; poll GET /api/batches/{id})."""
    require_reviewer(user)
    with connect() as conn:
        if jobs.describe(conn, batch_id) is None:
            raise HTTPException(404, "not found")
    background.add_task(refresh_in_background, batch_id, models)
    return {"batch_id": batch_id}


@app.get("/api/reviews")
def review_queue(
    status: Literal["processing", "awaiting_approval", "approved", "rejected", "failed"] | None = None,
    user: auth.User = Depends(auth.current_user),
):
    """The approval queue. Use ?status=awaiting_approval for what needs a decision."""
    require_reviewer(user)
    with connect() as conn:
        return store.list_reviews(conn, user.role, status)


@app.get("/api/reviews/{review_id}")
def get_review(
    review_id: int = Path(ge=1, le=2**63 - 1),
    user: auth.User = Depends(auth.current_user),
):
    require_reviewer(user)
    with connect() as conn:
        review = store.get_review(conn, review_id, user.role)
    if review is None:
        raise HTTPException(404, "not found")
    return review


@app.post("/api/reviews/{review_id}/decision")
def decide(
    body: DecisionBody,
    review_id: int = Path(ge=1, le=2**63 - 1),
    user: auth.User = Depends(auth.current_user),
    models: Models = Depends(get_models),
):
    """Approve, edit or reject. The decider is the logged-in user, never a name in the body."""
    require_reviewer(user)
    decision = Decision(**body.model_dump(), user=user.name)
    with connect() as conn:
        conn.autocommit = True
        try:
            service.decide_review(
                conn, review_id, user.role, decision, models.chat, models.embedder, models.reranker
            )
        except service.ReviewNotFound:
            raise HTTPException(404, "not found") from None
        except service.ReviewStateError as error:
            raise HTTPException(409, str(error)) from None
        return store.get_review(conn, review_id, user.role)


# --- audit ----------------------------------------------------------------------


@app.get("/api/audit")
def audit_trail(user: auth.User = Depends(auth.current_user)):
    """Who did what, when, with which model and prompt version. Newest first."""
    require_reviewer(user)
    with connect() as conn:
        return store.list_audit(conn)


# --- the web app ----------------------------------------------------------------
# In the Docker image the built web app sits next to the API, so one container serves
# both. This is the LAST route on purpose: every /api path above is matched first.
WEB_DIST = pathlib.Path(os.environ.get("WEB_DIST", ""))
if os.environ.get("WEB_DIST") and WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
