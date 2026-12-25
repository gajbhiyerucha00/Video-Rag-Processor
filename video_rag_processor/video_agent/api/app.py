"""FastAPI application factory.  Run:  python -m video_agent   (docs at http://127.0.0.1:8000/docs)"""
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .. import __version__
from ..config import AgentSettings
from ..exceptions import VideoAgentError
from ..service import VideoAgentService
from . import routes_health, routes_media, routes_query, routes_videos

log = logging.getLogger("video_agent.api")

FRONTEND_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]   # Phase 9 dev server

DESCRIPTION = """
Upload lecture or CCTV videos, then ask natural-language questions.
Every answer carries **timestamps** and **supporting evidence**. Retrieval and answer generation are done by the
Phase 7 Video-RAG pipeline; this API adds upload/processing management and an agent that routes each query to the
right retrieval tools (lecture, object, event/movement, trajectory, license plate, OCR).
"""


def create_app(settings: Optional[AgentSettings] = None, service: Optional[VideoAgentService] = None) -> FastAPI:
    settings = settings or (service.settings if service else AgentSettings.load())
    logging.basicConfig(level=getattr(logging, settings.server.log_level.upper(), logging.INFO),
                        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or VideoAgentService(settings)
        log.info("Video agent ready (backend=%s)", app.state.service.backend.name)
        yield
        app.state.service.shutdown()

    app = FastAPI(title="Video-RAG Agent API", version=__version__, description=DESCRIPTION, lifespan=lifespan)
    origins = list(dict.fromkeys(list(settings.server.cors_origins or []) + FRONTEND_ORIGINS))
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        request.state.request_id = rid
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:                                    # handled below by the generic handler path
            log.exception("unhandled error %s %s [%s]", request.method, request.url.path, rid)
            return JSONResponse(status_code=500, headers={"X-Request-ID": rid},
                                content={"error": {"code": "internal_error", "message": "Internal server error",
                                                   "request_id": rid}})
        response.headers["X-Request-ID"] = rid
        log.info("%s %s -> %s (%.0f ms) [%s]", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - t0) * 1000, rid)
        return response

    @app.exception_handler(VideoAgentError)
    async def agent_error_handler(request: Request, exc: VideoAgentError):
        rid = getattr(request.state, "request_id", None)
        if exc.status_code >= 500:
            log.error("%s: %s [%s]", exc.code, exc.message, rid)
        return JSONResponse(status_code=exc.status_code,
                            content={"error": {"code": exc.code, "message": exc.message, "request_id": rid}})

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        rid = getattr(request.state, "request_id", None)
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(x) for x in first.get("loc", []) if x != "body")
        msg = f"Invalid request: {where}: {first.get('msg', 'validation failed')}" if first else "Invalid request"
        return JSONResponse(status_code=422, content={
            "error": {"code": "validation_error", "message": msg, "request_id": rid},
            "detail": jsonable_encoder(exc.errors())})

    app.include_router(routes_videos.router)
    app.include_router(routes_media.router)
    app.include_router(routes_query.router)
    app.include_router(routes_health.router)
    return app