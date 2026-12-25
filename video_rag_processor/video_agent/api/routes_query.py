"""POST /search and POST /ask - both go through the agent, which calls Phase 7."""
from fastapi import APIRouter, Depends

from ..service import VideoAgentService
from .deps import get_service
from .schemas import ErrorResponse, QueryRequest, QueryResponse

router = APIRouter(tags=["query"])
ERRORS = {400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 409: {"model": ErrorResponse},
          502: {"model": ErrorResponse}}


@router.post("/search", response_model=QueryResponse, responses=ERRORS,
             summary="Find relevant video segments (no generated answer)")
def search(body: QueryRequest, service: VideoAgentService = Depends(get_service)):
    r = service.query("search", body.query, body.video_id, body.top_k, body.sources, body.category)
    return r.to_dict()


@router.post("/ask", response_model=QueryResponse, responses=ERRORS,
             summary="Ask a question: grounded answer + timestamps + evidence")
def ask(body: QueryRequest, service: VideoAgentService = Depends(get_service)):
    r = service.query("answer", body.query, body.video_id, body.top_k, body.sources, body.category)
    return r.to_dict()