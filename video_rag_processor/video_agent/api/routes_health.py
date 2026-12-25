from fastapi import APIRouter, Depends

from ..service import VideoAgentService
from .deps import get_service
from .schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="API and service status")
def health(service: VideoAgentService = Depends(get_service)):
    return service.health()