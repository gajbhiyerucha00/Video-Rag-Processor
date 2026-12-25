from fastapi import Request

from ..service import VideoAgentService


def get_service(request: Request) -> VideoAgentService:
    return request.app.state.service