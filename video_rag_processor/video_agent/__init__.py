"""Phase 8 - Agent and API layer for the multimodal Video-RAG project."""
__version__ = "1.0.0"

from .config import AgentSettings  # noqa: E402

__all__ = ["AgentSettings", "VideoAgentService", "VideoRAGAgent", "create_app", "__version__"]


def __getattr__(name):                      # lazy: importing the package must not require FastAPI
    if name == "VideoAgentService":
        from .service import VideoAgentService
        return VideoAgentService
    if name == "VideoRAGAgent":
        from .agent import VideoRAGAgent
        return VideoRAGAgent
    if name == "create_app":
        from .api.app import create_app
        return create_app
    raise AttributeError(name)