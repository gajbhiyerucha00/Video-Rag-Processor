"""VideoAgentService: the single entry point the API calls. All request-handling logic lives here (framework-free)."""
from __future__ import annotations

import logging
import shutil
import time
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from . import __version__
from .agent import VideoRAGAgent
from .artifacts import detect_artifacts
from .config import AgentSettings
from .exceptions import InvalidRequestError, VideoNotReadyError
from .llm_providers import create_provider
from .models import AgentResponse, VideoContext
from .processing import ProcessingManager
from .query_classifier import QueryClassifier
from .rag_interface import VideoRAGBackend, load_backend
from .uploads import ingest_upload
from .video_store import VIDEO_STATUSES, VideoRecord, VideoStore

log = logging.getLogger("video_agent.service")


class VideoAgentService:
    def __init__(self, settings: Optional[AgentSettings] = None, backend: Optional[VideoRAGBackend] = None,
                 store: Optional[VideoStore] = None, manager: Optional[ProcessingManager] = None,
                 classifier: Optional[QueryClassifier] = None):
        self.settings = settings or AgentSettings.load()
        self.backend = backend or load_backend(self.settings.phase7, self.settings.paths)
        self.store = store or VideoStore(self.settings.paths.resolve("storage_root"))
        self.manager = manager or ProcessingManager(self.settings, self.store, self.backend)
        self.llm = create_provider(self.settings.llm)
        self.classifier = classifier or QueryClassifier(self.llm, self.settings.llm)
        self.agent = VideoRAGAgent(self.settings, self.backend, self.classifier)
        self.started_at = time.time()

    # ------------------------------------------------------------------ videos
    def upload(self, stream: BinaryIO, filename: str, video_type: str = "auto",
               process: Optional[bool] = None) -> Tuple[Dict[str, Any], bool, bool]:
        """Returns (video_summary, duplicate, processing_started)."""
        rec, duplicate = ingest_upload(stream, filename, self.store, self.settings, video_type)
        do_process = self.settings.pipeline.auto_process if process is None else process
        started = False
        if do_process and rec.status in ("uploaded", "failed"):
            started = self.manager.submit(rec.video_id)
        return self._summary(self.store.require(rec.video_id)), duplicate, started

    def process_video(self, video_id: str, force: bool = False) -> Tuple[Dict[str, Any], bool]:
        self.store.require(video_id)
        started = self.manager.submit(video_id, force=force)
        return self._summary(self.store.require(video_id)), started

    def list_videos(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        if status is not None and status not in VIDEO_STATUSES:
            raise InvalidRequestError(f"status must be one of {list(VIDEO_STATUSES)}")
        return [self._summary(r) for r in self.store.all() if status in (None, r.status)]

    def get_video(self, video_id: str) -> Dict[str, Any]:
        rec = self.store.require(video_id)
        d = self._summary(rec)
        d.update({"sha256": rec.sha256, "size_bytes": rec.size_bytes, "video_type_requested": rec.video_type_requested,
                  "type_reason": rec.type_reason, "stages": rec.stages, "warnings": rec.warnings,
                  "video_info": rec.video_info, "artifacts": sorted(detect_artifacts(video_id, self.settings.paths))})
        return d

    def _summary(self, rec: VideoRecord) -> Dict[str, Any]:
        planned = self.settings.pipeline.stages.get(rec.video_type or "", [])
        done = sum(1 for n in planned if rec.stages.get(n, {}).get("status") in ("completed", "skipped"))
        return {"video_id": rec.video_id, "filename": rec.original_filename, "status": rec.status,
                "video_type": rec.video_type, "created_at": rec.created_at, "updated_at": rec.updated_at,
                "duration_sec": rec.video_info.get("duration_sec"), "error": rec.error,
                "progress": {"stages_done": done, "stages_total": len(planned)}}

    # ------------------------------------------------------------------ queries
    def _context(self, video_id: Optional[str]) -> VideoContext:
        if video_id:
            rec = self.store.require(video_id)
            if rec.status != "completed":
                hint = f": {rec.error}" if rec.status == "failed" and rec.error else ""
                raise VideoNotReadyError(f"Video '{video_id}' is not ready (status: {rec.status}){hint}",
                                         details={"status": rec.status})
            return VideoContext(video_id, rec.video_type or "general", detect_artifacts(video_id, self.settings.paths),
                                [video_id])
        done = [r for r in self.store.all() if r.status == "completed"]
        if not done:
            raise VideoNotReadyError("No processed videos are available yet")
        arts, types = set(), {r.video_type or "general" for r in done}
        for r in done:
            arts |= detect_artifacts(r.video_id, self.settings.paths)
        return VideoContext(None, types.pop() if len(types) == 1 else "general", arts, [r.video_id for r in done])

    def query(self, mode: str, query: str, video_id: Optional[str] = None, top_k: Optional[int] = None,
              sources: Optional[List[str]] = None, category: Optional[str] = None) -> AgentResponse:
        ctx = self._context(video_id)
        return self.agent.run(query, ctx, mode=mode, top_k=top_k, sources=sources, category=category)

    # ------------------------------------------------------------------ health
    def health(self) -> Dict[str, Any]:
        counts = {s: 0 for s in VIDEO_STATUSES}
        for r in self.store.all():
            counts[r.status] += 1
        backend = dict(self.backend.status())
        try:
            probe = self.store.root / ".write_test"
            probe.write_text("ok")
            probe.unlink()
            writable = True
        except OSError:
            writable = False
        mock = bool(getattr(self.backend, "is_mock", False))
        status = "ok" if writable and not mock else "degraded"
        return {"status": status, "version": __version__, "uptime_s": round(time.time() - self.started_at, 1),
                "services": {
                    "rag_backend": {**backend, "mock": mock},
                    "llm": {"provider": self.settings.llm.provider, "configured": self.llm.configured},
                    "storage": {"writable": writable, "videos": counts},
                    "processing": {"active": self.manager.active, "workers": self.settings.pipeline.max_workers},
                    "tools": {"ffmpeg": bool(shutil.which("ffmpeg")), "ffprobe": bool(shutil.which("ffprobe"))}},
                "notes": (["Phase 7 is not connected: using the MOCK backend"] if mock else [])}

    def shutdown(self) -> None:
        self.manager.shutdown(wait=False)