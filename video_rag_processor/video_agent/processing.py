"""ProcessingManager: runs the existing phases for an uploaded video and tracks status.

Statuses: uploaded -> processing -> completed | failed.  Finished stages are reused (their output exists), so
re-submitting a video never repeats work. Only stages marked ``required`` (frame extraction) fail the whole video;
a failed optional stage is recorded and the video still completes, with a warning, using whatever data exists.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

from .config import AgentSettings
from .stages import Stage, StageContext, build_default_stages
from .video_store import VideoStore, utcnow

log = logging.getLogger("video_agent.processing")


def detect_video_type(path: Path) -> Tuple[str, str]:
    """auto -> lecture if the file has an audio track, cctv if not (override with the upload's video_type)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return "general", "ffprobe not found; upload with video_type=lecture or cctv to choose a pipeline"
    try:
        out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type",
                              "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return "general", "ffprobe failed; upload with video_type=lecture or cctv"
    return ("lecture", "file has an audio track") if "audio" in out.stdout else ("cctv", "file has no audio track")


class ProcessingManager:
    def __init__(self, settings: AgentSettings, store: VideoStore, backend=None,
                 stages: Optional[Dict[str, Stage]] = None):
        self.settings, self.store, self.backend = settings, store, backend
        self.stages = stages if stages is not None else build_default_stages(settings)
        pc = settings.pipeline
        self._executor = None if pc.synchronous else ThreadPoolExecutor(max_workers=max(1, pc.max_workers),
                                                                       thread_name_prefix="video-proc")
        self._active: set = set()
        self._lock = threading.Lock()
        self._recover()

    # ------------------------------------------------------------------ #
    def _recover(self) -> None:
        for rec in self.store.all():
            if rec.status == "processing":
                self.store.update(rec.video_id, status="failed",
                                  error="Processing was interrupted (server restart). Call POST /videos/{id}/process "
                                        "to resume; finished stages are reused.")

    @property
    def active(self) -> int:
        return len(self._active)

    def submit(self, video_id: str, force: bool = False) -> bool:
        """Start processing. Returns False if it is already running."""
        with self._lock:
            if video_id in self._active:
                return False
            self.store.require(video_id)
            self._active.add(video_id)
        self.store.update(video_id, status="processing", error=None, warnings=[])
        if self._executor is None:
            self._run(video_id, force)
        else:
            self._executor.submit(self._run, video_id, force)
        return True

    def shutdown(self, wait: bool = False) -> None:
        if self._executor:
            self._executor.shutdown(wait=wait, cancel_futures=not wait)

    # ------------------------------------------------------------------ #
    def _run(self, video_id: str, force: bool) -> None:
        try:
            rec = self.store.require(video_id)
            path = self.store.video_path(rec)
            vtype, reason = (rec.video_type_requested, "chosen at upload") if rec.video_type_requested != "auto" \
                else detect_video_type(path)
            self.store.update(video_id, video_type=vtype, type_reason=reason)
            names = self.settings.pipeline.stages.get(vtype, [])
            warnings, fatal = [], None
            for name in names:
                stage = self.stages.get(name)
                if stage is None:
                    self.store.set_stage(video_id, name, status="skipped", reason="unknown stage name in config")
                    warnings.append(f"stage '{name}' is not defined")
                    continue
                prior = self.store.require(video_id).stages.get(name, {})
                ctx = StageContext(video_id, path, vtype, self.settings, self.backend, prior)
                skip = stage.skip_reason(ctx)
                if skip:
                    self.store.set_stage(video_id, name, status="skipped", reason=skip)
                    warnings.append(f"stage '{name}' skipped: {skip}")
                    continue
                if not force and stage.is_done(ctx):
                    self.store.set_stage(video_id, name, status="completed", reused_existing_output=True,
                                         error=None, finished_at=utcnow())
                    continue
                self.store.set_stage(video_id, name, status="running", started_at=utcnow(), error=None,
                                     reused_existing_output=False)
                try:
                    info = stage.run(ctx) or {}
                    self.store.set_stage(video_id, name, status="completed", finished_at=utcnow(), info=info)
                except Exception as exc:
                    msg = str(exc)[:2000]
                    log.error("stage %s failed for %s: %s", name, video_id, msg.splitlines()[0] if msg else exc)
                    self.store.set_stage(video_id, name, status="failed", finished_at=utcnow(), error=msg)
                    if stage.required:
                        fatal = f"Required stage '{name}' failed: {msg}"
                        break
                    warnings.append(f"stage '{name}' failed (video usable without it): {msg.splitlines()[0] if msg else exc}")
            if fatal:
                self.store.update(video_id, status="failed", error=fatal, warnings=warnings)
            else:
                self.store.update(video_id, status="completed", error=None, warnings=warnings)
        except Exception as exc:                          # never leave a video stuck in "processing"
            log.exception("processing crashed for %s", video_id)
            self.store.update(video_id, status="failed", error=f"Unexpected error: {type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                self._active.discard(video_id)