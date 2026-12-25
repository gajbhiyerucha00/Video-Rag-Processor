"""Processing stages: each one runs an EXISTING phase and never re-implements it.

Heavy phases run as subprocesses (``python -m ...`` / ``python examples/...``) so the API server stays light,
GPU memory is released after each stage and a crash in one phase cannot take the server down. The commands are
the documented CLIs of the earlier phases and can be overridden per stage with ``pipeline.commands`` in the config.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .artifacts import artifact_paths
from .config import AgentSettings
from .exceptions import StageError


@dataclass
class StageContext:
    video_id: str
    video_path: Path
    video_type: str
    settings: AgentSettings
    backend: Any = None
    prior: Dict[str, Any] = field(default_factory=dict)     # this stage's previous entry in record.stages

    def placeholders(self) -> Dict[str, str]:
        p, paths = self.settings.pipeline, self.settings.paths
        return {"python": sys.executable, "video_path": str(self.video_path), "video_id": self.video_id,
                "processed_root": str(paths.resolve("processed_root")), "audio_root": str(paths.resolve("audio_root")),
                "advanced_root": str(paths.resolve("advanced_root")),
                "tracks_path": str(artifact_paths(self.video_id, paths)["tracks"]),
                "model_type": p.embedding_model_type, "whisper_model": p.whisper_model, "stride": str(p.track_stride),
                "tracker": p.tracker, "interval": str(p.frame_interval_s), "device": p.device,
                "lecture_engine": p.lecture_ocr_engine}

    def artifact(self, key: str) -> Path:
        return artifact_paths(self.video_id, self.settings.paths)[key]


class Stage:
    name = "stage"
    required = False

    def skip_reason(self, ctx: StageContext) -> Optional[str]:
        return None

    def is_done(self, ctx: StageContext) -> bool:
        return False

    def run(self, ctx: StageContext) -> Dict[str, Any]:
        raise NotImplementedError


def run_command(argv: List[str], cwd: Path, timeout: int, name: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    try:
        proc = subprocess.run(argv, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise StageError(f"stage '{name}' timed out after {timeout}s") from None
    except OSError as exc:
        raise StageError(f"stage '{name}' could not start: {exc}") from None
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr.strip() or proc.stdout.strip()).splitlines()[-15:])[-1500:]
        raise StageError(f"stage '{name}' exited with code {proc.returncode}. Command: {' '.join(argv)}\n{tail}")
    return {"returncode": 0, "seconds": round(time.perf_counter() - t0, 1), "command": " ".join(argv)}


class CommandStage(Stage):
    def __init__(self, name: str, template: List[str], done_keys: Optional[List[str]] = None, required: bool = False,
                 skip: Optional[Callable[[StageContext], Optional[str]]] = None,
                 extra: Optional[Callable[[StageContext], List[str]]] = None):
        self.name, self.template, self.done_keys, self.required = name, template, done_keys, required
        self._skip, self._extra = skip, extra

    def skip_reason(self, ctx):
        return self._skip(ctx) if self._skip else None

    def is_done(self, ctx):
        if self.done_keys:
            return all(ctx.artifact(k).exists() for k in self.done_keys)
        return ctx.prior.get("status") == "completed"

    def argv(self, ctx: StageContext) -> List[str]:
        template = ctx.settings.pipeline.commands.get(self.name) or self.template
        ph = ctx.placeholders()
        try:
            argv = [tok.format(**ph) for tok in template]
        except (KeyError, IndexError) as exc:
            raise StageError(f"stage '{self.name}': unknown placeholder {exc} in pipeline.commands") from None
        if self.name not in ctx.settings.pipeline.commands and self._extra:
            argv += self._extra(ctx)
        return argv

    def run(self, ctx):
        return run_command(self.argv(ctx), ctx.settings.paths.root, ctx.settings.pipeline.stage_timeout_s, self.name)


class AdvancedStage(CommandStage):
    """Phase 5. CCTV videos need the Phase 4 tracks; lecture videos run slide/whiteboard OCR instead."""

    CCTV = ["{python}", "-m", "advanced_extraction", "{video_path}", "--tracks", "{tracks_path}", "--mode", "cctv",
            "--output-root", "{advanced_root}", "--video-id", "{video_id}", "--device", "{device}"]
    LECTURE = ["{python}", "-m", "advanced_extraction", "{video_path}", "--mode", "lecture",
               "--output-root", "{advanced_root}", "--video-id", "{video_id}", "--device", "{device}",
               "--lecture-engine", "{lecture_engine}"]

    def __init__(self):
        super().__init__("advanced", self.CCTV, done_keys=["extraction_summary"])

    def skip_reason(self, ctx):
        if ctx.video_type == "cctv" and not ctx.artifact("tracks").exists():
            return "no object-tracking output (tracking stage did not finish)"
        return None

    def argv(self, ctx):
        template = ctx.settings.pipeline.commands.get(self.name)
        if template is None:
            template = self.LECTURE if ctx.video_type == "lecture" else self.CCTV
        ph = ctx.placeholders()
        argv = [tok.format(**ph) for tok in template]
        if self.name not in ctx.settings.pipeline.commands and ctx.video_type == "cctv":
            model = ctx.settings.pipeline.plate_model
            argv += ["--plate-model", str(model)] if model else ["--no-plates"]
        return argv


class IndexStage(Stage):
    """Lets Phase 7 index the new video (if its pipeline offers an index method)."""
    name = "phase7_index"

    def skip_reason(self, ctx):
        if ctx.backend is None or getattr(ctx.backend, "is_mock", False) or not hasattr(ctx.backend, "index_video"):
            return "backend needs no indexing step"
        return None

    def is_done(self, ctx):
        return ctx.prior.get("status") == "completed"

    def run(self, ctx):
        return {"indexed": bool(ctx.backend.index_video(ctx.video_id))}


def build_default_stages(settings: AgentSettings) -> Dict[str, Stage]:
    return {s.name: s for s in [
        CommandStage("frames", ["{python}", "examples/run_example.py", "--video", "{video_path}", "--interval",
                                "{interval}", "--output", "{processed_root}"], done_keys=["frames"], required=True),
        CommandStage("embeddings", ["{python}", "examples/run_embedding_example.py", "--video-name", "{video_id}",
                                    "--model-type", "{model_type}"], done_keys=["embeddings"]),
        CommandStage("vector_index", ["{python}", "examples/run_vector_store_example.py", "--video-name", "{video_id}",
                                      "--model-type", "{model_type}"]),
        CommandStage("audio", ["{python}", "-m", "audio_processing.audio_pipeline", "--video", "{video_path}",
                               "--whisper-model", "{whisper_model}", "--output-dir", "{audio_root}"],
                     done_keys=["transcript"]),
        CommandStage("tracking", ["{python}", "-m", "object_tracking", "--video", "{video_path}", "--stride", "{stride}",
                                  "--tracker", "{tracker}", "--output-root", "{processed_root}"], done_keys=["tracks"]),
        AdvancedStage(),
        IndexStage(),
    ]}