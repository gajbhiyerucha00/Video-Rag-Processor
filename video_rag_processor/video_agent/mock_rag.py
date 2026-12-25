"""TEMPORARY stand-in for Phase 7's VideoRAGPipeline.

Phase 7 is the real retrieval + answer generator. This mock exists only so the agent and the API can be run
and tested before Phase 7 is connected. It does plain keyword matching over files that earlier phases already
wrote (Phase 5 ``search_records.jsonl`` and the audio phase transcript segments), has NO visual retrieval and
NO language model, and every result it produces is flagged ``mock=True``. It never invents evidence.
Replace it by setting ``phase7.backend`` to ``auto``/``phase7`` once Phase 7 exists - the API does not change.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .config import PathsConfig
from .models import Evidence, RAGRequest, RAGResult, Segment, format_timestamp

_STOP = {"the", "a", "an", "is", "are", "was", "were", "of", "in", "on", "at", "to", "and", "or", "did", "does", "do",
         "what", "when", "where", "which", "who", "how", "any", "there", "this", "that", "it", "me", "show", "find",
         "tell", "about", "video", "with", "for", "from", "by", "be", "has", "have", "had", "many"}
# which retrieval "sources" a stored record type can serve
_SERVES = {"event": {"event", "trajectory", "object"}, "license_plate": {"plate", "object"},
           "lecture_text": {"lecture_text"}, "transcript": {"transcript"}}


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    return w[:-1] if len(w) > 3 and w[-1] == w[-2] else w


def tokens(text: str) -> Set[str]:
    return {_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 1}


class MockVideoRAG:
    name = "mock"
    is_mock = True
    unavailable_reason: Optional[str] = None

    def __init__(self, paths: Optional[PathsConfig] = None, min_score: float = 0.25):
        self.paths = paths or PathsConfig()
        self.min_score = min_score

    # ------------------------------------------------------------------ #
    def _video_ids(self, video_id: Optional[str]) -> List[str]:
        if video_id:
            return [video_id]
        root = self.paths.resolve("advanced_root")
        return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []

    def _records(self, video_id: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        rec = self.paths.resolve("advanced_root") / video_id / "search_records.jsonl"
        if rec.exists():
            for line in rec.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        continue
        tr = self.paths.resolve("audio_root") / video_id / "transcript" / "transcript_segments.json"
        if tr.exists():
            try:
                data = json.loads(tr.read_text(encoding="utf-8"))
                for s in (data.get("segments", []) if isinstance(data, dict) else data):
                    out.append({"record_type": "transcript", "record_id": f"{video_id}_tr_{s.get('segment_id')}",
                                "video_id": video_id, "start_time": s.get("start_time_sec"),
                                "end_time": s.get("end_time_sec"), "text": s.get("text", "")})
            except ValueError:
                pass
        return out

    def _run(self, req: RAGRequest) -> RAGResult:
        q = tokens(req.query)
        want = set(req.sources) if req.sources else None
        types = set(req.event_types) if req.event_types else None
        hits = []
        for vid in self._video_ids(req.video_id):
            for r in self._records(vid):
                rtype = r.get("record_type", "")
                if want is not None and not (_SERVES.get(rtype, {rtype}) & want):
                    continue
                if types and rtype == "event" and r.get("event_type") not in types:
                    continue
                if r.get("start_time") is None:
                    continue
                overlap = len(q & tokens(str(r.get("text", ""))))
                score = overlap / len(q) if q else 0.0
                if overlap and score >= self.min_score:
                    hits.append((score, vid, r))
        hits.sort(key=lambda h: (-h[0], h[2].get("start_time", 0)))
        hits = hits[: req.top_k]

        res = RAGResult(backend=self.name, mock=True,
                        warnings=["MOCK backend: Phase 7 is not connected; keyword matching only, no visual retrieval."])
        for score, vid, r in hits:
            start, end = float(r["start_time"]), float(r.get("end_time") or r["start_time"])
            kind = {"license_plate": "plate"}.get(r.get("record_type"), r.get("record_type"))
            res.segments.append(Segment(vid, start, end, round(score, 3), str(r.get("text", "")), [kind]))
            res.evidence.append(Evidence(type=kind, video_id=vid, timestamp=start, end_timestamp=end,
                                         text=str(r.get("text", "")), score=round(score, 3), source=r.get("record_id"),
                                         frame_number=r.get("start_frame"), track_id=r.get("track_id")))
        if not hits:
            res.insufficient_evidence = True
            res.confidence = 0.0
            return res
        res.confidence = round(hits[0][0], 3)
        if req.mode == "answer":
            top = hits[0]
            res.answer = (f"[mock answer - Phase 7 not connected] {len(hits)} matching item(s). Best match at "
                          f"{format_timestamp(float(top[2]['start_time']))}: {top[2].get('text', '')}")
        return res

    def answer(self, request: RAGRequest) -> RAGResult:
        return self._run(request)

    def search(self, request: RAGRequest) -> RAGResult:
        r = self._run(request)
        r.answer = None
        return r

    def index_video(self, video_id: str) -> bool:      # nothing to index: it reads files on demand
        return False

    def status(self) -> Dict[str, Any]:
        return {"name": self.name, "mock": True, "available": True,
                "detail": self.unavailable_reason or "mock backend selected"}