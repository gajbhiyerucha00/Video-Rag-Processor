"""The Video-RAG agent: classify the query -> choose tools -> call Phase 7 -> assemble a grounded response.

The agent contains NO retrieval or answer-generation logic. Retrieval, temporal aggregation and answer
generation all happen in Phase 7 (``VideoRAGBackend``); the agent only decides *what* to ask for and handles
missing data, failures and weak evidence honestly (it never invents an answer).
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import replace
from typing import Any, Dict, List, Optional

from .config import AgentSettings
from .exceptions import BackendError, InvalidRequestError, VideoAgentError
from .models import (CATEGORIES, SOURCES, AgentResponse, Classification, RAGRequest, RAGResult,
                     VideoContext, format_timestamp)
from .query_classifier import QueryClassifier, extract_event_types
from .rag_interface import VideoRAGBackend
from .tools import (TOOLS, ToolPlan, all_available_sources, plan_for_sources, plan_tools)

log = logging.getLogger("video_agent.agent")


class VideoRAGAgent:
    def __init__(self, settings: AgentSettings, backend: VideoRAGBackend, classifier: Optional[QueryClassifier] = None):
        self.settings = settings
        self.cfg = settings.agent
        self.backend = backend
        self.classifier = classifier or QueryClassifier()

    # ------------------------------------------------------------------ #
    def run(self, query: str, ctx: VideoContext, mode: str = "answer", top_k: Optional[int] = None,
            sources: Optional[List[str]] = None, category: Optional[str] = None) -> AgentResponse:
        t0 = time.perf_counter()
        query = (query or "").strip()
        if not query:
            raise InvalidRequestError("query must not be empty")
        if len(query) > self.cfg.max_query_chars:
            raise InvalidRequestError(f"query is longer than {self.cfg.max_query_chars} characters")
        if mode not in ("answer", "search"):
            raise InvalidRequestError("mode must be 'answer' or 'search'")
        if sources:
            bad = [s for s in sources if s not in SOURCES]
            if bad:
                raise InvalidRequestError(f"unknown sources {bad}; valid: {list(SOURCES)}")
        if category and category not in CATEGORIES:
            raise InvalidRequestError(f"unknown category {category!r}; valid: {list(CATEGORIES)}")

        rid = uuid.uuid4().hex[:12]
        trace: List[str] = []
        warnings: List[str] = []

        # 1. classify ---------------------------------------------------- #
        if category:
            cls = Classification(category, [], 1.0, "override", {}, extract_event_types(query))
        else:
            cls = self.classifier.classify(query, ctx.video_type)
        warnings += cls.notes
        trace.append(f"classified as {cls.category} (+{cls.secondary}) conf={cls.confidence} via {cls.method}")

        # 2. choose tools ------------------------------------------------ #
        artifacts = ctx.artifacts if self.cfg.check_artifacts else None
        plan: ToolPlan = (plan_for_sources(sources, artifacts, self.cfg.tools) if sources
                          else plan_tools(cls, ctx.video_type, artifacts, self.cfg.tools))
        warnings += plan.warnings
        trace.append(f"tools: {plan.tools or 'none'}; skipped: {[s['tool'] for s in plan.skipped] or 'none'}")

        def respond(status: str, answer: Optional[str], result: Optional[RAGResult] = None) -> AgentResponse:
            return self._build(rid, query, ctx, mode, status, answer, cls, plan, result, warnings, trace, t0)

        if plan.empty:
            return respond("no_tools_available", self._no_tools_message(ctx, plan))

        # 3. call Phase 7 ------------------------------------------------ #
        req = RAGRequest(query=query, video_id=ctx.video_id, mode=mode,
                         top_k=top_k or self.settings.phase7.default_top_k, sources=plan.sources,
                         event_types=(cls.event_types or None) if "event" in plan.sources else None,
                         category=cls.category, hints={"video_type": ctx.video_type})
        broad = all_available_sources(artifacts, self.cfg.tools)
        result, error = self._call(req, trace)
        if error and self.cfg.fallback_on_error and set(broad) - set(req.sources or []):
            warnings.append("first retrieval attempt failed; retried with all available tools")
            req = replace(req, sources=broad, event_types=None)      # new object: never mutate a sent request
            result, error = self._call(req, trace)
        if error:
            return respond("backend_error", "The retrieval backend failed, so I could not answer this. "
                           "Please try again; the details are in the server log.")
        if result.empty and self.cfg.fallback_on_empty and set(broad) - set(req.sources or []):
            trace.append("no evidence; retrying with all available tools")
            wider = replace(req, sources=broad, event_types=None)
            retry, error2 = self._call(wider, trace)
            if retry is not None:
                req = wider                                   # report what was actually searched
                if not retry.empty:
                    result = retry
                    warnings.append("nothing found with the specialised tools; widened the search to all tools")

        # 4. judge the evidence ------------------------------------------ #
        weak = (result.insufficient_evidence or result.empty or
                (result.confidence is not None and result.confidence < self.cfg.min_confidence))
        if weak:
            msg = result.answer if (result.answer and not result.empty) else self._insufficient_message(req, plan)
            return respond("insufficient_evidence", msg, result)
        if mode == "answer" and not result.answer:
            warnings.append("backend returned evidence but no generated answer")
        return respond("ok", result.answer, result)

    # ------------------------------------------------------------------ #
    def _call(self, req: RAGRequest, trace: List[str]):
        try:
            fn = self.backend.search if req.mode == "search" else self.backend.answer
            res = fn(req)
            trace.append(f"{self.backend.name}.{req.mode}(sources={req.sources}) -> "
                         f"{len(res.segments)} segments, {len(res.evidence)} evidence")
            return res, None
        except VideoAgentError as exc:
            log.warning("backend call failed: %s", exc.message)
            trace.append(f"backend error: {exc.code}")
            return None, exc
        except Exception as exc:                       # a bug in Phase 7 must not crash the API
            log.exception("unexpected backend failure")
            trace.append(f"backend error: {type(exc).__name__}")
            return None, BackendError(f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _no_tools_message(ctx: VideoContext, plan: ToolPlan) -> str:
        why = "; ".join(f"{s['tool']}: {s['reason']}" for s in plan.skipped) or "no retrieval data exists for this video"
        return f"I can't answer this yet because the data needed is not available ({why})."

    @staticmethod
    def _insufficient_message(req: RAGRequest, plan: ToolPlan) -> str:
        searched = ", ".join(req.sources or []) or "the available sources"
        msg = f"I couldn't find enough evidence in the video to answer this (searched: {searched})."
        if plan.skipped:
            msg += " Not searched: " + "; ".join(f"{s['tool']} ({s['reason']})" for s in plan.skipped) + "."
        return msg

    # ------------------------------------------------------------------ #
    def _timestamps(self, result: Optional[RAGResult]) -> List[Dict[str, Any]]:
        if result is None:
            return []
        items = []
        if result.segments:
            ranked = sorted(result.segments, key=lambda s: (-(s.score if s.score is not None else -1), s.start_time))
            for s in ranked:
                items.append((s.video_id, s.start_time, s.end_time, s.score, s.text, s.modalities))
        else:
            for e in result.evidence:
                if e.timestamp is not None:
                    items.append((e.video_id, e.timestamp, e.end_timestamp if e.end_timestamp is not None else e.timestamp,
                                  e.score, e.text, [e.type]))
        seen, out = set(), []
        for vid, a, b, score, text, mods in items:
            key = (vid, round(a, 1), round(b, 1))
            if key in seen:
                continue
            seen.add(key)
            out.append({"video_id": vid, "start_time": a, "end_time": b,
                        "start_timestamp": format_timestamp(a), "end_timestamp": format_timestamp(b),
                        "score": score, "label": (text or "")[:160], "modalities": list(mods)})
            if len(out) >= self.cfg.max_timestamps:
                break
        return out

    def _build(self, rid, query, ctx, mode, status, answer, cls, plan, result, warnings, trace, t0) -> AgentResponse:
        warnings = list(warnings) + (result.warnings if result else [])
        video_ids = sorted({x.video_id for x in (result.segments if result else []) if x.video_id} |
                           {x.video_id for x in (result.evidence if result else []) if x.video_id} |
                           ({ctx.video_id} if ctx.video_id else set()))
        return AgentResponse(
            request_id=rid, query=query, video_id=ctx.video_id, mode=mode, status=status, answer=answer,
            category=cls.category, secondary_categories=list(cls.secondary), classification=cls.to_dict(),
            tools_used=list(plan.tools), tools_skipped=list(plan.skipped),
            timestamps=self._timestamps(result),
            segments=[s.to_dict() for s in (result.segments if result else [])],
            evidence=[e.to_dict() for e in (result.evidence if result else [])],
            video_ids=video_ids, warnings=warnings,
            backend={"name": self.backend.name, "mock": bool(getattr(self.backend, "is_mock", False))},
            trace=list(trace), latency_ms=round((time.perf_counter() - t0) * 1000, 1))