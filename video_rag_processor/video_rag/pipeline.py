"""VideoRAGPipeline: question -> multimodal retrieval -> temporal aggregation -> grounded answer."""
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

from .aggregation import TemporalAggregator, prepare_evidence
from .config import RAGConfig
from .exceptions import RetrievalError
from .generation import AnswerGenerator, FrameStore
from .llm import LLMClient, build_llm_client
from .models import Evidence, Modality, RAGAnswer, VideoSegment
from .retrievers import (EmbedFn, EvidenceRetriever, JsonMapping, JsonTimelineRetriever, TrackingRetriever,
                         VisualRetriever)
from .routing import QueryRouter, RoutingDecision
from .timeline import TimelineAligner, VideoCatalog

logger = logging.getLogger("video_rag.pipeline")
VideoIds = Union[None, str, Sequence[str]]


@dataclass
class SegmentSearch:
    """Result of retrieval + aggregation (no answer generation)."""
    segments: List[VideoSegment]
    evidence: List[Evidence]
    routing: RoutingDecision
    warnings: List[str] = field(default_factory=list)
    timings_sec: Dict[str, float] = field(default_factory=dict)


class VideoRAGPipeline:
    """
        pipeline = VideoRAGPipeline.from_project(RAGConfig(...))
        result = pipeline.answer("what is database normalization?", video_id="lecture01")
    """

    def __init__(self, config: Optional[RAGConfig] = None, retrievers: Sequence[EvidenceRetriever] = (),
                 llm: Optional[LLMClient] = None, catalog: Optional[VideoCatalog] = None,
                 frame_store: Optional[FrameStore] = None):
        self.config = config or RAGConfig()
        cfg = self.config
        self.retrievers = list(retrievers)
        self.catalog = catalog or VideoCatalog(cfg.processed_videos_root)
        self.aligner = TimelineAligner({n: m.offset_sec for n, m in cfg.modalities.items() if m.offset_sec})
        self.router = QueryRouter(cfg.routing_mode)
        self.aggregator = TemporalAggregator(cfg.segment, cfg.modalities)
        self.llm = llm if llm is not None else build_llm_client(cfg.llm)
        self.frame_store = frame_store or FrameStore(cfg.processed_videos_root, cfg.llm.image_max_side,
                                                     cfg.llm.jpeg_quality)
        self.generator = AnswerGenerator(self.llm, cfg.llm, self.frame_store if cfg.llm.send_images else None,
                                         cfg.on_ungrounded)

    # ------------------------------------------------------------------ #
    # Building from the project's existing modules
    # ------------------------------------------------------------------ #
    @classmethod
    def from_project(cls, config: Optional[RAGConfig] = None, llm: Optional[LLMClient] = None,
                     visual_searcher=None, visual_embed_fn: Optional[EmbedFn] = None,
                     extra_retrievers: Sequence[EvidenceRetriever] = ()) -> "VideoRAGPipeline":
        """
        Visual: Phase 2 CLIP/SigLIP + the Qdrant frame collection (pass `visual_searcher` + `visual_embed_fn`
        to reuse objects you already have, otherwise they are created from config.visual).
        Transcript/OCR/event JSON files from config.sources, Phase 4 tracking, and any `extra_retrievers`
        (e.g. a PayloadRetriever over your transcript-embedding collection).
        """
        cfg = config or RAGConfig()
        root = cfg.processed_videos_root
        retrievers: List[EvidenceRetriever] = []
        if cfg.visual.enabled:
            if visual_searcher is None or visual_embed_fn is None:
                visual_searcher, visual_embed_fn = _build_visual(cfg)
            retrievers.append(VisualRetriever(visual_searcher, visual_embed_fn, cfg.visual.floor, cfg.visual.ceil))
        for src in cfg.sources:
            if src.enabled:
                mapping = JsonMapping(src.items_key, src.start_key, src.end_key, src.time_key, tuple(src.text_keys),
                                      src.label_key, tuple(src.extra_keys), src.unit)
                retrievers.append(JsonTimelineRetriever(Modality(src.modality),
                                                        src.path_template.replace("{root}", root), mapping))
        if cfg.tracking_path_template:
            retrievers.append(TrackingRetriever(cfg.tracking_path_template.replace("{root}", root)))
        retrievers.extend(extra_retrievers)
        return cls(cfg, retrievers, llm=llm)

    def describe_sources(self) -> List[dict]:
        return [{"name": r.name, "modality": r.modality.value, "videos": r.available_videos()}
                for r in self.retrievers]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def find_segments(self, query: str, video_id: VideoIds = None) -> SegmentSearch:
        """Retrieve evidence from every relevant source and merge it into timestamped video segments."""
        query = (query or "").strip()
        if not query:
            raise ValueError("query must be a non-empty string")
        video_ids = self._normalize_ids(video_id)
        cfg = self.config
        t0 = time.time()

        active = [r for r in self.retrievers if cfg.modalities[r.modality.value].enabled]
        if not active:
            raise RetrievalError("No retrieval sources are configured or enabled.")
        routing = self.router.route(query, {r.modality for r in active})
        weights = {m: cfg.modalities[m.value].weight * mult for m, mult in routing.multipliers.items()}

        raw: List[Evidence] = []
        warnings: List[str] = []
        queried = failed = 0
        for retriever in active:
            if retriever.modality not in routing.multipliers:
                continue
            queried += 1
            try:
                raw.extend(retriever.retrieve(query, video_ids, cfg.modalities[retriever.modality.value].top_k))
            except Exception as exc:  # noqa: BLE001  (one broken source must not stop the others)
                failed += 1
                warnings.append(f"{retriever.name}: {exc}")
                logger.warning("Retriever %s failed: %s", retriever.name, exc)
        if queried and failed == queried:
            raise RetrievalError("All retrieval sources failed: " + "; ".join(warnings))
        t_retrieved = time.time()

        evidence = prepare_evidence(raw, self.aligner, self.catalog, cfg.modalities)
        segments = [s for s in self.aggregator.aggregate(evidence, self.catalog, weights)
                    if s.score >= cfg.segment.min_segment_score][: cfg.segment.max_segments]
        for i, seg in enumerate(segments, 1):
            seg.segment_id = f"S{i}"
        logger.info("Query %r: %d evidence item(s) -> %d segment(s)", query, len(evidence), len(segments))
        return SegmentSearch(segments, evidence, routing, warnings,
                             {"retrieval": round(t_retrieved - t0, 3), "aggregation": round(time.time() - t_retrieved, 3)})

    def answer(self, query: str, video_id: VideoIds = None) -> RAGAnswer:
        """Full Video-RAG: segments -> grounded, timestamp-cited answer (or a clear 'insufficient evidence')."""
        search = self.find_segments(query, video_id)
        t0 = time.time()
        result = self.generator.generate(query.strip(), search.segments)
        timings = dict(search.timings_sec, generation=round(time.time() - t0, 3))
        return RAGAnswer(
            query=query.strip(), video_ids=self._normalize_ids(video_id), answer=result.text,
            sufficient_evidence=result.sufficient, grounded=result.grounded, citations=result.citations,
            segments=search.segments, warnings=search.warnings + result.warnings, llm=result.llm_info,
            timings_sec=timings, routing=search.routing.to_dict())

    @staticmethod
    def _normalize_ids(video_id: VideoIds) -> Optional[List[str]]:
        if video_id is None:
            return None
        ids = [video_id] if isinstance(video_id, str) else list(video_id)
        ids = list(dict.fromkeys(v for v in ids if isinstance(v, str) and v.strip()))
        if not ids:
            raise ValueError("video_id must be a non-empty string or a list of ids (or None for all videos)")
        return ids


def _build_visual(cfg: RAGConfig):
    """Create the Phase 2 text encoder and the Phase 2 Qdrant searcher from config.visual (lazy: loads the model)."""
    from embedding import EmbeddingConfig, EmbeddingGenerator
    from vector_store import VectorStoreConfig, VideoSearcher
    v = cfg.visual
    generator = EmbeddingGenerator(EmbeddingConfig(model_type=v.model_type, model_name=v.model_name, device=v.device))
    searcher = VideoSearcher(generator.embedder.model_name,
                             VectorStoreConfig(qdrant_mode="local", local_path=v.qdrant_path,
                                               collection_name=v.collection_name,
                                               processed_videos_root=cfg.processed_videos_root))
    return searcher, generator.generate_text_embedding