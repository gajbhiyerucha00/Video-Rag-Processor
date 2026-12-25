"""UnifiedRetriever: one text query -> visual + transcript + event search -> fused 'moments'.

Fusion = Reciprocal Rank Fusion across branches (raw cosine scores of different models are not
comparable) + a keyword bonus for exact wording in speech / event text + an optional cut-off that
drops weak frame matches (CLIP is poor at abstract, text-heavy queries)."""
import re
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .config import VectorStoreConfig
from .qdrant_store import QdrantStore
from .search import VideoSearcher, TranscriptSearcher, EventSearcher, TimeRange
from .utils import setup_logger, format_timestamp

Encoder = Callable[[str], np.ndarray]

_STOP = set("""a an the is are was were be been am do does did what whats which who whom whose when where why how
of in on at to for from by with about as into than then that this these those it its and or but if so
can could should would will shall may might me my we our you your they their them i he she his her tell
explain describe show give find please""".split())


# ------------------------------------------------------------------ keyword matching
def _content_terms(text: Optional[str]) -> List[str]:
    """Lower-cased content words, crude plural stripping, stop words removed."""
    out = []
    for t in re.findall(r"[a-z0-9]+", (text or "").lower()):
        if t in _STOP:
            continue
        out.append(t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t)
    return out


def keyword_score(q_terms: List[str], text: Optional[str]) -> float:
    """1.0 = the query's content words appear in order, back to back (an exact phrase match);
    otherwise up to 0.5 for the fraction of distinct query words that appear anywhere."""
    if not q_terms or not text:
        return 0.0
    t = _content_terms(text)
    n = len(q_terms)
    for i in range(len(t) - n + 1):
        if t[i:i + n] == q_terms:
            return 1.0
    uniq = set(q_terms)
    return 0.5 * len(uniq & set(t)) / len(uniq)


class UnifiedRetriever:
    """
    Each branch needs a model name (selects its collection) and a query encoder (str -> vector)
    from the SAME model that embedded that branch's data:
      visual     : CLIP/SigLIP *text* encoder, matches frame embeddings
      transcript : sentence/text embedder used on transcript segments
      event      : text embedder used on event descriptions (defaults to the transcript one)
    A branch with no model/encoder is skipped.
    """

    def __init__(self, visual_model: Optional[str] = None, visual_query_encoder: Optional[Encoder] = None,
                 text_model: Optional[str] = None, text_query_encoder: Optional[Encoder] = None,
                 event_model: Optional[str] = None, event_query_encoder: Optional[Encoder] = None,
                 config: Optional[VectorStoreConfig] = None, store: Optional[QdrantStore] = None):
        self.config = config or VectorStoreConfig()
        self.logger = setup_logger("UnifiedRetriever", self.config.log_level)
        self.store = store or QdrantStore(self.config)
        event_model = event_model or text_model
        event_query_encoder = event_query_encoder or text_query_encoder
        self.branches: Dict[str, tuple] = {}
        if visual_model and visual_query_encoder:
            self.branches["visual"] = (VideoSearcher(visual_model, self.config, self.store), visual_query_encoder)
        if text_model and text_query_encoder:
            self.branches["transcript"] = (TranscriptSearcher(text_model, self.config, self.store), text_query_encoder)
        if event_model and event_query_encoder:
            self.branches["event"] = (EventSearcher(event_model, self.config, self.store), event_query_encoder)
        if not self.branches:
            raise ValueError("Give at least one (model, query_encoder) pair.")

    def search(self, query: str, top_k: int = 5, video_name: Optional[str] = None,
               objects: Optional[Sequence[str]] = None, time_range: Optional[TimeRange] = None,
               window_sec: float = 8.0, max_moment_sec: float = 30.0, candidates: Optional[int] = None,
               weights: Optional[Dict[str, float]] = None, rrf_k: int = 60,
               keyword_weight: float = 2.0, min_visual_score: Optional[float] = None,
               visual_margin: Optional[float] = 0.06) -> List[dict]:
        """
        objects        : only applies to visual frames and events (transcripts carry no objects).
        window_sec     : hits from any branches closer than this are merged into one moment.
        weights        : e.g. {"visual": 0.3} to trust frames less than speech.
        keyword_weight : bonus for exact wording. An exact phrase match is worth `keyword_weight`
                         rank-1 hits; 0 turns it off. With a video_name, speech segments containing the
                         exact phrase are also pulled in even if semantic search missed them.
        min_visual_score: drop frame matches with cosine below this (model dependent; CLIP is ~0.2-0.35).
        visual_margin  : drop frame matches more than this below the best frame match (None = off).
        """
        w = {"visual": 1.0, "transcript": 1.0, "event": 1.0, **(weights or {})}
        candidates = candidates or max(top_k * 4, 20)
        q_terms = _content_terms(query)
        hits, ran = [], 0
        for name, (searcher, encode) in self.branches.items():
            kwargs = {"objects": objects} if (objects and name in ("visual", "event")) else {}
            try:
                results = searcher.search(np.asarray(encode(query), dtype=np.float32), top_k=candidates,
                                          video_name=video_name, time_range=time_range, **kwargs)
            except ValueError as exc:   # collection missing / dim mismatch -> skip this branch
                self.logger.warning("Branch '%s' skipped: %s", name, exc)
                continue
            ran += 1
            if name == "visual":
                results = self._filter_visual(results, min_visual_score, visual_margin)
            if name == "transcript" and keyword_weight > 0 and q_terms and video_name:
                results = results + self._lexical_extras(searcher, video_name, q_terms, results, time_range)
            for rank, r in enumerate(results, start=1):
                start = r.get("timestamp_seconds") if name == "visual" else r.get("start_sec")
                if start is None:
                    continue
                end = start if name == "visual" else (r.get("end_sec") if r.get("end_sec") is not None else start)
                # Events describe long *states* (a car stays stopped for 20 s); for grouping, only
                # the first window_sec of one counts, otherwise dense events chain into one huge moment.
                cend = min(float(end), float(start) + window_sec) if name == "event" else float(end)
                text = r.get("text") if name == "transcript" else (r.get("description") if name == "event" else None)
                hits.append({"modality": name, "rank": rank, "start": float(start), "end": float(end),
                             "cend": cend, "video": r.get("video_name"), "data": r,
                             "lex": keyword_score(q_terms, text) if keyword_weight > 0 else 0.0})
        if not ran:
            raise ValueError("No branch could be searched. Index at least one modality first.")

        moments = self._cluster(hits, window_sec, max_moment_sec)
        for m in moments:
            best_rank: Dict[str, int] = {}
            for h in m["hits"]:
                best_rank[h["modality"]] = min(best_rank.get(h["modality"], 10 ** 9), h["rank"])
            m["keyword"] = max((h["lex"] for h in m["hits"]), default=0.0)
            m["score"] = (sum(w[mod] / (rrf_k + r) for mod, r in best_rank.items())
                          + keyword_weight * m["keyword"] / (rrf_k + 1))
        moments.sort(key=lambda m: m["score"], reverse=True)
        return [self._format(m) for m in moments[:top_k]]

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _filter_visual(results: List[dict], min_score: Optional[float], margin: Optional[float]) -> List[dict]:
        if not results:
            return results
        floor = -1.0
        if min_score is not None:
            floor = max(floor, min_score)
        if margin is not None:
            floor = max(floor, max(r["score"] for r in results) - margin)
        return [r for r in results if r["score"] >= floor]

    @staticmethod
    def _lexical_extras(searcher, video_name: str, q_terms: List[str], found: List[dict],
                        time_range: Optional[TimeRange], limit: int = 10) -> List[dict]:
        """Speech segments with an exact phrase match that semantic search did not return."""
        seen = {(r.get("segment_index"), r.get("start_sec")) for r in found}
        extras = []
        for _pid, p in searcher.store.scroll_payloads(searcher.collection, video_name):
            if keyword_score(q_terms, p.get("text")) < 1.0:
                continue
            if time_range:
                t0, t1 = time_range
                if (t1 is not None and (p.get("start_sec") or 0) > t1) or \
                        (t0 is not None and (p.get("end_sec") or 0) < t0):
                    continue
            if (p.get("segment_index"), p.get("start_sec")) in seen:
                continue
            r = searcher._format(p, 0.0)
            r["lexical_only"] = True          # found by wording, not by embedding similarity
            extras.append(r)
            if len(extras) >= limit:
                break
        return extras

    @staticmethod
    def _cluster(hits: List[dict], window_sec: float, max_moment_sec: float) -> List[dict]:
        clusters, cur = [], None
        for h in sorted(hits, key=lambda h: (str(h["video"]), h["start"])):
            if (cur and h["video"] == cur["video"] and h["start"] - cur["cend"] <= window_sec
                    and max(cur["cend"], h["cend"]) - cur["start"] <= max_moment_sec):
                cur["hits"].append(h)
                cur["end"] = max(cur["end"], h["end"])
                cur["cend"] = max(cur["cend"], h["cend"])
            else:
                cur = {"video": h["video"], "start": h["start"], "end": h["end"],
                       "cend": h["cend"], "hits": [h]}
                clusters.append(cur)
        return clusters

    @staticmethod
    def _format(m: dict) -> dict:
        by = lambda mod: sorted((h for h in m["hits"] if h["modality"] == mod), key=lambda h: h["rank"])
        visual, transcript, events = by("visual"), by("transcript"), by("event")
        objs = set()
        for h in visual + events:
            objs.update(h["data"].get("objects") or [])
        return {
            "video_name": m["video"],
            "start_seconds": m["start"], "end_seconds": m["end"],
            "start_timestamp": format_timestamp(m["start"]), "end_timestamp": format_timestamp(m["end"]),
            "score": round(m["score"], 5),
            "keyword_score": round(m["keyword"], 2),
            "modalities": sorted({h["modality"] for h in m["hits"]}),
            "visual": visual[0]["data"] if visual else None,
            "frames": [h["data"].get("frame_filename") for h in visual],
            "transcript": [h["data"] for h in sorted(transcript, key=lambda h: h["start"])],
            "events": [h["data"] for h in events],
            "objects": sorted(objs),
        }