"""Transcript segmentation: cleaned Whisper segments -> search-sized, sentence-aware chunks.

Pipeline
--------
1. Flatten the transcript into *tokens* (words). Real word timestamps are used when Whisper
   produced them; otherwise tokens get times interpolated *inside their Whisper segment*
   (proportional to character length) -- these are approximations and are flagged as such.
2. Split the token stream into sentences (terminal punctuation, abbreviation-aware). Sentences may
   span Whisper segments.
3. Greedily pack sentences into chunks limited by max_words / max_chars / max_duration and never
   across a pause longer than max_gap_sec. A sentence that alone exceeds a limit is split, preferring
   Whisper-segment boundaries, then commas/semicolons, then anywhere.
4. Merge chunks shorter than min_duration_sec / min_words into a neighbour when limits allow.
5. Optionally repeat the last `overlap_sentences` sentences at the start of the next chunk
   (done while packing, so the max_* limits still hold).

Timestamp precision (`timestamp_precision` on every output segment)
--------------------------------------------------------------------
* "word"        both boundaries come from Whisper word-level timestamps.
* "segment"     boundaries coincide with Whisper segment boundaries (segment-level accuracy).
* "approximate" at least one boundary falls *inside* a Whisper segment and was interpolated; the
                error is bounded by that Whisper segment's duration.
Exact sentence-level timing is never claimed when it cannot be established.
"""
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .config import AudioProcessingConfig
from .exceptions import SegmentationError
from .utils import seconds_to_timestamp_ms, setup_logger

_ABBREVIATIONS = {"mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.", "e.g.", "i.e.",
                  "fig.", "eq.", "no.", "approx.", "inc.", "ltd.", "cf.", "al."}
_TERMINAL = re.compile(r"[.!?…][\"')\]”’]*$")
_SOFT_BREAK = re.compile(r"[,;:–—][\"')\]”’]*$")
_INITIALISM = re.compile(r"^(?:[A-Za-z]\.){1,}$")      # "U.S." / "A."


@dataclass
class _Token:
    text: str
    start: float
    end: float
    seg_id: Any
    start_kind: str          # "word" | "segment" | "approx"
    end_kind: str
    seg_last: bool = False   # last token of its Whisper segment


def _is_sentence_end(text: str) -> bool:
    if not _TERMINAL.search(text):
        return False
    bare = text.rstrip("\"')]”’").lower()
    return bare not in _ABBREVIATIONS and not _INITIALISM.match(bare)


class TranscriptSegmenter:
    def __init__(self, config: Optional[AudioProcessingConfig] = None):
        self.config = config or AudioProcessingConfig()
        self.config.validate()
        self.logger = setup_logger("TranscriptSegmenter", self.config.log_level)

    # ------------------------------------------------------------------ public
    def segment(self, cleaned: Dict[str, Any]) -> Dict[str, Any]:
        segs = cleaned.get("segments") or []
        tokens = self._tokenize(segs)
        sentences = self._split_sentences(tokens)
        try:
            groups = self._merge_short(self._pack(sentences))
        except Exception as exc:
            raise SegmentationError(f"Segmentation failed: {exc}") from exc

        out = []
        for gid, group in enumerate(groups):
            toks = self._flat(group["seed"] + group["own"])
            text = " ".join(t.text for t in toks)
            first, last = toks[0], toks[-1]
            start, end = round(first.start, 3), round(max(last.end, first.start), 3)
            ids: List[Any] = []
            for t in toks:
                if t.seg_id not in ids:
                    ids.append(t.seg_id)
            out.append({
                "segment_id": gid,
                "start_time_sec": start, "end_time_sec": end,
                "start_timestamp": seconds_to_timestamp_ms(start), "end_timestamp": seconds_to_timestamp_ms(end),
                "text": text, "word_count": len(toks), "character_count": len(text),
                "source_segment_ids": ids,
                "timestamp_precision": self._precision(first.start_kind, last.end_kind),
            })
        counts: Dict[str, int] = {}
        for s in out:
            counts[s["timestamp_precision"]] = counts.get(s["timestamp_precision"], 0) + 1
        return {
            "num_segments": len(out),
            "segmentation_config": {k: getattr(self.config, k) for k in (
                "max_words", "max_chars", "max_duration_sec", "min_duration_sec", "min_words",
                "max_gap_sec", "overlap_sentences")},
            "timestamp_precision_counts": counts,
            "timestamp_note": ("'word': from Whisper word timestamps; 'segment': equals Whisper segment boundaries; "
                               "'approximate': a boundary lies inside a Whisper segment and was interpolated "
                               "(error <= that segment's duration)."),
            "segments": out,
        }

    # ------------------------------------------------------------------ step 1
    def _tokenize(self, segs: List[dict]) -> List[_Token]:
        tokens: List[_Token] = []
        for pos, seg in enumerate(segs):
            sid = seg.get("id", pos)
            text = " ".join(str(seg.get("text", "")).split())
            if not text:
                continue
            start, end = float(seg["start"]), float(seg["end"])
            words = seg.get("words") or []
            if words and "".join("".join(w["word"].split()) for w in words) == "".join(text.split()):
                toks = [_Token(w["word"], float(w["start"]), float(w["end"]), sid, "word", "word") for w in words]
            else:
                parts = text.split()
                weights = [len(p) + 1 for p in parts]
                total, acc, toks = float(sum(weights)), 0.0, []
                for p, wt in zip(parts, weights):
                    a = start + (end - start) * acc / total
                    acc += wt
                    b = start + (end - start) * acc / total
                    toks.append(_Token(p, a, b, sid, "approx", "approx"))
                toks[0].start, toks[0].start_kind = start, "segment"
                toks[-1].end, toks[-1].end_kind = end, "segment"
            toks[-1].seg_last = True
            tokens.extend(toks)
        return tokens

    # ------------------------------------------------------------------ step 2
    @staticmethod
    def _split_sentences(tokens: List[_Token]) -> List[List[_Token]]:
        sentences, cur = [], []
        for t in tokens:
            cur.append(t)
            if _is_sentence_end(t.text):
                sentences.append(cur)
                cur = []
        if cur:
            sentences.append(cur)
        return sentences

    # ------------------------------------------------------------------ limits
    def _fits(self, tokens: List[_Token]) -> bool:
        c = self.config
        if not tokens:
            return True
        chars = sum(len(t.text) for t in tokens) + len(tokens) - 1
        return (len(tokens) <= c.max_words and chars <= c.max_chars
                and tokens[-1].end - tokens[0].start <= c.max_duration_sec)

    @staticmethod
    def _flat(group: List[List[_Token]]) -> List[_Token]:
        return [t for s in group for t in s]

    # ------------------------------------------------------------------ step 3
    def _pack(self, sentences: List[List[_Token]]) -> List[dict]:
        """Greedy packing. A group is {"seed": [...], "own": [...]}: `seed` holds sentences repeated from
        the previous group (overlap), `own` the new ones. Limits apply to seed + own."""
        pieces: List[List[_Token]] = []
        for s in sentences:
            pieces.extend([s] if self._fits(s) else self._split_long(s))
        n = self.config.overlap_sentences
        groups: List[dict] = []
        cur: dict = {"seed": [], "own": []}
        for p in pieces:
            if cur["own"]:
                gap = p[0].start - cur["own"][-1][-1].end
                if gap > self.config.max_gap_sec or not self._fits(self._flat(cur["seed"] + cur["own"]) + p):
                    groups.append(cur)
                    allp = cur["seed"] + cur["own"]
                    seed = allp[-n:] if (n > 0 and len(allp) > n) else []
                    while seed and (gap > self.config.max_gap_sec or not self._fits(self._flat(seed) + p)):
                        seed = seed[1:]
                    cur = {"seed": seed, "own": []}
            cur["own"].append(p)
        if cur["own"]:
            groups.append(cur)
        return groups

    def _split_long(self, tokens: List[_Token]) -> List[List[_Token]]:
        """Split an over-long sentence, preferring segment boundaries > commas > anywhere."""
        out, rest = [], tokens
        while rest:
            n = 1
            while n < len(rest) and self._fits(rest[:n + 1]):
                n += 1
            if n >= len(rest):
                out.append(rest)
                break
            best_i, best_cls = n, 1
            for i in range(n, max(1, n // 2) - 1, -1):          # cut after token i-1
                tok = rest[i - 1]
                cls = 3 if tok.seg_last else (2 if _SOFT_BREAK.search(tok.text) else 1)
                if cls > best_cls:
                    best_i, best_cls = i, cls
                    if cls == 3:
                        break
            out.append(rest[:best_i])
            rest = rest[best_i:]
        return out

    # ------------------------------------------------------------------ step 4
    def _is_short(self, g: dict) -> bool:
        toks = self._flat(g["seed"] + g["own"])
        return (toks[-1].end - toks[0].start) < self.config.min_duration_sec or len(toks) < self.config.min_words

    def _can_merge(self, a: dict, b: dict) -> bool:
        gap = b["own"][0][0].start - a["own"][-1][-1].end
        return gap <= self.config.max_gap_sec and self._fits(self._flat(a["seed"] + a["own"] + b["own"]))

    def _merge_short(self, groups: List[dict]) -> List[dict]:
        """Merge short groups into a neighbour (seeds of the absorbed group are dropped: they duplicate its predecessor)."""
        i = 0
        while i < len(groups):
            if self._is_short(groups[i]):
                if i > 0 and self._can_merge(groups[i - 1], groups[i]):
                    groups[i - 1]["own"] = groups[i - 1]["own"] + groups[i]["own"]
                    del groups[i]
                    continue
                if i + 1 < len(groups) and self._can_merge(groups[i], groups[i + 1]):
                    groups[i]["own"] = groups[i]["own"] + groups[i + 1]["own"]
                    del groups[i + 1]
                    continue
            i += 1
        return groups

    @staticmethod
    def _precision(start_kind: str, end_kind: str) -> str:
        if start_kind == "word" and end_kind == "word":
            return "word"
        if start_kind in ("word", "segment") and end_kind in ("word", "segment"):
            return "segment"
        return "approximate"
