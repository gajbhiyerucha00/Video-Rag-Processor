"""Query classification: lecture_understanding | object_tracking | movement_analysis | license_plate | general_video_search.

Deterministic keyword rules by default (fast, free, testable). If an LLM provider is configured and the rules are not
confident, the LLM is asked to choose among the same categories; any failure silently falls back to the rules.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Dict, List, Optional, Tuple

from .config import LLMConfig
from .exceptions import LLMProviderError
from .llm_providers import LLMProvider, NullProvider
from .models import CATEGORIES, Classification

log = logging.getLogger("video_agent.classifier")
I = re.I

PATTERNS: Dict[str, List[Tuple[re.Pattern, float]]] = {
    "license_plate": [
        (re.compile(r"\b(?:licen[cs]e|number|registration|reg)\s*(?:plates?|no\.?|number)\b", I), 3),
        (re.compile(r"\bplates?\b", I), 2),
        (re.compile(r"\bregistration\b", I), 2),
        (re.compile(r"\b[a-z]{2}\s?\d{2}\s?[a-z]{1,3}\s?\d{4}\b", I), 3),          # looks like a registration number
    ],
    "movement_analysis": [
        (re.compile(r"\b(?:left|right)\s+turns?\b", I), 3),
        (re.compile(r"\bu-?\s?turns?\b", I), 3),
        (re.compile(r"\bturn(?:ed|ing|s)?\b", I), 2),
        (re.compile(r"\b(?:stop(?:ped|ping|s)?|halt(?:ed)?|park(?:ed|ing)?|wait(?:ed|ing)?|stationary|idle|standstill)\b", I), 2),
        (re.compile(r"\b(?:speed(?:ing)?|fast|slow(?:ed|ly)?|accelerat\w*|brak\w*)\b", I), 2),
        (re.compile(r"\bdirection\b", I), 2),
        (re.compile(r"\b(?:swerv\w*|overtak\w*|lane change|sudden\w*|abrupt\w*)\b", I), 2),
        (re.compile(r"\b(?:straight|moving|moved|movement|drove|driving)\b", I), 1),
    ],
    "object_tracking": [
        (re.compile(r"\btrack(?:ed|ing|s)?\b", I), 2),
        (re.compile(r"\btrack\s*id\b", I), 3),
        (re.compile(r"\bhow many (?:cars|vehicles|people|persons|trucks|buses|bikes|motorcycles|objects)\b", I), 3),
        (re.compile(r"\b(?:count|number of)\b", I), 1),
        (re.compile(r"\b(?:trajector\w+|path|route)\b", I), 2),
        (re.compile(r"\b(?:cars?|vehicles?|trucks?|buses|bus|bikes?|bicycles?|motorcycles?|person|people|pedestrians?)\b", I), 1),
        (re.compile(r"\b(?:enter\w*|exit\w*|appear\w*|leav\w*|cross\w*)\b", I), 1),
    ],
    "lecture_understanding": [
        (re.compile(r"\b(?:lecture|lecturer|professor|teacher|instructor|speaker|class)\b", I), 2),
        (re.compile(r"\b(?:explain\w*|taught|teach\w*|discuss\w*|cover\w*|mention\w*|said|says)\b", I), 2),
        (re.compile(r"\b(?:slides?|whiteboard|blackboard|board|diagram|equation|formula|definition|concept|example|topic|chapter|section)\b", I), 2),
        (re.compile(r"\bwhat (?:is|are)\b|\bdefine\b", I), 2),
        (re.compile(r"\b(?:summar\w+|overview|key points?|main points?)\b", I), 2),
        (re.compile(r"\btranscript\b", I), 2),
    ],
}

EVENT_TYPE_PATTERNS: List[Tuple[re.Pattern, List[str]]] = [
    (re.compile(r"\bleft[\s-]*turns?\b|\bturn(?:ed|s|ing)?\s+left\b", I), ["left_turn"]),
    (re.compile(r"\bright[\s-]*turns?\b|\bturn(?:ed|s|ing)?\s+right\b", I), ["right_turn"]),
    (re.compile(r"\bu-?\s?turns?\b", I), ["u_turn"]),
    (re.compile(r"\b(?:stop(?:ped|ping|s)?|halt(?:ed)?|park(?:ed|ing)?|wait(?:ed|ing)?|stationary|idle|standstill)\b", I), ["stopping", "stationary"]),
    (re.compile(r"\b(?:straight)\b", I), ["straight_movement"]),
    (re.compile(r"\b(?:swerv\w*|sudden\w*|abrupt\w*|direction change)\b", I), ["direction_change"]),
]


def extract_event_types(query: str) -> List[str]:
    out: List[str] = []
    for pat, types in EVENT_TYPE_PATTERNS:
        if pat.search(query):
            out += [t for t in types if t not in out]
    return out


class QueryClassifier:
    def __init__(self, llm: Optional[LLMProvider] = None, llm_cfg: Optional[LLMConfig] = None):
        self.llm = llm or NullProvider()
        self.llm_cfg = llm_cfg or LLMConfig()

    # ------------------------------------------------------------------ #
    def classify(self, query: str, video_type: str = "general") -> Classification:
        scores, matched = self._score(query, video_type)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        top_cat, top = ranked[0] if ranked else ("general_video_search", 0.0)
        if top < 1.0:
            result = Classification("general_video_search", [], 0.3, "rules", matched, extract_event_types(query))
        else:
            second = ranked[1][1] if len(ranked) > 1 else 0.0
            secondary = [c for c, s in ranked[1:] if s >= max(1.0, 0.5 * top)]
            conf = round(min(0.99, (top / (top + second)) * min(1.0, top / 3.0)), 3)
            result = Classification(top_cat, secondary, conf, "rules", matched, extract_event_types(query))
        if result.confidence < self.llm_cfg.classify_threshold and self.llm.configured:
            result = self._refine_with_llm(query, video_type, result)
        return result

    def _score(self, query: str, video_type: str):
        scores: Dict[str, float] = {}
        matched: Dict[str, List[str]] = {}
        for cat, pats in PATTERNS.items():
            s, hits = 0.0, []
            for pat, w in pats:
                m = pat.search(query)
                if m:
                    s += w
                    hits.append(m.group(0).lower())
            if s:
                scores[cat], matched[cat] = s, hits
        # the video type only breaks ties, it never creates a category from nothing
        bias = {"lecture": {"lecture_understanding": 0.5},
                "cctv": {"object_tracking": 0.5, "movement_analysis": 0.5, "license_plate": 0.5}}.get(video_type, {})
        for cat, b in bias.items():
            if cat in scores:
                scores[cat] += b
        return scores, matched

    def _refine_with_llm(self, query: str, video_type: str, rules: Classification) -> Classification:
        system = ("You route questions about videos. Reply with JSON only: "
                  '{"category": <one of ' + ", ".join(CATEGORIES) + '>, "secondary": [<categories>]}')
        try:
            raw = self.llm.complete(system, f"video type: {video_type}\nquestion: {query}")
            data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            cat = data.get("category")
            if cat not in CATEGORIES:
                raise ValueError(f"invalid category {cat!r}")
            sec = [c for c in data.get("secondary", []) if c in CATEGORIES and c != cat]
            return Classification(cat, sec, max(rules.confidence, 0.7), "llm", rules.matched, rules.event_types,
                                  [f"refined by {self.llm.name} (rules said {rules.category})"])
        except (LLMProviderError, ValueError, AttributeError, TypeError) as exc:
            log.warning("LLM classification failed (%s); keeping rule-based result", type(exc).__name__)
            rules.notes.append(f"LLM classification unavailable ({type(exc).__name__}); used rules")
            return rules