"""Decide which retrieval sources matter for a question (rule-based; Phase 8's agent can replace it)."""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Set

from .models import Modality

_RULES = {
    Modality.TRANSCRIPT: r"\b(say|said|says|mention\w*|talk\w*|explain\w*|discuss\w*|speak\w*|spoke\w*|told|announce\w*|audio|transcript|lecturer|professor|narrator)\b",
    Modality.OCR: r"\b(slides?|text|written|write|board|whiteboard|screen|read|sign|plates?|licen[sc]e|number|caption|title|heading|label)\b",
    Modality.EVENT: r"\b(turn\w*|left|right|stop\w*|enter\w*|exit\w*|leav\w*|cross\w*|overtak\w*|speed\w*|fast|slow|moving|parked|collision|accident|u-turn|stationary)\b",
    Modality.OBJECT: r"\b(cars?|trucks?|bus|buses|vehicles?|persons?|people|pedestrians?|bikes?|bicycles?|cyclists?|motorcycles?|motorbikes?|man|men|woman|women)\b",
}
BOOST, DAMP = 1.5, 0.7


@dataclass
class RoutingDecision:
    multipliers: Dict[Modality, float]
    matched: Set[Modality] = field(default_factory=set)
    reasons: List[str] = field(default_factory=list)

    @property
    def modalities(self) -> Set[Modality]:
        return set(self.multipliers)

    def to_dict(self) -> dict:
        return {"modalities": {m.value: round(w, 2) for m, w in self.multipliers.items()},
                "matched": sorted(m.value for m in self.matched), "reasons": self.reasons}


class QueryRouter:
    """
    mode "all":    query every available source with its configured weight.
    mode "auto":   query every source, boosting those the wording points to (e.g. "say" -> transcript).
    mode "strict": query only the sources the wording points to, plus visual.
    """

    def __init__(self, mode: str = "auto"):
        self.mode = mode

    def route(self, query: str, available: Set[Modality]) -> RoutingDecision:
        matched = {m for m, pattern in _RULES.items() if m in available and re.search(pattern, query, re.I)}
        reasons = [f"wording points to {m.value}" for m in sorted(matched, key=lambda m: m.value)]
        if self.mode == "all" or not matched:
            reasons = reasons or ["no specific cue in the question: using every source"]
            return RoutingDecision({m: 1.0 for m in available}, matched, reasons)
        if self.mode == "strict":
            keep = matched | ({Modality.VISUAL} & available)
            return RoutingDecision({m: 1.0 for m in keep}, matched, reasons)
        return RoutingDecision({m: (BOOST if m in matched else DAMP) for m in available}, matched, reasons)