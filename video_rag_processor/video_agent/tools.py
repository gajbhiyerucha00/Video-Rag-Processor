"""Tool registry and routing: which retrieval tools (= Phase 7 retrieval sources) a query needs.

A "tool" is a named retrieval capability. The agent never re-implements retrieval: choosing tools only decides the
``sources`` list handed to Phase 7. Tools can be disabled in config and are skipped when the data they need does not
exist for the video (e.g. no plate recognition output).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from .models import Classification


@dataclass(frozen=True)
class ToolSpec:
    name: str
    source: str                      # the Phase 7 retrieval source this tool maps to
    requires: str                    # artifact key that must exist
    description: str
    missing_hint: str


TOOLS: Dict[str, ToolSpec] = {t.name: t for t in [
    ToolSpec("transcript_retrieval", "transcript", "transcript", "spoken-content retrieval (speech transcript)",
             "no transcript (the audio stage has not run or the video has no speech)"),
    ToolSpec("visual_retrieval", "visual", "embeddings", "frame / scene retrieval by visual similarity",
             "no frame embeddings (the embedding stage has not run)"),
    ToolSpec("object_retrieval", "object", "tracks", "detected / tracked objects",
             "no object tracking output (the tracking stage has not run)"),
    ToolSpec("trajectory_retrieval", "trajectory", "tracks", "object trajectories",
             "no trajectory data (the tracking stage has not run)"),
    ToolSpec("event_retrieval", "event", "events", "movement events (turns, stops, ...)",
             "no event output (movement/event extraction has not run)"),
    ToolSpec("plate_retrieval", "plate", "plates", "license-plate readings",
             "no license-plate readings (plate model not configured, or no plate was read)"),
    ToolSpec("ocr_retrieval", "lecture_text", "lecture_text", "slide / whiteboard text (OCR)",
             "no slide/whiteboard text (lecture OCR has not run or found no text)"),
]}

CATEGORY_TOOLS: Dict[str, List[str]] = {
    "lecture_understanding": ["transcript_retrieval", "visual_retrieval", "ocr_retrieval"],
    "object_tracking": ["object_retrieval", "trajectory_retrieval", "visual_retrieval"],
    "movement_analysis": ["event_retrieval", "trajectory_retrieval", "object_retrieval"],
    "license_plate": ["plate_retrieval", "object_retrieval", "visual_retrieval"],
}
GENERAL_BY_TYPE: Dict[str, List[str]] = {
    "lecture": ["transcript_retrieval", "visual_retrieval", "ocr_retrieval"],
    "cctv": ["visual_retrieval", "object_retrieval", "event_retrieval", "plate_retrieval"],
    "general": ["visual_retrieval", "transcript_retrieval", "object_retrieval", "event_retrieval"],
}


@dataclass
class ToolPlan:
    tools: List[str] = field(default_factory=list)
    skipped: List[Dict[str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    fallback_used: bool = False

    @property
    def sources(self) -> List[str]:
        return [TOOLS[t].source for t in self.tools]

    @property
    def empty(self) -> bool:
        return not self.tools


def candidate_tools(cls: Classification, video_type: str) -> List[str]:
    ordered: List[str] = []
    cats = [cls.category] + list(cls.secondary)
    for cat in cats:
        names = CATEGORY_TOOLS.get(cat) or GENERAL_BY_TYPE.get(video_type, GENERAL_BY_TYPE["general"])
        ordered += [n for n in names if n not in ordered]
    return ordered


def plan_tools(cls: Classification, video_type: str, artifacts: Optional[Set[str]],
               enabled: Optional[Dict[str, bool]] = None) -> ToolPlan:
    """artifacts=None means "do not check data availability"."""
    enabled = enabled or {}
    plan = ToolPlan()

    def usable(name: str, record: bool) -> bool:
        if not enabled.get(name, True):
            if record:
                plan.skipped.append({"tool": name, "reason": "disabled in configuration"})
            return False
        spec = TOOLS[name]
        if artifacts is not None and spec.requires not in artifacts:
            if record:
                plan.skipped.append({"tool": name, "reason": spec.missing_hint})
            return False
        return True

    for name in candidate_tools(cls, video_type):
        if usable(name, True):
            plan.tools.append(name)

    if not plan.tools:                                       # nothing suitable: try everything that exists
        extra = [n for n in TOOLS if usable(n, False)]
        if extra:
            plan.tools, plan.fallback_used = extra, True
            plan.warnings.append(f"No suitable tool for '{cls.category}' has data for this video; "
                                 f"falling back to: {', '.join(extra)}")
    return plan


def all_available_sources(artifacts: Optional[Set[str]], enabled: Optional[Dict[str, bool]] = None) -> List[str]:
    enabled = enabled or {}
    return [t.source for n, t in TOOLS.items()
            if enabled.get(n, True) and (artifacts is None or t.requires in artifacts)]


def plan_for_sources(sources: Sequence[str], artifacts: Optional[Set[str]],
                     enabled: Optional[Dict[str, bool]] = None) -> ToolPlan:
    """Plan for an explicit user-chosen list of sources (still honours config and data availability)."""
    enabled = enabled or {}
    plan = ToolPlan()
    for name, spec in TOOLS.items():
        if spec.source not in sources:
            continue
        if not enabled.get(name, True):
            plan.skipped.append({"tool": name, "reason": "disabled in configuration"})
        elif artifacts is not None and spec.requires not in artifacts:
            plan.skipped.append({"tool": name, "reason": spec.missing_hint})
        else:
            plan.tools.append(name)
    return plan