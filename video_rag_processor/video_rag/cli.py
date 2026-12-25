"""Command line:  python -m video_rag --query "what is normalization?" --video-id lecture01"""
import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

from .config import LLM_PROVIDERS, RAGConfig
from .exceptions import VideoRAGError
from .pipeline import VideoRAGPipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m video_rag",
                                description="Ask a question about indexed videos; get a timestamp-grounded answer.")
    p.add_argument("--query", help="Your question.")
    p.add_argument("--video-id", action="append", help="Video folder name under processed_videos/ (repeatable; default: all).")
    p.add_argument("--config", help="JSON config file (see the README for the format).")
    p.add_argument("--root", help="processed_videos root folder.")
    p.add_argument("--segments-only", action="store_true", help="Only find segments; no answer generation.")
    p.add_argument("--list-sources", action="store_true", help="Show which retrieval sources found data, then exit.")
    p.add_argument("--max-segments", type=int)
    p.add_argument("--no-visual", action="store_true", help="Skip frame search (does not load CLIP).")
    p.add_argument("--visual-model-type", choices=["clip", "siglip"])
    p.add_argument("--device", help="auto | cpu | cuda")
    p.add_argument("--qdrant-path")
    p.add_argument("--llm-provider", choices=LLM_PROVIDERS)
    p.add_argument("--llm-model")
    p.add_argument("--llm-base-url", help="e.g. http://localhost:11434/v1 for a local OpenAI-compatible server.")
    p.add_argument("--llm-key-env", help="Environment variable holding the API key.")
    p.add_argument("--json", action="store_true", help="Print the full result as JSON.")
    p.add_argument("--output", help="Also save the result JSON to this file.")
    p.add_argument("--log-level", default="WARNING", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def _apply_overrides(cfg: RAGConfig, a: argparse.Namespace) -> RAGConfig:
    if a.root:
        cfg.processed_videos_root = a.root
    if a.max_segments:
        cfg.segment.max_segments = a.max_segments
    visual = cfg.visual
    if a.no_visual:
        visual = replace(visual, enabled=False)
    for flag, name in ((a.visual_model_type, "model_type"), (a.device, "device"), (a.qdrant_path, "qdrant_path")):
        if flag:
            visual = replace(visual, **{name: flag})
    cfg.visual = visual
    llm = cfg.llm
    for flag, name in ((a.llm_provider, "provider"), (a.llm_model, "model"),
                       (a.llm_base_url, "base_url"), (a.llm_key_env, "api_key_env")):
        if flag:
            llm = replace(llm, **{name: flag})
    cfg.llm = llm
    cfg.validate()
    return cfg


def main(argv: Optional[List[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):                  # transcripts may contain non-ASCII text (Windows consoles)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    try:
        cfg = _apply_overrides(RAGConfig.load(args.config) if args.config else RAGConfig(), args)
        pipeline = VideoRAGPipeline.from_project(cfg)
        if args.list_sources:
            for s in pipeline.describe_sources():
                print(f"{s['modality']:<11} {s['name']:<20} videos: {s['videos'] if s['videos'] is not None else '(not listed)'}")
            return 0
        if not args.query:
            print("ERROR: --query is required.", file=sys.stderr)
            return 2
        if args.segments_only:
            search = pipeline.find_segments(args.query, args.video_id)
            payload = {"query": args.query, "routing": search.routing.to_dict(), "warnings": search.warnings,
                       "segments": [s.to_dict() for s in search.segments]}
            segments, answer = search.segments, None
        else:
            answer = pipeline.answer(args.query, args.video_id)
            payload, segments = answer.to_dict(), answer.segments
    except (VideoRAGError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    if args.output:
        Path(args.output).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    if answer is not None:
        print(f"\n{answer.answer}\n")
        if not answer.sufficient_evidence:
            print("[evidence was insufficient]")
        if answer.citations and not answer.grounded:
            print("[warning: not every claim could be matched to the evidence]")
    print(f"=== {len(segments)} segment(s) ===")
    for s in segments:
        print(f"{s.segment_id}  {s.video_id}  {s.start_timestamp}-{s.end_timestamp}  score={s.score:.2f}  {'+'.join(s.modalities)}")
    for warning in (answer.warnings if answer else payload["warnings"]):
        print(f"warning: {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())