"""Phase 6 end-to-end check: index every branch of one video, then run a unified query.

Usage (from the project root):
    python examples\\run_phase6_check.py <video_name> "<query>" [events_root] [options]
Options:
    --top-k N            moments to show (default 5)
    --candidates N       hits fetched per branch before fusing (default 20; use 5 on short videos so
                         "found by both branches" actually means something)
    --visual-weight W    weight of the frame branch   (default 1.0; try 0.3 for abstract/lecture queries)
    --transcript-weight W, --event-weight W              (default 1.0)
    --window S           merge hits closer than S seconds into one moment (default 8)
    --max-moment S       longest moment (default 30)
    --keyword-weight W   bonus for exact wording in speech/event text (default 2.0; 0 = off)
    --min-visual-score S drop frame matches with cosine below S (default: off)
    --visual-margin M    drop frames more than M below the best frame match (default 0.06; -1 = off)
    --no-index           skip re-indexing, just search what is already stored
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # project root on sys.path

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

from vector_store import VectorStoreConfig, UnifiedIndexer, UnifiedRetriever

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video")
ap.add_argument("query")
ap.add_argument("events_root", nargs="?", default=None)
ap.add_argument("--top-k", type=int, default=5)
ap.add_argument("--candidates", type=int, default=None)
ap.add_argument("--visual-weight", type=float, default=1.0)
ap.add_argument("--transcript-weight", type=float, default=1.0)
ap.add_argument("--event-weight", type=float, default=1.0)
ap.add_argument("--window", type=float, default=8.0)
ap.add_argument("--max-moment", type=float, default=30.0)
ap.add_argument("--keyword-weight", type=float, default=2.0)
ap.add_argument("--min-visual-score", type=float, default=None)
ap.add_argument("--visual-margin", type=float, default=0.06)
ap.add_argument("--no-index", action="store_true")
args = ap.parse_args()

video, query = args.video, args.query
cfg = VectorStoreConfig()
if args.events_root:
    cfg.events_root = args.events_root     # folder holding <video>/events.json (e.g. phase5_test)

EVENT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_cache: Dict[str, Any] = {}


def st_model(name):
    if name not in _cache:
        _cache[name] = SentenceTransformer(name)
    return _cache[name]


# ---- 1. index every branch (a branch with missing input files is skipped, not fatal) ----
if args.no_index:
    # find out which models are already stored by indexing nothing: read them from the metadata files
    summary: Dict[str, Any] = {}
    try:
        summary["visual"] = {"model_name": json.load(open(cfg.embedding_metadata_path(video)))["model_name"]}
    except Exception:
        pass
    try:
        from vector_store import TranscriptIndexer
        emb, meta_path = TranscriptIndexer(cfg)._find_files(video)
        m = json.load(open(meta_path))
        summary["transcript"] = {"model_name": m.get("embedding_model") or m.get("model_name"),
                                 "query_prefix": m.get("query_prefix") or ""}
    except Exception:
        pass
    summary["events"] = {"num_indexed": True}
else:
    ev0 = st_model(EVENT_MODEL)
    summary = UnifiedIndexer(cfg).index_video(
        video, event_embed_fn=lambda texts: ev0.encode(texts), event_model_name=EVENT_MODEL)
    print(json.dumps(summary, indent=2, default=str))

# ---- 2. query encoders: must be the SAME models that embedded each branch ----
kw: Dict[str, Any] = {"config": cfg}
visual_model = summary.get("visual", {}).get("model_name")
if visual_model:
    tok = AutoTokenizer.from_pretrained(visual_model)
    vm = AutoModel.from_pretrained(visual_model).eval()

    def enc_visual(q):
        with torch.no_grad():
            out = vm.get_text_features(**tok([q], padding="max_length", truncation=True, return_tensors="pt"))
        out = out if torch.is_tensor(out) else out.pooler_output
        return out[0].numpy()

    kw.update(visual_model=visual_model, visual_query_encoder=enc_visual)

text_model = summary.get("transcript", {}).get("model_name")
if text_model:
    tm = st_model(text_model)
    qprefix = summary["transcript"].get("query_prefix", "")
    kw.update(text_model=text_model, text_query_encoder=lambda q: tm.encode(qprefix + q))

if summary.get("events", {}).get("num_indexed"):
    ev = st_model(EVENT_MODEL)
    kw.update(event_model=EVENT_MODEL, event_query_encoder=lambda q: ev.encode(q))

if len(kw) == 1:
    sys.exit("\nNothing was indexed for this video - see the 'skipped' reasons above.")

# ---- 3. unified search ----
branches = [k for k in ("visual_model", "text_model", "event_model") if k in kw]
print(f"\nQuery: {query!r}  branches={branches}  candidates={args.candidates or 'auto'}  "
      f"weights(v/t/e)={args.visual_weight}/{args.transcript_weight}/{args.event_weight}")
weights = {"visual": args.visual_weight, "transcript": args.transcript_weight, "event": args.event_weight}
try:
    moments = UnifiedRetriever(**kw).search(
        query, top_k=args.top_k, video_name=video, window_sec=args.window,
        max_moment_sec=args.max_moment, candidates=args.candidates, weights=weights,
        keyword_weight=args.keyword_weight, min_visual_score=args.min_visual_score,
        visual_margin=None if args.visual_margin < 0 else args.visual_margin)
except ValueError as exc:
    sys.exit(f"\nSearch failed: {exc}")

for i, m in enumerate(moments, 1):
    print(f"\n#{i} [{m['start_timestamp']} - {m['end_timestamp']}] fused={m['score']} keyword={m['keyword_score']} via {m['modalities']}")
    if m["visual"]:
        print(f"   frame: {m['visual']['frame_filename']}  (visual cosine {m['visual']['score']})")
    for t in m["transcript"][:2]:
        how = "keyword match only" if t.get("lexical_only") else f"cosine {t['score']}"
        print(f"   said ({how}): {(t['text'] or '')[:170]}")
    for e in m["events"][:2]:
        print(f"   event (cosine {e['score']}): {e['description']} @ {e['timestamp']}")
    if m["objects"]:
        print("   objects:", m["objects"])