"""
Index a video's embeddings into Qdrant, then run a text query against them.
The query is embedded with the Embedding Module so it shares the frames' vector space.

Usage:
    python examples/run_vector_store_example.py --video-name WIN_20260908_14_26_35_Pro \
        --query "person walking" --model-type clip
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vector_store import VectorStoreConfig, VideoIndexer, VideoSearcher
from embedding import EmbeddingConfig, EmbeddingGenerator


def main():
    p = argparse.ArgumentParser(description="Index embeddings into Qdrant and run a sample search.")
    p.add_argument("--video-name", required=True)
    p.add_argument("--processed-videos-root", default="processed_videos")
    p.add_argument("--collection-name", default="video_frames")
    p.add_argument("--qdrant-path", default="qdrant_storage")
    p.add_argument("--query", default="person walking")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--model-type", choices=["clip", "siglip"], default="clip",
                   help="Must match the model used to embed this video.")
    p.add_argument("--model-name", default=None)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = p.parse_args()

    vs_cfg = VectorStoreConfig(qdrant_mode="local", local_path=args.qdrant_path,
                               processed_videos_root=args.processed_videos_root,
                               collection_name=args.collection_name)
    indexer = VideoIndexer(vs_cfg)
    info = indexer.index_video(args.video_name)

    print("\n=== Indexing Summary ===")
    print(f"Video: {info['video_name']}")
    print(f"Collection: {info['collection_name']}")
    print(f"Embedding dim: {info['embedding_dim']}")
    print(f"Vectors indexed: {info['num_indexed']}")
    print(f"Total vectors in collection: {indexer.store.count(info['collection_name'])}")

    generator = EmbeddingGenerator(EmbeddingConfig(model_type=args.model_type,
                                                   model_name=args.model_name, device=args.device))
    query_vec = generator.generate_text_embedding(args.query)

    # Reuse the indexer's store: embedded local Qdrant allows only one open client per folder.
    results = VideoSearcher(generator.embedder.model_name, vs_cfg, store=indexer.store).search(query_vec, top_k=args.top_k,
                                                                video_name=args.video_name)
    print(f"\n=== Top {len(results)} results for {args.query!r} ===")
    for r in results:
        print(f"  score={r['score']:.4f}  t={r['timestamp']}  frame={r['frame_filename']}  video={r['video_name']}")


if __name__ == "__main__":
    main()
