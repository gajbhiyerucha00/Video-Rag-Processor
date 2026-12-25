"""
Example / CLI for the CLIP/SigLIP Embedding Module.

Usage:
    python examples/run_embedding_example.py --video-name WIN_20260908_14_26_35_Pro \
        --model-type clip --query "a person standing near a whiteboard"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embedding import EmbeddingConfig, EmbeddingGenerator


def main():
    p = argparse.ArgumentParser(description="Generate CLIP/SigLIP embeddings for extracted keyframes.")
    p.add_argument("--video-name", required=True, help="Subfolder name under processed_videos/.")
    p.add_argument("--processed-videos-root", default="processed_videos")
    p.add_argument("--model-type", choices=["clip", "siglip"], default="clip")
    p.add_argument("--model-name", default=None, help="Override default HF model id/path.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--query", default="a person standing near a whiteboard")
    args = p.parse_args()

    config = EmbeddingConfig(model_type=args.model_type, model_name=args.model_name,
                             batch_size=args.batch_size, device=args.device,
                             processed_videos_root=args.processed_videos_root)
    generator = EmbeddingGenerator(config)
    result = generator.generate_for_video(args.video_name)

    print("\n=== Image Embeddings ===")
    print(f"Model: {result['model_type']} ({result['model_name']})")
    print(f"Embedding dimension: {result['embedding_dim']}")
    print(f"Frames in metadata: {result['num_frames_total']}")
    print(f"Frames embedded: {result['num_embeddings']}")
    print(f"Frames skipped: {result['num_skipped']}")

    q = generator.generate_text_embedding(args.query)
    print("\n=== Text Query Embedding ===")
    print(f"Query: {args.query!r}")
    print(f"Embedding shape: {q.shape}")

    emb_path = Path(result["embeddings_file"])
    meta_path = emb_path.parent / config.embedding_metadata_filename
    print("\n=== Output Files ===")
    print(f"{emb_path} -> exists: {emb_path.exists()}")
    print(f"{meta_path} -> exists: {meta_path.exists()}")


if __name__ == "__main__":
    main()
