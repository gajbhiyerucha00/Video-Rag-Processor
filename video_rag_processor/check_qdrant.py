
from pathlib import Path
from video_rag import RAGConfig, VideoRAGPipeline

VIDEO_ID = "vidssave_com_Introduction_to_Database_Normalization_720P"


def main():
    # Use Phase 7 default configuration
    cfg = RAGConfig()

    # Initialize the Video-RAG pipeline
    pipeline = VideoRAGPipeline.from_project(cfg)

    # Find the visual retriever
    visual = next(
        (r for r in pipeline.retrievers
         if r.modality.value == "visual"),
        None
    )

    if visual is None:
        print("ERROR: Visual retriever was not initialized.")
        return

    # Reuse the Qdrant client opened by the visual retriever
    client = visual.searcher.store.client

    try:
        print("\n========== CONFIGURATION ==========")
        print("Processed videos root:", cfg.processed_videos_root)
        print("Qdrant path:", cfg.visual.qdrant_path)
        print("Collection configured:", cfg.visual.collection_name)
        print("Model type:", cfg.visual.model_type)
        print("Model name:", cfg.visual.model_name)

        # Check video files
        video_dir = Path(cfg.processed_videos_root) / VIDEO_ID

        print("\n========== VIDEO FILES ==========")
        print("Video folder:", video_dir.resolve())
        print("Video folder exists:", video_dir.exists())
        print("Embeddings folder exists:",
              (video_dir / "embeddings").exists())
        print("Embeddings file exists:",
              (video_dir / "embeddings" / "embeddings.npy").exists())
        print("Embedding metadata exists:",
              (video_dir / "embeddings" / "embedding_metadata.json").exists())

        # Inspect Qdrant collections
        print("\n========== QDRANT COLLECTIONS ==========")

        collections = client.get_collections().collections

        if not collections:
            print("No collections found in Qdrant.")

        for collection in collections:
            name = collection.name

            print(f"\nCollection: {name}")

            try:
                info = client.get_collection(name)

                count = client.count(
                    collection_name=name,
                    exact=True
                ).count

                print("Point count:", count)
                print("Vector configuration:",
                      info.config.params.vectors)

                points, _ = client.scroll(
                    collection_name=name,
                    limit=5,
                    with_payload=True,
                    with_vectors=False
                )

                print("Sample payloads:")

                if not points:
                    print("No points found.")

                for point in points:
                    print(point.payload)

            except Exception as exc:
                print("Could not inspect collection:", repr(exc))

        print("\n========== CHECK COMPLETE ==========")

    finally:
        # Close the Qdrant client
        client.close()


if __name__ == "__main__":
    main()
