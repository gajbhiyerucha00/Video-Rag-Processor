# Multimodal Video Search and Understanding Agent

Ask questions about a video in plain English and get answers backed by timestamps. Built for two use cases: **lecture videos** and **CCTV footage**.

## Features

- Search video frames by meaning using CLIP/SigLIP embeddings
- Timestamped speech transcripts using Whisper
- Object detection and tracking using YOLO
- OCR, event detection and movement analysis
- Vector search with Qdrant
- An agent that classifies each question and selects retrieval tools
- FastAPI backend and React frontend

## How it works

```mermaid
flowchart TD
    A[Video upload] --> B[Frames and scenes]
    A --> C[Audio transcription]
    B --> D[Embeddings, objects, OCR, events]
    C --> E[Qdrant and metadata]
    D --> E
    E --> F[Video-RAG pipeline]
    F --> G[Agent and FastAPI]
    G --> H[React frontend]
```

## Project structure

| Folder | Purpose |
|---|---|
| `video_processor` | Frame extraction, scene detection, deduplication |
| `embedding` | CLIP/SigLIP embeddings |
| `audio_processing` | Audio extraction and transcription |
| `object_tracking` | Object detection and tracking |
| `advanced_extraction` | OCR, events, movement, license plates |
| `vector_store` | Qdrant indexing and search |
| `video_rag` | Retrieval, aggregation and answer generation |
| `video_agent` | Query classification, tools and API |
| `frontend` | React user interface |

## Setup

Requires Python, Node.js and FFmpeg.

```bash
git clone https://github.com/gajbhiyerucha00/Video-Rag-Processor.git
cd Video-Rag-Processor/video_rag_processor

python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt -r video_agent/requirements.txt

cd frontend
npm install
npm run dev
```

## My contribution

- *Add the modules and features you personally built.*
