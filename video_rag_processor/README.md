# Video Processing Module — Multimodal Video Search Engine (Video-RAG)

Stage 1 of the project: **video ingestion + keyframe extraction**.
This module takes a raw video and produces a folder of representative
keyframes plus a `metadata.json` file with exact timestamps — ready to be
fed into a later CLIP/SigLIP embedding stage. No embedding, indexing,
agent, or API code is included here by design.

## Pipeline

```
Video → Read metadata → Sample frames (time interval + scene change)
      → Remove near-duplicates → Save frames + timestamps + metadata.json
```

## Project structure

```
video_rag_processor/
├── video_processor/              # the reusable package
│   ├── __init__.py                # public API: VideoProcessor, ProcessingConfig
│   ├── config.py                  # all tunable settings (ProcessingConfig)
│   ├── utils.py                   # logging, timestamp formatting, filename helpers
│   ├── metadata_extractor.py      # video validation + duration/fps/resolution
│   ├── scene_detector.py          # pluggable scene/shot-change detection
│   ├── dedup.py                   # perceptual-hash near-duplicate filtering
│   └── processor.py               # VideoProcessor: orchestrates the full pipeline
├── examples/
│   └── run_example.py             # CLI script to process a real video file
├── tests/
│   └── test_video_processor.py    # unittest suite (generates its own test video)
├── requirements.txt
└── README.md

processed_videos/                  # created at runtime
└── <video_name>/
    ├── frames/
    │   ├── frame_0000000_t00-00-00.jpg
    │   ├── frame_0000015_t00-00-01.jpg
    │   └── ...
    └── metadata.json
```

## Install

```bash
pip install -r requirements.txt
```

## Run on a sample video

```bash
python examples/run_example.py --video path/to/your_video.mp4 --interval 1.0
```

Useful flags:

```bash
python examples/run_example.py \
  --video path/to/your_video.mp4 \
  --interval 1.5 \                 # sample at least every 1.5s
  --output processed_videos \      # output root folder
  --max-width 720 \                # resize saved frames (keeps aspect ratio)
  --scene-threshold 0.55           # lower = more sensitive scene-change detection
```

## Use as a library

```python
from video_processor import VideoProcessor, ProcessingConfig

config = ProcessingConfig(
    sampling_interval_sec=1.0,
    output_root="processed_videos",
    max_frame_width=720,
)

processor = VideoProcessor(config)
result = processor.process("path/to/video.mp4")

for frame in result["frames"]:
    print(frame["timestamp"], "->", frame["frame_path"])
```

## Run tests

```bash
python -m unittest tests.test_video_processor -v
```

The test suite generates its own short synthetic video (solid-color segments
with abrupt cuts), so no external sample file is required to verify the
pipeline works.

## metadata.json shape

```json
{
  "video_metadata": {
    "filename": "sample_video.mp4",
    "filepath": "/abs/path/sample_video.mp4",
    "duration_sec": 10.0,
    "fps": 15.0,
    "width": 480,
    "height": 360,
    "total_frames": 150
  },
  "processing_config": { "...": "..." },
  "num_frames_extracted": 10,
  "processing_time_sec": 0.315,
  "frames": [
    {
      "frame_filename": "frame_0000000_t00-00-00.jpg",
      "frame_path": "processed_videos/sample_video/frames/frame_0000000_t00-00-00.jpg",
      "frame_index": 0,
      "timestamp_sec": 0.0,
      "timestamp": "00:00:00",
      "timestamp_precise": "00:00:00.000",
      "trigger": "interval",
      "width": 480,
      "height": 360,
      "phash": "a6ae0c92d2bbb05d"
    }
  ]
}
```

`timestamp` (`HH:MM:SS`) is exactly what a later "relevant moment found at
01:23:42" search result needs. `timestamp_sec` and `timestamp_precise`
(millisecond precision) are kept too in case the search UI wants finer
granularity. `trigger` tells you whether a frame was captured because of
uniform time sampling or a detected scene change — useful later for
weighting/debugging retrieval quality.

## Design notes / how each requirement is satisfied

- **Video input & validation**: `metadata_extractor.py` checks the file
  exists, has a plausible extension (mp4/avi/mov/mkv/webm), and can actually
  be opened by OpenCV; it raises `InvalidVideoError` otherwise. Duration,
  fps, width/height and total frame count are all read directly from the
  container via `cv2.VideoCapture`.
- **Configurable time-based sampling**: `ProcessingConfig.sampling_interval_sec`
  controls how often a frame is guaranteed to be saved (e.g. every 1–2s).
  This is converted to a frame-count interval using the video's actual FPS,
  so timestamps stay accurate regardless of frame rate.
- **Scene-change detection, modular**: `scene_detector.py` defines
  `BaseSceneChangeDetector` as an abstract interface; `HistogramSceneChangeDetector`
  is the current lightweight implementation (grayscale histogram
  correlation between consecutive frames). Swapping in a smarter method
  later (SSIM, deep embeddings, PySceneDetect) only means adding a new class
  and registering it in `get_scene_detector`.
- **Duplicate/near-duplicate filtering**: `dedup.py` computes a perceptual
  hash (pHash) for every *candidate* frame and compares it (Hamming
  distance) against the last few *saved* frames, so visually static periods
  don't flood the output.
- **Corrupted frame handling**: the read loop in `processor.py` catches
  `cap.read()` failures and processing exceptions per-frame, logs a
  warning, and continues; it aborts early only if too many consecutive
  reads fail (configurable), rather than crashing the whole run.
- **Output structure**: `processed_videos/<video_name>/frames/*.jpg` +
  `processed_videos/<video_name>/metadata.json`, exactly as requested.
  Frame filenames embed both the zero-padded frame index and the `HH:MM:SS`
  timestamp so they're identifiable at a glance.
- **Resolution for downstream embedding**: frames are resized (default max
  width 720px, configurable, aspect-ratio preserved) before saving — a
  reasonable balance between visual detail for CLIP/SigLIP and disk usage.

## Known limitations / future improvements (student-project scope)

- The scanning loop currently decodes every frame sequentially (`cap.read()`)
  rather than seeking, which is the simplest and most timestamp-accurate
  approach but not the fastest for very long videos. A future optimization
  could use `cap.grab()` to cheaply skip frames between sampling points and
  only `cap.retrieve()`/decode when a frame is actually a candidate.
- Scene-change detection is intentionally simple (global histogram
  correlation) so it's fast and has no extra ML dependencies. It's isolated
  behind `BaseSceneChangeDetector` specifically so it can be upgraded later.
- Not covered here (by design, per project scope): CLIP/SigLIP embeddings,
  Qdrant/FAISS indexing, the search agent, FastAPI service, and any
  frontend — this module only produces the frames + timestamps + metadata
  that those later stages will consume.

---

# Stage 2: CLIP/SigLIP Embedding Module (`embedding/`)

Reads `processed_videos/<video>/metadata.json` + `frames/`, writes
`processed_videos/<video>/embeddings/embeddings.npy` and `embedding_metadata.json`.
Row *i* of `embeddings.npy` corresponds to `frames[i]` (`embedding_index == i`).
Timestamps are copied from `metadata.json`, never recomputed.

```bash
python examples/run_embedding_example.py --video-name <video_name> --model-type clip \
    --query "a person standing near a whiteboard"
```
Use `--model-type siglip` for SigLIP. The first run downloads model weights from Hugging Face (internet needed).

# Stage 3: Qdrant Vector Store (`vector_store/`)

Indexes embeddings into a persistent local Qdrant folder (`qdrant_storage/`). One shared
collection holds all videos; each point's payload has `video_name`, `frame_filename`,
`frame_number`, `timestamp_seconds`, `timestamp`. Re-indexing a video replaces only its own points.

```bash
python examples/run_vector_store_example.py --video-name <video_name> --query "person walking" --model-type clip
```
Use the same `--model-type` that produced the embeddings. Embedded local Qdrant allows one process per
storage folder; for a multi-process FastAPI backend later, switch to `qdrant_mode="server"` (Docker).

# Run all tests (offline, no model download)
```bash
python -m unittest discover -s tests -v
```

---

# Robustness changes (v2)

- **Strict FPS**: invalid/zero FPS now raises an error instead of silently assuming 25 fps (all timestamps depend on it).
- **Saved-frame check**: a JPEG that fails to write is reported in `failed_frames` instead of being recorded as saved.
- **`metadata.json`** now includes `num_failed_frames` and `failed_frames`; embedding output includes `skipped_frames` and `library_versions`.
- **Atomic writes**: JSON and `.npy` outputs are written via a temp file then renamed, so a crash can't leave a half-written file.
- **One collection per model checkpoint**: Qdrant collections are named `video_frames__<model_slug>`, so CLIP and SigLIP
  (or two different checkpoints) can never mix. `VideoSearcher` now takes the model name:
  `VideoSearcher("openai/clip-vit-base-patch32", config).search(query_vec, top_k=5)`.
- **Safe re-indexing**: new points are upserted first; stale points are deleted only afterwards. A failed upsert leaves old data intact.
- **Query validation**: empty text, wrong-dimension, NaN/Inf vectors and invalid `top_k` raise clear errors.

If you ran an earlier version, delete the old `qdrant_storage` folder once; old data lived in a collection named `video_frames`
that the new code no longer reads. Re-run the vector-store step to re-index.

Known limitation: timestamps are `frame_index / fps` (assumes constant frame rate).

---

# Phase 3: Audio Processing & Transcription (`audio_processing/`)

```
Video → ffprobe/FFmpeg audio extraction → validation → preprocessing → Whisper →
cleaning → sentence-aware segmentation → Sentence-Transformers embeddings → files
```

Independent of the visual modules: it only *reads* the video and writes to its own folder
`audio_processed/<video_name>/`. `<video_name>` is produced by the same `sanitize_filename` rule as
`processed_videos/<video_name>/`, so the audio and visual outputs of one video share a name.
Transcript vectors use **Sentence-Transformers** (`all-MiniLM-L6-v2`, 384-d), never CLIP/SigLIP, and are meant for
their **own** Qdrant collection (`transcript_embeddings`).

## Install

FFmpeg (and ffprobe) must be on `PATH`.

```powershell
# Windows (PowerShell)
winget install Gyan.FFmpeg          # or: choco install ffmpeg   /   scoop install ffmpeg
ffmpeg -version                     # open a NEW terminal first so PATH is refreshed
```
```bash
sudo apt install ffmpeg             # Ubuntu/Debian        |  brew install ffmpeg   # macOS
```

Python packages:

```powershell
pip install -r requirements.txt
# or with uv:
uv venv; .\.venv\Scripts\Activate.ps1; uv pip install -r requirements.txt
```
For GPU use a CUDA build of PyTorch (see pytorch.org); no OpenAI API key is needed anywhere.
First run downloads the Whisper weights and the MiniLM model once.

## Run

```powershell
python -m audio_processing.audio_pipeline --video path\to\lecture.mp4
python -m audio_processing.audio_pipeline --video lecture.mp4 --whisper-model small --language en `
    --device cuda --word-timestamps --embedding-model sentence-transformers/all-MiniLM-L6-v2 `
    --batch-size 64 --output-dir audio_processed
```
Other options: `--task translate`, `--fp16 auto|on|off`, `--chunk-duration/--chunk-overlap`, `--trim-silence`,
`--audio-stream N`, `--max-words/--max-duration/--overlap-sentences`, `--no-overwrite`, `--fail-on-no-speech`.
Several videos can be passed to `--video`; models are loaded once and reused. Exit code is `1` if any video failed.

```python
from audio_processing import AudioProcessingConfig, AudioProcessingPipeline

cfg = AudioProcessingConfig(whisper_model="small", word_timestamps=True)   # tiny|base|small|medium|large
pipe = AudioProcessingPipeline(cfg)
summary = pipe.process("lecture.mp4")          # models loaded lazily, reused for the next call

# query side (same model, same prefixes as indexing)
from audio_processing import TranscriptTextEmbedder
q = TranscriptTextEmbedder(cfg).embed_query("Where does the professor explain database normalization?")
```

* **Device / precision:** `device="auto"` picks CUDA when available. FP16 is used only on CUDA (`fp16=None`); forcing it on CPU is ignored with a warning.
* **Long audio:** processed in `chunk_duration_sec` windows (default 600 s) with `chunk_overlap_sec` overlap; a segment is kept by the chunk that contains its midpoint, so none is duplicated or lost. Segments longer than the overlap that straddle a chunk edge may be truncated by Whisper — raise the overlap if your speakers talk in very long segments. Language is auto-detected once (first chunk) and reused.
* **Status values:** `completed`, `completed_no_speech` (`no_audio_stream` / `silent_audio` / `empty_transcript` — nothing to index, not an error), `failed` (see `failed_stage`, `error`). Outputs of stages that succeeded are kept when a later stage fails; stale outputs from an older run are removed at the start of a run.

## Output

```
audio_processed/<video_name>/
├── audio/extracted_audio.wav            16 kHz mono PCM (processed_audio.wav only if gain/trim was applied)
├── transcript/raw_transcript.json       Whisper output, timestamps on the VIDEO timeline (+ audio_start/audio_end)
├── transcript/cleaned_transcript.json   whitespace/empties removed, timestamps validated, issues listed
├── transcript/transcript_segments.json  search chunks (see below)
├── embeddings/transcript_embeddings.npy                float32 (N, 384); row i == metadata segments[i]
├── embeddings/transcript_embedding_metadata.json       per-row video_name, segment_id, times, text, model, dim, normalization
└── metadata.json                        status, per-stage status/timing, audio stats, offsets, config
```

Segment example (`transcript_segments.json`):
```json
{"segment_id": 0, "start_time_sec": 325.4, "end_time_sec": 348.7,
 "start_timestamp": "00:05:25.400", "end_timestamp": "00:05:48.700",
 "text": "Normalization is the process of organizing data.", "word_count": 7, "character_count": 47,
 "source_segment_ids": [42, 43], "timestamp_precision": "segment"}
```

### Timestamp accuracy
All times are seconds on the **video timeline** (first video frame = 0, the same clock as `timestamp_sec` in the
visual `metadata.json`): `audio_time + audio_start_offset_sec (container) + trim_offset_sec (silence trimming)`.
`timestamp_precision` says how trustworthy a chunk's boundaries are:
`word` (Whisper word timestamps, use `--word-timestamps`), `segment` (equal to Whisper segment boundaries) or
`approximate` (a boundary is inside a Whisper segment and interpolated; error ≤ that segment's duration).
Exact sentence timing is never claimed when it can't be established.

### Qdrant preparation
`build_qdrant_points(embeddings.npy, embedding_metadata.json)` returns `{id, vector, payload}` items for a separate
`transcript_embeddings` collection; payload = `video_name, segment_id, start_time_sec, end_time_sec, transcript_text, embedding_model`.
The upsert itself belongs to the vector-store phase.

## Tests

```powershell
python -m unittest discover -s audio_processing/tests -t . -v
```
Unit tests mock Whisper and Sentence-Transformers (no downloads) but use the real FFmpeg and real WAV handling, so FFmpeg
must be installed (those tests skip otherwise). `test_real_models.py` runs real weights and skips if they can't be
downloaded; set `AUDIO_TEST_VIDEO=path\to\speech.mp4` to also assert real transcription.

## Known limitations
* Sentence splitting assumes whitespace-separated languages (Latin, Cyrillic, ...); for Chinese/Japanese use `--word-timestamps` and expect coarser chunking.
* Whisper may hallucinate text on music/noise; `drop_no_speech_prob_above` (e.g. `0.9`) can filter those segments.
* Low-volume gain is capped at `max_gain_db` (24 dB) and also amplifies noise.



---

# Phase 5: Advanced Event and Information Extraction (`advanced_extraction/`)

```
Phase 4 tracks (trajectories.json) + video
   ├─ CCTV mode:    movement analysis → event detection (turns / stops / straight / direction change)
   │                → license-plate detection → plate OCR → merge repeated readings
   └─ Lecture mode: frame sampling → slide/whiteboard OCR → noise cleaning → de-duplication → text segments
→ JSON / CSV / JSONL files with original frame numbers and timestamps
```

Independent of the earlier phases: it only *reads* the video and the Phase 4 tracking output, and writes to its own
folder `advanced_processed/<video_name>/`. CCTV event extraction and lecture OCR are separate workflows.

| Workflow | Modules | Input |
|---|---|---|
| **CCTV** (`--mode cctv`) | movement analysis, event detection, license plates | video + Phase 4 `trajectories.json` |
| **Lecture** (`--mode lecture`) | slide / whiteboard OCR with de-duplication and grouping | video only |

`--mode auto` (default) = CCTV when `--tracks` is given, otherwise lecture. `--mode all` runs everything.
Each module can be switched with `--movement/--no-movement`, `--events/--no-events`, `--plates/--no-plates`,
`--lecture/--no-lecture`, or in the config file.

## Project structure

```
advanced_extraction/
├── __init__.py  __main__.py
├── config.py  config.example.json      all thresholds (PipelineConfig)
├── exceptions.py  utils.py
├── track_loader.py                      reads Phase 4 trajectories.json / CSV / JSONL
├── movement_analyzer.py                 speed, heading, moving/stopped per track
├── event_detector.py                    left/right/U-turn, stopping, straight, direction change
├── ocr_engines.py                       EasyOCR / PaddleOCR / Tesseract wrappers (lazy imports)
├── plate_detector.py                    plate localisation (YOLO plate weights) + vehicle association
├── plate_ocr.py                         plate preprocessing, OCR, merging of repeated readings
├── plate_pipeline.py                    frame selection → detection → association → OCR → merge
├── lecture_ocr.py                       slide / whiteboard OCR, cleaning, de-dup, segmentation
├── metadata_manager.py                  JSON / CSV / JSONL storage
├── processor.py                         AdvancedExtractionPipeline + CLI
└── tests/                               pytest suite
examples/run_advanced_extraction_example.py
```

## Install

New packages (everything else, e.g. `opencv-python`, `numpy`, `torch`, `ultralytics`, is already in `requirements.txt`):

```powershell
pip install easyocr pytest
# or with uv:
uv pip install easyocr pytest
# optional, for lecture OCR with Tesseract:  pip install pytesseract   (+ the Tesseract program, see below)
# optional alternative:                      pip install paddleocr paddlepaddle
```

* **OpenCV:** `easyocr` can pull in `opencv-python-headless` and overwrite `opencv-python`. If `import cv2` or video reading
  breaks afterwards: `pip uninstall -y opencv-python-headless opencv-python` then `pip install opencv-python`.
* **Tesseract (optional):** install the Windows build, then add it to `PATH` or set `lecture.tesseract_cmd` to
  `C:\Program Files\Tesseract-OCR\tesseract.exe`. With `lecture.engine: "auto"` the order tried is PaddleOCR → Tesseract →
  EasyOCR, so EasyOCR alone is enough to start.
* **GPU:** EasyOCR and the plate model use your existing PyTorch; `device: "auto"` selects CUDA when available
  (force with `--device cpu` / `--device cuda:0`). EasyOCR downloads its English model on first use.
* **License-plate model:** a general COCO YOLO11 model cannot find plates. Download or train YOLO plate-detection weights and set
  `plates.model_path` (or `--plate-model models\plate.pt`). Without them the plate stage is skipped with a logged reason;
  events and lecture OCR still run. `plates.allow_opencv_fallback: true` enables a crude contour locator (low reliability).

## Run

```powershell
# CCTV: events + plates (Phase 4 output as input)
python -m advanced_extraction VIDEO.mp4 --tracks processed_videos\<video_name>\tracking\trajectories.json --plate-model models\plate.pt

# CCTV: events only (no plate model needed)
python -m advanced_extraction VIDEO.mp4 --tracks processed_videos\<video_name>\tracking\trajectories.json --no-plates

# Lecture video
python -m advanced_extraction LECTURE.mp4 --mode lecture --lecture-engine tesseract

# With a config file / other output folder
python -m advanced_extraction VIDEO.mp4 --tracks tracks.json --config advanced_extraction\config.example.json --output-root phase5_out
```

Other options: `--metadata <phase2 metadata.json>`, `--video-id`, `--device`, `--plate-ocr easyocr|paddleocr|auto`, `--log-level`.
Exit code is `1` if a stage failed (skipped stages, e.g. a missing plate model, are not failures).

```python
from advanced_extraction import AdvancedExtractionPipeline, PipelineConfig

cfg = PipelineConfig(mode="cctv")
cfg.plates.model_path = "models/license_plate_yolo.pt"
res = AdvancedExtractionPipeline(cfg).process_video("video.mp4", tracks_path="processed_videos/video/tracking/trajectories.json")
for e in res.events:
    print(e.event_type, e.track_id, e.object_class, e.start_time, e.end_time, e.start_frame, e.end_frame)
```

## Input: Phase 4 tracking output

`load_tracks()` reads the `trajectories.json` written by `object_tracking` (`tracks[].trajectory[]` with `frame_index`,
`timestamp_sec`, `bbox`, `confidence`, `class_name`). It also accepts CSV / JSONL / other JSON layouts with common key aliases
(`frame`/`frame_index`, `timestamp`/`timestamp_sec`, `track_id`/`id`, `class_name`/`class`, `bbox`/`xyxy`/`x1,y1,x2,y2`).
Pass `trajectories.json` (or `tracked_objects.csv`), **not** `tracking_summary.json`. Original frame numbers and the
timestamps stored by Phase 4 are preserved in every output.

## Output

```
advanced_processed/<video_name>/
├── video_metadata.json
├── motion_summary.json                  per-track speed / direction / path length
├── events.json  events.csv              CCTV mode
├── plates.json  plates.csv              CCTV mode, plate model required
├── plate_crops/                         best crop per plate
├── lecture_text.json  lecture_text.csv  lecture mode
├── lecture_frames.jsonl                 per-frame OCR lines
├── search_records.jsonl                 one text record per event / plate / lecture segment (for retrieval)
├── advanced_extraction.json             everything in one file
└── extraction_summary.json              counts, timings, config used, skipped operations, errors
```

Every JSON file has `schema_version` (`"1.0"`), `video_id`, `count` and `items`.

* **Event:** `event_id, event_type, track_id, object_class, start_time, end_time, duration, start_frame, end_frame, score,
  attributes{angle_change_deg, mean_speed_px_s, ...}, bboxes[{frame, timestamp, bbox}],
  trajectory_points[{frame, timestamp, cx, cy}], frame_refs[]`
* **Plate:** `plate_id, track_id, vehicle_class, text, confidence, status (confirmed | low_confidence | unassociated),
  n_readings, first/last/best frame + timestamp, plate_bbox, vehicle_bbox, observations, alternates, quality, crop_path`
* **Lecture segment:** `segment_id, start/end time + frame, text, mean_confidence,
  lines[{text, confidence, bbox, first_frame, last_frame}], ocr_frames[]`

## How it works / what to tune (all thresholds are in `config.py`)

* **Kinematics:** positions are smoothed over a time window; velocity comes from a window slope; heading is `atan2(-vy, vx)`.
  Moving/stopped uses hysteresis on speed in bbox-diagonals per second (resolution independent; `speed_mode: "absolute"` uses
  px/s). Tracks are split at gaps longer than `max_gap_s`; nothing is interpolated. Frame stride is handled automatically
  (windows are in seconds).
* **Turns:** need a run of at least `min_consecutive_samples` samples with angular rate ≥ `turn_rate_min_deg_s`, a net heading
  change ≥ `turn_min_deg`, a duration within `min/max_turn_duration_s` and a minimum path length. Left/right is from the object's
  point of view (counter-clockwise on screen = left; assumes a static top-down or oblique camera; set `invert_turn_direction`
  for mirrored footage). Net change ≥ `uturn_min_deg` → `u_turn`. Near-instant jumps (typical ID switches) become
  `direction_change` / `abrupt`; zigzags become `direction_change` / `swerve`; very slow long curves `gradual_curve`.
* **Stopping:** `stopping` (was moving, then still for ≥ `min_stop_duration_s`) and `stationary` (never moved).
* **`score`** is a heuristic (detector confidence × margin over the threshold), not a calibrated probability.
* **Plates:** frames per vehicle are chosen by box size / confidence / edge clipping; plates are searched inside the vehicle
  box (`vehicle_crop`, gives the association) or on the full frame (matched by containment). Crops are quality-gated (size,
  sharpness); OCR runs over several preprocessing variants (resize, denoise, CLAHE, thresholds); text is normalised and can be
  corrected toward `plate_patterns`; repeated readings per vehicle are merged by edit distance + per-character confidence voting.
* **Lecture OCR:** frames are sampled every `sample_interval_s`; unchanged frames are not re-OCR'd (the segment just extends).
  Whiteboard lighting is flattened, dark slides are inverted for Tesseract. Noise lines are dropped by confidence / length /
  symbol ratio; lines are merged across frames by fuzzy matching (best-confidence reading kept); a new segment starts when the
  content really changes. `lecture.keyframes_file` can supply Phase 1 keyframes instead of interval sampling.

## Tests

```powershell
pytest advanced_extraction/tests -v
```

Covers left/right/U-turns, gentle curves, jitter, missing detections, jumps, stopping, speed, timestamps and track-ID
association, the Phase 4 loader format, config validation, storage schema, plate association / merging / quality gating,
lecture cleaning / de-duplication / grouping, and end-to-end CCTV and lecture runs including unreadable frames, failed OCR,
and a missing plate model or tracks file. Plate and lecture tests use stub detector/OCR *models* so they run offline; the two
tests that use a real OCR engine run only when EasyOCR / PaddleOCR / Tesseract is installed.

## Known limitations

* Left/right depends on camera geometry. Check a few events against the video and use `invert_turn_direction` if needed.
* A moving camera (dashcam) breaks the static-camera assumption: image-plane motion then includes camera motion.
* Plate quality depends on the plate model and on plate resolution; low-confidence readings are flagged, not hidden.
* `content_mode: "auto"` (slide vs whiteboard) is a heuristic; set it explicitly when you know.
* Timestamps follow the video / Phase 4 clock (`frame_index / fps`, constant frame rate assumed).