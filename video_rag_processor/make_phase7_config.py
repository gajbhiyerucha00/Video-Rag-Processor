
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(".")

START = [
    "start_time_sec", "start_time", "start", "start_sec",
    "first_timestamp", "timestamp_sec", "timestamp"
]
END = [
    "end_time_sec", "end_time", "end", "end_sec", "last_timestamp"
]
TEXT = ["text", "transcript_text", "content"]

SPECS = [
    (
        "transcript",
        "audio_processed/{video_id}/transcript/transcript_segments.json",
        TEXT,
        None,
        ["segment_id", "timestamp_precision"]
    ),
    (
        "event",
        "advanced_processed/{video_id}/events.json",
        ["object_class", "event_type"],
        "event_type",
        ["track_id", "object_class", "event_id", "start_frame", "end_frame"]
    ),
    (
        "ocr",
        "advanced_processed/{video_id}/lecture_text.json",
        TEXT,
        None,
        ["segment_id", "mean_confidence"]
    ),
    (
        "ocr",
        "advanced_processed/{video_id}/plates.json",
        TEXT,
        None,
        ["track_id", "vehicle_class", "confidence", "status"]
    ),
]


def find_items(data):
    if isinstance(data, list):
        return None, data

    if isinstance(data, dict):
        for key in ("items", "segments", "events", "results"):
            if isinstance(data.get(key), list):
                return key, data[key]

        for key, value in data.items():
            if (
                isinstance(value, list)
                and value
                and isinstance(value[0], dict)
            ):
                return key, value

    return None, []


def first(sample, candidates):
    return next((key for key in candidates if key in sample), None)


def build_source(modality, template, text_pref, label, extras):
    files = sorted(glob.glob(template.replace("{video_id}", "*")))

    if not files:
        print(f"  - {modality:10s} No file found: {template}")
        return None

    path = files[0]

    try:
        data = json.loads(
            Path(path).read_text(encoding="utf-8")
        )
    except Exception as exc:
        print(f"  - Could not read {path}: {exc}")
        return None

    items_key, items = find_items(data)

    if not items or not isinstance(items[0], dict):
        print(f"  - No usable records in {path}")
        return None

    sample = items[0]

    start = first(sample, START)
    end = first(sample, END)

    if not start:
        print(f"  - No timestamp key in {path}: {list(sample)[:8]}")
        return None

    text_keys = [key for key in text_pref if key in sample]

    if not text_keys:
        fallback = first(sample, TEXT)
        text_keys = [fallback] if fallback else []

    source = {
        "modality": modality,
        "path_template": template,
        "items_key": items_key,
        "start_key": start,
        "end_key": end,
        "text_keys": text_keys or ["text"],
        "label_key": label if label and label in sample else None,
        "extra_keys": [key for key in extras if key in sample],
        "unit": "ms" if start.endswith("_ms") else "s",
    }

    if not end:
        source["time_key"] = start
        source["end_key"] = None

    print(
        f"  + {modality:10s} {path}\n"
        f"      start={start!r}, end={end!r}, "
        f"text={source['text_keys']}"
    )

    return source


def build_llm_config():
    provider = os.getenv("PHASE7_LLM_PROVIDER", "").strip().lower()
    model = os.getenv("PHASE7_LLM_MODEL", "").strip()
    base_url = os.getenv("PHASE7_LLM_BASE_URL", "").strip()

    if provider not in ("openai", "anthropic"):
        raise ValueError(
            "Set PHASE7_LLM_PROVIDER to 'openai' or 'anthropic'."
        )

    if not model:
        raise ValueError(
            "Set PHASE7_LLM_MODEL to your actual model name."
        )

    llm = {
        "provider": provider,
        "model": model,
        "max_tokens": 800,
        "temperature": 0,
        "send_images": True,
        "max_images": 6,
        "fallback_to_extractive": True,
    }

    if base_url:
        llm["base_url"] = base_url

    print(f"\nLLM provider: {provider}")
    print(f"LLM model: {model}")

    return llm


def main():
    print("Inspecting processed output files...")

    sources = [
        source
        for source in (build_source(*spec) for spec in SPECS)
        if source
    ]

    try:
        llm_config = build_llm_config()
    except ValueError as exc:
        print(f"\nCONFIGURATION ERROR: {exc}")
        return 1

    config = {
        "processed_videos_root": "processed_videos",
        "routing_mode": "auto",

        # Keep visual retrieval enabled.
        "visual": {
            "enabled": True,
            "model_type": "clip",
            "device": "auto",
            "qdrant_path": "qdrant_storage",
            "collection_name": "video_frames",
        },

        # Default modality settings remain enabled.
        "sources": sources,

        "tracking_path_template":
            "{root}/{video_id}/tracking/tracking_summary.json",

        # Use a real LLM provider instead of provider=none.
        "llm": llm_config,
    }

    output = Path("phase7_config.json")

    output.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    print(f"\nCreated {output}")
    print(f"Configured JSON sources: {len(sources)}")
    print("Visual retrieval: ENABLED")
    print("LLM answer generation: ENABLED")
    print("Tracking retrieval: CONFIGURED")

    if not sources:
        print(
            "\nWARNING: No JSON sources were detected. "
            "Check your processed output folders."
        )

    print(
        "\nIMPORTANT: Local Qdrant storage should be accessed "
        "by only one process at a time."
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
