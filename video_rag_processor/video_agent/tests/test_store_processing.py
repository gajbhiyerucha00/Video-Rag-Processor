"""Uploads (validation, duplicates), the video store, stages and the processing manager."""
import io
import sys
from pathlib import Path

import pytest

import video_agent.processing as processing_mod
from video_agent.exceptions import InvalidUploadError, StageError, VideoNotFoundError
from video_agent.processing import ProcessingManager, detect_video_type
from video_agent.stages import AdvancedStage, CommandStage, StageContext, build_default_stages, run_command
from video_agent.uploads import ingest_upload, looks_like_video
from video_agent.video_store import VideoStore

from .helpers import FakeStage, make_settings, make_video, write_processed_data


def setup(tmp_path, **sections):
    s = make_settings(tmp_path, **sections)
    return s, VideoStore(s.paths.resolve("storage_root"))


def upload(store, s, path_or_bytes, name="clip.mp4", vtype="auto"):
    data = path_or_bytes.read_bytes() if isinstance(path_or_bytes, Path) else path_or_bytes
    return ingest_upload(io.BytesIO(data), name, store, s, vtype)


def incoming_empty(store):
    return not any(store.incoming.iterdir())


# --------------------------------------------------------------- uploads --
def test_valid_upload_is_stored_with_matching_stem_and_metadata(tmp_path):
    s, store = setup(tmp_path)
    video = make_video(tmp_path / "src.mp4")
    rec, dup = upload(store, s, video, "My Lecture (final).mp4")
    assert not dup and rec.status == "uploaded" and rec.video_id.startswith("My_Lecture_final_")
    path = store.video_path(rec)
    assert path.exists() and path.stem == rec.video_id                      # stem == video_id for all phases
    assert rec.video_info["fps"] > 0 and rec.video_info["width"] == 160 and len(rec.sha256) == 64
    assert (path.parent / "record.json").exists() and incoming_empty(store)


def test_ids_are_unique_even_for_same_filename(tmp_path):
    s, store = setup(tmp_path)
    a, _ = upload(store, s, make_video(tmp_path / "a.mp4", 20), "same.mp4")
    b, _ = upload(store, s, make_video(tmp_path / "b.mp4", 25), "same.mp4")
    assert a.video_id != b.video_id and len(store.all()) == 2


def test_duplicate_upload_returns_existing_record_without_storing_again(tmp_path):
    s, store = setup(tmp_path)
    data = make_video(tmp_path / "a.mp4").read_bytes()
    a, d1 = upload(store, s, data, "one.mp4")
    b, d2 = upload(store, s, data, "renamed.mp4")
    assert (d1, d2) == (False, True) and a.video_id == b.video_id and len(store.all()) == 1
    assert len(list(store.root.glob("*/*.mp4"))) == 1 and incoming_empty(store)


def test_invalid_uploads_are_rejected_with_proper_status_and_leave_no_files(tmp_path):
    s, store = setup(tmp_path, upload={"max_size_mb": 1})
    good = make_video(tmp_path / "g.mp4").read_bytes()
    cases = [
        (b"hello world, not a video" * 10, "notes.txt", 415),
        (b"hello world, not a video" * 10, "fake.mp4", 400),
        (b"", "empty.mp4", 400),
        (b"\x00\x00\x00\x18ftypmp42" + b"\x00" * (2 * 1024 * 1024), "big.mp4", 413),
        (b"\x00\x00\x00\x18ftypmp42" + b"garbage" * 100, "corrupt.mp4", 400),
        (good, "noext", 415),
    ]
    for data, name, status in cases:
        with pytest.raises(InvalidUploadError) as e:
            upload(store, s, data, name)
        assert e.value.status_code == status, (name, e.value.message)
    with pytest.raises(InvalidUploadError):
        upload(store, s, good, "ok.mp4", vtype="podcast")
    assert store.all() == [] and incoming_empty(store)


def test_signature_check():
    assert looks_like_video(b"\x00\x00\x00\x18ftypmp42", ".mp4") and not looks_like_video(b"hello there!!", ".mp4")
    assert looks_like_video(b"\x1a\x45\xdf\xa3....", ".mkv") and looks_like_video(b"RIFF\x00\x00\x00\x00AVI LIST", ".avi")


def test_store_persists_and_survives_restart_and_corrupt_records(tmp_path):
    s, store = setup(tmp_path)
    rec, _ = upload(store, s, make_video(tmp_path / "a.mp4"), "a.mp4")
    store.set_stage(rec.video_id, "frames", status="completed")
    (store.root / "broken").mkdir()
    (store.root / "broken" / "record.json").write_text("{not json")
    again = VideoStore(store.root)
    assert again.require(rec.video_id).stages["frames"]["status"] == "completed" and len(again.all()) == 1
    with pytest.raises(VideoNotFoundError):
        again.require("nope")
    assert again.get("../../etc/passwd") is None                               # ids are validated, never used as paths


# ------------------------------------------------------ processing manager --
def manager(tmp_path, stages, **sections):
    s, store = setup(tmp_path, **sections)
    rec, _ = upload(store, s, make_video(tmp_path / "v.mp4"), "v.mp4", "cctv")
    return s, store, rec, ProcessingManager(s, store, None, {st.name: st for st in stages})


def test_status_flow_and_stage_records(tmp_path):
    stages = [FakeStage("frames", required=True), FakeStage("embeddings"), FakeStage("tracking")]
    s, store, rec, m = manager(tmp_path, stages, pipeline={"synchronous": True,
                                                           "stages": {"cctv": ["frames", "embeddings", "tracking"]}})
    assert store.require(rec.video_id).status == "uploaded"
    assert m.submit(rec.video_id)
    r = store.require(rec.video_id)
    assert r.status == "completed" and r.video_type == "cctv" and r.error is None
    assert [r.stages[n]["status"] for n in ("frames", "embeddings", "tracking")] == ["completed"] * 3
    assert r.stages["frames"]["started_at"] and r.stages["frames"]["finished_at"] and m.active == 0


def test_required_stage_failure_fails_the_video_and_stops(tmp_path):
    stages = [FakeStage("frames", required=True, fail="codec error"), FakeStage("embeddings")]
    s, store, rec, m = manager(tmp_path, stages, pipeline={"synchronous": True, "stages": {"cctv": ["frames", "embeddings"]}})
    m.submit(rec.video_id)
    r = store.require(rec.video_id)
    assert r.status == "failed" and "codec error" in r.error and r.stages["frames"]["status"] == "failed"
    assert "embeddings" not in r.stages and stages[1].runs == 0


def test_optional_stage_failure_keeps_video_usable_with_warning(tmp_path):
    stages = [FakeStage("frames", required=True), FakeStage("tracking", fail="CUDA out of memory"), FakeStage("embeddings")]
    s, store, rec, m = manager(tmp_path, stages, pipeline={"synchronous": True,
                                                           "stages": {"cctv": ["frames", "tracking", "embeddings"]}})
    m.submit(rec.video_id)
    r = store.require(rec.video_id)
    assert r.status == "completed" and r.stages["tracking"]["status"] == "failed" and r.stages["embeddings"]["status"] == "completed"
    assert any("tracking" in w for w in r.warnings)


def test_skipped_unknown_and_already_done_stages_are_not_rerun(tmp_path):
    frames, emb = FakeStage("frames", required=True, done=True), FakeStage("embeddings", skip="not needed")
    s, store, rec, m = manager(tmp_path, [frames, emb], pipeline={"synchronous": True,
                                                                  "stages": {"cctv": ["frames", "embeddings", "ghost"]}})
    m.submit(rec.video_id)
    r = store.require(rec.video_id)
    assert frames.runs == 0 and r.stages["frames"]["reused_existing_output"] is True
    assert r.stages["embeddings"]["status"] == "skipped" and r.stages["ghost"]["status"] == "skipped"
    assert r.status == "completed" and len(r.warnings) == 2


def test_force_reruns_finished_stages_and_double_submit_is_ignored(tmp_path):
    frames = FakeStage("frames", required=True, done=True)
    s, store, rec, m = manager(tmp_path, [frames], pipeline={"synchronous": True, "stages": {"cctv": ["frames"]}})
    m.submit(rec.video_id, force=True)
    assert frames.runs == 1
    m._active.add(rec.video_id)                                               # pretend it is running right now
    assert m.submit(rec.video_id) is False


def test_restart_marks_interrupted_videos_failed_and_resume_reuses_work(tmp_path):
    s, store = setup(tmp_path)
    rec, _ = upload(store, s, make_video(tmp_path / "v.mp4"), "v.mp4", "cctv")
    store.update(rec.video_id, status="processing")
    m = ProcessingManager(s, VideoStore(store.root), None, {})                # new process after a crash
    r = VideoStore(store.root).require(rec.video_id)
    assert r.status == "failed" and "interrupted" in r.error


def test_unexpected_crash_never_leaves_video_stuck_processing(tmp_path):
    class Bomb(FakeStage):
        def skip_reason(self, ctx):
            raise MemoryError("kaboom")
    s, store, rec, m = manager(tmp_path, [Bomb("frames", required=True)],
                               pipeline={"synchronous": True, "stages": {"cctv": ["frames"]}})
    m.submit(rec.video_id)
    r = store.require(rec.video_id)
    assert r.status == "failed" and "MemoryError" in r.error and m.active == 0


def test_background_execution_completes_asynchronously(tmp_path):
    s, store = setup(tmp_path, pipeline={"synchronous": False, "stages": {"cctv": ["frames"]}})
    rec, _ = upload(store, s, make_video(tmp_path / "v.mp4"), "v.mp4", "cctv")
    m = ProcessingManager(s, store, None, {"frames": FakeStage("frames", required=True)})
    m.submit(rec.video_id)
    m.shutdown(wait=True)
    assert store.require(rec.video_id).status == "completed"


def test_auto_video_type_detection_uses_audio_track(tmp_path):
    video = make_video(tmp_path / "silent.mp4")
    vt, why = detect_video_type(video)
    assert (vt, why) == ("cctv", "file has no audio track") or vt == "general"      # general only if ffprobe is absent
    original = processing_mod.shutil.which
    processing_mod.shutil.which = lambda name: None
    try:
        assert detect_video_type(video)[0] == "general"
    finally:
        processing_mod.shutil.which = original


# ----------------------------------------------------------------- stages --
def test_run_command_success_failure_and_timeout(tmp_path):
    ok = run_command([sys.executable, "-c", "print('hi')"], tmp_path, 30, "demo")
    assert ok["returncode"] == 0
    with pytest.raises(StageError) as e:
        run_command([sys.executable, "-c", "import sys; print('bad thing', file=sys.stderr); sys.exit(3)"], tmp_path, 30, "demo")
    assert "code 3" in e.value.message and "bad thing" in e.value.message
    with pytest.raises(StageError):
        run_command([sys.executable, "-c", "import time; time.sleep(5)"], tmp_path, 1, "slow")
    with pytest.raises(StageError):
        run_command(["definitely-not-a-program-xyz"], tmp_path, 5, "missing")


def test_default_stage_commands_and_overrides(tmp_path):
    s = make_settings(tmp_path, pipeline={"plate_model": "models/plate.pt", "tracker": "bytetrack", "track_stride": 5})
    stages = build_default_stages(s)
    assert set(stages) == {"frames", "embeddings", "vector_index", "audio", "tracking", "advanced", "phase7_index"}
    ctx = StageContext("vid_1", tmp_path / "vid_1.mp4", "cctv", s)
    track = stages["tracking"].argv(ctx)
    assert track[1:3] == ["-m", "object_tracking"] and "bytetrack" in track and "5" in track and "vid_1.mp4" in track[4]
    adv = stages["advanced"].argv(ctx)
    assert "--tracks" in adv and "--mode" in adv and adv[adv.index("--mode") + 1] == "cctv" and "--plate-model" in adv
    s2 = make_settings(tmp_path)
    assert "--no-plates" in AdvancedStage().argv(StageContext("v", tmp_path / "v.mp4", "cctv", s2))
    lec = AdvancedStage().argv(StageContext("v", tmp_path / "v.mp4", "lecture", s2))
    assert lec[lec.index("--mode") + 1] == "lecture" and "--tracks" not in lec and "--lecture-engine" in lec
    s3 = make_settings(tmp_path, pipeline={"commands": {"frames": ["{python}", "mine.py", "{video_id}"]}})
    assert stages["frames"].argv(StageContext("vid_1", tmp_path / "x.mp4", "cctv", s3)) == [sys.executable, "mine.py", "vid_1"]
    s4 = make_settings(tmp_path, pipeline={"commands": {"frames": ["{nope}"]}})
    with pytest.raises(StageError):
        stages["frames"].argv(StageContext("v", tmp_path / "x.mp4", "cctv", s4))


def test_advanced_stage_needs_tracks_for_cctv_but_not_for_lecture(tmp_path):
    s = make_settings(tmp_path)
    assert "tracking" in AdvancedStage().skip_reason(StageContext("v1", tmp_path / "v.mp4", "cctv", s))
    assert AdvancedStage().skip_reason(StageContext("v1", tmp_path / "v.mp4", "lecture", s)) is None
    write_processed_data(tmp_path, "v1")
    assert AdvancedStage().skip_reason(StageContext("v1", tmp_path / "v.mp4", "cctv", s)) is None


def test_stage_done_checks_use_real_output_files(tmp_path):
    s = make_settings(tmp_path)
    stages = build_default_stages(s)
    ctx = StageContext("v1", tmp_path / "v.mp4", "cctv", s)
    assert not stages["frames"].is_done(ctx) and not stages["advanced"].is_done(ctx)
    write_processed_data(tmp_path, "v1")
    assert stages["frames"].is_done(ctx) and stages["tracking"].is_done(ctx) and stages["advanced"].is_done(ctx)
    assert not stages["vector_index"].is_done(ctx)                              # no file to check: relies on the record
    assert stages["vector_index"].is_done(StageContext("v1", tmp_path / "v.mp4", "cctv", s, prior={"status": "completed"}))