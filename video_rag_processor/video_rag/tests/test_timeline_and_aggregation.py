"""Timestamp alignment, nearby-frame merging, overlapping segments, duplicates, length limits."""
import tempfile
import unittest
from pathlib import Path

from video_rag import Evidence, Modality as M, RAGConfig, TemporalAggregator, TimelineAligner, VideoCatalog
from video_rag import TimestampError, parse_time, prepare_evidence
from video_rag.timeline import frame_to_seconds


def vis(t, rel=0.8, video="v", frame=None):
    return Evidence(video, M.VISUAL, t, t, rel, frame_filename=frame or f"f{t}.jpg", frame_index=int(t * 30))


def span(modality, start, end, rel=0.8, video="v", text="x"):
    return Evidence(video, modality, start, end, rel, text=text)


class TestTimestamps(unittest.TestCase):
    def test_parse_formats(self):
        self.assertEqual([parse_time(v) for v in (12.5, "12.5", "00:01:12", "01:12", "1:02:03.5")],
                         [12.5, 12.5, 72.0, 72.0, 3723.5])
        self.assertEqual(parse_time(1500, "ms"), 1.5)
        self.assertEqual(parse_time("00:00:01", "ms"), 1.0)        # unit applies to plain numbers only

    def test_invalid_timestamps_raise(self):
        for bad in (True, None, "abc", -1, float("nan"), float("inf"), [1]):
            with self.subTest(bad=bad), self.assertRaises(TimestampError):
                parse_time(bad)

    def test_frame_to_seconds_matches_phase1_convention(self):
        self.assertAlmostEqual(frame_to_seconds(450, 30.0), 15.0)
        with self.assertRaises(TimestampError):
            frame_to_seconds(10, 0)


class TestAligner(unittest.TestCase):
    def test_offset_applied_and_original_kept(self):
        out = TimelineAligner({"transcript": 2.0}).align(span(M.TRANSCRIPT, 10, 14))
        self.assertEqual((out.start_sec, out.end_sec), (12.0, 16.0))
        self.assertEqual((out.metadata["original_start_sec"], out.metadata["original_end_sec"]), (10, 14))

    def test_other_modalities_untouched(self):
        ev = vis(10)
        self.assertIs(TimelineAligner({"transcript": 2.0}).align(ev), ev)

    def test_reversed_span_negative_and_clamp(self):
        out = TimelineAligner().align(span(M.TRANSCRIPT, 20, 10))
        self.assertEqual((out.start_sec, out.end_sec), (10, 20))
        out = TimelineAligner({"ocr": -5}).align(span(M.OCR, 3, 4))
        self.assertEqual((out.start_sec, out.end_sec), (0.0, 0.0))
        out = TimelineAligner().align(span(M.EVENT, 110, 130), duration_sec=120)
        self.assertEqual(out.end_sec, 120)

    def test_evidence_after_end_of_video_is_dropped(self):
        self.assertIsNone(TimelineAligner().align(vis(130), duration_sec=120))


class TestAggregation(unittest.TestCase):
    def setUp(self):
        self.cfg = RAGConfig()
        self.agg = TemporalAggregator(self.cfg.segment, self.cfg.modalities)
        self.tmp = tempfile.mkdtemp()
        self.catalog = VideoCatalog(self.tmp)               # no metadata.json -> unknown duration
        self.w = {m: 1.0 for m in M}

    def run_agg(self, evidence, catalog=None):
        return self.agg.aggregate(evidence, catalog or self.catalog, self.w)

    def test_nearby_frames_merge_into_one_segment_with_padding(self):
        (seg,) = self.run_agg([vis(10), vis(12), vis(14)])
        self.assertEqual((seg.start_sec, seg.end_sec), (8.0, 16.0))
        self.assertEqual([f.timestamp_sec for f in seg.frames], [10.0, 12.0, 14.0])

    def test_distant_frames_stay_separate(self):
        segs = sorted(self.run_agg([vis(10), vis(30)]), key=lambda s: s.start_sec)
        self.assertEqual([(s.start_sec, s.end_sec) for s in segs], [(8.0, 12.0), (28.0, 32.0)])

    def test_gap_threshold_boundary(self):
        self.assertEqual(len(self.run_agg([vis(10), vis(18)])), 1)   # intervals [8,12] [16,20]: gap 4 == threshold
        self.assertEqual(len(self.run_agg([vis(10), vis(19)])), 2)   # gap 5 > threshold

    def test_overlapping_spans_of_different_modalities_merge(self):
        (seg,) = self.run_agg([span(M.TRANSCRIPT, 10, 20), span(M.EVENT, 15, 25)])
        self.assertEqual((seg.start_sec, seg.end_sec), (9.5, 27.0))
        self.assertEqual(seg.modalities, ["event", "transcript"])

    def test_original_evidence_timestamps_are_preserved(self):
        (seg,) = self.run_agg([vis(10), span(M.TRANSCRIPT, 9, 13)])
        self.assertEqual(sorted((e.modality.value, e.start_sec, e.end_sec) for e in seg.evidence),
                         [("transcript", 9, 13), ("visual", 10, 10)])
        self.assertEqual(seg.frames[0].frame_index, 300)

    def test_agreement_across_modalities_scores_higher(self):
        single = self.run_agg([vis(10, 0.6)])[0].score
        multi = self.run_agg([vis(10, 0.6), span(M.TRANSCRIPT, 9, 13, 0.6)])[0].score
        self.assertAlmostEqual(single, 0.6)
        self.assertGreater(multi, single)
        self.assertLessEqual(multi, 1.0)

    def test_modality_weights_matter(self):
        evidence = [vis(10, 0.9)]
        low = self.agg.aggregate(evidence, self.catalog, {M.VISUAL: 0.5, M.TRANSCRIPT: 1.0})[0].score
        high = self.agg.aggregate(evidence, self.catalog, {M.VISUAL: 1.0, M.TRANSCRIPT: 1.0})[0].score
        self.assertLess(low, high)

    def test_long_continuous_activity_is_split_without_overlap(self):
        segs = sorted(self.run_agg([vis(t) for t in range(0, 101, 5)]), key=lambda s: s.start_sec)
        self.assertGreater(len(segs), 1)
        self.assertTrue(all(s.duration_sec <= self.cfg.segment.max_segment_sec + 1e-9 for s in segs))
        self.assertTrue(all(a.end_sec <= b.start_sec + 1e-9 for a, b in zip(segs, segs[1:])))
        self.assertEqual(sum(len(s.evidence) for s in segs), 21)       # nothing lost

    def test_very_long_span_is_capped(self):
        (seg,) = self.run_agg([span(M.OBJECT, 0, 300)])
        self.assertLessEqual(seg.duration_sec, self.cfg.segment.max_segment_sec)

    def test_short_matches_are_widened_and_clamped_to_the_video(self):
        self.cfg.segment.min_segment_sec = 10.0
        (seg,) = self.run_agg([vis(1)])
        self.assertEqual((seg.start_sec, seg.end_sec), (0.0, 10.0))
        (vdir := Path(self.tmp) / "v").mkdir()
        (vdir / "metadata.json").write_text('{"video_metadata": {"duration_sec": 60.0, "fps": 30}}')
        (seg,) = self.run_agg([vis(59)], VideoCatalog(self.tmp))
        self.assertEqual(seg.end_sec, 60.0)
        self.assertEqual(seg.duration_sec, 10.0)

    def test_different_videos_never_merge(self):
        segs = self.run_agg([vis(10, video="a"), vis(10, video="b")])
        self.assertEqual(sorted(s.video_id for s in segs), ["a", "b"])

    def test_frame_references_are_capped_and_chronological(self):
        self.cfg.segment.max_frames_per_segment = 2
        (seg,) = self.run_agg([vis(10, 0.5), vis(11, 0.9), vis(12, 0.7), vis(13, 0.6)])
        self.assertEqual([f.timestamp_sec for f in seg.frames], [11.0, 12.0])   # the two most relevant, in time order


class TestPrepareEvidence(unittest.TestCase):
    def setUp(self):
        self.cfg = RAGConfig()
        self.catalog = VideoCatalog(tempfile.mkdtemp())

    def prep(self, evidence, aligner=None):
        return prepare_evidence(evidence, aligner or TimelineAligner(), self.catalog, self.cfg.modalities)

    def test_duplicates_collapse_keeping_the_most_relevant(self):
        out = self.prep([vis(10, 0.5), vis(10, 0.9), vis(10, 0.7)])
        self.assertEqual([e.relevance for e in out], [0.9])

    def test_weak_evidence_is_dropped(self):
        self.assertEqual(self.prep([vis(10, 0.05)]), [])              # below visual min_relevance 0.15

    def test_top_k_per_modality(self):
        self.cfg.modalities["visual"].top_k = 3
        out = self.prep([vis(t, 0.5 + t / 100) for t in range(10)])
        self.assertEqual(sorted(e.start_sec for e in out), [7, 8, 9])

    def test_modality_offset_aligns_transcript_to_video_clock(self):
        out = self.prep([span(M.TRANSCRIPT, 10, 12)], TimelineAligner({"transcript": 1.5}))
        self.assertEqual((out[0].start_sec, out[0].end_sec), (11.5, 13.5))


if __name__ == "__main__":
    unittest.main()