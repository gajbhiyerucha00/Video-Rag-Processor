import unittest

from audio_processing.config import AudioProcessingConfig
from audio_processing.exceptions import TranscriptValidationError
from audio_processing.transcript_processor import TranscriptProcessor
from audio_processing.transcript_segmenter import TranscriptSegmenter


def seg(i, a, b, text, **kw):
    return {"id": i, "start": a, "end": b, "text": text, **kw}


def words_for(text, a, b):
    ws = text.split()
    step = (b - a) / len(ws)
    return [{"word": " " + w, "start": round(a + i * step, 3), "end": round(a + (i + 1) * step, 3), "probability": 0.9}
            for i, w in enumerate(ws)]


class CleaningTests(unittest.TestCase):
    def clean(self, segments, **cfg):
        return TranscriptProcessor(AudioProcessingConfig(log_level="ERROR", **cfg)).clean({"segments": segments, "language": "en"})

    def test_whitespace_empty_and_technical_content_preserved(self):
        out = self.clean([seg(0, 0, 2, "  The   TCP/IP stack,\n uses 3.14 & O(n log n)!  "), seg(1, 2, 3, "   "), seg(2, 3, 4, "")])
        self.assertEqual([s["text"] for s in out["segments"]], ["The TCP/IP stack, uses 3.14 & O(n log n)!"])
        self.assertEqual(out["num_dropped"], 2)
        self.assertEqual(out["language"], "en")          # metadata carried over

    def test_ids_and_optional_fields_preserved(self):
        out = self.clean([seg(7, 0, 2, "hello world", avg_logprob=-0.3)])
        self.assertEqual(out["segments"][0]["id"], 7)
        self.assertEqual(out["segments"][0]["avg_logprob"], -0.3)

    def test_invalid_timestamps_dropped_and_reported(self):
        out = self.clean([seg(0, 5, 2, "backwards"), seg(1, float("nan"), 3, "nan"), seg(2, 0, 1, "ok"),
                          {"id": 3, "text": "no times"}])
        self.assertEqual([s["text"] for s in out["segments"]], ["ok"])
        self.assertEqual(len(out["issues"]), 3)

    def test_strict_mode_raises(self):
        with self.assertRaises(TranscriptValidationError):
            self.clean([seg(0, 5, 2, "backwards")], strict_transcript=True)

    def test_out_of_order_sorted(self):
        out = self.clean([seg(0, 10, 12, "second"), seg(1, 0, 2, "first")])
        self.assertEqual([s["text"] for s in out["segments"]], ["first", "second"])
        self.assertTrue(any("chronological" in i for i in out["issues"]))

    def test_negative_start_clamped(self):
        out = self.clean([seg(0, -0.4, 2, "early")])
        self.assertEqual(out["segments"][0]["start"], 0.0)

    def test_no_speech_filter_optional(self):
        segs = [seg(0, 0, 2, "real", no_speech_prob=0.1), seg(1, 2, 4, "Thanks for watching", no_speech_prob=0.95)]
        self.assertEqual(len(self.clean(segs)["segments"]), 2)
        self.assertEqual(len(self.clean(segs, drop_no_speech_prob_above=0.9)["segments"]), 1)

    def test_empty_transcript_status(self):
        self.assertEqual(self.clean([])["status"], "empty")

    def test_words_cleaned(self):
        out = self.clean([seg(0, 0, 2, "a b", words=[{"word": " a", "start": 0, "end": 1, "probability": .9},
                                                    {"word": "  ", "start": 1, "end": 1.5},
                                                    {"word": " b", "start": 2, "end": 1}])])
        self.assertEqual([w["word"] for w in out["segments"][0]["words"]], ["a"])


class SegmenterTests(unittest.TestCase):
    def seg(self, segments, **cfg):
        c = AudioProcessingConfig(log_level="ERROR", min_duration_sec=0, min_words=1, **cfg)
        return TranscriptSegmenter(c).segment({"segments": segments})["segments"]

    def test_required_fields_and_formats(self):
        out = self.seg([seg(42, 325.4, 330.0, "Normalization is the process"), seg(43, 330.0, 348.7, "of organizing data.")])
        self.assertEqual(len(out), 1)
        s = out[0]
        self.assertEqual(s["segment_id"], 0)
        self.assertEqual(s["start_time_sec"], 325.4)
        self.assertEqual(s["end_time_sec"], 348.7)
        self.assertEqual(s["start_timestamp"], "00:05:25.400")
        self.assertEqual(s["end_timestamp"], "00:05:48.700")
        self.assertEqual(s["text"], "Normalization is the process of organizing data.")
        self.assertEqual(s["word_count"], 7)
        self.assertEqual(s["character_count"], len(s["text"]))
        self.assertEqual(s["source_segment_ids"], [42, 43])
        self.assertEqual(s["timestamp_precision"], "segment")

    def test_sentence_spanning_whisper_segments_not_split(self):
        out = self.seg([seg(0, 0, 4, "Normalization reduces"), seg(1, 4, 8, "redundancy in tables. Next we discuss keys.")],
                       max_words=7)
        self.assertEqual(out[0]["text"], "Normalization reduces redundancy in tables.")
        self.assertEqual(out[1]["text"], "Next we discuss keys.")

    def test_interior_boundary_is_approximate_not_exact(self):
        out = self.seg([seg(0, 0, 10, "One two three four five. Six seven eight nine ten.")], max_words=5)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["timestamp_precision"], "approximate")     # ends mid-segment -> interpolated
        self.assertEqual(out[0]["start_time_sec"], 0.0)
        self.assertGreater(out[0]["end_time_sec"], 3.0)
        self.assertLess(out[0]["end_time_sec"], 7.0)
        self.assertEqual(out[1]["end_time_sec"], 10.0)

    def test_word_level_timestamps_exact(self):
        text = "One two three four five. Six seven eight nine ten."
        out = self.seg([seg(0, 0, 10, text, words=words_for(text, 0, 10))], max_words=5)
        self.assertEqual([s["timestamp_precision"] for s in out], ["word", "word"])
        self.assertEqual(out[0]["end_time_sec"], 5.0)
        self.assertEqual(out[1]["start_time_sec"], 5.0)

    def test_limits_respected(self):
        text = " ".join(f"Sentence number {i} says words." for i in range(40))
        out = self.seg([seg(0, 0, 200, text)], max_words=20, max_chars=120, max_duration_sec=30)
        self.assertGreater(len(out), 5)
        for s in out:
            self.assertLessEqual(s["word_count"], 20)
            self.assertLessEqual(s["character_count"], 120)
            self.assertLessEqual(s["end_time_sec"] - s["start_time_sec"], 30 + 1e-6)

    def test_all_text_preserved_without_overlap(self):
        text = " ".join(f"Point {i} is made here." for i in range(30))
        out = self.seg([seg(0, 0, 100, text)], max_words=18)
        self.assertEqual(" ".join(s["text"] for s in out), text)

    def test_chronological_and_non_overlapping_without_overlap_option(self):
        text = " ".join(f"Fact {i} holds true." for i in range(30))
        out = self.seg([seg(0, 0, 90, text)], max_words=12)
        for a, b in zip(out, out[1:]):
            self.assertLessEqual(a["end_time_sec"], b["start_time_sec"] + 1e-6)

    def test_oversized_unpunctuated_text_prefers_segment_boundaries(self):
        segs = [seg(i, i * 6, i * 6 + 6, " ".join(f"w{i}x{j}" for j in range(6))) for i in range(6)]
        out = self.seg(segs, max_words=14)
        for s in out:
            self.assertLessEqual(s["word_count"], 14)
        self.assertEqual([s["word_count"] for s in out], [12, 12, 12])     # cut on whisper boundaries
        self.assertEqual({s["timestamp_precision"] for s in out}, {"segment"})

    def test_abbreviations_and_decimals_do_not_end_sentences(self):
        out = self.seg([seg(0, 0, 10, "Dr. Smith measured 3.5 units, e.g. in the U.S. lab. Then he left.")], max_words=11)
        self.assertEqual(out[0]["text"], "Dr. Smith measured 3.5 units, e.g. in the U.S. lab.")

    def test_short_chunks_merged(self):
        c = AudioProcessingConfig(log_level="ERROR", min_duration_sec=5, min_words=6, max_words=12)
        out = TranscriptSegmenter(c).segment({"segments": [seg(0, 0, 1, "Yes."), seg(1, 1, 2, "Right."),
                                                           seg(2, 2, 3, "Okay then.")]})["segments"]
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["source_segment_ids"], [0, 1, 2])

    def test_no_merge_across_long_pause(self):
        out = self.seg([seg(0, 0, 2, "First idea."), seg(1, 60, 62, "Much later idea.")], max_gap_sec=5)
        self.assertEqual(len(out), 2)

    def test_sentence_overlap_repeats_previous_sentence_within_limits(self):
        sents = [f"Statement {i} is here." for i in range(7)]
        out = self.seg([seg(0, 0, 70, " ".join(sents))], max_words=12, overlap_sentences=1)
        self.assertGreater(len(out), 2)
        for a, b in zip(out, out[1:]):
            last_sentence = " ".join(a["text"].split()[-4:])      # each sentence has 4 words
            self.assertTrue(b["text"].startswith(last_sentence), (a["text"], b["text"]))
            self.assertLessEqual(b["word_count"], 12)
        covered = " ".join(s["text"] for s in out)
        for sentence in sents:
            self.assertIn(sentence, covered)
        self.assertEqual(self.seg([seg(0, 0, 70, " ".join(sents))], max_words=12)[1]["text"].split()[0:2], ["Statement", "3"])

    def test_empty_input(self):
        self.assertEqual(self.seg([]), [])

    def test_single_giant_token_does_not_loop(self):
        out = self.seg([seg(0, 0, 5, "x" * 2000)], max_chars=100)
        self.assertEqual(len(out), 1)


if __name__ == "__main__":
    unittest.main()
