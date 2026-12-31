"""Self-contained offline unit checks for tools/artpipe/subtitles.py."""

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import subtitles  # noqa: E402


def _forbid_render(*_args, **_kwargs):
    raise AssertionError("subtitles is CPU-only and must not call render")


class SubtitlesTests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.dest = Path(self.temp.name)

    def _write_cues(self, name: str, payload, encoding: str = "utf-8") -> Path:
        path = self.dest / name
        if isinstance(payload, bytes):
            path.write_bytes(payload)
        elif isinstance(payload, str):
            path.write_text(payload, encoding=encoding)
        else:
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding=encoding)
        return path

    def test_module_contract(self):
        self.assertEqual(subtitles.FIELDS.split(), ["input", "format", "offset_ms", "structured", "line_length"])
        self.assertEqual(subtitles.REQUIRED, "input")
        self.assertTrue(callable(subtitles.subtitles))
        self.assertTrue(callable(subtitles.validate))

    def test_synthetic_cues_vtt_and_srt(self):
        cues = [
            {"text": "First cue.", "start": 0.0, "end": 1.3},
            {"text": "Second cue line.", "start": 1.4, "end": 3.55},
            {"text": "Final cue line.", "start": 3.65, "end": 6.05},
        ]
        src = self._write_cues("cues.json", cues)

        vtt_dest = self.dest / "vtt"
        vtt_dest.mkdir()
        vtt_path = subtitles.subtitles(
            {"kind": "subtitles", "input": "@voice/cues.json"},
            vtt_dest,
            lambda _ref: src,
            _forbid_render,
        )
        self.assertEqual(vtt_path, vtt_dest / "subtitles.vtt")
        self.assertEqual(
            vtt_path.read_text(encoding="utf-8"),
            "WEBVTT\n\n"
            "1\n00:00:00.000 --> 00:00:01.300\nFirst cue.\n\n"
            "2\n00:00:01.400 --> 00:00:03.550\nSecond cue line.\n\n"
            "3\n00:00:03.650 --> 00:00:06.050\nFinal cue line.\n",
        )

        srt_dest = self.dest / "srt"
        srt_dest.mkdir()
        srt_path = subtitles.subtitles(
            {"kind": "subtitles", "input": "@voice/cues.json", "format": "srt", "offset_ms": 250},
            srt_dest,
            lambda _ref: src,
            _forbid_render,
        )
        self.assertEqual(srt_path, srt_dest / "subtitles.srt")
        self.assertEqual(
            srt_path.read_text(encoding="utf-8"),
            "1\n00:00:00,250 --> 00:00:01,550\nFirst cue.\n\n"
            "2\n00:00:01,650 --> 00:00:03,800\nSecond cue line.\n\n"
            "3\n00:00:03,900 --> 00:00:06,300\nFinal cue line.\n",
        )

    def test_structured_clocks_and_readback(self):
        import timed_text
        cue = dict(speaker="A & B", language="fr-CA", region="top",
                   start=1, end=62, text="Une\nlune <bleue>.",
                   words=[dict(text="Une", start=1, end=18), dict(text="lune", start=22, end=35)])
        raw = dict(timebase=[1001, 24000], regions={"top": [10, 5, 60, 20]}, cues=[cue])
        path = self._write_cues("frames.json", raw)
        for fmt in ("ttml", "vtt", "srt"):
            dest = self.dest / fmt
            dest.mkdir()
            out = subtitles.subtitles(dict(input=str(path), structured=True, format=fmt, offset_ms=125),
                                      dest, Path, _forbid_render)
            data = out.read_text()
            report = json.loads((dest / "timing.json").read_text())
            self.assertEqual(report["source"], raw)
            self.assertEqual(report["timestamps_checked"], dict(ttml=6, vtt=4, srt=2)[fmt])
            self.assertLessEqual(report["max_error_ms"], .5)
            if fmt == "ttml":
                self.assertIn('begin="4001t"', data)
                self.assertIn('begin="21021t"', data)
                self.assertEqual(report["max_error_source_units"], 0)
                self.assertIn("<br", data)
            if fmt == "vtt":
                self.assertIn("region:top", data)
                self.assertIn("<v A &amp; B><lang fr-CA>Une\n<00:00:01.043>lune", data)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                timed_text.verify(timed_text.prepare(raw, fmt, 125), data.replace("lune", "mer"))

    def test_long_sentences_become_captions_of_two_short_lines(self):
        text = "We counted seven crates, three hundred and twelve barrels and a single boot, which nobody would claim."
        japanese = "設定を保存してから、もう一度ゲームを始めてください。その後で新しい地図を開いて、北の橋まで歩きましょう。"
        cues = [dict(start=4.775, end=11.05, text=text), dict(start=12, end=15, text=japanese), dict(start=16, end=17, text="Short & sweet.")]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cues.json"
            path.write_text(json.dumps(cues), encoding="utf-8")
            for fmt in ("vtt", "srt", "ttml"):
                out = subtitles.subtitles(dict(input=str(path), format=fmt), Path(temp), Path, None)
                if fmt == "ttml":
                    self.assertEqual(json.loads((out.parent / "timing.json").read_text())["source"], cues)
                    self.assertEqual(out.read_text(encoding="utf-8").count("<p "), 5)
                    continue
                blocks = [b.split("\n") for b in out.read_text(encoding="utf-8").strip().split("\n\n") if "-->" in b]
                self.assertEqual(len(blocks), 5)
                for _, _, *lines in blocks:
                    self.assertLessEqual(len(lines), 2)
                    self.assertLessEqual(max(map(subtitles._width, lines)), 42)
                self.assertEqual(" ".join(" ".join(b[2:]) for b in blocks[:2]), text)
                self.assertEqual("".join("".join(b[2:]) for b in blocks[2:4]), japanese)
                stamps = [b[1].split(" --> ") for b in blocks[:2]]
                self.assertEqual((stamps[0][0][-6:-4], stamps[1][1][-6:]), ("04", "11.050" if fmt == "vtt" else "11,050"))
                self.assertEqual(stamps[0][1], stamps[1][0])
            whole = subtitles.subtitles(dict(input=str(path), line_length=0), Path(temp), Path, None).read_text(encoding="utf-8")
            self.assertIn(text, whole)
        self.assertEqual(subtitles.pages("Donaudampfschifffahrtsgesellschaftskapitän ahoi", 20),
                         ["Donaudampfschifffahrtsgesellschaftskapitän\nahoi"])
        for bad in (5, True, "42"):
            with self.assertRaisesRegex(ValueError, "line_length"):
                subtitles.validate(dict(line_length=bad))

    def test_a_japanese_line_breaks_where_a_word_starts(self):
        self.assertEqual(subtitles.pages("月が港の上にのぼり、古い灯台の明かりがゆっくりと海を照らし始めました。", 42),
                         ["月が港の上にのぼり、古い灯台の\n明かりがゆっくりと海を照らし始めました。"])

    def test_two_speakers_keep_their_lines(self):
        cue = lambda text: [dict(start=0, end=2, text=text)]  # noqa: E731
        for fmt in ("vtt", "srt"):
            self.assertIn("\n– Up?\n– Up!\n", subtitles.format_cues(cue("– Up?\r\n– Up!"), fmt, line_length=42) + "\n")
            self.assertIn("Look up. Two moons.", subtitles.format_cues(cue("Look up.\nTwo moons."), fmt, line_length=42))
            self.assertIn("– Up? – Up!", subtitles.format_cues(cue("– Up?\n– Up!"), fmt))

    def test_cues_with_word_times_or_own_breaks_stay_whole(self):
        long = "one two three four five six seven eight nine ten eleven twelve"
        for extra in (dict(text=long.replace("six ", "six\n")), dict(text=long, words=[dict(text="one", start=0, end=1)])):
            doc = dict(cues=[dict(start=0, end=9, text=long) | extra])
            self.assertEqual(subtitles._structured(doc, 20), doc)

    def test_structured_validation(self):
        cue = dict(start=0, end=2, text="hello")
        for invalid in (dict(region="missing"), dict(language="bad\ncode"), dict(text="a\n\nb"),
                        dict(words=[dict(start=0, end=3, text="hello")]),
                        dict(words=[dict(start=0, end=1, text="gone")])):
            with self.assertRaises(ValueError):
                subtitles.format_cues([{**cue, **invalid}], "ttml")
        with self.assertRaises(ValueError):
            subtitles.format_cues(dict(timebase=[0, 24], cues=[cue]), "ttml")
        with self.assertRaises(ValueError):
            subtitles.validate(dict(structured="yes"))

    def test_validate_preflight(self):
        subtitles.validate({"input": "@voice/cues.json"})
        subtitles.validate({"input": "cues.json", "format": "vtt", "offset_ms": 0})
        subtitles.validate({"input": "@voice/cues.json", "format": "srt", "offset_ms": -500})
        subtitles.validate({"format": "vtt", "offset_ms": 12.5})

        invalid_jobs = [
            "not-a-dict",
            {"input": ""},
            {"input": "   "},
            {"input": 123},
            {"format": "ass"},
            {"format": "VTT"},
            {"format": None},
            {"format": 1},
            {"offset_ms": True},
            {"offset_ms": False},
            {"offset_ms": "100"},
            {"offset_ms": None},
            {"offset_ms": float("nan")},
            {"offset_ms": float("inf")},
            {"offset_ms": float("-inf")},
            {"offset_ms": subtitles.MAX_SRT_MS + 1},
            {"offset_ms": -(subtitles.MAX_SRT_MS + 1)},
        ]
        for bad in invalid_jobs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    subtitles.validate(bad)

    def test_unicode_and_utf8_bom(self):
        cues = [
            {"start": 0.0, "end": 1.2, "text": "こんにちは、世界。"},
            {"start": 1.3, "end": 2.8, "text": "테스트 — Café naïve… «bonjour» 🎵"},
            {"start": 2.9, "end": 4.0, "text": "测试文本。Привет мир. e\u0301"},
        ]
        src = self._write_cues("bom_cues.json", cues, encoding="utf-8-sig")
        out_dir = self.dest / "uni"
        out_dir.mkdir()
        out_vtt = subtitles.subtitles(
            {"input": str(src), "format": "vtt"},
            out_dir,
            Path,
            _forbid_render,
        )
        vtt_text = out_vtt.read_text(encoding="utf-8")
        self.assertIn("こんにちは、世界。", vtt_text)
        self.assertIn("테스트 — Café naïve… «bonjour» 🎵", vtt_text)
        self.assertIn("测试文本。Привет мир. e\u0301", vtt_text)

        srt_text = subtitles.format_cues(cues, fmt="srt")
        self.assertIn("こんにちは、世界。", srt_text)
        self.assertIn("테스트 — Café naïve… «bonjour» 🎵", srt_text)

    def test_rounding_and_rollover_boundaries(self):
        cues = [
            {"start": 0.29, "end": 1.135, "text": "Binary float decimals"},
            {"start": 59.9994, "end": 59.9995, "text": "Minute rollover"},
            {"start": 3599.9996, "end": 3600.001, "text": "Hour rollover"},
        ]
        vtt = subtitles.format_cues(cues, fmt="vtt")
        self.assertIn("00:00:00.290 --> 00:00:01.135", vtt)
        self.assertIn("00:00:59.999 --> 00:01:00.000", vtt)
        self.assertIn("01:00:00.000 --> 01:00:00.001", vtt)

        shifted = subtitles.format_cues(
            [{"start": 0.5, "end": 1.5, "text": "Shifted"}], fmt="srt", offset_ms=-500
        )
        self.assertIn("00:00:00,000 --> 00:00:01,000", shifted)

        at_limit = [{"start": 359999.0, "end": 359999.999, "text": "Max SRT"}]
        self.assertIn("99:59:59,000 --> 99:59:59,999", subtitles.format_cues(at_limit, fmt="srt"))

        over_srt = [{"start": 359999.0, "end": 360000.0, "text": "Over SRT"}]
        with self.assertRaises(ValueError):
            subtitles.format_cues(over_srt, fmt="srt")
        self.assertIn("99:59:59.000 --> 100:00:00.000", subtitles.format_cues(over_srt, fmt="vtt"))

        with self.assertRaises(ValueError):
            subtitles.format_cues([{"start": 1.0001, "end": 1.0004, "text": "Too short"}])
        ok_1ms = subtitles.format_cues([{"start": 1.0004, "end": 1.0006, "text": "One ms"}])
        self.assertIn("00:00:01.000 --> 00:00:01.001", ok_1ms)

    def test_overlapping_monotonic_cues_allowed(self):
        cues = [
            {"start": 0.0, "end": 2.0, "text": "Speaker A"},
            {"start": 1.5, "end": 3.0, "text": "Speaker B"},
        ]
        vtt = subtitles.format_cues(cues, fmt="vtt")
        self.assertEqual(vtt.count(" --> "), 2)

    def test_wrapped_cues_remain_in_time_order_across_overlapping_speakers(self):
        cues = [
            {"start": 0, "end": 8, "text": "A quiet room. The rain drips. A door opens and someone walks inside."},
            {"start": 1, "end": 2, "text": "Yes."},
        ]
        for structured in (False, True):
            with self.subTest(structured=structured):
                text = subtitles.format_cues(cues, structured=structured, line_length=18)
                starts = [line.split(" --> ")[0] for line in text.splitlines() if " --> " in line]
                self.assertGreater(len(starts), len(cues))
                self.assertEqual(starts, sorted(starts))
                self.assertIn("00:00:01.000 --> 00:00:02.000\nYes.", text)
                with self.assertRaisesRegex(ValueError, "previous cue|monotonic"):
                    subtitles.format_cues(cues[::-1], structured=structured, line_length=18)

    def test_bad_times_and_malformed_cues(self):
        bad_cases = [
            [],
            {},
            ["not-a-dict"],
            [{"start": 0.0, "end": 1.0}],
            [{"start": 0.0, "text": "hi"}],
            [{"end": 1.0, "text": "hi"}],
            [{"start": -0.1, "end": 1.0, "text": "neg start"}],
            [{"start": 1.0, "end": 1.0, "text": "zero duration"}],
            [{"start": 2.0, "end": 1.0, "text": "inverted"}],
            [{"start": True, "end": 1.0, "text": "bool start"}],
            [{"start": 0.0, "end": False, "text": "bool end"}],
            [{"start": "0.0", "end": 1.0, "text": "string start"}],
            [{"start": None, "end": 1.0, "text": "none start"}],
            [{"start": float("nan"), "end": 1.0, "text": "nan"}],
            [{"start": 0.0, "end": float("inf"), "text": "inf"}],
            [{"start": 0.0, "end": 1.0, "text": 123}],
            [{"start": 0.0, "end": 1.0, "text": "   \r\n\t\u2028\x00  "}],
            [{"start": 2.0, "end": 3.0, "text": "second"}, {"start": 1.0, "end": 2.5, "text": "out of order"}],
        ]
        for bad in bad_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    subtitles.format_cues(bad)

        with self.assertRaises(ValueError):
            subtitles.format_cues([{"start": 0.1, "end": 1.0, "text": "early"}], offset_ms=-200)
        with self.assertRaises(ValueError):
            subtitles.format_cues([{"start": 0.0, "end": 1.0, "text": "tiny neg"}], offset_ms=-0.1)

    def test_bad_files_json_and_encoding(self):
        out_dir = self.dest / "bad_files"
        out_dir.mkdir()

        nan_file = self._write_cues("nan.json", '[{"start": 0, "end": NaN, "text": "x"}]')
        with self.assertRaises(ValueError):
            subtitles.subtitles({"input": str(nan_file)}, out_dir, Path, _forbid_render)

        broken = self._write_cues("broken.json", "[{bad")
        with self.assertRaises(ValueError):
            subtitles.subtitles({"input": str(broken)}, out_dir, Path, _forbid_render)

        bad_utf8 = self._write_cues("bad.bin", b"\xff\xfe\x00\x01")
        with self.assertRaises(ValueError):
            subtitles.subtitles({"input": str(bad_utf8)}, out_dir, Path, _forbid_render)

        with self.assertRaises(ValueError):
            subtitles.subtitles({"input": str(out_dir)}, out_dir, Path, _forbid_render)

    def test_newline_and_markup_injection_neutralized(self):
        payload = (
            "Hello\n\n99\n00:00:09.000 --> 00:00:10.000\nInjected"
            "\r\n\r\nWEBVTT\u2028NOTE bad\u2029\x85\x0b\x0c\x00\x1b"
            "<b>tag</b> & arrow ---> test"
        )
        cues = [{"start": 0.0, "end": 2.0, "text": payload}]

        vtt = subtitles.format_cues(cues, fmt="vtt")
        blocks = vtt.strip("\n").split("\n\n")
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0], "WEBVTT")
        cue_lines = blocks[1].split("\n")
        self.assertEqual(len(cue_lines), 3)
        self.assertEqual(cue_lines[0], "1")
        self.assertEqual(cue_lines[1], "00:00:00.000 --> 00:00:02.000")
        text_line = cue_lines[2]
        self.assertNotIn("-->", text_line)
        self.assertNotIn("\r", vtt)
        self.assertNotIn("\x00", vtt)
        self.assertNotIn("\x1b", vtt)
        self.assertNotIn("\u2028", vtt)
        self.assertNotIn("\u2029", vtt)
        self.assertIn("&lt;b&gt;tag&lt;/b&gt; &amp; arrow ---&gt; test", text_line)
        self.assertEqual(vtt.count("-->"), 1)

        srt = subtitles.format_cues(cues, fmt="srt")
        srt_blocks = srt.strip("\n").split("\n\n")
        self.assertEqual(len(srt_blocks), 1)
        srt_lines = srt_blocks[0].split("\n")
        self.assertEqual(len(srt_lines), 3)
        self.assertEqual(srt_lines[0], "1")
        self.assertEqual(srt_lines[1], "00:00:00,000 --> 00:00:02,000")
        self.assertNotIn("-->", srt_lines[2])
        self.assertIsNone(re.search(r"-{2,}>", srt_lines[2]))
        self.assertIn("& arrow --- > test", srt_lines[2])
        self.assertEqual(srt.count("-->"), 1)


if __name__ == "__main__":
    unittest.main()
