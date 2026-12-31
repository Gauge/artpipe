"""Fast probes on generated in-memory media, with no renderers or network."""
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import acceptance
import health
import health_media
import main


class TimeMediaProbeContractTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.temp = Path(directory.name)

    def test_generated_colour_key_counts_as_transparency(self):
        path = self.temp / "pass-01.png"
        Image.new("RGB", (3, 4), "red").save(path, transparency=(255, 0, 0))
        info = acceptance.Gates({"kind": "edit"}, {}).inspect(path)
        self.assertIn("transparent", " ".join(info.get("warnings", [])))

    def test_blank_model_pass_is_reported_even_after_pasting(self):
        output = self.temp / "retouched.png"
        Image.new("RGB", (32, 32), "blue").save(output)
        for mode, colour, word in [("RGB", "black", "black"), ("RGBA", (80, 0, 4, 0), "transparent")]:
            with self.subTest(mode=mode):
                Image.new(mode, (32, 32), colour).save(self.temp / "pass-01.png")
                info = acceptance.Gates({"kind": "repair"}, {}).inspect(output)
                self.assertIn(word, " ".join(info.get("warnings", [])))

    def test_blank_declared_graph_image_warns_on_primary_report(self):
        path = self.temp / "picture.png"
        Image.new("RGB", (8, 8)).save(path)
        report = self.temp / "graph.json"
        report.write_text("{}")
        for kind in ("comfygraph", "provider"):
            with self.subTest(kind=kind):
                gates = acceptance.Gates({"kind": kind, "save": {"picture.png": "image"}}, {})
                result = gates.inspect(report)
                gates.inspect(path, primary=False)
                self.assertIn("picture.png", " ".join(result.get("warnings", [])))

    def test_model_maps_with_the_wrong_canvas_are_flagged(self):
        source, output = self.temp / "source.png", self.temp / "map.png"
        Image.new("RGB", (64, 64), "red").save(source)
        Image.new("RGBA", (11, 7), "white").save(output)
        for kind in ("cutout", "depth"):
            with self.subTest(kind=kind):
                info = acceptance.Gates({"kind": kind}, {}, input_path=source).inspect(output)
                self.assertIn("64", " ".join(info.get("warnings", [])))

    def test_generated_image_warnings_distinguish_blank_and_wrong_size(self):
        path = self.temp / "pass-01.png"
        for kind, mode, colour, size, warning in (
            ("image", "RGB", "black", (64, 64), "black"),
            ("icon", "RGBA", (20, 30, 40, 0), (64, 64), "transparent"),
            ("pose", "RGB", "blue", (11, 7), "64"),
            ("image", "RGB", "blue", (64, 64), None),
        ):
            with self.subTest(kind=kind, colour=colour):
                Image.new(mode, size, colour).save(path)
                info = acceptance.Gates({"kind": kind, "width": 64, "height": 64}, {}).inspect(path)
                if warning:
                    self.assertIn(warning, " ".join(info.get("warnings", [])))
                else:
                    self.assertNotIn("warnings", info)

    def test_a_cut_off_sprite_is_pointed_out_and_a_full_tile_sheet_is_not(self):
        sprite, sheet = (Image.new("RGBA", (64, 32), (90, 60, 30, 0)) for _ in range(2))
        sprite.paste((90, 60, 30, 255), (20, 8, 44, 32))                       # runs out at the bottom
        sheet.paste((90, 60, 30, 255), (0, 0, 64, 16)), sheet.paste((90, 60, 30, 255), (0, 16, 48, 32))
        for name, image, told in (("sprite.png", sprite, True), ("sheet.png", sheet, False)):
            image.save(self.temp / name)
            info = acceptance.Gates({}, {}).inspect(self.temp / name)
            self.assertEqual("clipping" in " ".join(info.get("warnings", [])), told, name)

    def test_video_probe_and_decoder_preserve_the_local_stream_arguments(self):
        import subprocess

        path = self.temp / "fixture.MP4"
        prefix = ["-v", "error", "-protocol_whitelist", "file", "-threads", "2", "-f", "mov", "-i", str(path)]
        self.assertEqual(health_media.video_source(path), prefix)
        info = {"streams": [{"width": 1, "height": 1, "avg_frame_rate": "30000/1001"}],
                "format": {"duration": "1.75"}}
        with (patch.object(subprocess, "check_output", return_value=json.dumps(info)) as probe,
              patch.object(subprocess, "Popen") as decoder):
            process = decoder.return_value.__enter__.return_value
            process.stdout = BytesIO(b"".join(bytes([level]) * 3 for level in (0, 100, 200, 0, 0)))
            process.wait.return_value = 0
            process.poll.return_value = 0
            metrics = {}
            health_media.video_metrics(path, metrics, {"flicker"})
            probe.assert_called_once_with([
                "ffprobe", *prefix, "-select_streams", "v:0", "-show_entries",
                "stream=width,height,duration,avg_frame_rate:format=duration", "-of", "json",
            ], stderr=subprocess.PIPE, timeout=30)
            decoder.assert_called_once_with([
                "ffmpeg", "-nostdin", "-xerror", "-noautorotate", *prefix, "-map", "0:v:0",
                "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-threads", "2", "pipe:1",
            ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            process.wait.assert_called_once_with(timeout=30)
            process.kill.assert_not_called()
            self.assertEqual(metrics, {"seconds": 1.75, "fps": 30000 / 1001, "black_frames": 3,
                                       "frozen_frames": 1, "flicker": (300 / 510 + 200 / 510) / 3})

            process.stdout = BytesIO(bytes(3))
            process.wait.return_value = 2
            process.poll.return_value = None
            with self.assertRaisesRegex(ValueError, "video decode failed"):
                health_media.video_metrics(path, {}, {"flicker"})
            process.kill.assert_called_once()

    def test_short_and_empty_frames_fail_with_distinct_metrics_errors(self):
        for payload, expected in [(b"", "no frames"), (b"11", "short video frame")]:
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, expected):
                health_media.scan_video(BytesIO(payload), (1, 1))
        self.assertEqual(health_media.scan_video(BytesIO(bytes(6)), (1, 1)),
                         {"black_frames": 2, "frozen_frames": 1, "flicker": None})
        three = BytesIO(bytes(3) + bytes([255]) * 3 + bytes(3))
        self.assertEqual(health_media.scan_video(three, (1, 1)),
                         {"black_frames": 2, "frozen_frames": 0, "flicker": 1.})

    def test_clip_metrics_ignore_rgb_if_alpha_is_zero_and_compare_only_visible_edges(self):
        images = [Image.new("RGBA", (5, 3), (250, 20, 80, 0)) for _ in range(3)]
        for image, xy in zip(images, [(0, 1), (1, 1), (3, 1)]):
            image.putpixel(xy, (30, 60, 90, 128))
        values = {}
        health_media._clip(iter(images), values, {"palette_count"})
        self.assertEqual(values, {"frames": 3, "jitter_px": .5, "palette_count": 1,
                                  "loop_seam": (15 + 30 + 45 + 128) / (255 * 4)})

        single = {}
        health_media._clip(iter([images[0].convert("RGB")]), single, {"palette_count"})
        self.assertEqual(single, {"frames": 1, "jitter_px": None, "palette_count": 2})
        same_shape = {}
        health_media._clip(iter([images[0], images[1]]), same_shape, set())
        self.assertIn("loop_seam", same_shape)

        from unittest.mock import call
        import numpy as np

        empty = Image.new("RGBA", (5, 3))
        values = {}
        with patch.object(np, "zeros", wraps=np.zeros) as allocate:
            health_media._clip(iter([Image.new("L", (5, 3)), empty]), values, {"palette_count"})
        self.assertIn(call(2**24, dtype=bool), allocate.call_args_list)
        self.assertEqual(values, {"frames": 2, "jitter_px": None, "loop_seam": .25, "palette_count": 1})

    def test_atlas_reader_restores_rotated_trimmed_sprites_from_memory_and_disk(self):
        sheet = Image.new("RGBA", (5, 4))
        sheet.filename = str(self.temp / "sheet.png")
        sheet.putpixel((1, 2), (255, 14, 30, 128))
        sheet.putpixel((3, 1), (20, 30, 60, 255))
        Image.new("RGB", (5, 4), (11, 12, 13)).save(self.temp / "disk.png")
        pages = [{"image": "sheet.png"}, {"image": "disk.png"}]
        first = {"page": 0, "x": 1, "y": 1, "tw": 2, "th": 3, "rotated": True,
                 "trimmed": True, "ox": 2, "oy": 1, "sw": 6, "sh": 6}
        second = {"page": 1, "x": 3, "y": 2, "tw": 2, "th": 2, "rotated": False, "trimmed": False}
        import animqa

        with patch.object(animqa, "_check_budget", wraps=animqa._check_budget) as budget:
            restored, cropped, repeated = list(health_media._atlas_images(self.temp, pages, [first, second, second], sheet))
        budget.assert_called_once_with((6, 6), 1)
        self.assertEqual((restored.size, restored.mode), ((6, 6), "RGBA"))
        self.assertEqual(restored.getpixel((3, 3)), (255, 14, 30, 128))
        self.assertEqual(restored.getpixel((2, 1)), (20, 30, 60, 255))
        self.assertEqual(restored.getpixel((0, 0)), (0, 0, 0, 0))
        self.assertEqual((cropped.size, cropped.mode, cropped.getpixel((1, 1))), ((2, 2), "RGBA", (11, 12, 13, 255)))
        self.assertEqual(cropped.tobytes(), repeated.tobytes())
        for crop in (dict(second, x=4), dict(second, y=3)):
            with self.subTest(crop=crop), self.assertRaisesRegex(ValueError, "atlas rectangle exceeds page"):
                list(health_media._atlas_images(self.temp, pages, [crop], None))

    def test_animation_summaries_read_direction_frames_and_fast_frame_listing(self):
        values = {}
        health_media.animation_metrics(self.temp / "dircheck.json", {
            "directions": {"front": {"frame_count": 2}, "side": {"frame_count": 5}},
            "metrics": {"silhouette": {"max_pivot_drift_px": 1.75}},
        }, None, values, set(), None)
        self.assertEqual(values, {"frames": 7, "pivot_drift_px": 1.75})

        qa = {"directions": [
            {"frames": [{"pivot_jitter_px": None, "pivot_px": [1, 0]}, {"pivot_jitter_px": .75, "pivot_px": [4, 0]}],
             "seam": {"delta": .09}},
            {"frames": [{"pivot_jitter_px": 1.25, "pivot_px": [3, 0]}], "seam": None},
        ]}
        values = {}
        health_media.animation_metrics(self.temp / "qa.json", qa, None, values, set(), None)
        self.assertEqual(values, {"frames": 3, "jitter_px": 1.25, "pivot_drift_px": 2., "loop_seam": .09})

        import animqa

        frame_index = self.temp / "frames.json"
        source = Mock(count=2)
        source.images.return_value = iter([Image.new("RGBA", (2, 2), "red")] * 2)
        meta = {"count": 7, "anchor": [0, 0]}
        with patch.object(animqa, "read_source", return_value=source) as read_source:
            values = {}
            health_media.animation_metrics(frame_index, meta, None, values, set(), None)
            self.assertEqual(values, {"frames": 7, "pivot_drift_px": 0., "trim_ratio": 0.})
            read_source.assert_not_called()
            values = {}
            health_media.animation_metrics(frame_index, meta, None, values, {"loop_seam"}, None)
            self.assertEqual(values, {"frames": 2, "pivot_drift_px": 0., "trim_ratio": 0.,
                                      "loop_seam": 0., "jitter_px": None})
            values = {}
            health_media.animation_metrics(self.temp / "frames", {}, None, values, set(), None)
            self.assertEqual(values, {"frames": 2, "trim_ratio": 0.})
            self.assertEqual(read_source.call_count, 2)
            source.images.assert_called_once()

    def test_flipbook_and_25d_use_source_pages_and_keep_pivots_in_source_pixels(self):
        shot = self.temp / "sheet.png"
        sprite = Image.new("RGBA", (6, 3))
        sprite.putpixel((0, 0), (255, 0, 0, 128))
        sprite.putpixel((3, 0), (0, 0, 255, 255))
        sprite.save(shot)
        source = self.temp / "atlas.json"
        doc = {"frames": [
            {"frame": {"x": 0, "y": 0, "w": 3, "h": 3}, "pivot": {"x": .25, "y": .25}},
            {"frame": {"x": 3, "y": 0, "w": 3, "h": 3}, "pivot": {"x": .75, "y": .75}},
        ], "meta": {"image": "sheet.png", "size": {"w": 6, "h": 3}}}
        source.write_text(json.dumps(doc), encoding="utf-8")
        values = dict(jitter_px=None, loop_seam=None, palette_count=None)
        health_media.animation_metrics(self.temp / "flipbook.json", {"unused": True}, None, values,
                                       {"loop_seam", "palette_count"}, source)
        self.assertEqual((values["frames"], values["trim_ratio"], values["palette_count"]), (2, 0., 2))
        self.assertAlmostEqual(values["pivot_drift_px"], .75 * 2 ** .5)
        self.assertAlmostEqual(values["loop_seam"], (128 + 255 + 127) / (255 * 4))

        pixels = self.temp / "pixels.png"
        sprite.save(pixels)
        (self.temp / "motion.json").write_text(json.dumps({
            "size": [6, 3],
            "frames": [{"page": 0, "rect": [0, 0, 3, 3]}, {"page": 0, "rect": [3, 0, 3, 3]}],
        }), encoding="utf-8")
        values = {}
        health_media.animation_metrics(pixels, None, None, values, set(), None)
        self.assertEqual(values, {"frames": 2, "pivot_drift_px": 0., "trim_ratio": 0.})


class TextMediaProbeContractTests(unittest.TestCase):
    def test_detects_distinct_scripts_and_word_evidence_without_external_services(self):
        for snippet, expected in [
            ("das ist ein Buch und die Karte", "de"), ("O mapa da cidade e do parque", "pt"),
            ("かな", "ja"), ("カナ", "ja"), ("한글", "ko"), ("汉字", "zh"),
            ("Ελληνικά", "el"), ("ภาษาไทย", "th"), ("xylophone", None),
        ]:
            with self.subTest(expected=expected):
                self.assertEqual(health_media._language(snippet), expected)

    def test_text_payload_excludes_metadata_and_preserves_utterance_breaks(self):
        data = {"id": "hidden", "rows": ["header", {"start": "a", "to": "b", "text": "line",
                                                    "speaker": "unused"}, 1]}
        self.assertEqual(list(health_media._strings(data)), ["header", "line"])
        cases = [
            ("alignment.json", {"transcribed_text": "Hello you", "language_detected": "en"}, 9, "en"),
            ("bank.json", {"lines": [{"text": "das ist ein Buch"}, {"text": "die Karte"}]}, 26, "de"),
            ("captions.srt", """1
00:00:00,000 --> 00:00:02,000
The first line

2
00:00:02,000 --> 00:00:03,000
and the second
""", 29, "en"),
            ("captions.ttml", '<tt xmlns="http://www.w3.org/ns/ttml"><body><div><p>the <span>red</span> kite</p>'
                              '<p>and the string</p></div></body></tt>', 27, "en"),
        ]
        for name, payload, length, language in cases:
            with self.subTest(name=name):
                values = {"language": None}
                health_media.text_metrics(Path(name), {}, payload, values, None)
                self.assertEqual(values, {"language": language, "length": length})


class HealthTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))

    def inspect(self, path, **step):
        record = acceptance.Gates(step, {}).inspect(path)["health"]
        self.assertEqual(set(record["metrics"]), set(health.FIELDS[record["media"]]))
        self.assertGreaterEqual(record["elapsed_ms"], 0)
        json.dumps(record, allow_nan=False)
        return record["metrics"]

    def test_plan_limits(self):
        for bad in (True, {"limits": {"typo": {"max": 0}}}, {"measure": "flicker"},
                    {"limits": {"peak": {"max": True}}}, {"limits": {"peak": {"min": 1, "max": 0}}},
                    {"limits": {"peak": {"min": float("nan")}}}, {"limits": {"peak": {}}}):
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, "health"):
                main.validate({"goal": "particles", "seed": 7, "health": bad})
        main.validate({"goal": "particles", "seed": 7, "health": {"limits": {"loop_seam": {"max": 0}}}})

    def test_plan_limits_accept_each_documented_shape(self):
        for options in ({"measure": ["width", "stddev"]}, {"limits": {"peak": {"min": 0.1}}},
                        {"limits": {"peak": {"max": 0.9}}}, {"limits": {"peak": {"min": 0.1, "max": 0.9}}},
                        {"limits": {"peak": {"min": 0.5, "max": 0.5}}}, {"limits": {"peak": {"eq": 0.5}}},
                        {"limits": {"language": {"eq": "de"}}},
                        {"limits": {"texture_sizes": {"eq": [[32, 16], [64, 64]]}}},
                        {"limits": {"texture_sizes": {"eq": [[1, 16]]}}}):
            with self.subTest(options=options):
                self.assertIsNone(health.validate(options))

    def test_plan_limits_reject_malformed_eq_rules(self):
        for options, expected in [
            ({"limits": {"language": {"eq": 5}}}, "language expects eq with a str"),
            ({"limits": {"language": {"min": 1}}}, "language expects eq with a str"),
            ({"limits": {"texture_sizes": {"eq": "32x16"}}}, "texture_sizes expects eq with a list"),
            ({"limits": {"texture_sizes": {"eq": [[0, 16]]}}}, "texture_sizes"),
            ({"limits": {"texture_sizes": {"eq": [[32.0, 16]]}}}, "texture_sizes"),
            ({"limits": {"texture_sizes": {"eq": [[32]]}}}, "texture_sizes"),
            ({"limits": {"peak": {"eq": 0.5, "min": 0.5}}}, "finite ordered min/max"),
            ({"limits": {"peak": {"min": 1, "max": 2, "eq": 1.5}}}, "finite ordered min/max"),
        ]:
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, expected):
                health.validate(options)

    def test_media_declare_the_metrics_they_report(self):
        self.assertEqual(health.FIELDS, {
            "image": ("width", "height", "alpha_coverage", "halo", "edge_coverage", "clipped_rgb",
                      "uniform_ratio", "stddev"),
            "animation": ("frames", "jitter_px", "pivot_drift_px", "loop_seam", "palette_count", "trim_ratio"),
            "audio": ("peak", "true_peak_dbtp", "integrated_lufs", "clipped_samples", "silence_ratio",
                      "dc_offset", "boundary_jump", "seconds"),
            "video": ("seconds", "fps", "black_frames", "frozen_frames", "flicker"),
            "mesh": ("triangles", "open_edges", "nonmanifold_edges", "components", "scale", "uv_coverage",
                     "materials", "draw_calls", "texture_sizes", "max_texture_side"),
            "text": ("length", "language"),
            "other": (),
        })

    def test_media_type_classifies_each_primary_by_name_and_extension(self):
        for name, step, expected in [
            ("atlas.json", {}, "animation"), ("frames.json", {}, "animation"),
            ("animexport.json", {}, "animation"), ("flipbook.json", {}, "animation"),
            ("dircheck.json", {}, "animation"), ("frames", {}, "animation"),
            ("sprites.png", {"kind": "pixelanim"}, "animation"),
            ("sprites.png", {"kind": "animqa"}, "animation"),
            ("render.png", {}, "image"), ("frame.jpg", {}, "image"), ("frame.jpeg", {}, "image"),
            ("frame.webp", {}, "image"), ("frame.avif", {}, "image"), ("tile.ktx2", {}, "image"),
            ("radiance.exr", {}, "image"), ("layers.ora", {}, "image"), ("logo.svg", {}, "image"),
            ("take.wav", {}, "audio"), ("audioqa.json", {}, "audio"), ("wavcheck.json", {}, "audio"),
            ("audiopack.json", {}, "audio"), ("asset.glb", {}, "mesh"), ("glbcheck.json", {}, "mesh"),
            ("clip.mp4", {}, "video"), ("clip.webm", {}, "video"),
            ("lines.txt", {}, "text"), ("subs.vtt", {}, "text"), ("subs.srt", {}, "text"),
            ("subs.ttml", {}, "text"), ("alignment.json", {}, "text"), ("bank.json", {}, "text"),
            ("notes.md", {}, "other"),
        ]:
            with self.subTest(name=name, step=step):
                self.assertEqual(health.media_type(Path(name), step), expected)

    def test_unmeasured_audio_levels_report_not_requested(self):
        path = self.temp / "sample.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            wav.writeframes(b"\x00\x00\x00\x80")
        record = acceptance.Gates({}, {}).inspect(path)["health"]
        self.assertEqual(record["unavailable"], {"true_peak_dbtp": "not requested",
                                                 "integrated_lufs": "not requested"})

    def test_unmeasured_video_frames_report_not_requested(self):
        with patch("subprocess.check_output", return_value=json.dumps(
                {"streams": [{"duration": "1.25", "avg_frame_rate": "24000/1001"}]})):
            record = health.record(self.temp / "movie.mp4", {})
        self.assertEqual(record["unavailable"], {"black_frames": "not requested",
                                                 "frozen_frames": "not requested",
                                                 "flicker": "not requested"})

    def test_unscanned_animation_metrics_report_not_requested(self):
        record = health.record(self.temp / "frames.json", {}, analysis={"count": 2, "anchor": [0, 0]})
        self.assertEqual(record["metrics"], {"frames": 2, "jitter_px": None, "pivot_drift_px": 0.,
                                             "loop_seam": None, "palette_count": None, "trim_ratio": 0.})
        self.assertEqual(record["unavailable"], {"jitter_px": "not requested", "loop_seam": "not requested",
                                                 "palette_count": "not requested"})

    def test_openraster_records_measure_the_merged_layer(self):
        path = self.temp / "layers.ora"
        merged = BytesIO()
        Image.new("RGBA", (5, 3), (10, 20, 30, 255)).save(merged, "PNG")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("mimetype", "image/openraster")
            archive.writestr("stack.xml", '<image w="5" h="3"><stack>'
                                           '<layer src="mergedimage.png"/></stack></image>')
            archive.writestr("mergedimage.png", merged.getvalue())
        m = self.inspect(path)
        self.assertEqual((m["width"], m["height"], m["uniform_ratio"]), (5, 3, 1))

    def test_brief_keeps_each_media_headline_metrics(self):
        headline = {"image": ("width", "height", "alpha_coverage", "uniform_ratio"),
                    "animation": ("frames", "pivot_drift_px", "jitter_px", "loop_seam"),
                    "audio": ("peak", "clipped_samples", "silence_ratio", "integrated_lufs"),
                    "video": ("seconds", "fps", "black_frames", "frozen_frames", "flicker"),
                    "mesh": ("triangles", "open_edges", "nonmanifold_edges", "components"),
                    "text": ("length", "language")}
        rows, expected = [], {}
        for media, fields in headline.items():
            metrics = {field: float(index) for index, field in enumerate(fields)}
            rows.append({"id": media, "result": {"health": {"media": media, "elapsed_ms": 2.5,
                                                            "metrics": metrics}}})
            expected[media] = {"media": media, "ms": 2.5, **metrics}
        self.assertEqual(health.brief(rows), expected)

    def test_transparency_and_uniformity(self):
        path = self.temp / "image.png"
        for mode, color, coverage in (("RGBA", (42, 90, 12, 0), 0), ("RGB", (0, 0, 0), 1)):
            Image.new(mode, (5, 3), color).save(path)
            m = self.inspect(path)
            self.assertEqual((m["width"], m["height"], m["alpha_coverage"]), (5, 3, coverage))
            self.assertEqual(m["uniform_ratio"], 1)
            self.assertEqual(m["clipped_rgb"], coverage)
        im = Image.new("RGBA", (2, 1), "white")
        im.putpixel((1, 0), (0, 0, 0, 64))
        im.save(path)
        self.assertEqual(self.inspect(path)["halo"], 1)

    def test_animation(self):
        path = self.temp / "atlas.png"
        im = Image.new("RGBA", (9, 3))
        frames = []
        for i, x in enumerate([0, 2, 0]):
            im.putpixel((3*i+x, 1), (19, 3, 5, 255))
            frames.append(dict(frame=dict(x=i*3, y=0, w=3, h=3), pivot=dict(x=x/3, y=1)))
        im.save(path)
        path.with_suffix(".json").write_text(json.dumps(dict(
            frames=frames, meta=dict(image=path.name, size=dict(w=9, h=3)))))
        self.assertIsNone(self.inspect(path)["jitter_px"])
        m = self.inspect(path, health={"measure": ["palette_count"], "limits": {"jitter_px": {"max": 2}}})
        self.assertEqual((m["pivot_drift_px"], m["jitter_px"], m["palette_count"]), (2, 2, 1))
        self.assertEqual((m["loop_seam"], m["trim_ratio"]), (0, 0))

    def test_audio_and_unavailable_limit(self):
        path = self.temp / "sample.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", ""))
            wav.writeframes(b"\x00\x00\x00\x80")
        with patch("wavcheck.levels", side_effect=RuntimeError("missing")) as scan:
            m = self.inspect(path)
            scan.assert_not_called()
            self.assertEqual((m["clipped_samples"], m["dc_offset"], m["silence_ratio"], m["boundary_jump"]),
                             (1, .5, .5, 1))
            self.assertIsNone(self.inspect(path, health={"measure": ["integrated_lufs"]})["integrated_lufs"])
            with self.assertRaisesRegex(acceptance.Rejected, "health.integrated_lufs"):
                self.inspect(path, health={"limits": {"integrated_lufs": {"max": 0}}})
            self.assertEqual(scan.call_count, 2)

    def test_video(self):
        result = health_media.scan_video(BytesIO(bytes(3) + b"\xff" * 3 + bytes(6)), (1, 1))
        self.assertEqual(result, {"black_frames": 3, "frozen_frames": 1, "flicker": .75})
        with patch("subprocess.check_output", return_value=json.dumps({
                "streams": [{"duration": "1.25", "avg_frame_rate": "24000/1001"}]})):
            with patch("subprocess.Popen") as decoder:
                record = health.record(self.temp / "movie.mp4", {})
                decoder.assert_not_called()
        self.assertEqual(record["metrics"]["fps"], 24000/1001)
        self.assertEqual(record["unavailable"]["flicker"], "not requested")

    def test_text_content_and_language(self):
        path = self.temp / "notes.txt"
        path.write_text("The answer is one")
        m = self.inspect(path)
        self.assertEqual(m, {"length": 17, "language": "en"})
        path.write_text("La llave de la puerta")
        self.assertIsNone(self.inspect(path)["language"])
        path.write_text("El mapa y la llave")
        m = self.inspect(path, health={"limits": {"language": {"eq": "es"}}})
        self.assertEqual(m["language"], "es")

    def test_subtitle_payload(self):
        path = self.temp / "captions.vtt"
        path.write_text("WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\nHello {name}\n")
        cues = self.temp / "cues.json"
        cues.write_text(json.dumps([{"text": "Hello {name}"}]))
        m = acceptance.Gates({}, {}, input_path=cues).inspect(path)["health"]["metrics"]
        self.assertEqual(m["length"], 12)

    def test_other_and_failed_probe(self):
        path = self.temp / "metadata.json"
        path.write_text("{}")
        self.assertEqual(self.inspect(path), {})
        path = self.temp / "image.png"
        Image.new("RGB", (2, 1)).save(path)
        with patch("qacheck.image_metrics", side_effect=ValueError("probe failed")):
            m = self.inspect(path)
            self.assertEqual(m["width"], 2)
            self.assertIsNone(m["halo"])
            with self.assertRaisesRegex(acceptance.Rejected, "health.halo"):
                self.inspect(path, health={"limits": {"halo": {"max": 0}}})

    def test_partial_topology(self):
        report = {"geometry": {"topology": {"checked_primitives": 0}, "primitives": 1,
                  "non_triangle_primitives": 0, "draw_calls": 1, "uv_coverage": 1.0},
                  "budget": {"effective_triangles": 12}, "action_readiness": {"ready": False},
                  "images": {"items": [{"size": [32, 16]}]}, "materials": {"count": 1},
                  "bounds": {"size": [.5, 1., .5]}}
        path = self.temp / "glbcheck.json"
        path.write_text(json.dumps(report))
        m = self.inspect(path)
        self.assertEqual((m["triangles"], m["max_texture_side"], m["scale"]), (12, 32, 1))
        self.assertIsNone(m["open_edges"])
        self.assertIsNone(m["components"])
        with self.assertRaisesRegex(acceptance.Rejected, "open_edges"):
            self.inspect(path, health={"limits": {"open_edges": {"max": 0}}})
