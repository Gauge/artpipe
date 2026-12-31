"""Fast stdlib-only unit tests for tools/dev/art-dev gallery using tiny in-memory and temp fixtures."""

import argparse
import ast
from html.parser import HTMLParser
import inspect
import io
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave
import zlib


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import gallery


def _make_png(width, height, rgb=(120, 180, 220)):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    row = b"\x00" + bytes(rgb) * width
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(row * height)) + chunk(b"IEND", b"")


def _make_wav_bytes(nframes=16, sr=8000, channels=1, sampwidth=2, amplitude=0.5):
    buf = bytearray()
    for i in range(nframes):
        v = amplitude * math.sin(2 * math.pi * 440 * i / sr)
        for _ in range(channels):
            if sampwidth == 1:
                buf.append(max(0, min(255, int(round((v + 1.0) * 127.5)))))
            elif sampwidth == 2:
                buf.extend(struct.pack("<h", max(-32768, min(32767, int(round(v * 32767))))))
            elif sampwidth == 3:
                iv = max(-8388608, min(8388607, int(round(v * 8388607))))
                buf.extend(iv.to_bytes(3, "little", signed=True))
            elif sampwidth == 4:
                buf.extend(struct.pack("<i", max(-2147483648, min(2147483647, int(round(v * 2147483647))))))
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))
    return out.getvalue()


def _make_float32_wav_bytes(nframes=16, sr=8000):
    data = b"".join(struct.pack("<f", 0.4 * math.sin(2 * math.pi * 330 * i / sr)) for i in range(nframes))
    fmt = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    riff = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(riff)) + riff


def _make_glb_bytes():
    meta = b'{"asset":{"version":"2.0"}} '
    header = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(meta), len(meta), b"JSON")
    return header + meta


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


class HtmlStructureValidator(HTMLParser):
    """Verify balanced HTML tags and collect src/href resource attributes."""

    VOID = {"meta", "link", "img", "input", "br", "hr", "source"}

    def __init__(self):
        super().__init__()
        self.stack = []
        self.errors = []
        self.resource_urls = []
        self.script_srcs = []

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if tag in ("img", "audio", "video", "source", "script", "link"):
            url = attr_map.get("src") or attr_map.get("href")
            if url:
                self.resource_urls.append((tag, url))
                if tag == "script":
                    self.script_srcs.append(url)
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if not self.stack:
            self.errors.append(f"unexpected closing </{tag}>")
            return
        if self.stack[-1] != tag:
            self.errors.append(f"mismatched </{tag}>, expected </{self.stack[-1]}>")
            return
        self.stack.pop()


class GalleryInMemoryInvariantTests(unittest.TestCase):
    """Invariant tests across varied generated inputs."""

    def test_export_keeps_an_unrelated_temporary_file_beside_the_html(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            sibling = home / "review.tmp"
            sibling.write_bytes(b"another program's notes")
            result = gallery.build(home=home, out="review.html")
            self.assertTrue(Path(result["path"]).is_file())
            self.assertEqual(sibling.read_bytes(), b"another program's notes")

    def test_export_refuses_to_replace_user_files_but_refreshes_its_own_page(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            for name, contents in (("project.json", b'{"assets":[]}'),
                                   ("index.html", b"<!DOCTYPE html><title>Project notes</title>")):
                with self.subTest(name=name):
                    existing = home / name
                    existing.write_bytes(contents)
                    with self.assertRaisesRegex(ValueError, "Refusing to replace"):
                        gallery.build(home=home, out=name)
                    self.assertEqual(existing.read_bytes(), contents)
            out = home / "review.html"
            gallery.build(home=home, out=out.name)
            with out.open("a", encoding="utf-8") as stream:
                stream.write("<!-- from last build -->")
            gallery.build(home=home, out=out.name)
            self.assertNotIn("from last build", out.read_text(encoding="utf-8"))

    def test_human_review_classification_matrix(self):
        cases = [
            (False, "human", "pending", {}, False),
            (True, "", "reviewed", {}, False),
            (True, "Artpipe agent", "reviewed", {}, False),
            (True, "Codex (agent)", "reviewed", {}, False),
            (True, "Artpipe audioloop worker (agent)", "technical_review", {}, False),
            (True, "Taylor", "technical_review", {}, False),
            (True, "Taylor", "superseded", {}, False),
            (True, "Taylor", "pending", {}, False),
            (True, "awaiting human", "reviewed", {}, False),
            (True, "human", "reviewed", {}, True),
            (True, "human (owner)", "accepted", {}, True),
            (True, "Taylor", "reviewed", {}, True),
            (False, "agent", "pending", {"human_reviewed": True}, True),
            (True, "agent", "reviewed", {"reviewer_type": "human"}, True),
        ]
        for reviewed, reviewer, state, kwargs, expected in cases:
            with self.subTest(reviewed=reviewed, reviewer=reviewer, state=state, kwargs=kwargs):
                self.assertEqual(gallery.is_human_review(reviewed, reviewer, state, **kwargs), expected)

    def test_waveform_generation_across_wav_variants_in_memory(self):
        variants = [
            ("pcm8_mono", _make_wav_bytes(channels=1, sampwidth=1, sr=8000, amplitude=0.6), 1, 8000),
            ("pcm16_mono", _make_wav_bytes(channels=1, sampwidth=2, sr=16000, amplitude=0.5), 1, 16000),
            ("pcm16_stereo", _make_wav_bytes(channels=2, sampwidth=2, sr=22050, amplitude=0.8), 2, 22050),
            ("pcm24_mono", _make_wav_bytes(channels=1, sampwidth=3, sr=16000, amplitude=0.4), 1, 16000),
            ("pcm32_mono", _make_wav_bytes(channels=1, sampwidth=4, sr=8000, amplitude=0.5), 1, 8000),
            ("silence", _make_wav_bytes(channels=1, sampwidth=2, sr=8000, amplitude=0.0), 1, 8000),
            ("clipped", _make_wav_bytes(channels=1, sampwidth=2, sr=8000, amplitude=1.0), 1, 8000),
            ("float32_mono", _make_float32_wav_bytes(sr=8000), 1, 8000),
        ]
        for name, wav_bytes, exp_ch, exp_sr in variants:
            with self.subTest(variant=name):
                meta, env = gallery._read_wav_envelope_bytes(wav_bytes, bins=64)
                self.assertIsNotNone(meta)
                self.assertEqual(len(env), 64)
                self.assertEqual(meta["channels"], exp_ch)
                self.assertEqual(meta["sample_rate"], exp_sr)
                png = gallery._render_waveform_png(env, width=64, height=32, meta=meta)
                self.assertEqual(gallery._image_dimensions_bytes(png), (64, 32))
                self.assertIn(b"artpipe_wav\x00", png)

    def test_image_dimension_variants_in_memory(self):
        for w, h in [(1, 1), (16, 16), (48, 32), (1024, 768)]:
            self.assertEqual(gallery._image_dimensions_bytes(_make_png(w, h)), (w, h))
        gif_head = b"GIF89a" + struct.pack("<HH", 320, 240) + b"\x00" * 16
        self.assertEqual(gallery._image_dimensions_bytes(gif_head), (320, 240))
        webp_vp8x = b"RIFF\x20\x00\x00\x00WEBPVP8X" + b"\x00" * 8 + (639).to_bytes(3, "little") + (479).to_bytes(3, "little")
        self.assertEqual(gallery._image_dimensions_bytes(webp_vp8x), (640, 480))
        self.assertIsNone(gallery._image_dimensions_bytes(b"not an image"))

    def test_markdown_report_variants_in_memory(self):
        for h1, h2 in [("Control", "New result"), ("Before", "After"), ("Baseline", "Fixed")]:
            text = (
                "# Fix report\n\nReview on December 16, 2026.\n\n"
                f"| Case | Verdict | {h1} | {h2} | Remaining limitation |\n"
                "| --- | --- | --- | --- | --- |\n"
                "| Outpaint 100 | Fixed | [old](before/a.png) | [new](after/b.png) | Edge soft |\n"
            )
            ba, _ = gallery._parse_report_text(text, Path("/virtual/fixes/f/REPORT.md"), check_files=False)
            self.assertEqual(len(ba), 1, (h1, h2))
            self.assertEqual(ba[0]["before_image"].name, "a.png")
            self.assertEqual(ba[0]["after_image"].name, "b.png")
            self.assertEqual(ba[0]["date"], "2026-12-16")

        val_md = (
            "# Validation\n\n| Workflow | Status | Seed | Output | Review |\n"
            "| --- | --- | ---: | --- | --- |\n"
            "| [sprite](sprite/brief.json) | works with defects | 12 | [out](sprite/pass.png) | Faint rim |\n"
        )
        _, rows = gallery._parse_report_text(
            val_md,
            Path("/virtual/2026-12-15/REPORT.md"),
            provenance={"sprite": {"manifest": "output/artpipe/20261215T010203Z-abcd1234/manifest.json", "step_types": ["cutout"]}},
            check_files=False,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["run_id"], "20261215T010203Z-abcd1234")
        self.assertEqual(rows[0]["kind_hint"], "cutout")

    def test_cli_parser_and_option_validation_in_process(self):
        ap = argparse.ArgumentParser()
        sub = ap.add_subparsers(dest="command", required=True)
        gallery.add_parser(sub)
        args = ap.parse_args(["gallery", "--kind", "cutout,voice", "--kind", "sfx", "--date", "2026-12-16", "--no-worktrees", "--limit", "3"])
        self.assertEqual(gallery._parse_kinds(args.kind), ["cutout", "sfx", "voice"])
        self.assertFalse(args.worktrees)
        self.assertEqual(args.limit, 3)

        with self.assertRaises(ValueError):
            gallery.build(home=Path("/nonexistent"), limit=0)
        with self.assertRaises(ValueError):
            gallery.build(home=Path("/nonexistent"), date="2026-13-99")
        with self.assertRaises(ValueError):
            gallery._resolve_under_home(Path("/tmp/fake_home"), "../escape.html")

    def test_selection_ranking_and_date_kind_filters_in_memory(self):
        entries = [
            {"kind": "pixelize", "step_id": "new_unrev", "run_id": "20261216T100000Z-1", "state": "ok",
             "date": "2026-12-16", "timestamp": "2026-12-16T10:00:00Z", "source_type": "runtime",
             "source_label": "runtime", "reviewed": False, "human_reviewed": False},
            {"kind": "pixelize", "step_id": "old_rev", "run_id": "20261214T090000Z-2", "state": "ok",
             "date": "2026-12-14", "timestamp": "2026-12-14T09:00:00Z", "source_type": "review",
             "source_label": "review", "reviewed": True, "human_reviewed": True},
            {"kind": "pixelize", "step_id": "failed_unrev", "run_id": "20261216T120000Z-3", "state": "failed",
             "date": "2026-12-16", "timestamp": "2026-12-16T12:00:00Z", "source_type": "runtime",
             "source_label": "runtime", "reviewed": False, "human_reviewed": False},
            {"kind": "voice", "step_id": "v1", "run_id": "20261215T080000Z-4", "state": "ok",
             "date": "2026-12-15", "timestamp": "2026-12-15T08:00:00Z", "source_type": "runtime",
             "source_label": "runtime", "reviewed": False, "human_reviewed": False},
            {"kind": "music", "step_id": "m1", "run_id": "20261215T090000Z-5", "state": "ok",
             "date": "2026-12-15", "timestamp": "2026-12-15T09:00:00Z", "source_type": "worktree",
             "source_label": "feature/music", "reviewed": True, "human_reviewed": False},
            {"kind": "sfx", "step_id": "s1", "run_id": "20261214T110000Z-6", "state": "ok",
             "date": "2026-12-14", "timestamp": "2026-12-14T11:00:00Z", "source_type": "review",
             "source_label": "review", "reviewed": True, "human_reviewed": True},
        ]
        ba = [{"kind_hint": "outpaint", "date": "2026-12-16"}, {"kind_hint": "pixelize", "date": "2026-12-14"}]

        # Reviewed wins over newer unreviewed; failed unreviewed excluded; audio ear excludes human-reviewed sfx
        by_kind, cards, ear = gallery._select_cards_and_ear(entries, limit=1)
        self.assertEqual(set(by_kind), {"music", "pixelize", "sfx", "voice"})
        pix_card = next(c for c in cards if c["kind"] == "pixelize")
        self.assertEqual(pix_card["step_id"], "old_rev")
        self.assertEqual([e["step_id"] for e in ear], ["m1", "v1"])

        # Limit 2 surfaces both reviewed and newer unreviewed pixelize
        _, cards2, _ = gallery._select_cards_and_ear(entries, limit=2)
        self.assertEqual([c["step_id"] for c in cards2 if c["kind"] == "pixelize"], ["old_rev", "new_unrev"])

        # Date and kind filtering
        f_ent, f_ba = gallery._filter_items(entries, ba, kinds=["pixelize"], date="2026-12-14")
        self.assertEqual([e["step_id"] for e in f_ent], ["old_rev"])
        self.assertEqual(len(f_ba), 1)
        f_rng, f_ba2 = gallery._filter_items(entries, ba, since="2026-12-15", until="2026-12-15")
        self.assertEqual({e["kind"] for e in f_rng}, {"voice", "music"})
        self.assertEqual(f_ba2, [])

    def test_gallery_uses_stdlib_imports_only(self):
        import quality
        import quality_evidence
        import step_cache
        import review_index
        import showcase
        modules = (gallery, quality, quality_evidence, step_cache, review_index, showcase)
        tree = ast.parse("\n".join(inspect.getsource(module) for module in modules))
        allowed = sys.stdlib_module_names | {"paths", "model_records"} | {m.__name__ for m in modules}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], allowed)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".")[0], allowed)


class GalleryFixtureLayoutTests(unittest.TestCase):
    """End-to-end tests over a compact temporary fixture tree covering all layouts."""

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory(prefix="artpipe-gallery-test-")
        cls.home = Path(cls._td.name)
        cls._populate(cls.home)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    @staticmethod
    def _populate(home):
        png16 = _make_png(16, 16, (200, 120, 60))
        png32 = _make_png(32, 16, (255, 80, 80))
        wav16 = _make_wav_bytes(nframes=16)
        glb = _make_glb_bytes()

        # 1. Runtime multi-step manifest: pixelize (with checks+license), flipbook, unreviewed voice, missing media
        rt_run = "20261215T100000Z-aaaa1111"
        rt_dir = home / "output/artpipe" / rt_run
        for sub in ("crate", "anim", "voice", "ghost"):
            (rt_dir / sub).mkdir(parents=True)
        (rt_dir / "crate/pixel.png").write_bytes(png16)
        (rt_dir / "anim/atlas.png").write_bytes(png32)
        _write_json(rt_dir / "anim/flipbook.json", {
            "schema": "artpipe.flipbook.v1",
            "image": "atlas.png",
            "atlas_size": [32, 16],
            "frame_size": [16, 16],
            "uvs": [[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 1.0, 1.0]],
            "timeline": {"fps": 8, "durations_ms": [100, 150]},
            "loop": True,
        })
        (rt_dir / "voice/voice.wav").write_bytes(wav16)
        _write_json(rt_dir / "manifest.json", {
            "id": rt_run,
            "state": "ok",
            "manifest": f"output/artpipe/{rt_run}/manifest.json",
            "job": {"steps": [
                {"id": "crate", "kind": "pixelize", "seed": 17},
                {"id": "anim", "kind": "flipbook", "seed": 5},
                {"id": "voice", "kind": "voice", "seed": 42},
                {"id": "ghost", "kind": "prop", "seed": 1},
            ]},
            "steps": [
                {
                    "id": "crate",
                    "state": "ok",
                    "result": {"path": f"output/artpipe/{rt_run}/crate/pixel.png"},
                    "files": {"pixel.png": "a"},
                    "checks": [
                        {"name": "nonempty", "op": "==", "actual": True, "threshold": True, "ok": True},
                        {"name": "coverage", "op": ">=", "actual": 0.15, "threshold": 0.2, "ok": False},
                    ],
                    "provenance": {"kind": "pixelize", "seed": 17, "models": [{"id": "cutout/birefnet.safetensors", "license": "mit"}]},
                },
                {"id": "anim", "state": "ok", "result": {"path": f"output/artpipe/{rt_run}/anim/flipbook.json"}, "files": {"flipbook.json": "b", "atlas.png": "c"}},
                {"id": "voice", "state": "ok", "result": {"path": f"output/artpipe/{rt_run}/voice/voice.wav"}, "files": {"voice.wav": "d"}},
                {"id": "ghost", "state": "ok", "result": {"path": f"output/artpipe/{rt_run}/ghost/missing.png"}},
            ],
        })

        # 2. Standalone review bundle: older reviewed pixelize (wins over unreviewed) + human-reviewed sfx
        rev_dir = home / "output/review/20261214T090000Z-bbbb2222"
        for sub in ("crate_rev", "click"):
            (rev_dir / sub).mkdir(parents=True)
        (rev_dir / "crate_rev/pixel.png").write_bytes(png16)
        (rev_dir / "click/sfx.wav").write_bytes(wav16)
        _write_json(rev_dir / "review.json", {
            "state": "reviewed",
            "manifest": "output/artpipe/20261214T090000Z-bbbb2222/manifest.json",
            "assets": [
                {"id": "crate_rev", "kind": "pixelize", "seed": 11, "reviewed": True, "reviewer": "human (owner)", "rights": "Cleared", "files": {"pixel.png": "1"}},
                {"id": "click", "kind": "sfx", "seed": 2, "reviewed": True, "reviewer": "Taylor", "files": {"sfx.wav": "2"}},
            ],
        })

        # 3. Archived worktree evidence under output/worktrees/diorama/
        ar_run = "20261216T094000Z-ffff8888"
        ar_dir = home / "output/worktrees/diorama/artpipe" / ar_run
        (ar_dir / "cards").mkdir(parents=True)
        (ar_dir / "cards/scene.glb").write_bytes(glb)
        (ar_dir / "cards/preview.png").write_bytes(png32)
        _write_json(ar_dir / "manifest.json", {
            "id": ar_run,
            "state": "ok",
            "manifest": f"output/artpipe/{ar_run}/manifest.json",
            "job": {"steps": [{"id": "cards", "kind": "diorama", "seed": 9}]},
            "steps": [{"id": "cards", "state": "ok", "result": {"path": f"output/artpipe/{ar_run}/cards/scene.glb"}, "files": {"scene.glb": "s", "preview.png": "p"}}],
        })

        # 4. Live worktree under .worktrees/<project>/video/ with branch HEAD
        wt_dir = home / ".worktrees" / home.name / "video"
        git_meta = home / ".git/worktrees/video"
        git_meta.mkdir(parents=True)
        (git_meta / "HEAD").write_text("ref: refs/heads/feature/video\n", encoding="utf-8")
        vid_run = "20261216T095000Z-99990000"
        (wt_dir / "output/artpipe" / vid_run / "clip").mkdir(parents=True)
        (wt_dir / ".git").write_text(f"gitdir: {git_meta}\n", encoding="utf-8")
        (wt_dir / "output/artpipe" / vid_run / "clip/video.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
        _write_json(wt_dir / "output/artpipe" / vid_run / "manifest.json", {
            "id": vid_run,
            "state": "ok",
            "manifest": f"output/artpipe/{vid_run}/manifest.json",
            "job": {"steps": [{"id": "clip", "kind": "video", "seed": 31}]},
            "steps": [{"id": "clip", "state": "ok", "result": {"path": f"output/artpipe/{vid_run}/clip/video.mp4"}, "files": {"video.mp4": "v"}}],
        })

        # 5. Validation fix report with before/after images
        fix_dir = home / "output/validation/fixes/sample"
        fix_dir.mkdir(parents=True)
        (fix_dir / "before.png").write_bytes(png16)
        (fix_dir / "after.png").write_bytes(png16)
        (fix_dir / "REPORT.md").write_text(
            "# Fix\n\nDecember 16, 2026.\n\n"
            "| Finding | Verdict | Control | New result | Remaining limitation |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| Outpaint 121517 | Fixed | [old](before.png) | [new](after.png) | Soft edge |\n",
            encoding="utf-8",
        )

    def test_full_build_html_self_containment_and_missing_media(self):
        src_png = self.home / "output/review/20261214T090000Z-bbbb2222/crate_rev/pixel.png"
        mtime_before = src_png.stat().st_mtime_ns

        res = gallery.build(code_root=self.home, home=self.home)
        self.assertTrue(res["ok"])
        self.assertEqual(res["gallery"], "output/gallery/index.html")
        # Capabilities: diorama, flipbook, pixelize, prop, sfx, video, voice -> 7
        self.assertEqual(res["counts"]["capabilities"], 7)
        self.assertEqual(res["counts"]["cards"], 7)
        # Unreviewed voice needs a human ear; human-reviewed sfx does not
        self.assertEqual(res["counts"]["needs_human_ear"], 1)
        self.assertEqual(res["counts"]["before_after"], 1)
        self.assertEqual(res["counts"]["missing_media"], 1)
        self.assertTrue(res["missing_media"][0].endswith("missing.png"))
        self.assertEqual(res["counts"]["thumbs_generated"], 2)
        self.assertEqual(src_png.stat().st_mtime_ns, mtime_before)

        html_text = Path(res["path"]).read_text(encoding="utf-8")
        # Older reviewed pixelize wins over newer unreviewed run
        self.assertIn("crate_rev", html_text)
        self.assertIn("human (owner)", html_text)
        self.assertIn("feature/video", html_text)
        self.assertIn("archived:diorama", html_text)
        self.assertIn("<video ", html_text)
        self.assertIn("<audio ", html_text)
        self.assertIn("pixelated", html_text)
        self.assertIn("Outpaint 121517", html_text)

        parser = HtmlStructureValidator()
        parser.feed(html_text)
        self.assertEqual(parser.errors, [])
        self.assertEqual(parser.stack, [])
        self.assertEqual(parser.script_srcs, [])
        for tag, url in parser.resource_urls:
            self.assertFalse(url.startswith(("http://", "https://", "//")), f"external resource on <{tag}>: {url}")

        # Verify waveform thumbnail cache hit without modifying source WAV
        cache_stats = {"thumbs_generated": 0, "thumbs_cached": 0}
        wav_path = self.home / "output/artpipe/20261215T100000Z-aaaa1111/voice/voice.wav"
        tp, meta = gallery._get_or_make_waveform(wav_path, self.home / "output/gallery/thumbs", cache_stats)
        self.assertIsNotNone(tp)
        self.assertEqual(meta["sample_rate"], 8000)
        self.assertEqual(cache_stats, {"thumbs_generated": 0, "thumbs_cached": 1})

        # Verify --no-worktrees excludes the live worktree manifest (3 with worktrees -> 2 without)
        self.assertEqual(res["counts"]["sources_scanned"]["manifests"], 3)
        manifests_nowt = list(gallery._scan_manifest_dirs(self.home, include_worktrees=False))
        self.assertEqual(len(manifests_nowt), 2)


class GalleryMediaContractTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.step = self.home / "run" / "step"
        self.step.mkdir(parents=True)

    def png(self, leaf, dimensions=(32, 16)):
        path = self.step / leaf
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_make_png(*dimensions))
        return path

    def test_gallery_header_boundaries_and_waveform_pixels(self):
        webp = b"RIFF" + bytes(4) + b"WEBPVP8L" + bytes(4) + b"\x2f" + (63 | 31 << 14).to_bytes(4, "little")
        self.assertEqual(gallery._image_dimensions_bytes(webp + bytes(5)), (64, 32))
        for marker in (0xC0, 0xC3):
            jpeg = b"\xff\xd8" + bytes(10) + b"\xff\xd7\xff" + bytes([marker]) + struct.pack(">HBHH", 7, 8, 17, 19) + b"\x00"
            self.assertEqual(len(jpeg), 24)
            self.assertEqual(gallery._image_dimensions_bytes(jpeg), (19, 17))
        self.assertIsNone(gallery._image_dimensions_bytes(b"\xff\xd8" + b"\xff" * 22))
        rgb = [(12, 80, 110), (30, 2, 245)]
        self.assertEqual(gallery._encode_png_rgb(1, 2, [bytes(row) for row in rgb]),
                         b"\x89PNG\r\n\x1a\n" + self._png_rgb_chunks(1, rgb))
        png = gallery._render_waveform_png([(1, 0), (0.5, 0)], width=2, height=16)
        length = struct.unpack_from(">I", png, 33)[0]
        self.assertEqual(png[37:41], b"IDAT")
        pixels = zlib.decompress(png[41:41 + length])
        self.assertEqual(pixels[7 * 7 + 1:7 * 7 + 7], bytes((232, 93, 93, 56, 152, 184)))

    @staticmethod
    def _png_rgb_chunks(width, rows):
        chunks = [
            (b"IHDR", struct.pack(">IIBBBBB", width, len(rows), 8, 2, 0, 0, 0)),
            (b"IDAT", zlib.compress(b"".join(b"\x00" + bytes(row) for row in rows))),
            (b"IEND", b""),
        ]
        return b"".join(struct.pack(">I", len(data)) + tag + data
                        + struct.pack(">I", zlib.crc32(tag + data)) for tag, data in chunks)

    def test_gallery_waveform_reports_exact_retained_samples(self):
        for bits, samples, payload in (
            (16, [0.25, 0.75, 0.125], struct.pack("<3h", 8192, -24576, 4096)),
            (24, [0.25, 0.75, 0.125], b"".join(v.to_bytes(3, "little", signed=True)
                                             for v in (2**21, -3 * 2**21, 2**20))),
        ):
            with self.subTest(bits=bits):
                stream = io.BytesIO()
                with wave.open(stream, "wb") as w:
                    w.setparams((1, bits // 8, 8000, 0, "NONE", ""))
                    w.writeframes(payload)
                meta, env = gallery._read_wav_envelope_bytes(stream.getvalue(), bins=1)
                self.assertEqual(meta, {"sample_width": bits // 8, "channels": 1,
                                        "sample_rate": 8000, "duration_s": 0.0})
                self.assertEqual(env, [(0.75, math.sqrt(sum(s*s for s in samples) / 3))])
        fmt = struct.pack("<HHIIHH", 3, 1, 8000, 32000, 4, 32)
        data = struct.pack("<4f", float("nan"), -0.5, float("inf"), 2.0)
        riff = (b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
                + b"data" + struct.pack("<I", len(data)) + data)
        _, envelope = gallery._read_wav_envelope_bytes(b"RIFF" + struct.pack("<I", len(riff)) + riff, bins=1)
        self.assertEqual(envelope, [(1, math.sqrt(1.25 / 4))])

    def test_gallery_recovers_worktree_media_and_finds_review_layouts(self):
        self.png("../peer/sub/preview.png")
        self.assertEqual(gallery._safe_resolve_step_file(
            self.step, "output/artpipe/run/peer/sub/preview.png", self.home / "missing", self.home),
            self.step.parent / "peer/sub/preview.png")
        archived = self.home / "output/worktrees/archive/output/review/rev"
        live_root = self.home / ".worktrees" / self.home.name / "branch"
        live = live_root / "output/review/rev"
        (live_root / "git-data").mkdir(parents=True)
        (live_root / ".git").write_text("gitdir: git-data\n")
        (live_root / "git-data/HEAD").write_text("12345678901\n")
        for path in (archived, live):
            path.mkdir(parents=True)
        self.assertEqual(list(gallery._scan_review_files(self.home, True)), [
            ("archived_worktree", "archived:archive", self.home / "output/worktrees/archive", archived / "review.json"),
            ("worktree", "branch (1234567)", live_root, live / "review.json"),
        ])

    def test_gallery_licenses_prefer_provenance_and_match_exact_model_file(self):
        provenance = {"provenance": {"models": [
            {"id": "models/item.bin", "license": "MIT", "source": "example registry", "commercial_use": "allowed"},
            {"id": "models/item.bin", "license": "MIT"},
        ]}}
        expected = {"id": "models/item.bin", "license": "MIT", "source": "example registry",
                    "commercial_use": "allowed"}
        self.assertEqual(gallery._extract_model_licenses(provenance, {}, {}, {}), [expected])
        manifest = {"models": {"other": {"files": {"local": "models/item.bin"}, "license": "fallback"}}}
        self.assertEqual(gallery._extract_model_licenses({}, manifest, {"item.bin": expected}, {}), [expected])
        self.assertNotIn("commercial: unknown", gallery._render_licenses({"licenses": [{"id": "file",
                                                                                      "commercial_use": "unknown"}]}))

    def test_gallery_report_omits_short_rows_and_reads_validation_provenance(self):
        path = self.step / "REPORT.md"
        path.write_text(
            "# Example\n"
            "| Finding | Before | After | Verdict | Notes |\n|---|---|---|---|---|\n"
            "| short |\n"
            "| Turntable 17 | [before](old.png) | unavailable |\n"
            "| Custom 25 | [before](old.png) | [after](new.png) | Fixed | Keep texture |\n\n"
            "| Workflow | Status | Output | Review | Seed |\n|---|---|---|---|---|\n"
            "| short |\n"
            "| [Effects](custom/notes.md) | Reviewed | [visual](preview.png) | [audio](spectrogram.png) | 23 |\n")
        self.png("preview.png")
        self.png("spectrogram.png")
        _write_json(self.step / "provenance.json", {"custom": {"manifest": "output/artpipe/run/manifest.json",
                                                             "step_types": ["compose", "music"]}})
        comparisons, rows = gallery._parse_report(path, self.home)
        self.assertEqual([(r["kind_hint"], r["seed"], r["verdict"], r["notes"]) for r in comparisons],
                         [("flipbook", 17, "", ""), ("custom", 25, "Fixed", "Keep texture")])
        row, = rows
        self.assertEqual((row["kind_hint"], row["step_types"], row["run_id"], row["seed"], row["review_text"]),
                         ("music", ["compose", "music"], "run", 23, "audio"))
        self.assertEqual(row["preview_images"], [self.step / "preview.png"])
        self.assertEqual(row["spectrograms"], [self.step / "spectrogram.png"])
        bad = "| Name | Value |\n| ---x | : |\n| ignored | value |"
        self.assertEqual(gallery._parse_md_tables(bad), [])

    def test_gallery_animation_metadata_durations_and_sheet_bounds(self):
        atlas = self.png("atlas.png")
        meta = self.step / "atlas.json"
        _write_json(meta, {"frames": [{"frame": {"w": 5, "h": 8}, "sourceSize": {"w": 7, "h": 12}},
                                      {"frame": {"x": 5, "w": 4, "h": 5}},
                                      {"frame": {"w": 4, "h": 0}}]})
        anim = gallery._build_atlas_anim(meta, atlas)
        self.assertEqual((anim["sheet_w"], anim["sheet_h"], anim["frame_w"], anim["frame_h"]), (32, 16, 7, 12))
        self.assertEqual([f["h"] for f in anim["frames"]], [8, 5])
        _write_json(meta, {"frames": []})
        self.assertIsNone(gallery._build_atlas_anim(meta, atlas))
        self.assertIsNone(gallery._build_atlas_anim(meta, self.step / "missing.png"))

        flipbook = self.step / "flipbook.json"
        _write_json(flipbook, [])
        self.assertIsNone(gallery._build_flipbook_anim(flipbook, self.step, {}, self.home, self.home))
        nested = self.png("source/atlas.png")
        atlas.unlink()
        step = {"inputs": {"atlas": {"path": str(nested)}}}
        _write_json(flipbook, {"image": "atlas.png", "uvs": [[0.0, 0.0, 0.5, 1.0], [0, 0], "bad"]})
        spec = gallery._detect_animation({"flipbook.json": flipbook}, self.step,
                                         {"raw_step": step, "run_root": self.home, "home": self.home})
        self.assertEqual(spec["atlas_path"], nested)
        self.assertEqual(spec["frames"], [{"x": 0, "y": 0, "w": 16, "h": 16, "ms": 83,
                                           "ox": 0, "oy": 0, "rot": False}])
        self.assertIn("Full sprite sheet", gallery._render_anim_block(spec, self.home))

        first = self.png("frames/a.png")
        second = self.png("frames/b.png")
        settings = self.step / "frames.json"
        _write_json(settings, {"durations_ms": [17, 99], "loop": False})
        sequence = gallery._build_frames_anim([first, second], settings, default_fps=0)
        self.assertEqual(sequence["durations_ms"], [17, 99])
        self.assertFalse(sequence["loop"])
        html = gallery._render_anim_block(sequence, self.home)
        self.assertIn('"mode":"frames"', html)
        self.assertIn('"durations_ms":[17,99]', html)
        self.assertNotIn("Full sprite sheet", html)

    def test_gallery_25d_skips_unavailable_frames_without_losing_display_order(self):
        atlas = self.png("atlas.png")
        meta = self.step / "25d.json"
        frames = [{"page": 0, "rect": [0, 0, 5, 8], "source_size": [7, 12]},
                  {"page": 1, "rect": [0, 0, 3, 3]},
                  {"page": 0, "rect": [5, 0, 4, 5], "offset": [2, 3], "rotated": True}]
        keys = [{"frame": i, "duration_ms": t} for i, t in ((0, 12), (3, 50), (1, 100), (2, 31))]
        doc = {"schema": "artpipe.25d.v1", "pages": [{"image": atlas.name}], "frames": frames,
               "clips": [{"keys": keys, "loop": False}]}
        _write_json(meta, doc)
        anim = gallery._build_25d_anim(meta)
        self.assertEqual((anim["fps"], anim["frame_w"], anim["frame_h"], anim["loop"]), (42.55, 7, 12, False))
        self.assertEqual(anim["frames"], [
            {"x": 0, "y": 0, "w": 5, "h": 8, "ms": 16, "ox": 0, "oy": 0, "rot": False},
            {"x": 5, "y": 0, "w": 4, "h": 5, "ms": 31, "ox": 2, "oy": 3, "rot": True},
        ])
        _write_json(meta, dict(doc, clips=[{"keys": [keys[2], keys[0]]}]))
        self.assertIsNone(gallery._build_25d_anim(meta))

    def test_gallery_25d_unavailable_first_clip_key_cannot_abort_the_gallery(self):
        self.png("atlas.png")
        meta = self.step / "25d.json"
        _write_json(meta, {"schema": "artpipe.25d.v1", "pages": [{"image": "atlas.png"}],
                           "frames": [{"rect": [0, 0, 5, 5]}],
                           "clips": [{"keys": [{"frame": 1}, {"frame": 0}]}]})
        self.assertIsNone(gallery._build_25d_anim(meta))

    def test_gallery_media_prefers_main_rasters_and_keeps_audio_and_mesh_details(self):
        pictures = {leaf: self.png(leaf, (128, 128))
                    for leaf in ("albedo.png", "z.png", "a.png", "slices/a.png", "frames/a.png")}
        self.assertEqual(gallery._rank_step_images(pictures["z.png"], pictures, [pictures["a.png"]]),
                         [pictures[key] for key in ("z.png", "albedo.png", "a.png")])
        args = ([], {}, self.home / "thumbs", {"generated": 0, "reused": 0}, [])
        entry = {"kind": "render", "step_dir": self.step, "primary_path": pictures["z.png"]}
        image_step = self.home / "image"
        image_step.mkdir()
        only_image = image_step / "preview.png"
        only_image.write_bytes(_make_png(128, 128))
        media = gallery._extract_step_media(dict(entry, step_dir=image_step, primary_path=only_image), *args)
        self.assertIs(media["pixel_art"], True)

        audio = self.step / "external"
        audio.mkdir()
        audio_primary = audio / "master.opus"
        audio_primary.touch()
        spectra = [self.png(f"spectro{i}.png") for i in (0, 1, 2)]
        cues = self.step / "cues.json"
        _write_json(cues, [{"text": "x" * 241}])
        media = gallery._extract_step_media(dict(entry, primary_path=self.step / "missing.opus",
                                                result={"path": str(audio_primary)},
                                                validation_spectrograms=spectra[:1]),
                                            *args[:4], [])
        self.assertEqual(media["tracks"][0]["path"], audio_primary)
        self.assertEqual(media["spectrograms"], spectra[:2])
        self.assertEqual(media["cues_text"], "x" * 240)
        self.assertIn("Spectrogram:", gallery._render_audio_block(media, self.home))

        data = self.step / "data.json"
        _write_json(data, {"scalar": 12, "series": [1, 2], "nested": {"x": 5}})
        self.assertEqual(json.loads(gallery._read_data_summary(data, {})), {"scalar": 12, "series": [1, 2]})
        mesh = self.step / "mesh.json"
        _write_json(mesh, {"topology": {"open_edges": 2, "triangles": 9}})
        self.assertEqual(gallery._read_mesh_meta({"mesh.json": mesh}, {"triangles": 18, "bytes": 400}),
                         {"triangles": 9, "open_edges": 2, "bytes": 400})

    def test_gallery_cli_and_html_expose_filters_and_feedback(self):
        parser = argparse.ArgumentParser()
        gallery.add_parser(parser.add_subparsers(required=True))
        args = parser.parse_args(["gallery", "--since", "2026-12-19", "--until", "2026-12-20",
                                  "--kind", "mesh", "--no-worktrees", "--limit", "3"])
        result = gallery.command(self.home, self.home, args)
        self.assertIs(result["ok"], True)
        rendered = Path(result["path"]).read_text()
        for text in ("since=2026-12-19", "until=2026-12-20", "kinds=mesh", "worktrees=off", "limit=3"):
            self.assertIn(text, rendered)
        self.assertIn("with --serve, also show new media", parser._subparsers._group_actions[0].choices["gallery"].format_help())
        self.assertFalse(gallery.is_human_review(True, "Auto", "accepted"))
        self.assertIn("badge-warn", gallery._review_badge(
            {"human_reviewed": False, "validation_status": "minor defect", "reviewed": True}))
        self.assertEqual(gallery._json_for_script({"label": "</script>", "extra": 2}),
                         '{"label":"<\\/script>","extra":2}')
        self.assertIn("badge-warn", gallery._render_before_after([{
            "report_path": self.step / "REPORT.md", "title": "Test", "report_title": "Example",
            "date": "2026-12-19", "verdict": "partially fixed",
        }], self.home))

    def test_gallery_additional_format_and_report_limits(self):
        self.assertEqual(gallery._infer_kind_from_text("Motion"), "flipbook")
        _, no_pcm = gallery._read_wav_envelope_bytes(_make_wav_bytes(nframes=0), bins=5)
        self.assertIsNone(no_pcm)
        meta, one = gallery._read_wav_envelope_bytes(_make_wav_bytes(nframes=1), bins=1)
        self.assertEqual((meta["sample_rate"], one), (8000, [(0, 0)]))
        stream = io.BytesIO()
        with wave.open(stream, "wb") as w:
            w.setparams((1, 2, 8000, 0, "NONE", ""))
            w.writeframes(struct.pack("<4h", 0, 0, 16384, 16384))
        _, env = gallery._read_wav_envelope_bytes(stream.getvalue(), bins=2)
        self.assertEqual(env, [(0, 0), (0.5, 0.5)])
        self.assertEqual(gallery._parse_report_text(
            "| Finding | Before | After |\n|---|---|---|\n| incomplete | before |\n\n"
            "| Workflow | Output |\n|---|---|\n| mesh | [a](a.png) |",
            self.step / "REPORT.md", check_files=False), ([], []))
        cues = self.step / "cues.json"
        _write_json(cues, {"cues": [{"text": "x" * 200}, {"text": "y" * 100}]})
        self.assertEqual(gallery._read_audio_cues({"cues.json": cues}), "x" * 200 + " / " + "y" * 37)
        rendered = gallery._render_anim_block(
            {"mode": "atlas", "atlas_path": self.step / "atlas.png", "sheet_w": 600, "sheet_h": 400,
             "frame_w": 300, "frame_h": 400, "frames": [], "loop": True, "fps": 3},
            self.home, pixel_default=True)
        self.assertIn("pixelated", rendered)
        self.assertIn('"mode":"atlas"', rendered)
        self.assertEqual(gallery._e('A "quoted" model'), "A &quot;quoted&quot; model")
        bounds = gallery._render_checks({"warnings": ["Check alignment"]})
        self.assertIn("1 warn", bounds)
        self.assertIn("Check alignment", bounds)
        self.assertIn("file: unknown", gallery._render_licenses({"licenses": [{"id": "file"}]}))
        self.assertIn('"missing":null', gallery._json_for_script({"missing": None}))

    def test_gallery_scans_sorted_artifacts_and_cross_run_mesh_previews(self):
        step = self.step
        first = self.png("previews/a.png")
        second = self.png("previews/b.png")
        self.png("slices/unlisted.png")
        self.assertEqual(gallery._find_step_files(step, {}, None), {"previews/a.png": first, "previews/b.png": second})
        glb = step / "scene.glb"
        glb.write_bytes(_make_glb_bytes())
        entry = {"step_id": "mesh", "step_dir": step, "result": {"sha256": "mesh-token"}}
        preview = gallery._find_glb_preview(entry, {"previews/a.png": first, "previews/b.png": second}, [], {}, glb)
        self.assertEqual((preview["kind"], preview["source"], preview["anim"]["frame_paths"]),
                         ("animation", "step", [first, second]))
        html = gallery._render_media({"type": "glb", "glb_path": glb, "preview": preview}, self.home, "mesh")
        self.assertIn("Turntable (step)", html)
        self.assertIn('"mode":"frames"', html)
        local = self.png("preview.png")
        image = gallery._find_glb_preview(entry, {"preview.png": local, "over.png": first}, [], {}, glb)
        self.assertEqual(image, {"kind": "image", "src_path": local, "dims": (32, 16), "source": "step"})
        other_step = self.home / "other"
        other_step.mkdir()
        other_image = other_step / "preview.png"
        other_image.write_bytes(_make_png(48, 24))
        other = {"step_dir": other_step, "run_id": "other-id"}
        output = gallery._find_glb_preview(entry, {}, [], {"mesh-token": other}, glb)
        self.assertEqual(output, {"kind": "image", "src_path": other_image, "dims": (48, 24), "source": "run:other-id"})
        self.assertEqual(gallery._rank_step_images(None, {"slices/unlisted.png": step / "slices/unlisted.png"}, []), [])
        # A cross-run preview can be recorded without a parent scan if its path is nested.
        deeper = other_step / "nested"
        deeper.mkdir()
        other_image.rename(deeper / "preview.png")
        sibling = {"step_id": "preview", "kind": "atlas", "state": "ok", "step_dir": step}
        preview = gallery._find_glb_preview(entry, {}, [sibling], {}, glb)
        self.assertEqual((preview["kind"], preview["source"]), ("animation", "sibling:preview"))
        sibling["step_dir"] = other_step
        (other_step / "preview.png").write_bytes(_make_png(48, 24))
        (other_step / "z.png").write_bytes(_make_png(16, 16))
        preview = gallery._find_glb_preview(entry, {}, [sibling], {}, glb)
        self.assertEqual(preview, {"kind": "image", "src_path": other_step / "preview.png",
                                   "dims": (48, 24), "source": "sibling:preview"})
        (other_step / "preview.png").unlink()
        (other_step / "z.png").unlink()
        other["files"] = {"nested/preview.png": "fixture"}
        output = gallery._find_glb_preview(entry, {}, [], {"mesh-token": other}, glb)
        self.assertEqual(output, {"kind": "image", "src_path": deeper / "preview.png",
                                  "dims": (48, 24), "source": "run:other-id"})

    def test_gallery_merges_reviews_and_attaches_validation_files_to_the_recorded_run(self):
        run_id = "20261219T010203Z-abc"
        manifest = self.home / "output/artpipe" / run_id / "manifest.json"
        raw = [{"id": "lead", "state": "ok", "result": {}},
               {"id": "voice", "state": "ok", "result": {}},
               {"id": "volume", "state": "ok", "inputs": {"mesh": {"path": "asset.glb", "sha256": "token"}}}]
        _write_json(manifest, {"id": run_id,
                              "job": {"steps": [{"id": "lead", "kind": "image"}, {"id": "voice", "kind": "voice"},
                                                {"id": "volume", "kind": "voxstack"}]},
                              "steps": raw})
        def review(name, state, entries):
            path = self.home / "output/review" / name / "review.json"
            _write_json(path, {"state": state, "manifest": f"output/artpipe/{run_id}",
                               "assets": entries})
            return path

        check = {"name": "duration", "ok": True}
        first = review("a-initial", "pending", [
            {"id": "lead", "reviewer": "Taylor", "human_reviewed": True, "reviewed": True,
             "checks": [check]}, {"id": "voice"},
        ])
        review("aa-pending", "pending", [{"id": "voice", "reviewer": "pending note"}])
        later = review("b-review", "reviewed", [{"id": "lead", "reviewer": "Morgan", "human_reviewed": True}])
        review("c-superseded", "superseded", [{"id": "volume", "reviewer": "Taylor", "reviewed": True}])
        report = self.home / "output/validation/fixes/example/REPORT.md"
        report.parent.mkdir(parents=True)
        report.write_text(
            "| Workflow | Status | Output | Review |\n|---|---|---|---|\n"
            "| [voice](voice/details.md) | Confirmed | [audio](voice.wav) | [spectro](spectrogram.png) |\n"
            "| [old](old/details.md) | Broken | [audio](orphan.wav) | [notes](notes.txt) |\n")
        (report.parent / "spectrogram.png").write_bytes(_make_png(16, 16))
        _write_json(report.parent / "provenance.json", {
            "voice": {"manifest": f"output/artpipe/{run_id}/manifest.json", "step_types": ["voice"]},
            "old": {"manifest": "output/artpipe/older/manifest.json", "step_types": ["music"]},
        })
        entries, _, previews, counts = gallery.collect(home=self.home, code_root=self.home)
        self.assertEqual(counts, {"manifests": 1, "reviews": 4, "reports": 1})
        by_step = {e["step_id"]: e for e in entries}
        self.assertEqual(by_step["lead"]["checks"], [check])
        self.assertEqual((by_step["lead"]["reviewer"], by_step["lead"]["review_path"]), ("Morgan", later))
        self.assertEqual(by_step["voice"]["review_path"], first)
        self.assertEqual(by_step["voice"]["validation_spectrograms"], [report.parent / "spectrogram.png"])
        self.assertEqual((by_step["voice"]["reviewer"], by_step["voice"]["review_state"]),
                         ("validation agent", "Confirmed"))
        self.assertFalse(by_step["volume"]["reviewed"])
        self.assertEqual(previews["token"]["step_id"], "volume")
        self.assertEqual(by_step["lead"]["manifest_path"], manifest)
        orphan = by_step["old"]
        self.assertIsNone(orphan["manifest_path"])
        self.assertEqual((orphan["run_id"], orphan["state"], orphan["review_state"], orphan["reviewed"],
                          orphan["validation_status"]), ("older", "failed", "Broken", True, "Broken"))
        self.assertTrue(gallery._is_audio_entry({"kind": "prop", "primary_path": report.parent / "audio.wav"}))
        filtered, _, _, _ = gallery.collect(home=self.home, code_root=self.home, kinds=["audio"])
        self.assertEqual({entry["step_id"] for entry in filtered}, {"old"})

    def test_gallery_offline_showcase_renders_image_model_and_limitation_labels(self):
        from unittest.mock import patch

        image = self.png("sample.png")
        model = self.step / "sample.glb"
        model.write_bytes(_make_glb_bytes())
        refs = [{"path": image.relative_to(self.home).as_posix(), "type": "image", "label": "Small image"},
                {"path": model.relative_to(self.home).as_posix(), "type": "model", "label": "Small mesh"}]
        card = {"title": "Example", "style": "Illustration", "inputs": refs, "outputs": [],
                "caption": "Caption", "context": "Context"}
        rows = [dict(card, title="Limited", result="limitation"), dict(card, result="success")]
        meta = {"title": "Mesh examples", "summary": "Preview library"}
        with patch("showcase.Shelf") as shelf:
            shelf.return_value.entries = {"mesh": (None, meta, rows), "image": (None, meta, rows)}
            html = gallery._showcase_html(self.home, self.home, ["mesh", "image"], {})
        self.assertIn('<img loading="lazy" src="run/step/sample.png" alt="Small image">', html)
        self.assertIn("Open the live gallery to rotate this model.", html)
        self.assertEqual(html.count('<b class="warn">Limitation</b>'), 2)
        self.assertEqual(html.count('Limited · Illustration <b class="warn">Limitation</b>'), 2)
        self.assertNotIn('Example · Illustration <b class="warn">Limitation</b>', html)


if __name__ == "__main__":
    unittest.main()
