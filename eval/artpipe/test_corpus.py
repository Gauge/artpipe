"""No downloads, renderers or shared corpus files required."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import corpus
import corpus_calibrate as calibration
import corpus_probes

# Checksums cover raw pixel or PCM bytes for the synthetic fixtures, independent of file encoding.
HDR_PAIR = [[[171, 161, 148], [179, 171, 161]]] * 2
RASTER_BYTES = {
    "pixel": "21aeae2a4e887e2bf7eaf7765a170ad74b38aa1cb3c8698caef1c428ddcd197b",
    "wires": "2a3819595eafdd7324b247d2c938469577b9a795014cad6399cc4fcabf1ff5c1",
    "hair": "620025955558b2c7d57dfeefd34ad0358dc4cb0429cb976eef78b803aa0471e5",
    "foliage": "1662b5e7592fd13b7e9e97ea9b27c4d5c24f1aa149cfe6bc1a790f5b81646973",
    "line": "9e589f9fe3937fef2f897899f2460782165ae1fb9cbc30890246cfc199d3f439",
    "texture": "eda40abe8f6f671b68f8d5ce6241b03cf540bc677cb899437155e97ddd7f29db",
    "gradient": "cee2fbbe28d79054553b661b1bbb557f0dd6cbd60be659698ad39954b011cf50",
    "shapes": "e5f3d685a88c74fa33b1fae0c4d8e39ccdf55bf35e319b65338aa0c368f20385",
    "empty": "68759c7aeaec08736341a86049846fad33738a8fe44bda6057f5f5d4a9730901",
}
FRAME_BYTES = {
    ("walker", False): "75be303448a38df5bd771549b550ffdd43ebdcd690ba8ca6b194659c65310d93",
    ("walker", True): "71e9eeb957de4e9c8073de751736018d3127e0322497ee20d50b44c902bc41f2",
    ("ball", False): "3ad28598d89c331088fa3feaa7974ba47571be8e2615220c9b941a72adb6514d",
    ("ball", True): "c0057e629df50f3528bef967ab4a48a938ce2c63af84fc4fe756ba45bd179f88",
    ("streak", False): "0c7c800a30cd1757d11f6c11156c3b8985fface54ae96e4cb5a7cf1fe53c7599",
    ("streak", True): "09818f9786b1aa2fa4d12d3c9aa66825da6d22e5e58a7e350c373d9d0429b1c6",
    ("standing", False): "6c6b0050c9bd9250fbeb9d9f3a858b5933616ca34a6df91d2d1ef25194cc2d05",
    ("standing", True): "a03d29be236b8e573d86f618549a14eee216ba6e3ec19eef0c2e3a9f28162131",
    ("narrow", False): "ddedcd2361c41b3b4848f0ca983cc2de806fb9e137ce28fc30e7f0d5208d2349",
    ("narrow", True): "42918786984463e71fce82e8c9e584835c61b6cfb18179a7ba1ae12f5c2c4008",
}
AUDIO_BYTES = {
    "music": "83b14b8fb592adb7d6618cdb1ddc7d7cf51c6e2dc0e5384ee27281cf4959d4b8",
    "synth": "e2ede5244f29126e66ae3bcbebd127ddeb903ab2e09a5febb3781e7a500d9d45",
    "ambience": "afb507c7a77afc824833e2dc6b4e2c64d9f3709022f9bcb0612ec1e4932a7e07",
    "bell": "6fb2c434838250d472d43bbaba8eb5e89572b40e16aa64450042cd06d41c1c09",
    "impact": "3bb0625d5c28be689ce762bd6c5a9830bf1819b57056d14abc55e58d42d59668",
    "clip": "52cf5ed5650183f5de294e689e79cc084fb58678c67de9f17a3eb3d765cdfedf",
    "tone": "c0d11e19da676138e97d405a2887450bedec5a79ea917b2da9f2a8f8b8ab6da4",
}


class CorpusProbeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "fixture"
        self.source.write_bytes(b"synthetic media")
        self.enterContext(patch.object(corpus_probes, "code_root", self.root))
        self.inside_lock = False

        @contextmanager
        def lock():
            self.assertFalse(self.inside_lock)
            self.inside_lock = True
            try:
                yield
            finally:
                self.inside_lock = False

        self.enterContext(patch.object(corpus_probes, "render_lock", side_effect=lock))

    def test_scratch_created_under_probe_root_and_removed(self):
        base = self.root / "data/artpipe/tmp"
        for _ in range(2):
            with corpus_probes._scratch() as folder:
                self.assertEqual(Path(folder).parent, base)
                self.assertTrue(Path(folder).is_dir())
            self.assertFalse(Path(folder).exists())

    @staticmethod
    def expected_bones():
        return [
            ("spine", None, [0, .45, .64], [0, -.45, .64]),
            ("head", 0, [0, -.45, .64], [0, -.66, 1.1]),
            ("tail", 0, [0, .45, .64], [0, 1.1, .79]),
            ("leg3", 0, [-.18, -.45, .60], [-.18, -.45, .02]),
            ("leg4", 0, [-.18, .45, .60], [-.18, .45, .02]),
            ("leg5", 0, [.18, -.45, .60], [.18, -.45, .02]),
            ("leg6", 0, [.18, .45, .60], [.18, .45, .02]),
        ]

    def test_quadruped_landmarks_are_in_scaled_world_space(self):
        for tags, scale in (([], [1, 1, 1]), (["nonuniform"], [.4, 1.15, 1.8])):
            expected = [dict(name=name, parent=parent,
                             head=[coord * factor for coord, factor in zip(head, scale)],
                             tail=[coord * factor for coord, factor in zip(tail, scale)])
                        for name, parent, head, tail in self.expected_bones()]
            self.assertEqual(corpus_probes._quadruped(tags), expected)

    def test_binding_measures_both_modes_and_checks_strict_five_percent_ceiling(self):
        import rigging
        import spatial

        for tags, proxy, expected in (([], .05, (True, {"heat": .05, "proxy": .05}, [])),
                                       (["quadruped", "nonuniform"], .051,
                                        (False, {"heat": .05, "proxy": .051}, ["proxy"]))):
            modes = iter(["heat", "proxy"])

            def render(dest, name):
                self.assertTrue(self.inside_lock)
                self.assertEqual(name, "rig_scene.py")
                self.assertEqual((dest / "mesh.glb").read_bytes(), self.source.read_bytes())
                mode = next(modes)
                options = dict(rigging.DEFAULTS["rig"], input=str(dest / "mesh.glb"), skeleton="humanoid",
                               skinning=mode, max_fallback_fraction=None)
                if tags:
                    options["template"] = corpus_probes._quadruped(tags)
                self.assertEqual(json.loads((dest / "rig.json").read_text()), options)
                (dest / "skeleton.json").write_text(json.dumps({"binding": {
                    "fallback_fraction": .05 if mode == "heat" else proxy,
                }}))

            with self.subTest(tags=tags), patch.object(spatial, "run_blender", side_effect=render) as blender:
                self.assertEqual(corpus_probes.binding({"tags": tags}, self.source), expected)
                self.assertEqual(blender.call_count, 2)

    def test_mesh_stages_ignore_welding_scale_and_track_worst_transform(self):
        import spatial

        def entry(name, size, components, codes, **extra):
            return dict(stage=name, bbox_size=size, topology={"components": components, **extra}, codes=codes)

        for tags, output, history, expected, codes in (
            (["open"], True, [
                entry("decode", [10, 0, 8], 8, ["raw"]),
                entry("weld_orient", [100, 0, 8], 4, ["weld"], intersection_pairs=0),
                entry("decimate", [40, 5, 7.2], 3, ["simplified"], intersection_pairs=2),
                entry("decimate", [32, 4, 3.6], 1, [], intersection_pairs=3),
            ], {"weld_orient_intersections": 0, "decimate_intersections": 3,
                "min_size": .4, "max_size": .9, "components": .75}, ["raw", "weld", "simplified"]),
            ([], False, [
                entry("decode", [1, 2, 4], 1, []),
                entry("remesh", [2, 1, 4], 2, ["open"]),
            ], {"min_size": .5, "max_size": 2., "components": 2.}, ["open"]),
        ):
            def render(dest, script):
                self.assertTrue(self.inside_lock)
                self.assertEqual(script, "mesh_scene.py")
                self.assertEqual((dest / "decoded.glb").read_bytes(), self.source.read_bytes())
                self.assertEqual(json.loads((dest / "surface.json").read_text()),
                                 {"faces": 16000, "allow_open": bool(tags)})
                (dest / "stages.json").write_text(json.dumps(history))
                if output:
                    (dest / "surface.glb").touch()

            with self.subTest(tags=tags), patch.object(spatial, "run_blender", side_effect=render) as blender:
                self.assertEqual(corpus_probes.stages({"tags": tags}, self.source), (output, expected, codes))
                blender.assert_called_once()

    def test_audio_mastering_reports_per_stream_errors_and_expected_failures(self):
        import audiopack

        def master(job, dest, resolve, render):
            self.assertEqual(resolve(job["input"]), self.source)
            self.assertIsNone(render)
            result = dest / "audio.json"
            result.write_text(json.dumps({
                "qa": {"integrated_lufs": -18., "true_peak_dbtp": -.6},
                "encoded": {"mp3": {"integrated_lufs": -14., "true_peak_dbtp": -.4},
                            "opus": {"integrated_lufs": None, "true_peak_dbtp": -.8}},
                "target_lufs": -16., "warnings": ["opus not measured"],
            }))
            return result

        with patch.object(audiopack, "audiopack", side_effect=master):
            self.assertEqual(corpus_probes.mastering({}, self.source),
                             (True, {"wav_dbtp": -.6, "wav_error_lu": 2., "mp3_dbtp": -.4,
                                     "mp3_error_lu": 2., "opus_dbtp": -.8}, ["opus not measured"]))
        for message in ("silent source", "true peak ceiling exceeded"):
            with self.subTest(message=message), patch.object(audiopack, "audiopack", side_effect=ValueError(message)):
                self.assertEqual(corpus_probes.mastering({}, self.source), (False, {}, [message]))
        with patch.object(audiopack, "audiopack", side_effect=ValueError("malformed input")):
            with self.assertRaisesRegex(ValueError, "malformed input"):
                corpus_probes.mastering({}, self.source)


class CorpusMediaTests(unittest.TestCase):
    def setUp(self):
        import corpus_media

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.media = corpus_media

    def test_source_verifies_reused_copies_and_download_payloads(self):
        self.assertEqual(self.media.SOURCES["Mage.glb"][1], 3589240)
        self.assertEqual(self.media.SOURCES["kiara_1_dawn.hdr"][1], 1475077)
        local = self.root / "fixture.glb"
        good = b"sample"
        local.write_bytes(good)
        fixtures = {"Mage.glb": ("https://example.org/mesh", len(good), hashlib.sha256(good).hexdigest()),
                    "other.glb": ("https://example.org/other", len(good), hashlib.sha256(good).hexdigest())}
        with (
            patch.object(corpus, "root", return_value=self.root),
            patch.object(self.media, "SOURCES", fixtures),
            patch.object(self.media, "runtime_path", return_value=local) as runtime,
            patch("urllib.request.urlopen", return_value=io.BytesIO(good)) as request,
        ):
            reused = self.media.source("Mage.glb", download=False)
            self.assertEqual((reused, reused.read_bytes()), (self.root / "sources/Mage.glb", good))
            runtime.assert_called_once_with("models/motions/kaykit-1.glb")
            request.assert_not_called()
            with self.assertRaisesRegex(FileNotFoundError, "Missing .*other.glb"):
                self.media.source("other.glb", download=False)
            downloaded = self.media.source("other.glb", download=True)
            self.assertEqual(downloaded.read_bytes(), good)
            request.assert_called_once_with("https://example.org/other", timeout=60)
            downloaded.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "Unexpected size or SHA-256"):
                self.media.source("other.glb", download=False)
            downloaded.unlink()
            downloaded.symlink_to(reused)
            with self.assertRaisesRegex(ValueError, "Unexpected source link"):
                self.media.source("other.glb", download=False)

    def test_hdr_input_is_exposed_tone_mapped_and_cropped(self):
        import cv2

        colors = np.array([[[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]],
                           [[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]]], np.float32)
        fixture = {"size": [2, 2], "tags": [], "seed": 1, "source": "kiara_1_dawn.hdr", "crop": 1, "exposure": .5}
        with patch.object(self.media, "source", return_value=self.root / "hdr") as source, patch.object(cv2, "imread", return_value=colors):
            img = self.media._raster(fixture, True)
        source.assert_called_once_with("kiara_1_dawn.hdr", True)
        self.assertEqual(img.mode, "RGB")
        np.testing.assert_array_equal(img, HDR_PAIR)

    def test_procedural_rasters_match_pinned_pixel_data(self):
        for name, size, tags in (
            ("pixel", [32, 32], ["pixel"]), ("wires", [107, 64], ["wires"]),
            ("hair", [72, 70], ["hair"]), ("foliage", [83, 77], ["foliage"]),
            ("line", [78, 78], ["line"]), ("texture", [45, 35], ["texture"]),
            ("gradient", [45, 35], ["gradient"]), ("shapes", [58, 70], ["opaque"]),
            ("empty", [35, 28], ["empty"]),
        ):
            with self.subTest(name=name):
                fixture = dict(source="synthetic", size=size, tags=tags, seed=413, base=10, span=202)
                image = self.media._raster(fixture, False)
                self.assertEqual(image.size, tuple(size))
                self.assertEqual(hashlib.sha256(image.tobytes()).hexdigest(), RASTER_BYTES[name])

    def test_generated_frames_have_expected_silhouettes_tint_and_vanishing_frame(self):
        for name, tags, size, count in (
            ("walker", ["walk", "fast", "jump", "pop", "jitter", "drift", "asymmetric", "short", "tint", "flicker", "soft", "vanish"], [74, 62], 5),
            ("ball", ["ball", "fast", "jump"], [74, 62], 5), ("streak", ["streak", "drift"], [74, 62], 5),
            ("standing", [], [74, 62], 5), ("narrow", ["walk"], [15, 28], 4),
        ):
            cfg = dict(size=size, columns=count, tags=tags, color="#316aa5")
            for right in (False, True):
                with self.subTest(name=name, right=right):
                    frames = list(self.media._frames(cfg, right=right))
                    self.assertEqual(len(frames), count)
                    self.assertEqual(hashlib.sha256(b"".join(f.tobytes() for f in frames)).hexdigest(),
                                     FRAME_BYTES[name, right])
                    if "vanish" in tags:
                        self.assertIsNone(frames[3].getbbox())
                        self.assertEqual(frames[0].getchannel("A").getextrema(), (0, 138))

    def test_animation_writes_sequence_sheet_and_encoder_input(self):
        cfg = dict(size=[41, 38], columns=4, fps=10, tags=["sequence", "ball"], loop=False, color="#316aa5")
        target = self.root / "sequence.json"
        self.media._animation(cfg, target)
        self.assertEqual(json.loads(target.read_text()), {"schema": "artpipe.frames.v1", "size": [41, 38],
                                                        "anchor": [20, 38], "count": 4, "fps": 10,
                                                        "loop": False, "blend": "normal"})
        self.assertEqual(sorted(p.name for p in (self.root / "frames").iterdir()),
                         ["0000.png", "0001.png", "0002.png", "0003.png"])
        rgb = [f.tobytes() for f in self.media._frames(cfg)]
        with patch.object(self.media.subprocess, "run") as encode:
            dest = self.root / "anim.mp4"
            self.media._animation({**cfg, "tags": ["video", "ball"]}, dest)
        encode.assert_called_once_with(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgba",
                                        "-video_size", "41x38", "-framerate", "10", "-i", "-", "-threads", "1",
                                        "-c:v", "mpeg4", "-fflags", "+bitexact", "-flags:v", "+bitexact", str(dest)],
                                       input=b"".join(rgb), check=True)
        folder = self.root / "sheet"
        folder.mkdir()
        target = folder / "atlas.json"
        self.media._animation({**cfg, "tags": ["timing", "bad-normal", "tint"]}, target)
        doc = json.loads(target.read_text())
        self.assertEqual(doc["meta"]["padding"], 0)
        self.assertEqual([f["duration"] for f in doc["frames"]], [100, 100, 100, 100, 100, 116, 100, 100])
        with Image.open(folder / "normals.png") as normals:
            self.assertEqual(normals.size, (164, 76))
            self.assertEqual(normals.getpixel((40, 37)), (128, 128, 127))
            self.assertEqual(normals.getpixel((41, 37)), (128, 128, 255))

    def test_audio_streams_preserve_exact_pcm_and_encoder_parameters(self):
        path = self.root / "sound.wav"
        with patch.object(self.media.subprocess, "run") as speech:
            self.media._audio(dict(tags=["speech"], voice="en", speed=145, transcript="A small bell."), path)
        speech.assert_called_once_with(["espeak-ng", "-v", "en", "-s", "145", "-a", "65", "-w", str(path),
                                        "--", "A small bell."], check=True)
        for name, tags, gain in (
            ("music", ["music"], .4), ("synth", ["music", "synth", "drums"], .6),
            ("ambience", ["ambience", "stereo"], .42), ("bell", ["bell", "click"], 1.1),
            ("impact", ["impact"], .7), ("clip", ["impulse", "stereo", "antiphase"], 1.1),
            ("tone", [], .37),
        ):
            with self.subTest(name=name):
                cfg = dict(tags=tags, rate=8000, seconds=.72, seed=23, gain=gain, bias=.05,
                           bpm=102, notes=[0, 5, -3], decay=3.2)
                self.media._audio(cfg, path)
                with wave.open(str(path), "rb") as stream:
                    self.assertEqual(stream.getparams()[:4], (2 if "stereo" in tags else 1, 2, 8000, 5760))
                    samples = stream.readframes(5760)
                self.assertEqual(hashlib.sha256(samples).hexdigest(), AUDIO_BYTES[name])
                if name == "clip":
                    np.testing.assert_array_equal(np.frombuffer(samples, "<i2").reshape(-1, 2)[3], [32767, -32768])

    def test_hollow_stair_voxels_encode_dimensions_and_palette_wrap(self):
        import voxstack

        path = self.root / "sample.vox"
        self.media._companion({"tags": ["vox", "hollow"], "size": [3, 4, 40]}, path)
        data = path.read_bytes()
        self.assertEqual(data[:16], b"VOX \x96\x00\x00\x00MAIN\x00\x00\x00\x00")
        volume, info = voxstack.read_vox(path)
        self.assertEqual(info["native_size"], [3, 4, 40])
        self.assertEqual(np.count_nonzero(volume[..., 3]), 404)
        self.assertEqual(volume[36, 0, 0].tolist(), voxstack._default_vox_palette()[2].tolist())
        self.media._companion({"tags": ["vox", "stairs"], "size": [4, 3, 4]}, path)
        volume, _ = voxstack.read_vox(path)
        self.assertEqual(np.count_nonzero(volume[..., 3], axis=(1, 2)).tolist(), [12, 9, 6, 3])

    def test_layered_inputs_bundle_the_same_two_layers_in_both_formats(self):
        fixture = {"tags": ["layers"]}
        target = self.root / "stack.ora"
        self.media._companion(fixture, target)
        with zipfile.ZipFile(target) as archive:
            self.assertEqual(archive.namelist(), ["mimetype", "stack.xml", "bg.png", "fg.png", "mergedimage.png"])
            self.assertEqual(archive.read("mimetype"), b"image/openraster")
            self.assertEqual(archive.read("stack.xml"), b'<image w="64" h="64"><stack>'
                             b'<layer src="fg.png"/><layer src="bg.png"/></stack></image>')
            layers = {name: np.array(Image.open(io.BytesIO(archive.read(name + ".png"))))
                      for name in ("bg", "fg", "mergedimage")}
        self.assertEqual(layers["bg"].shape, (64, 64, 4))
        self.assertEqual(layers["fg"][19, 25].tolist(), [239, 114, 83, 255])
        np.testing.assert_array_equal(layers["mergedimage"],
                                      np.where(layers["fg"][..., 3:] > 0, layers["fg"], layers["bg"]))
        target = self.root / "layers.json"
        self.media._companion(fixture, target)
        self.assertEqual(json.loads(target.read_text()), {"size": [64, 64], "layers": ["bg.png", "fg.png"]})
        for name in ("bg", "fg"):
            with Image.open(self.root / f"{name}.png") as layer:
                np.testing.assert_array_equal(layer, layers[name])
        self.media._companion({"tags": [], "content": "Écriture"}, self.root / "copy.txt")
        self.assertEqual((self.root / "copy.txt").read_bytes(), b"\xc3\x89criture")

    def test_generate_dispatches_to_fixture_type_and_emits_image_mask(self):
        fixture = dict(type="image", size=[16, 12], tags=["masked", "empty"], seed=1, source="synthetic")
        path = self.root / "asset.png"
        with patch.object(self.media, "_raster", wraps=self.media._raster) as raster:
            self.media.generate(fixture, path)
        raster.assert_called_once_with(fixture, False)
        with Image.open(path) as img, Image.open(self.root / "mask.png") as mask:
            self.assertEqual((img.size, img.getbbox(), mask.getbbox()), ((16, 12), None, (0, 0, 9, 7)))
        geometry = Mock()
        geometry.scene.return_value = b"mesh"
        geometry.clip.return_value = b"skinned"
        with patch.dict(sys.modules, {"corpus_geometry": geometry}), patch.object(self.media, "source", return_value=path):
            self.media.generate(dict(type="mesh", tags=[]), path)
            self.assertEqual(path.read_bytes(), b"mesh")
            self.media.generate(dict(type="companion", tags=["skin"], source="dummy", clip="walk"), path)
            self.assertEqual(path.read_bytes(), b"skinned")
            geometry.clip.assert_called_once_with(path, "walk")
        for kind, callee in (("animation", "_animation"), ("audio", "_audio"), ("companion", "_companion")):
            fixture = dict(type=kind, tags=[])
            with patch.object(self.media, callee) as generated:
                self.media.generate(fixture, path)
                generated.assert_called_once_with(fixture, path)


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = corpus.load()

    def test_manifest_and_media_families(self):
        cases = self.cases
        self.assertEqual({c["type"] for c in cases}, set(corpus.TYPES))
        self.assertTrue(all(c["source"] and c["license"] for c in cases))
        fields = {"prompt": "text", "settings": "options"}
        self.assertTrue(all(fields.get(c["type"], "sha256") in c for c in cases))
        for kind, tags in (("image", "transparent opaque photo pixel line thin dark"),
                           ("mesh", "open solid thin humanoid quadruped high-poly nonuniform"),
                           ("animation", "walk idle fast looping non-looping sheet video skin"),
                           ("audio", "speech ambience music transient clipping dc silence")):
            self.assertLessEqual(set(tags.split()), {t for c in cases if c["type"] == kind for t in c["tags"]})
        with patch.object(corpus, "load", return_value=cases):
            for kind in corpus.SELECTORS:
                self.assertTrue(corpus.sample(kind))
            for c in corpus.sample("tile3d"):
                self.assertEqual(c["size"], c["options"]["tile_size"])
            for kind in ("music", "sfx", "voice", "background", "pose", "edit", "video"):
                self.assertGreaterEqual(len({c["stratum"] + c["tags"][-1] for c in corpus.sample(kind)}), 3)
            self.assertTrue(all("text" in c for c in corpus.sample("video")))
            self.assertTrue(all(c["columns"] >= 2 for c in corpus.sample("interpolate")))

    def test_stratification_filter_and_reproducibility(self):
        with patch.object(corpus, "load", return_value=self.cases):
            for kind in ("normalmap", "glbcheck", "dircheck", "wavcheck"):
                with self.subTest(kind=kind):
                    all_cases = corpus.sample(kind, seed=19)
                    subset = corpus.sample(kind, n=8, seed=19)
                    self.assertEqual(subset, all_cases[:8])
                    self.assertEqual(len({c["id"] for c in subset}), 8)
                    self.assertEqual(corpus.select(reversed(all_cases), 8, 19), subset)
                    self.assertEqual(len({c["stratum"] for c in subset}),
                                     min(8, len({c["stratum"] for c in all_cases})))
            self.assertNotEqual(corpus.sample("prompt", 8, 1), corpus.sample("prompt", 8, 2))
            tagged = corpus.sample("glbcheck", 200, tags=["character", "humanoid"])
            self.assertTrue(all({"humanoid", "character", "glb"} <= set(c["tags"]) for c in tagged))
            for args in (("unknown",), ("wavcheck", 0), ("image", -1), ("audio", 2, 4, ["glb"])):
                with self.assertRaises(ValueError):
                    corpus.sample(*args)

    def test_rare_properties(self):
        pool = [{"id": str(i), "tags": ["typical"], "stratum": "same"} for i in range(15)]
        pool.append({"id": "edge", "tags": ["tiny", "alpha"], "stratum": "same"})
        for seed in (17, 31, 44):
            self.assertIn("edge", {c["id"] for c in corpus.select(pool, 2, seed)})

    def scratch(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def test_invalid_manifest(self):
        folder = Mock()
        path = Mock()
        folder.glob.return_value = [path]
        c = next(c for c in self.cases if "path" in c)
        for fields in ({"id": "../escape"}, {"path": "C:/media.png"}, {"path": "../media.png"},
                       {"seed": True}, {"tags": []}, {"sha256": "broken"}, {"sha256": 10**63}, {"license": ""},
                       {"siblings": {"../escape": c}}):
            path.read_text.return_value = json.dumps({"version": 1, "cases": [dict(c, **fields)]})
            with self.assertRaises(ValueError):
                corpus.load(folder)
        path.read_text.return_value = json.dumps({"version": 1, "cases": [c, c]})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            corpus.load(folder)

    def test_generated_variants(self):
        import corpus_geometry
        import corpus_media
        import normalmap
        import numpy as np

        for c in self.cases:
            if c["id"] in ("image-crab", "image-wires", "image-mist", "image-blank"):
                image = corpus_media._raster(c, False)
                self.assertEqual(image.size, tuple(c["size"]))
                self.assertEqual("A" in image.getbands(), "transparent" in c["tags"])
                normals = normalmap.height_to_normals(np.asarray(image.convert("L"))/255.)
                np.testing.assert_allclose(np.linalg.norm(normals, axis=2), 1)
            if c["id"] in ("mesh-parcel", "mesh-pins", "mesh-card", "mesh-puncture", "mesh-burr"):
                for vertices, faces in corpus_geometry._pieces(c):
                    self.assertTrue(0 <= faces.min() <= faces.max() < len(vertices))
                    edges = Counter(tuple(sorted((f[i-1], f[i]))) for f in faces for i in range(3))
                    if "solid" in c["tags"] and "defect" not in c["tags"]:
                        self.assertEqual(set(edges.values()), {2})
                    else:
                        self.assertTrue(any(v != 2 for v in edges.values()))

    def test_siblings_and_tamper(self):
        base = self.scratch()
        with patch.object(corpus, "root", return_value=base):
            path = base/"atlas.json"
            other = base/"atlas.png"
            path.write_bytes(b"{}")
            other.write_bytes(b"test")
            c = dict(path=path.name, siblings={other.name: corpus.digest(other)}, **corpus.digest(path))
            self.assertEqual(corpus.verify(c), path)
            other.write_bytes(b"edit")
            with self.assertRaisesRegex(ValueError, "changed"):
                corpus.verify(c)
            other.unlink()
            with self.assertRaisesRegex(ValueError, "Missing"):
                corpus.verify(c)

    def test_cli_filters_before_staging(self):
        parser = argparse.ArgumentParser()
        corpus.add_parser(parser.add_subparsers())

        with patch.object(corpus, "root", return_value=Path("shared")), \
                patch.object(corpus, "stage", return_value="copy") as stage, \
                patch.object(corpus, "load", return_value=self.cases):
            args = parser.parse_args("corpus sample image --n 2 --seed 31 --tag transparent --tag thin --stage".split())
            result = corpus.command(args)
            self.assertEqual(result["seed"], 31)
            self.assertEqual(len(result["cases"]), 2)
            self.assertTrue(all({"thin", "transparent"} <= set(c["tags"]) for c in result["cases"]))
            stage.assert_called_once_with(result["cases"])

    def test_calibration_failure_directions_and_missing(self):
        cases = [dict(id=str(i), seed=i, tags=["defect"] if i == 0 else [], path=f"{i}.wav") for i in range(5)]

        def check(c, path):
            i = c["seed"]
            if i == 4:
                raise RuntimeError("unreadable file")
            return i != 0, {"error": i, "quality": i if i else None}, []

        with patch.object(corpus, "verify", return_value=Path("example")):
            result = calibration.measure(cases, check, ["quality"])
            self.assertFalse(result["ok"])
            self.assertEqual(result["passed"], 3)
            self.assertEqual(result["pass_rate"], .6)
            self.assertEqual(result["errors"], 1)
            self.assertEqual(result["groups"]["defect"]["passed"], 0)
            self.assertEqual(result["metrics"]["error"]["p50"], 1.5)
            self.assertEqual(result["metrics"]["error"]["worst"][0]["path"], "3.wav")
            self.assertEqual(result["metrics"]["quality"]["n"], 3)
            self.assertEqual(result["metrics"]["quality"]["worst"][0]["path"], "1.wav")
            invalid = calibration.measure(cases, lambda *_: (True, {"bad": float("nan")}, []))
            self.assertEqual(invalid["errors"], len(cases))
            json.dumps(invalid, allow_nan=False)


class CorpusCalibrationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def image(self, name, values):
        path = self.root / name
        Image.fromarray(np.asarray(values, dtype=np.uint8)).save(path)
        return path

    def row(self, key, metrics=None, *, passed=True, tags=()):
        return {"id": key, "path": f"{key}.png", "seed": 17, "tags": list(tags), "passed": passed, "metrics": metrics or {}}

    def test_summary_interpolates_percentiles_and_preserves_unavailable_values(self):
        counts = [5., 10.1, 2.6, 30.9, 9.3]
        cases = [self.row(str(i), {"coverage": v / 40., "error": v, "optional": None}, passed=i != 0,
                          tags=["defect"] if i in (0, 3) else []) for i, v in enumerate(counts)]
        doc = calibration.summarize(cases, lower_is_worse=("coverage",))
        self.assertEqual({k: doc[k] for k in ("ok", "n", "passed", "errors", "pass_rate", "groups")}, {
            "ok": True, "n": 5, "passed": 4, "errors": 0, "pass_rate": .8,
            "groups": {"ordinary": {"n": 3, "passed": 3}, "defect": {"n": 2, "passed": 1}},
        })
        self.assertEqual(set(doc["metrics"]), {"coverage", "error"})
        self.assertEqual(doc["metrics"]["error"], {
            "n": 5, "min": 2.6, "max": 30.9, "p5": 3.08, "p50": 9.3, "p90": 22.58, "p95": 26.74,
            "p99": 30.068, "worst": [{"value": v, "id": str(i), "path": f"{i}.png"} for v, i in [(30.9, 3), (10.1, 1), (9.3, 4)]],
        })
        self.assertEqual([r["id"] for r in doc["metrics"]["coverage"]["worst"]], ["2", "0", "4"])
        precise = calibration.summarize([self.row("precise", {"tiny": .123456789})])
        self.assertEqual(precise["metrics"]["tiny"]["p50"], .12345679)
        with self.assertRaisesRegex(ValueError, "Cannot calibrate without cases"):
            calibration.summarize([])
        for value in (True, "12", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Invalid metric for invalid"):
                calibration.summarize([self.row("invalid", {"metric": value})])

    def test_measure_distinguishes_rejected_checks_from_measurement_errors(self):
        rows = [self.row(name) for name in ("pass", "reject", "bad-boolean", "bad-metric")]
        rows[0]["sha256"] = "fixture"
        verdicts = [(True, {"amount": 1.}, []), (False, {"amount": 0., "missing": None}, ["expected defect"]),
                    (1, {}, []), (False, {"amount": float("nan")}, [])]
        with patch.object(calibration.corpus, "verify", side_effect=lambda case: Path(case["path"])):
            check = Mock(side_effect=verdicts)
            doc = calibration.measure(rows, check, ["amount"])
        self.assertFalse(doc["ok"])
        self.assertEqual((doc["passed"], doc["errors"], doc["groups"]), (1, 2, {"ordinary": {"n": 4, "passed": 1}}))
        self.assertEqual(doc["cases"][0]["sha256"], "fixture")
        self.assertEqual(doc["cases"][1]["reasons"], ["expected defect"])
        self.assertEqual([r["error"] for r in doc["cases"][2:]],
                         ["ValueError: expected a boolean verdict and finite metrics"] * 2)
        self.assertEqual([w["id"] for w in doc["metrics"]["amount"]["worst"]], ["reject", "pass"])

    def test_normal_map_checks_shape_vector_norm_and_quantization_boundary(self):
        import normalmap

        height = self.image("height.png", np.full((3, 5), 120, np.uint8))
        ok, metrics, failures = calibration._normalmap({"size": [5, 3]}, height)
        self.assertTrue(ok)
        self.assertAlmostEqual(metrics["unit_error"], .000015378582942426)
        self.assertEqual(failures, [])
        shape_wrong = calibration._normalmap({"size": [3, 5]}, height)
        self.assertEqual(shape_wrong, (False, metrics, ["normal encoding"]))
        with patch.object(normalmap, "height_to_normals", return_value=np.full((3, 5, 3), np.nan)):
            with patch.object(normalmap, "encode_normals", return_value=np.full((3, 5, 3), 128, np.uint8)):
                result = calibration._normalmap({"size": [5, 3]}, height)
        self.assertFalse(result[0])
        with patch.object(normalmap, "encode_normals", return_value=np.tile([3, 105, 122], (3, 5, 1))):
            edge = calibration._normalmap({"size": [5, 3]}, height)
        self.assertTrue(edge[0])
        self.assertAlmostEqual(edge[1]["unit_error"], .006774194374124853)
        with patch.object(normalmap, "encode_normals", return_value=np.full((3, 5, 3), 128, np.uint8)):
            self.assertEqual(calibration._normalmap({"size": [5, 3]}, height)[2], ["normal encoding"])

    def test_image_measure_uses_alpha_threshold_and_edge_boundaries(self):
        array = np.full((6, 7, 4), [33, 55, 77, 0], np.uint8)
        transparent = self.image("empty.png", array)
        self.assertEqual(calibration._image({}, transparent),
                         (False, {"spread": 0., "coverage": 0., "opaque": 0., "touches_edge": 0, "alpha_channel": 1},
                          ["empty", "nearly solid"]))
        for y, x in ((0, 3), (4, 0), (5, 2), (2, 6), (1, 1)):
            p = array.copy()
            p[y, x, 3] = 128
            p[2:4, 2:4, 3] = 1
            derived = self.image("partial.png", p)
            at_edge = y in (0, 5) or x in (0, 6)
            with self.subTest(y=y, x=x):
                self.assertEqual(calibration._image({}, derived), (
                    True, dict(spread=0., coverage=5 / 42, opaque=1 / 42, touches_edge=int(at_edge), alpha_channel=1),
                    ["nearly solid", "edge contact"] if at_edge else ["nearly solid"],
                ))
        p = self.image("opaque.png", array[..., :3])
        self.assertEqual(calibration._image({}, p),
                         (True, dict(spread=0., coverage=1., opaque=1., touches_edge=0, alpha_channel=0),
                          ["nearly solid"]))

    def test_outpaint_probes_both_seams_and_never_changes_protected_core(self):
        xx = np.arange(132, dtype=np.uint8)[None, :]
        values = np.repeat((xx + (xx > 98) * 25).astype(np.uint8), 31, axis=0)
        image = self.image("frame.png", np.repeat(values[..., None], 3, axis=2))
        ok, metrics, issues = calibration._outpaint({}, image)
        self.assertFalse(ok)
        self.assertEqual(issues, ["feather_band"])
        self.assertEqual(metrics, {"interior_p95": 1., "natural": 1., "natural_band": 1.,
                                   "shift": 49., "shift_band": 49., "feather": 0., "feather_band": 5.})
        white = self.image("white.png", np.full((32, 132, 3), 255, np.uint8))
        self.assertEqual(calibration._outpaint({}, white), (True, {k: 0. for k in metrics}, []))
        blend = Image.new("L", (132, 31), 255)
        with patch("visual._outpaint_masks", return_value=(blend, blend)):
            with self.assertRaisesRegex(ValueError, "Changed protected core"):
                calibration._outpaint({}, image)

    def test_glb_calibration_distinguishes_partial_topology_and_strict_checks(self):
        report = {"geometry": {"triangles": 20, "primitives": 3, "topology": {
            "checked_primitives": 3, "skipped_primitives": 0, "open_edges": 5, "nonmanifold_edges": 0,
        }}, "warnings": ["wide geometry"]}
        expected = dict(triangles=20, primitives=3, checked_primitives=3, skipped_primitives=0,
                        open_edges=5, nonmanifold_edges=0, open_per_triangle=.25)
        with (patch("glbcheck._inspect", return_value=(report, [])),
              patch("mesh_quality.quality_codes", return_value=["mesh-open"]) as strict):
            self.assertEqual(calibration._glb({}, self.root / "test.glb"), (True, expected, ["wide geometry"]))
            strict.assert_not_called()
            self.assertEqual(calibration._glb({}, self.root / "test.glb", strict=True),
                             (False, expected, ["mesh-open"]))
        strict.assert_called_once_with(report["geometry"]["topology"], 20, strict=True)
        report["geometry"]["topology"]["skipped_primitives"] = 1
        with patch("glbcheck._inspect", return_value=(report, ["bad buffer"])):
            self.assertEqual(calibration._glb({}, self.root / "bad.glb"),
                             (False, dict(triangles=20, primitives=3, checked_primitives=3, skipped_primitives=1,
                                          open_edges=None, nonmanifold_edges=None), ["bad buffer"]))

    def test_audio_calibration_dispatches_cpu_semantic_and_waveform_reports(self):
        path = self.root / "tone.wav"
        case = {"tags": ["looping"], "bpm": 135, "transcript": "A red cup", "language": "en", "prompt": "sine tone"}
        pcm = np.array([[128, 640], [-128, 384]], np.int16)
        technical = dict(peak=.78, rms=.11, clipped_samples=0, integrated_lufs=-17.25, silence_ratio=.04,
                         true_peak_dbtp=-2.5, mono_downmix={"correlation": .25, "mono_to_stereo_ratio": .8},
                         tempo_grid={"drift_ms": -12.})
        loop = {"boundary_jump": .022, "tail_head_rms_diff_db": 1.5, "spectral_similarity": .93,
                "seam_spectral_flux_ratio": .31, "seam_onset_ratio": .3, "head_tail_onset_ratio": .07}
        wave_report = {**technical, "ok": False, "warnings": ["drift"], "loop": loop}
        semantic = {"technical": technical, "ok": True, "warnings": [],
                    "loop": {}, "speech": {"passed": False, "wer": .25},
                    "prompt_adherence": {"passed": True, "similarity": .75}}
        expected = dict(peak=.78, rms=.11, clipped_samples=0, integrated_lufs=-17.25, silence_ratio=.04,
                        true_peak_dbtp=-2.5, abs_dc=.015625, correlation=.25, mono_to_stereo_ratio=.8, abs_drift_ms=12.)
        with (
            patch("wavcheck.read_wav16", return_value=(pcm, 22050)) as read,
            patch("wavcheck.analyze_pcm", return_value=wave_report) as wave_check,
            patch("audioqa._params", side_effect=lambda p: p) as config,
            patch("audioqa.inspect_audio", return_value=semantic) as audioqa,
        ):
            self.assertEqual(calibration._audio(case, path, "wavcheck"), (False, {**expected, **loop}, ["drift"]))
            self.assertEqual(calibration._audio(case, path, "audioqa"), (True, expected, []))
            self.assertEqual(calibration._audio(case, path, "wer"), (False, {"wer": .25}, ["wer"]))
            self.assertEqual(calibration._audio(case, path, "clap"), (True, {"similarity": .75}, []))
        self.assertEqual(read.call_count, 4)
        read.assert_called_with(path)
        self.assertEqual(wave_check.call_args.kwargs, {"loop": True, "bpm": 135})
        self.assertIs(wave_check.call_args.args[0], pcm)
        self.assertEqual(wave_check.call_args.args[1], 22050)
        common = dict(input=str(path), device="cpu", loop=True, bpm=135)
        self.assertEqual([call.args[0] for call in config.call_args_list], [
            common, {**common, "text": "A red cup", "language": "en"}, {**common, "prompt": "sine tone"},
        ])
        self.assertEqual(audioqa.call_count, 3)

    def test_direction_calibration_reports_hard_failures_and_identity_worst_view(self):
        from unittest.mock import call

        report = {
            "metrics": {"silhouette": {"max_height_drift_ratio": .04, "max_pivot_drift_px": 2},
                        "mirror": {"min_iou": .92}, "palette": {"max_delta_e": 7},
                        "normals": {"max_bad_unit_ratio": .03, "max_nonpositive_nz_ratio": .01},
                        "timing": {"max_timing_drift_ms": 4}},
            "directions": {"left": {"identity_mean_similarity": .57}, "right": {"identity_mean_similarity": .83}},
            "summary": {"passed_checks": ["silhouette"]}, "ok": False, "hard_failures": [{"message": "pivot drift"}],
        }
        path = self.root / "atlas.png"
        with patch("dircheck.inspect_directions", return_value=report) as check:
            self.assertEqual(calibration._directions({"columns": 4}, path),
                             (False, dict(height=.04, pivot_px=2, iou=.92, palette=7, bad_unit=.03, bad_z=.01, timing_ms=4),
                              ["pivot drift"]))
            self.assertEqual(calibration._directions({"columns": 4}, path, identity=True),
                             (False, {"similarity": .57}, ["identity"]))
            report["summary"]["passed_checks"].append("identity")
            self.assertEqual(calibration._directions({"columns": 4}, path, identity=True),
                             (True, {"similarity": .57}, []))
        options = dict(directions=["left", "right"], columns=4, rows=2, normals=self.root / "normals.png",
                       identity_device="cpu")
        self.assertEqual(check.call_args_list, [call(path, **options, identity_check=flag) for flag in (False, True, True)])

    def test_animation_calibration_combines_worst_track_values_and_optional_fields(self):
        import animqa

        tracks = [
            {"frames": [{"pivot_jitter_px": 1.4}, {"pivot_jitter_px": None}],
             "transitions": [{"slide_px": 2.1, "iou": .65}, {"slide_px": None, "iou": .91}],
             "seam": {"excess_delta": .45, "flow_jump_px": None},
             "timing": {"durations_ms": None, "expected_ms": [11, 15]}},
            {"frames": [{"pivot_jitter_px": 3.2}], "transitions": [{"slide_px": 1.4, "iou": .7}],
             "seam": {"excess_delta": .8, "flow_jump_px": 2.7},
             "timing": {"durations_ms": [15, 9], "expected_ms": [12, 16]}},
        ]
        report = {"directions": tracks, "issues": [{"code": "slide"}, {"code": "jitter"}, {"code": "slide"}]}
        path = self.root / "frames"
        with (
            patch("animqa.read_source", return_value=object()) as source,
            patch("animqa_metrics.analyze", return_value=(report, [])) as analyze,
        ):
            result = calibration._animation({"fps": 18, "loop": True}, path)
        self.assertEqual(result, (False, dict(jitter_px=3.2, slide_px=2.1, iou=.65, timing_ms=7., seam=.8, flow_px=2.7),
                                  ["jitter", "slide"]))
        opts = {**animqa.DEFAULTS, "directions": 2, "fps": 18, "loop": True}
        self.assertEqual(source.call_args.args[:3], (path, opts, Path))
        analyze.assert_called_once_with(source.return_value, None, opts)

    def test_temporal_stability_uses_visible_overlap_and_fresh_state_per_direction(self):
        frames = []
        for intensity in (10, 30, 50, 100, 70, 40):
            frame = np.array([[[0, 30, 42, int(intensity == 10)], [intensity, 0, 0, 1]]], dtype=np.uint8)
            frames.append(frame)
        calls = []
        def smooth(frame, cfg, unused, state):
            self.assertIsNone(unused)
            strength = cfg["stability"]
            current = float(frame[0, 1, 0])
            calls.append((strength, current, state))
            height = frame.astype(float)
            height[0, 0, 0] = 400 if int(current) % 3 else 0
            height[0, 1, 0] = current if state is None else current * (1. - strength) + strength * state
            return {"normal": frame, "height": height}, current
        with (
            patch("dircheck._load_atlas_frames", return_value=(frames, [])),
            patch("litsprite._frame", side_effect=smooth),
        ):
            verdict, deltas, issues = calibration._stability({"columns": 3}, self.root / "atlas.png")
        self.assertTrue(verdict)
        self.assertEqual(issues, [])
        self.assertAlmostEqual(deltas["baseline"], 25. / 255)
        self.assertAlmostEqual(deltas["smoothed"], 17.5 / 255)
        self.assertAlmostEqual(deltas["change"], -7.5 / 255)
        self.assertEqual([i for i, call in enumerate(calls) if call[2] is None], [0, 3, 6, 9])

    def test_integrity_and_dispatch_preserve_failure_metrics_and_metric_direction(self):
        from acceptance import Rejected

        gate = Mock()
        gate.results = [{"name": "visible", "actual": True, "ok": True}, {"name": "coverage", "actual": .1, "ok": False}]
        gate.inspect.side_effect = Rejected("coverage rejected")
        path = self.root / "image.png"
        with patch("acceptance.Gates", return_value=gate):
            self.assertEqual(calibration._integrity({"tags": ["solid"]}, path), (False, {"visible": 1, "coverage": .1}, ["coverage"]))
        gate.inspect.assert_called_once_with(path, solid=True)
        with patch.object(calibration, "measure", side_effect=lambda cases, check, low: (check, set(low))) as measure:
            mapping = {"rig": corpus_probes.binding, "animqa": calibration._animation, "integrity": calibration._integrity}
            for name, adapter in mapping.items():
                selected, low = calibration.run(name, [])
                self.assertIs(selected, adapter)
                self.assertTrue({"visible", "finite", "opaque", "alpha_channel"} <= low)
            with patch.object(calibration, "_directions", return_value=(True, {}, [])) as directions:
                selected, _ = calibration.run("identity", [])
                selected({}, path)
            directions.assert_called_once_with({}, path, True)
            for mode in ("wavcheck", "audioqa", "wer", "clap"):
                with patch.object(calibration, "_audio", return_value=(True, {}, [])) as audio:
                    selected, _ = calibration.run(mode, [])
                    selected({}, path)
                audio.assert_called_once_with({}, path, mode)
            with self.assertRaisesRegex(ValueError, "No calibration adapter for invalid"):
                calibration.run("invalid", [])
        self.assertEqual(measure.call_count, 8)
