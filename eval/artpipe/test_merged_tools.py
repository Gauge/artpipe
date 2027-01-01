"""Offline tests for merged image/audio/repair tools, aliases, visible defaults,
prompt facts, overridable fixed prompts, fixed backend labels, gallery sections, and the
ACE-Step source-edit worker's sampler conditioning and device binding.
"""

import contextlib
import io
import json
from pathlib import Path
import site
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock
import wave
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import ace_edit
import acestep
from capabilities.copyreview import search as copy_search
from capabilities.lookreview import run as look_run
import comfy_graphs
import contract
import gallery
from picture_choice import KLEIN  # noqa: E402
import held
import main
import model_profiles as profiles
import registry
import review_index
import review_server
import showcase
import sound
import steer
import visual
from picture_choice import SDXL


def _png_bytes(width=64, height=64, rgb=(120, 160, 200)):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    row = b"\x00" + bytes(rgb) * width
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(row * height)) + chunk(b"IEND", b"")


def _wav48_bytes(seconds=2):
    frames = b"\x00\x10" * (48000 * seconds)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(frames)
    return buf.getvalue()


def _cli(*args):
    out = io.StringIO()
    with mock.patch.object(sys, "argv", ["art", *args]), contextlib.redirect_stdout(out):
        code = main.cli()
    return code, json.loads(out.getvalue())


class MergedToolsTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        td = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)
        self.rel_tmp = self.tmp.relative_to(ROOT).as_posix()
        (self.tmp / "src.png").write_bytes(_png_bytes(64, 64))
        (self.tmp / "mask.png").write_bytes(_png_bytes(64, 64, (255, 255, 255)))
        (self.tmp / "cue.wav").write_bytes(_wav48_bytes(2))

    def rel(self, leaf):
        return f"{self.rel_tmp}/{leaf}"

    def test_merged_image_options_and_alias_parity(self):
        # Neutral default size [1024, 1024] on image, matching prop/icon/texture/illustration
        img_plan = main.plan({"goal": "image", "prompt": "Stone lantern", "seed": 17, **KLEIN})
        prop_plan = main.plan({"goal": "prop", "prompt": "Stone lantern", "seed": 17, **KLEIN})
        self.assertEqual(
            {k: v for k, v in img_plan["steps"][0].items() if k != "kind"},
            {k: v for k, v in prop_plan["steps"][0].items() if k != "kind"},
        )
        self.assertEqual(comfy_graphs.build(img_plan["steps"][0]), comfy_graphs.build(prop_plan["steps"][0]))

        # Alias sizes match explicit size on image
        for alias, expected_size in profiles.IMAGE_SIZES.items():
            if alias == "image":
                continue
            alias_step = main.plan({"goal": alias, "prompt": "Test subject", "seed": 23, **KLEIN, "size": list(expected_size)})["steps"][0]
            merged_step = main.plan({
                "goal": "image", "prompt": "Test subject", "seed": 23, **KLEIN, "size": list(expected_size)
            })["steps"][0]
            self.assertEqual(
                comfy_graphs.build(alias_step),
                comfy_graphs.build(merged_step),
                msg=f"graph mismatch for {alias}",
            )

        # Regions, optical_sizes, KTX2/web companions, cutout, and tileable work on image and every alias
        for kind in profiles.DRAW:
            plan = main.plan({
                "steps": [{
                    "id": "draw1",
                    "kind": kind,
                    "seed": 31,
                    "prompt": "Carved emblem",
                    **SDXL,
                    "size": [512, 512],
                    "regions": [{"box": [0, 0, 256, 256], "prompt": "Gold rim", "strength": 0.8}],
                    "optical_sizes": [32, 16],
                    "ktx2": "uastc",
                    "image_formats": ["webp"],
                    "cutout": True,
                    "tileable": True,
                }, {
                    "id": "up1",
                    "kind": "upscale",
                    "seed": 31,
                    "input": "@draw1/optical/32-icon.png",
                }]
            })
            step0 = plan["steps"][0]
            self.assertEqual(step0["engine"], "sdxl")
            self.assertIn("pass-01.ktx2", plan["bundle"]["draw1"])
            self.assertIn("pass-01.webp", plan["bundle"]["draw1"])
            self.assertIn("optical", plan["bundle"]["draw1"])

        # Optical-only CPU uikit layout works on both image and icon
        for goal in ("image", "icon"):
            opt_plan = main.plan({"goal": goal, "input": self.rel("src.png"), "optical_sizes": [32, 16], "seed": 7})
            self.assertEqual(opt_plan["steps"][0]["kind"], "uikit")
            self.assertTrue(opt_plan["steps"][0]["layout_only"])

        # Reject simultaneous size and width/height
        with self.assertRaisesRegex(ValueError, "size or width/height"):
            main.plan({"goal": "image", "prompt": "Box", "size": 512, "width": 512})

    def test_merged_audio_and_repair_parity_and_references(self):
        # Audio sfx & music parity
        for mode in ("sfx", "music"):
            alias_plan = main.plan({"goal": mode, "prompt": "Gentle chime", "seed": 19})
            merged_plan = main.plan({"goal": "audio", "mode": mode, "prompt": "Gentle chime", "seed": 19})
            s_alias = dict(alias_plan["steps"][0])
            s_merged = dict(merged_plan["steps"][0])
            s_merged.pop("mode", None)
            self.assertEqual(
                {k: v for k, v in s_alias.items() if k != "kind"},
                {k: v for k, v in s_merged.items() if k != "kind"},
            )
            self.assertEqual(sound.audio_graph(alias_plan["steps"][0]), sound.audio_graph(merged_plan["steps"][0]))

        # Audio with ACE-Step and MOSS engines and @references
        ace_plan = main.plan({
            "steps": [
                {"id": "cue", "kind": "audio", "engine": "acestep", "tags": "synthwave", "seconds": 12, "seed": 11},
                {"id": "chk", "kind": "wavcheck", "input": "@cue/audio.wav", "seed": 11},
            ]
        })
        self.assertEqual(ace_plan["bundle"]["cue"], ["audio.wav", "audio.json"])

        moss_plan = main.plan({"goal": "audio", "engine": "moss", "prompt": "Rain on tin roof", "seconds": 2, "seed": 5})
        self.assertEqual(moss_plan["steps"][0]["kind"], "sfx_moss")
        with self.assertRaisesRegex(ValueError, "sfx only"):
            main.plan({"goal": "audio", "engine": "moss", "mode": "music", "prompt": "Song"})

        # Repair modes parity with inpaint, outpaint, img2img
        src, mask = self.rel("src.png"), self.rel("mask.png")
        own = {key: value for key, value in SDXL.items() if key != "size"}
        cases = [
            ("inpaint", {"input": src, "mask": mask, "prompt": "Patch stone", **own}),
            ("outpaint", {"input": src, "pad": [64, 0, 64, 0], "prompt": "Extend stone", **own}),
            ("img2img", {"input": src, "input_tint": "#446688", "prompt": "Weather stone", **own}),
        ]
        for alias, opts in cases:
            a_step = main.plan({"goal": alias, "seed": 29, **opts})["steps"][0]
            r_step = main.plan({"goal": "repair", "mode": alias, "seed": 29, **opts})["steps"][0]
            self.assertEqual(
                visual.repair_graph(a_step, Path(".")),
                visual.repair_graph(r_step, Path(".")),
            )
            self.assertEqual(
                {k: v for k, v in a_step.items() if k != "kind"},
                {k: v for k, v in r_step.items() if k not in ("kind", "mode")},
            )

        # CPU recolor works on repair with mode=img2img without prompt
        recolor_plan = main.plan({
            "steps": [{
                "id": "rec",
                "kind": "repair",
                "mode": "img2img",
                "input": src,
                "recolor": [{"name": "trim", "mask": mask, "color": "#225588"}],
                "seed": 3,
            }, {
                "id": "up",
                "kind": "upscale",
                "method": "esrgan",
                "input": "@rec/retouched.png",
                "seed": 3,
            }]
        })
        self.assertEqual(recolor_plan["needs"], ["cpu", "comfy/upscale"])

        # Conflicting mode on alias or wrong-mode field on repair fails cleanly
        with self.assertRaisesRegex(ValueError, "sets mode=inpaint"):
            main.plan({"goal": "inpaint", "mode": "outpaint", "input": src, "mask": mask, "prompt": "x"})
        with self.assertRaisesRegex(ValueError, "incompatible with repair mode outpaint"):
            main.plan({"goal": "repair", "mode": "outpaint", "input": src, "input_tint": "#112233", "prompt": "x"})

        # Existing multi-step goals keep working unchanged
        for goal, extra in (
            ("sprite", {"prompt": "Mug", **KLEIN}),
            ("pixel", {"prompt": "Lantern", **KLEIN}),
            ("backdrop", {"prompt": "Hills", **KLEIN}),
            ("material", {"prompt": "Cobblestone", **KLEIN}),
            ("model", {"prompt": "Chair", **KLEIN}),
            ("gameprop", {"prompt": "Jug", **KLEIN}),
            ("score", {"prompt": "Piano", "bars": 4, "bpm": 90}),
            ("foley", {"prompt": "Click"}),
            ("ambienceloop", {"prompt": "Wind", "seconds": 6}),
        ):
            if goal in held.names():
                continue
            planned = main.plan({"goal": goal, "seed": 41, **extra})
            self.assertTrue(planned["ok"], goal)

    def test_route_and_describe_aliases_defaults_and_prompt_facts(self):
        code, route_all = _cli("route", "--full")
        self.assertEqual(code, 0)
        listed = {name for rows in route_all["blocks"].values() for name in rows}
        self.assertLessEqual({"image", "repaint", "foley"}, listed)
        # Only the aliases the goal catalogue names on purpose are listed beside their tools.
        self.assertEqual(listed & set(profiles.ALIAS_OF), {"inpaint", "music", "outpaint", "portrait"})

        _, char_route = _cli("route", "character", "--full")
        self.assertEqual(char_route["alias_for"], {"kind": "image", "size": [832, 1216]})

        code, desc_all = _cli("describe", "--all")
        self.assertEqual(code, 0)
        sf = desc_all["step_fields"]
        self.assertTrue({"image", "repair", "audio"} <= sf.keys())
        self.assertFalse(set(profiles.ALIAS_OF) & sf.keys())

        # Verify every requested default is visible in describe
        self.assertEqual(sf["image"]["aliases"]["background"], {"size": [1536, 864]})
        self.assertEqual(sf["image"]["aliases"]["character"], {"size": [832, 1216]})
        self.assertEqual(sf["image"]["aliases"]["portrait"], {"size": [896, 1152]})
        self.assertIn("No default", sf["image"]["choose_model"])

        self.assertEqual(sf["pose"]["defaults"]["pose"], "stand_apy")
        self.assertEqual(sf["pose"]["defaults"]["figure_scale"], 0.86)
        self.assertIn("stand_apy", sf["pose"]["implicit_skeleton"])

        self.assertEqual(sf["repair"]["defaults"]["pad"], [128, 0, 128, 0])
        self.assertEqual(sf["repair"]["defaults"]["denoise"], {"inpaint": 0.95, "outpaint": 0.88, "img2img": 0.45})

        self.assertIn("inpaint", sf["diorama"]["options"]["fill_path"])
        self.assertIn("cpu", sf["diorama"]["options"]["fill_path"])

        ace_defaults = sf["audio"]["acestep"]["defaults"]
        self.assertEqual(ace_defaults["key"], "C major")
        self.assertEqual(ace_defaults["lyrics"], "[Instrumental]")
        self.assertEqual(ace_defaults["instruction"]["repaint"], acestep.REPAINT_INSTRUCTION)
        self.assertEqual(ace_defaults["instruction"]["stems"], acestep.STEM_INSTRUCTION)

        # Explicit describe on alias works and marks alias_for
        _, out_desc = _cli("describe", "outpaint", "--full")
        self.assertEqual(out_desc["step_fields"]["outpaint"]["alias_for"],
                         {"kind": "repair", "mode": "outpaint", "denoise": 0.88})
        self.assertEqual(out_desc["step_fields"]["outpaint"]["defaults"]["pad"], [128, 0, 128, 0])

        # Verify per-engine prompt facts cover all required engines with no templates
        seen_facts = {}
        for kind in ("image", "repair", "pose", "edit", "audio", "voice", "video", "guidedvideo"):
            seen_facts.update(sf[kind].get("prompt_facts", {}))
        expected_engines = {
            "klein", "sdxl", "anime", "zimage", "animagine", "qwenedit", "flux1", "krea2", "chroma", "sd15",
            "acestep_base", "acestep_xl", "stable_audio", "acestep", "moss", "kokoro", "qwen",
            "ti2v", "vace", "vace14", "a14b",
        }
        self.assertEqual(set(seen_facts), expected_engines)
        for eng, text in seen_facts.items():
            self.assertIn("Licence:", text, eng)
            self.assertNotIn("{prompt}", text, eng)

    def test_overridable_fixed_prompts_and_defaults(self):
        # 1. ACE-Step edit instructions
        self.assertEqual(ace_edit.instruction(""), acestep.REPAINT_INSTRUCTION)
        self.assertEqual(ace_edit.instruction("drums"), "Generate the DRUMS track based on the audio context:")
        self.assertEqual(ace_edit.instruction("bass", "Isolate {track} layer:"), "Isolate BASS layer:")
        self.assertEqual(ace_edit.instruction("", "Custom repaint instruction:"), "Custom repaint instruction:")
        ace_edit_step = main.plan({
            "steps": [{
                "id": "ed",
                "kind": "audio",
                "engine": "acestep",
                "mode": "repaint",
                "input": self.rel("cue.wav"),
                "region": [0.2, 1.0],
                "prompt": "Warm pad",
                "instruction": "Smoothly bridge the masked bars:",
                "seed": 7,
            }]
        })["steps"][0]
        self.assertEqual(ace_edit_step["instruction"], "Smoothly bridge the masked bars:")

        # 3. lookreview prompt & embed_prompt
        _, desc_lr = _cli("describe", "lookreview", "--field", "prompt")
        self.assertEqual(look_run.DEFAULT_PROMPT, desc_lr["option"]["default"])
        self.assertEqual(
            look_run.build_prompt({}, {"brief": "Warm torch"}),
            look_run.DEFAULT_PROMPT + ' Brief: {"brief": "Warm torch"}',
        )
        self.assertEqual(
            look_run.build_prompt({"prompt": "Score candidate vs {brief} now."}, {"brief": "Warm torch"}),
            'Score candidate vs {"brief": "Warm torch"} now.',
        )

        # 4. copyreview & lookreview embed_prompt
        _, desc_cr = _cli("describe", "copyreview", "--field", "embed_prompt")
        self.assertEqual("Represent the user's input.", desc_cr["option"]["default"])
        self.assertEqual(copy_search.embed_messages({})[0]["content"][0]["text"], "Represent the user's input.")
        self.assertEqual(
            copy_search.embed_messages({"embed_prompt": "Embed game sprite silhouette."})[0]["content"][0]["text"],
            "Embed game sprite silhouette.",
        )

        # 5. score goal tempo_suffix
        default_score = main.plan({"goal": "score", "prompt": " Chamber strings", "bars": 4, "bpm": 100, "seed": 5})
        self.assertTrue(default_score["steps"][0]["prompt"].endswith(
            ". Steady 100 BPM, 4 beats per bar, seamless 4-bar loop."
        ))
        custom_score = main.plan({
            "goal": "score", "prompt": "Chamber strings", "bars": 8, "bpm": 120, "beats_per_bar": 3,
            "tempo_suffix": " [{bpm}bpm {meter}/4 {bars}b]", "seed": 5,
        })
        self.assertEqual(custom_score["steps"][0]["prompt"], "Chamber strings [120bpm 3/4 8b]")
        bare_score = main.plan({
            "goal": "score", "prompt": "Chamber strings", "bars": 4, "bpm": 90,
            "tempo_suffix": "", "seed": 5,
        })
        self.assertEqual(bare_score["steps"][0]["prompt"], "Chamber strings")

    def test_fixed_backend_labels(self):
        self.assertEqual(registry.PLUGINS["videodepth"]["backend"], "python")
        self.assertEqual(registry.PLUGINS["maskparts"]["backend"], "comfy")
        self.assertEqual(registry.PLUGINS["mocap"]["backend"], "blender+onnx")

        _, vd_route = _cli("route", "videodepth", "--full")
        self.assertEqual(vd_route["requires"]["backends"], ["cuda"])
        self.assertEqual(registry.needs({"kind": "videodepth", "engine": "da3"})["group"], "comfy/depth")
        self.assertEqual(registry.needs({"kind": "videodepth", "device": "cpu"})["group"], "cpu")

        _, mp_route = _cli("route", "maskparts", "--full")
        self.assertEqual(mp_route["requires"]["server"], "comfyui")
        self.assertEqual(mp_route["requires"]["backends"], ["comfy/sdxl"])

        if "mocap" not in held.names():
            _, mc_route = _cli("route", "mocap", "--full")
            self.assertEqual(mc_route["requires"]["backends"], ["blender", "onnx"])

    def test_gallery_groups_merged_tools_with_former_kind_sections(self):
        home = self.tmp / "gallery_home"
        (home / "output").mkdir(parents=True)
        (home / "output/sample.png").write_bytes(_png_bytes(16, 16))
        (home / "output/sample.wav").write_bytes(_wav48_bytes(1))

        def write_showcase(kind, title, media_leaf):
            path = home / "output/showcase" / kind / "showcase.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            doc = {
                "kind": kind,
                "title": title,
                "summary": f"Summary for {kind}.",
                "examples": [{
                    "id": "ex1",
                    "use_case": f"{kind} example",
                    "style": "Clean",
                    "caption": f"Caption for {kind}",
                    "result": "works",
                    "inputs": [],
                    "outputs": [{"path": f"output/{media_leaf}", "label": media_leaf}],
                }],
            }
            raw = json.dumps(doc).encode()
            path.write_bytes(raw)
            return path, raw

        files = [
            write_showcase("character", "Characters", "sample.png"),
            write_showcase("icon", "Icons", "sample.png"),
            write_showcase("sfx", "Sound effects", "sample.wav"),
            write_showcase("music", "Music cues", "sample.wav"),
            write_showcase("inpaint", "Inpainting", "sample.png"),
            write_showcase("outpaint", "Outpainting", "sample.png"),
        ]

        shelf = showcase.Shelf(home, review_index.TYPES)
        self.assertTrue(shelf.update())
        # Raw showcase shelf preserves original folder keys
        self.assertEqual(set(shelf.entries), {"character", "icon", "sfx", "music", "inpaint", "outpaint"})

        live = review_server.Showcase(home, shelf)
        self.assertEqual(set(live.kinds), {"image", "audio", "repair"})
        self.assertEqual([s["kind"] for s in live.kinds["image"]["sections"]], ["character", "icon"])
        self.assertEqual([s["kind"] for s in live.kinds["audio"]["sections"]], ["sfx", "music"])
        self.assertEqual([s["kind"] for s in live.kinds["repair"]["sections"]], ["inpaint", "outpaint"])
        self.assertEqual({item["key"] for item in live.items.values()}, {
            "showcase/character/ex1", "showcase/icon/ex1",
            "showcase/sfx/ex1", "showcase/music/ex1",
            "showcase/inpaint/ex1", "showcase/outpaint/ex1",
        })

        # Static HTML gallery groups merged tools with former-kind sections and leaves showcase files untouched
        built = gallery.build(home=home, include_worktrees=False)
        html_doc = Path(built["path"]).read_text(encoding="utf-8")
        for tool in ("image", "audio", "repair"):
            self.assertIn(f'data-kind="{tool}"', html_doc)
        for sec in ("character", "icon", "sfx", "music", "inpaint", "outpaint"):
            self.assertIn(f'data-section="{sec}"', html_doc)
        for path, raw in files:
            self.assertEqual(path.read_bytes(), raw)


class AceEditSamplerTests(unittest.TestCase):
    """Offline checks on the ACE-Step sampler, with torch and the pinned core replaced by doubles."""

    def sample(self, lego=False):
        """Run one sampling pass and hand back the doubles the sampler called into."""
        frames = np.zeros((1, 800, 8))
        torch = mock.MagicMock()
        core = types.ModuleType("comfy")
        core.model_management = mock.MagicMock()
        model = mock.MagicMock()
        model.load_device = "cuda:0"
        model.model.model_sampling.sigma.return_value = []
        dit = model.model.diffusion_model
        dit.encoder.return_value = (mock.MagicMock(), None)
        embeddings = {"cond": mock.MagicMock(), "conditioning_lyrics": mock.MagicMock()}
        for value, sent in zip(embeddings.values(), ("text", "lyrics")):
            value.to.return_value = sent
        silence = mock.MagicMock()
        moved = mock.MagicMock()
        moved.__getitem__.side_effect = frames.__getitem__
        silence.to.return_value = moved
        with mock.patch.dict(sys.modules, {"torch": torch, "comfy": core}):
            ace_edit.sample(model, embeddings, mock.MagicMock(), silence, mock.MagicMock(), 17, lego)
        return types.SimpleNamespace(torch=torch, core=core, model=model, dit=dit)

    def test_sampler_loads_the_model_and_conditions_on_both_embeddings(self):
        seen = self.sample()
        seen.core.model_management.load_model_gpu.assert_called_once_with(seen.model)
        passed = seen.dit.encoder.call_args.kwargs
        self.assertEqual((passed["text_hidden_states"], passed["lyric_hidden_states"]), ("text", "lyrics"))

    def test_sampler_timbre_is_the_first_750_silence_frames(self):
        seen = self.sample()
        self.assertEqual(seen.dit.encoder.call_args.kwargs["refer_audio_acoustic_hidden_states_packed"].shape,
                         (1, 750, 8))

    def test_sampler_joins_the_mask_on_the_feature_axis(self):
        torch = self.sample().torch
        torch.cat.assert_called_once()
        self.assertEqual(torch.cat.call_args.kwargs["dim"], -1)

    def test_lego_sampler_takes_32_steps(self):
        self.sample(lego=True).torch.linspace.assert_called_once_with(1, 0, 33, device="cuda:0")


class AceEditWorkerTests(unittest.TestCase):
    """Offline checks on the source-edit worker: device binding, the VRAM floor and its report."""

    def setUp(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        td = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)
        self.dest = self.tmp / "worker"
        self.dest.mkdir()
        self.core = self.tmp / "core"
        self.core.mkdir()

    def worker(self, spec, *, available=True, count=1, has_count=True, free_mib=16384,
               peak_bytes=2048 * 2**20, seconds=1.25):
        """Run ace_edit.main() against a fake pinned core and report the paths, calls and file it left."""
        if spec["device"] != "cpu":
            spec = {**spec, "weights": {"checkpoint": "fixture.safetensors"}}
        cuda = {
            "is_available": lambda: available,
            "mem_get_info": mock.Mock(side_effect=lambda *args: (free_mib * 2**20, 16 * 2**30)),
            "max_memory_allocated": mock.Mock(return_value=peak_bytes),
            "set_device": mock.Mock(),
        }
        if has_count:
            cuda["device_count"] = mock.Mock(return_value=count)
        torch = mock.MagicMock()
        torch.cuda = types.SimpleNamespace(**cuda)
        torch.inference_mode.return_value = contextlib.nullcontext()
        core = types.ModuleType("comfy")
        cli = types.ModuleType("comfy.cli_args")
        cli.args = types.SimpleNamespace(cpu=False)
        before = list(sys.path)
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(spec))), \
                mock.patch.object(sys, "argv", ["ace_edit.py", str(self.dest)]), \
                mock.patch.dict(sys.modules, {"torch": torch, "comfy": core, "comfy.cli_args": cli}), \
                mock.patch.object(ace_edit, "runtime_path", return_value=self.core) as runtime, \
                mock.patch.object(ace_edit, "render_lock", return_value=contextlib.nullcontext()) as lock, \
                mock.patch("setup_settings.configured_gpu_device", return_value=None), \
                mock.patch.object(ace_edit, "run", return_value=seconds) as run, \
                mock.patch("step_measure.process_peak", return_value=5120.0) as measured, \
                mock.patch("step_measure.peak") as recorded:
            try:
                ace_edit.main()
                added = sys.path[len(before):]
            finally:
                sys.path[:] = before
        report = self.dest / "inference.json"
        return types.SimpleNamespace(torch=torch, args=cli.args, runtime=runtime, lock=lock, run=run,
                                      recorded=recorded, measured=measured, added=added,
                                      text=report.read_text() if report.exists() else None)

    def test_cpu_worker_forces_cpu_and_reports_cpu(self):
        seen = self.worker({"device": "cpu"}, seconds=0.5)
        self.assertTrue(seen.args.cpu)
        seen.lock.assert_not_called()
        self.assertEqual(seen.run.call_args.args, ({"device": "cpu"}, self.dest, "cpu"))
        self.assertEqual(seen.text, json.dumps({"device": "cpu", "inference_seconds": 0.5,
                                                "peak_allocated_bytes": 0}) + "\n")

    def test_gpu_worker_binds_its_ordinal_and_reports_the_cuda_peak(self):
        seen = self.worker({"device": "cuda:1"}, count=2, seconds=2.5, peak_bytes=4096 * 2**20)
        seen.torch.cuda.mem_get_info.assert_called_once_with(1)
        seen.torch.cuda.set_device.assert_called_once_with(1)
        seen.lock.assert_called_once_with(vram_mib=8192, warm_weights=(self.core,))
        self.assertEqual(seen.run.call_args.args[2], "cuda")
        seen.measured.assert_called_once_with(seen.torch, 1)
        seen.recorded.assert_called_once_with(5120.0)     # the whole process, not torch's 4096
        self.assertEqual(seen.text, json.dumps({"device": "cuda:1", "inference_seconds": 2.5,
                                                "peak_allocated_bytes": 4096 * 2**20}) + "\n")

    def test_gpu_worker_refuses_below_the_8192_mebibyte_floor(self):
        with self.assertRaisesRegex(RuntimeError, "require 8192 MiB free VRAM"):
            self.worker({"device": "cuda"}, free_mib=8191)
        for free_mib in (8192, 9000, 10000):
            with self.subTest(free_mib=free_mib):
                self.worker({"device": "cuda"}, free_mib=free_mib)

    def test_worker_refuses_cuda_when_the_host_has_no_cuda_device(self):
        with self.assertRaisesRegex(RuntimeError, "no CUDA device"):
            self.worker({"device": "cuda"}, available=False, count=3)

    def test_worker_assumes_one_gpu_when_the_core_cannot_report_a_count(self):
        seen = self.worker({"device": "cuda"}, has_count=False)
        self.assertEqual(json.loads(seen.text)["device"], "cuda:0")

    def test_worker_assumes_one_gpu_when_the_reported_count_is_not_a_number(self):
        seen = self.worker({"device": "cuda"}, count="unknown")
        self.assertEqual(json.loads(seen.text)["device"], "cuda:0")

    def test_worker_puts_the_pinned_core_and_its_virtualenv_on_the_path(self):
        seen = self.worker({"device": "cpu"})
        seen.runtime.assert_called_once_with("comfyui")
        for entry in [str(self.core), *site.getsitepackages([str(self.core / ".venv")])]:
            self.assertIn(entry, seen.added)


if __name__ == "__main__":
    unittest.main()
