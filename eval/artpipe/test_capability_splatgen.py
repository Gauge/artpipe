import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from PIL import Image

import main
import mesh_subject
import numpy as np
import registry
from capabilities.splatgen import plan
from capabilities.splatgen.run import SH, dark_rim, graph, lifted, restore, run


def kinds(nodes):
    return [n["class_type"] for n in nodes.values()]


class SplatgenTests(unittest.TestCase):
    def step(self, **extra):
        return registry.normalize({"kind": "splatgen", "seed": 5, "input": "a.png", **extra})

    def test_count_must_fit_the_decoder(self):
        plan.validate(self.step(gaussians=65536))
        with self.assertRaisesRegex(ValueError, "multiple of 32"):
            plan.validate(self.step(gaussians=65537))

    def test_every_file_in_the_graph_is_pinned_and_seed_and_count_reach_it(self):
        nodes = graph({"seed": 5, "gaussians": 32768}, "a.png")
        used = {v for n in [*nodes.values(), *mesh_subject.graph(None, "a.png").values()] for v in n["inputs"].values()
                if isinstance(v, str) and v.endswith(".safetensors")}
        self.assertEqual(used, set(plan.FILES.values()))
        rows = plan.weights({}, main.read_job("workflows/artpipe/weights.lock.json"))
        self.assertEqual({r["path"].rsplit("/", 1)[-1] for r in rows}, used)
        self.assertTrue(all(len(r["sha256"]) == 64 for r in rows))
        by_kind = {n["class_type"]: n["inputs"] for n in nodes.values()}
        self.assertEqual(by_kind["KSampler"]["seed"], 5)
        self.assertEqual(by_kind["VAEDecodeTripoSplat"]["num_gaussians"], 32768)

    def test_run_cuts_out_an_opaque_picture_lifts_a_dark_subject_and_refuses_an_empty_one(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            seen = []

            def render(nodes):
                seen.append(kinds(nodes))
                if "SaveImage" in seen[-1]:
                    raw = dest / "raw.png"
                    self.picture((200, 90, 90), foot=(9, 9, 9)).save(raw)
                else:
                    raw = dest / "raw.ply"
                    self.ply(raw, [0.5, 0.5, 0.5])
                return raw

            step = {"seed": 5, "gaussians": 32768, "input": dest / "in.png"}
            with patch("capabilities.splatgen.run.preview.render", return_value=(None, {"count": 1})) as look:
                for picture, passes, lift in ((self.picture((200, 90, 90)).convert("RGB"), 2, True),
                                              (self.picture((200, 90, 90), foot=(9, 9, 9)), 1, True),
                                              (self.picture((200, 90, 90)), 1, False), (self.picture((9, 9, 9)), 1, False)):
                    picture.save(step["input"])
                    seen.clear()
                    self.assertEqual(run(step, dest, Path, render), dest / "object.ply")
                    self.assertEqual(len(seen), passes)
                    self.assertEqual("RemoveBackground" in seen[0], passes == 2)
                    self.assertIs(json.loads((dest / "splatgen.json").read_text())["lifted"], lift)
            self.assertEqual(look.call_args.args[0]["up"], "-y")
            Image.new("RGBA", (8, 8)).save(step["input"])
            with self.assertRaisesRegex(ValueError, "fully transparent"):
                run(step, dest, Path, render)

    def test_a_dark_generated_scan_gets_a_visible_preview_without_changing_the_scan(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            source, raw = dest / "in.png", dest / "raw.ply"
            self.picture((9, 9, 9)).save(source)
            scan = b"generated scan"
            raw.write_bytes(scan)
            points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]], float)
            data = (points, np.full((4, 3), .05), np.tile([1., 0, 0, 0], (4, 1)), np.full((4, 3), .03), np.ones(4))
            with patch("capabilities.splatgen.run.preview.read_scan", return_value=data):
                path = run(self.step(input=source), dest, Path, lambda nodes: raw)
            self.assertEqual(path.read_bytes(), scan)
            facts = json.loads((dest / "splatgen.json").read_text())
            self.assertEqual(facts["preview"]["background"], "#a0a0a0")
            with Image.open(dest / "preview.webp") as im:
                self.assertEqual(im.convert("RGB").getpixel((0, 0)), (160, 160, 160))

    def test_the_lift_is_taken_out_of_the_colours_again(self):
        rgba = np.asarray(self.picture((20, 100, 240)))
        self.assertEqual(dark_rim(rgba), 0)
        up = lifted(rgba)[32, 32, :3] / 255
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.ply"
            self.ply(path, up)
            size = path.stat().st_size
            restore(path)
            self.assertEqual(path.stat().st_size, size)
            got = 0.5 + SH * np.frombuffer(path.read_bytes()[-16:], "<f4")
            np.testing.assert_allclose(got[:3] * 255, [20, 100, 240], atol=1)
            self.assertEqual(np.frombuffer(path.read_bytes()[-4:], "<f4")[0], 7)

    @staticmethod
    def picture(colour, foot=None):
        im = Image.new("RGBA", (64, 64))
        im.paste((*colour, 255), (12, 12, 52, 52))
        if foot:
            im.paste((*foot, 255), (12, 44, 52, 52))
        return im

    @staticmethod
    def ply(path, rgb):
        fields = "".join(f"property float {n}\n" for n in ("f_dc_0", "f_dc_1", "f_dc_2", "opacity"))
        head = f"ply\nformat binary_little_endian 1.0\nelement vertex 1\n{fields}end_header\n"
        path.write_bytes(head.encode() + np.array([*((np.asarray(rgb) - 0.5) / SH), 7], "<f4").tobytes())


if __name__ == "__main__":
    unittest.main()
