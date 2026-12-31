"""The estimate for a large edit follows the size of the result and the number of references, and says when nobody measured it."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import broker_runner
import capacity
import comfy_memory
import edit_memory
import job_fit
import model_profiles as profiles
import step_measure
import steer

HOST = {"ram_mib": 96000, "ram_available_mib": 80000, "device_resolution": {
    "ok": True, "device": {"id": "cuda:0", "vram_mib": 16303, "free_mib": 15800}}}


def step(**extra):
    return {"id": "e", "kind": "edit", "prompt": "Make it red.", "seed": 1, "input": "@before/image.png", **extra}


def doctor(job):
    import main
    selected = profiles.selected([job])
    return job_fit.rows([job], HOST, capacity.selections([job], main.locks(), selected), steer.backend)[0]


def graph(width, height, others=0):
    nodes = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-4b-fp8.safetensors"}},
             "2": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height}}}
    for n in range(others + 1):
        scale = {"width": width, "height": height} if not n else {"megapixels": 1.0}
        nodes |= {f"s{n}": {"class_type": "ImageScale" if not n else "ImageScaleToTotalPixels", "inputs": {"image": ["9", 0], **scale}},
                  f"v{n}": {"class_type": "VAEEncode", "inputs": {"pixels": [f"s{n}", 0]}}}
        for side in "pn":       # the positive and the negative branch look at the same picture
            nodes[side + str(n)] = {"class_type": "ReferenceLatent", "inputs": {"latent": [f"v{n}", 0]}}
    return nodes


class EditMemory(unittest.TestCase):
    def test_an_estimate_never_falls_when_the_size_or_the_references_grow(self):
        for model in edit_memory.PEAKS:
            last = 0
            for side in range(256, 3073, 128):
                rows = [edit_memory.need(model, (side, side, bool(n), max(0, n - 1)))["vram_mib"] for n in (0, 1, 2, 4)]
                self.assertEqual(rows, sorted(rows))
                self.assertGreaterEqual(rows[1], last)
                last = rows[1]

    def test_a_size_that_was_read_carries_no_note_and_another_one_does(self):
        self.assertNotIn("note", edit_memory.need("klein", (2048, 1152, 1, 0)))
        large = edit_memory.need("klein", (3072, 3072, 1, 0), 16303)
        self.assertFalse(large["measured"])
        self.assertIn("no measurement for 3072x3072", large["note"])
        w, h = large["fits"]
        self.assertLessEqual(edit_memory.need("klein", (w, h, 1, 0), 16303)["vram_mib"], 16303)
        self.assertIsNone(edit_memory.need("klein", (1024, 1024, 1, 0), 8192))       # nobody read an 8 GB card
        self.assertIsNone(edit_memory.need("something-else", (1024, 1024, 1, 0)))

    def test_the_doctor_names_the_missing_measurement_and_the_size_that_fits_without_refusing(self):
        usual, wide, large = doctor(step()), doctor(step(width=2048, height=1152)), doctor(step(width=3072, height=3072, references=["@a", "@b"]))
        self.assertNotIn("no measurement", usual["reason"])
        self.assertGreaterEqual(wide["vram_mib"], usual["vram_mib"])
        self.assertGreater(large["vram_mib"], wide["vram_mib"])
        self.assertIn("no measurement for 3072x3072 with 3 pictures", large["reason"])
        self.assertIn("fits this card", large["reason"])
        self.assertEqual(large["verdict"], "here")
        self.assertEqual(len(large["fits_size"]), 2)

    def test_a_model_without_its_own_record_takes_the_reading_and_not_the_size_of_its_files(self):
        row = doctor(step(model="klein-9b"))
        self.assertLess(row["vram_mib"], 16303)
        self.assertIn("highest peak of runs", row["memory_source"])
        for model in ("klein", "klein-9b", "klein-base-4b"):
            needs = [doctor(step(model=model, width=side, height=side))["vram_mib"] for side in (512, 1024, 1120, 1536, 2048)]
            self.assertEqual(needs, sorted(needs), model)

    def test_the_queue_estimate_follows_the_size_and_keeps_the_main_memory_figure(self):
        import main

        def estimate(width, height, others=0, kind="edit"):
            return broker_runner.estimate({**step(), "kind": kind}, graph(width, height, others), Path("runtime"),
                                          {"devices": [{"name": "cuda:0", "vram_total": 16303 * 2**20}]}, main.locks)["resources"]
        with mock.patch.object(comfy_memory, "batches", return_value=[]):
            usual, large = estimate(1024, 1024), estimate(3072, 3072, 2)
        self.assertGreater(large["vram_mib"], usual["vram_mib"])
        self.assertEqual(large["ram_mib"], usual["ram_mib"])
        self.assertEqual(large["source"], "edit_size")

    def test_a_supplied_graph_is_read_for_its_size_and_references(self):
        self.assertEqual(edit_memory.graph_shape(graph(2048, 1152, 2)), ("klein", (2048, 1152, 1, 2)))
        self.assertIsNone(edit_memory.graph_shape({"1": graph(64, 64)["1"]}))
        with tempfile.TemporaryDirectory() as tmp, mock.patch("paths.code_root", Path(tmp).resolve()):
            (Path(tmp) / "g.json").write_text(json.dumps(graph(3072, 3072)))
            row, = job_fit.rows([{"id": "g", "kind": "comfygraph", "graph": "g.json"}], HOST, [], steer.backend)
        self.assertIn("no measurement for 3072x3072", row["reason"])

    def test_a_reading_is_not_reused_for_another_size_of_the_same_path(self):
        with tempfile.TemporaryDirectory(dir=profiles.runtime_home) as tmp:
            tmp = Path(tmp).resolve()
            job = step(input="in.png")
            seen = set()
            with mock.patch("paths.code_root", tmp):
                for size in ((512, 512), (1024, 640), (1024, 640)):
                    Image.new("RGB", size).save(tmp / "in.png")
                    seen.add((comfy_memory._cache(tmp, job, {}, {}).name, next(step_measure.identities([job], steer.backend, tmp))[3]))
                self.assertEqual(edit_memory.shape(job), (1024, 640, 1, 0))
            self.assertEqual(len(seen), 2)
            self.assertIn("canvas", json.loads(sorted(x[1] for x in seen)[0])[0])


if __name__ == "__main__":
    unittest.main()
