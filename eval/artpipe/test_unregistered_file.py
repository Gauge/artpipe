"""A weight file that lies on disk but is registered nowhere: plan and doctor say so, and their command mends it."""
import json
import os
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILE = "own folder/Some Painter 2.safetensors"


def weights(path):
    names = {"model.diffusion_model.input_blocks.0.0.weight": [2, 2], "model.diffusion_model.label_emb.0.0.weight": [2, 2],
             "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight": [2, 2],
             "conditioner.embedders.1.model.ln_final.weight": [2, 2], "first_stage_model.decoder.conv_in.weight": [2, 2]}
    head = json.dumps({name: {"dtype": "F16", "shape": shape, "data_offsets": [8 * at, 8 * at + 8]}
                       for at, (name, shape) in enumerate(names.items())}).encode()
    path.parent.mkdir(parents=True)
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"\0" * 8 * len(names))


class UnregisteredFile(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        weights(self.home / "comfyui/models/checkpoints" / FILE)
        self.env = {**os.environ, "ARTPIPE_HOME": str(self.home), "CUDA_VISIBLE_DEVICES": ""}
        self.job = {"steps": [{"id": "draft", "kind": "image", "engine": "sdxl", "checkpoint": FILE, "prompt": "a red barn",
                               "width": 832, "height": 1216, "steps": 25, "cfg": 6.5, "sampler": "dpmpp_2m",
                               "scheduler": "karras", "seed": 1}]}

    def art(self, *words):
        done = subprocess.run([sys.executable, str(ROOT / "art.py"), *words], cwd=self.home, env=self.env,
                              capture_output=True, text=True, timeout=120)
        return json.loads(done.stdout or done.stderr)

    def test_the_command_of_plan_and_doctor_registers_the_file_and_the_job_stays_as_it_is(self):
        job = json.dumps(self.job)
        plan, doctor = self.art("plan", job), self.art("doctor", "--job", job)
        for report in (plan, doctor):
            row, = report["runnability"]
            self.assertNotEqual(row["verdict"], "now")
            said = " ".join(report["warnings"]) + row["reason"]
            self.assertIn("Some Painter 2.safetensors", said)
            self.assertEqual({part.split()[1] for part in said.split("./art register ")[1:]}, {"sdxl"})     # for no other engine
        self.assertEqual(plan["fix_cmd"], doctor["fix_cmd"].split(" && ")[0])
        self.assertFalse(doctor["ok"])
        words = shlex.split(plan["fix_cmd"])
        self.assertEqual(words[:4], ["./art", "register", "some-painter-2", "sdxl"])
        self.assertEqual(json.loads(words[4]), {"files": {"checkpoint": FILE}})

        self.assertTrue(self.art(*words[1:])["ok"])
        after = self.art("plan", job)
        self.assertNotIn("register", json.dumps([after.get("warnings"), after["runnability"], after.get("fix_cmd")]))
        listed = self.art("install", "--dry-run", "--job", job)
        self.assertNotIn("unregistered_models", listed)
        self.assertTrue(all(row["sha256"] and row["state"] == "present" for row in listed["checks"]))

        # What the run itself asks before it starts.
        asked = ("import json, sys; sys.path.insert(0, sys.argv[1]); import model_registry, steer; "
                 "models = model_registry.Registry(); files = steer.dependencies(json.loads(sys.argv[2])['steps'], models.rows)['files']; "
                 "print(json.dumps([row['verification'] for row in model_registry.Verifier(models).verify(files)[0]]))")
        ran = subprocess.run([sys.executable, "-c", asked, str(ROOT / "tools/artpipe"), job], cwd=self.home, env=self.env,
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(json.loads(ran.stdout or "null"), ["verified"], ran.stderr[-900:])

    def test_when_only_the_pin_is_lacking_the_file_and_its_command_are_the_whole_answer(self):
        sys.path.insert(0, str(ROOT / "tools/artpipe"))
        import installation

        plan = object.__new__(installation.Plan)
        row = {"path": "comfyui/models/checkpoints/" + FILE, "group": "sdxl", "own": True}
        plan.unregistered, plan.problems = [row], [row["path"]]
        said = plan.unregistered_only()
        self.assertIn(row["path"], said)
        self.assertIn("./art register some-painter-2 sdxl ", said)
        plan.problems = [row["path"], "comfyui"]
        self.assertIsNone(plan.unregistered_only())
        plan.unregistered, plan.problems = [], []
        self.assertIsNone(plan.unregistered_only())


if __name__ == "__main__":
    unittest.main()
