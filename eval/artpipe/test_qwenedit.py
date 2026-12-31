"""Offline checks for the optional Qwen-Image-Edit engine on the edit kind."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import comfy_graphs
import contract
import model_profiles as profiles
import model_registry as models
import steer


def nodes(graph, kind):
    return [n["inputs"] for n in graph.values() if n["class_type"] == kind]


class QwenEditTests(unittest.TestCase):
    def test_graph_uses_every_image_and_the_distilled_sampler(self):
        job = dict(kind="edit", engine="qwenedit", input="$hero", references=["$cape"], prompt="Stand in an A-pose",
                   seed=23, width=832, height=1216)
        graph = comfy_graphs.build(job)
        self.assertEqual([n["image"] for n in nodes(graph, "LoadImage")], ["$hero", "$cape"])
        lora, = nodes(graph, "LoraLoaderModelOnly")
        self.assertEqual(lora["strength_model"], 1.0)
        sampler, = nodes(graph, "KSampler")
        self.assertEqual((sampler["steps"], sampler["cfg"], sampler["seed"]), (4, 1.0, 23))
        latent, = nodes(graph, "EmptySD3LatentImage")
        self.assertEqual((latent["width"], latent["height"]), (832, 1216))
        texts = nodes(graph, "TextEncodeQwenImageEditPlus")
        self.assertTrue(any(t["prompt"].endswith("Stand in an A-pose") for t in texts))
        self.assertTrue(all({"image1", "image2"} <= t.keys() for t in texts))
        self.assertFalse(nodes(graph, "CLIPTextEncode"))
        encoder, = nodes(graph, "CLIPLoader")
        self.assertEqual(encoder["type"], "qwen_image")

    def test_contract_keeps_klein_the_default_and_rejects_unsupported_options(self):
        self.assertEqual(profiles.FAMILIES["edit"][0], "klein")
        contract.settings(dict(kind="edit", engine="qwenedit", input="$a", prompt="x"))
        with self.assertRaises(ValueError):
            contract.settings(dict(kind="edit", engine="sdxl", input="$a", prompt="x"))
        with self.assertRaises(ValueError):
            comfy_graphs.build(dict(kind="edit", engine="qwenedit", input="$a", prompt="x", seed=1,
                                    regions=[dict(reference="$b", mask="$m")]))
        with self.assertRaises(ValueError):
            comfy_graphs.build(dict(kind="edit", engine="qwenedit", input="$a", references=["$b", "$c", "$d"],
                                    prompt="x", seed=1))
        self.assertEqual(steer.backend(dict(kind="edit", engine="qwenedit")), "comfy/qwenedit")

    def test_distill_false_drops_the_speed_lora_and_uses_the_official_schedule(self):
        job = dict(kind="edit", engine="qwenedit", input="$hero", prompt="Stand in an A-pose", seed=5,
                   width=832, height=1216, distill=False)
        graph = comfy_graphs.build(job)
        self.assertFalse(nodes(graph, "LoraLoaderModelOnly"))
        sampler, = nodes(graph, "KSampler")
        self.assertEqual((sampler["steps"], sampler["cfg"]), (40, 4.0))
        sampler, = nodes(comfy_graphs.build(dict(job, steps=30, cfg=2.5)), "KSampler")
        self.assertEqual((sampler["steps"], sampler["cfg"]), (30, 2.5))

    def test_contract_allows_cfg_only_without_the_speed_lora(self):
        def step(**kw):
            contract.step(dict(id="e", kind="edit", engine="qwenedit", input="$a", prompt="x", **kw), {},
                          lambda p: Path(p), {})

        for bad in (dict(cfg=4.0), dict(distill="no"), dict(distill=True, cfg=4.0)):
            with self.assertRaises(ValueError, msg=bad):
                step(**bad)
        with self.assertRaises(ValueError):
            contract.step(dict(id="e", kind="edit", input="$a", prompt="x", distill=False), {}, lambda p: Path(p), {})
        step(distill=False, cfg=4.0, steps=40)

    def test_separately_obtained_copy_keeps_its_own_terms(self):
        db = models.Registry()
        rows = {r["path"]: r for r in db.rows}
        anima = db.component(rows["comfyui/models/vae/qwen_image_vae.safetensors"])
        apache = db.component(rows["comfyui/models/vae/qwen_image_vae_comfyorg.safetensors"])
        self.assertEqual(anima["sha256"], apache["sha256"])
        self.assertEqual((anima["id"], anima["commercial_use"]), ("anima.vae", "no"))
        self.assertEqual((apache["id"], apache["commercial_use"], apache["license"]),
                         ("qwen-image.vae", "yes", "apache-2.0"))
        result = db.resolve("qwenedit")
        self.assertEqual((result["commercial_use"], result["commercial_outputs"]), ("yes", "yes"))
        self.assertNotIn("anima.vae", {c["id"] for c in result["components"]})
        # The generated licence table lists the copy under its own terms, and Anima's rows stay NC.
        table = models.model_table(db).splitlines()
        vae, = [line for line in table if "`qwen-image.vae`" in line]
        self.assertIn("(https://huggingface.co/Comfy-Org/Qwen-Image)", vae)
        self.assertNotIn("CircleStone", vae)
        self.assertTrue(all("circlestone" in line for line in table if "`anima.vae`" in line))


if __name__ == "__main__":
    unittest.main()
