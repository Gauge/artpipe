"""Offline checks for the editable ComfyUI templates and managed starts."""

import json
from itertools import combinations
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(Path(__file__).parent))

import comfy_launch
import comfy_layout
import comfy_server
import comfy_templates as make
import comfy_workflows
import smoke_guided_windows as smoke

SCHEMA = json.loads((Path(__file__).parent / "fixtures/comfy_template_schema.json").read_text(encoding="utf-8"))


class Templates(unittest.TestCase):
    def test_every_template_matches_the_production_graph(self):
        files = {path.stem: path for path in make.PACK.glob("*.json")}
        self.assertEqual(set(files), set(comfy_workflows.TITLES))
        self.assertEqual(set(files), {workflow.name for workflow in make.all_workflows()})
        for workflow in make.all_workflows():
            with self.subTest(workflow=workflow.name):
                doc = json.loads(files[workflow.name].read_text(encoding="utf-8"))
                self.assertEqual(doc, make.document(workflow, SCHEMA))
                self.assertFalse({"linearMode", "linearData"} & doc["extra"].keys())
                self.assertEqual(comfy_layout.wire_intrusions(doc), [])
                for a, b in combinations(doc["nodes"], 2):
                    ax, ay, ar, ab = comfy_layout.bounds(a)
                    bx, by, br, bb = comfy_layout.bounds(b)
                    self.assertFalse(max(ax, bx) < min(ar, br) and max(ay, by) < min(ab, bb),
                                     (a["id"], b["id"]))
                self.assertTrue(any(n["type"] == "MarkdownNote" and "./art install" in n["widgets_values"][0]
                                    for n in doc["nodes"]))
                by_id = {node["id"]: node for node in doc["nodes"]}
                for edge, start, slot, end, place, kind in doc["links"]:
                    self.assertIn(edge, by_id[start]["outputs"][slot]["links"])
                    self.assertEqual(by_id[end]["inputs"][place]["link"], edge)
                    self.assertEqual(by_id[end]["inputs"][place]["type"], kind)
                for node in doc["nodes"]:
                    if node["type"] not in {"Note", "MarkdownNote"}:
                        module = SCHEMA[node["type"]]["python_module"]
                        if node["type"] in make.IMAGE_LOADERS | {"ArtpipeScaleEditImage"}:
                            self.assertEqual(module, "custom_nodes.Artpipe")
                        else:
                            self.assertRegex(module, r"^(nodes$|comfy_extras\.)")
                prompt = make.prompt_from_template(doc, SCHEMA)
                active_saves = []
                for key, node in workflow.graph.data.items():
                    if by_id[int(key)]["mode"] == 4:
                        self.assertNotIn(key, prompt)
                        continue
                    self.assertEqual(prompt[key]["class_type"], node["class_type"])
                    self.assertEqual({name: prompt[key]["inputs"][name] for name in node["inputs"]}, node["inputs"])
                    if node["class_type"] in make.IMAGE_SAVERS:
                        active_saves.append(key)
                self.assertEqual(len(active_saves), 1)
                if workflow.name.startswith("Generate-"):
                    self.assertEqual(sum(n["mode"] == 4 and n["type"] == "SaveImage" for n in doc["nodes"]),
                                     1 if workflow.name == comfy_workflows.DRAFT_NAMES["sdxl"] else 2)

    def test_start_links_to_templates_the_server_offers(self):
        args = SimpleNamespace(comfy_command="start", profile="default", idle_timeout=0, startup_timeout=None)
        all_links = comfy_workflows.links(8190)
        for name, link in all_links.items():
            address = urlsplit(link)
            query = parse_qs(address.query)
            self.assertEqual(address.netloc, "127.0.0.1:8190")
            self.assertEqual(query["source"], ["Artpipe"])
            self.assertNotIn("mode", query)
            self.assertRegex(query["template"][0], r"^[a-zA-Z0-9-]+$")
            self.assertTrue((make.PACK / (query["template"][0] + ".json")).is_file())
        for offered, shown in ((list(comfy_workflows.TITLES), list(all_links)),
                               ([comfy_workflows.FOREGROUND], ["Cut out what stands in front"]), ([], [])):
            with mock.patch.object(comfy_server, "LOCAL", True), \
                    mock.patch.object(comfy_server, "start", return_value={"ok": True}), \
                    mock.patch.object(comfy_server, "api", return_value={"Artpipe": offered}):
                self.assertEqual(list(comfy_server.command(args).get("templates", {})), shown)
        with mock.patch.object(comfy_server, "start", return_value={"ok": False}):
            self.assertEqual(comfy_server.command(args), {"ok": False})

    def test_first_picture_guide_uses_the_first_templates_model(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        first = json.loads(re.search(r"./art plan '(\{[^']+\})'", readme).group(1))
        self.assertEqual(next(iter(comfy_workflows.TITLES)), comfy_workflows.DRAFT_NAMES[first["engine"]])

    def test_note_ranges_include_the_values_in_the_nodes(self):
        number = r"(\d+(?:\.\d+)?)"
        patterns = {
            "steps": rf"{number}(?: to {number})? steps",
            "denoise": rf"denoise {number} to {number}",
            "scale": rf"{number} to {number} times the source size",
            "threshold": rf"threshold of {number} to {number}",
            "refine_iterations": rf"{number} to {number} refinement iterations",
            "resolution": rf"resolution of {number} to {number} pixels",
        }
        for filename in sorted(make.PACK.glob("*.json")):
            doc = json.loads(filename.read_text(encoding="utf-8"))
            prompt = make.prompt_from_template(doc, SCHEMA)
            for group in doc["groups"]:
                _, top, _, height = group["bounding"]
                nodes = [n for n in doc["nodes"] if top < n["pos"][1] < top + height]
                note, = (n["widgets_values"][0] for n in nodes if n["type"] == "Note")
                operations = [prompt[str(n["id"])] for n in nodes if str(n["id"]) in prompt]
                values = {"steps": [], "denoise": [], "threshold": [], "refine_iterations": [], "resolution": []}
                for op in operations:
                    inputs, kind = op["inputs"], op["class_type"]
                    for name in values.keys() & inputs.keys():
                        if name != "denoise" or kind in ("BasicScheduler", "KSampler"):
                            values[name].append(inputs[name])
                if group["title"] in ("Second pass", "Enlarge"):
                    values["scale"] = [op["inputs"]["scale_by"] for op in operations if op["class_type"] == "ImageScaleBy"]
                    self.assertTrue(values["scale"])
                for name, candidates in values.items():
                    if not candidates:
                        continue
                    with self.subTest(template=filename.stem, group=group["title"], setting=name):
                        match = re.search(patterns[name], note)
                        # Draft and instruction-edit denoise is fixed at full
                        # strength. Only the repair stages describe a range for it.
                        if name == "denoise" and group["title"] in ("Draft", "Generate the change"):
                            self.assertIsNone(match)
                            continue
                        self.assertIsNotNone(match, note)
                        low, high = match.groups()
                        for value in candidates:
                            self.assertLessEqual(float(low), value)
                            self.assertLessEqual(value, float(high or low))

    def test_every_node_and_wire_can_be_followed(self):
        for filename in sorted(make.PACK.glob("*.json")):
            doc = json.loads(filename.read_text(encoding="utf-8"))
            with self.subTest(template=filename.stem):
                for node in doc["nodes"]:
                    if node["type"] not in {"Note", "MarkdownNote", *make.IMAGE_SAVERS, "PreviewImage"}:
                        self.assertTrue(any(output["links"] for output in node["outputs"]), (node["id"], node["type"]))
                points = {point["id"]: point for point in doc["extra"]["reroutes"]}
                ends = {row["id"]: row["parentId"] for row in doc["extra"]["linkExtensions"]}
                stretches = set()
                for edge, source, slot, *_ in doc["links"]:
                    path, point = [], ends.get(edge)
                    while point is not None:
                        path.append(points[point]["pos"])
                        point = points[point].get("parentId")
                    for a, b in zip(path, path[1:]):
                        axis = 0 if a[1] == b[1] else 1
                        stretches.add(((source, slot), axis, a[1 - axis], *sorted((a[axis], b[axis]))))
                for (one, axis, rail, low, high), (two, other, line, start, end) in combinations(stretches, 2):
                    if one != two and (axis, rail) == (other, line):
                        self.assertLess(min(high, end) - max(low, start), 30, (one, two))

    def test_own_pictures_keep_their_proportions(self):
        for filename in sorted(make.PACK.glob("*.json")):
            prompt = make.prompt_from_template(json.loads(filename.read_text(encoding="utf-8")), SCHEMA)
            with self.subTest(template=filename.stem):
                self.assertNotIn("ImageScale", {node["class_type"] for node in prompt.values()})
        from PIL import Image

        with Image.open(make.PACK.parent / comfy_workflows.SAMPLE) as sample:
            width, height = sample.size
        # The rule of ComfyUI's Scale Image to Total Pixels node.
        factor = (make.SAMPLE_MEGAPIXELS * 1024 * 1024 / (width * height)) ** 0.5
        self.assertEqual([round(side * factor / 16) * 16 for side in (width, height)], make.SAMPLE_SIZE)

    def test_edit_graphs_validate_the_size_before_resizing(self):
        for painted in (False, True):
            graph = make.change(painted).graph.data
            resize, = (entry for entry in graph.values() if entry["class_type"] in (
                "ImageScaleToTotalPixels", "ArtpipeScaleEditImage"))
            self.assertEqual(resize["class_type"], "ArtpipeScaleEditImage")
            self.assertEqual(resize["inputs"]["resolution_steps"], 16)

    def test_painted_area_composites_every_generated_take(self):
        doc = json.loads((make.PACK / (comfy_workflows.PAINTED + ".json")).read_text(encoding="utf-8"))
        graph = make.prompt_from_template(doc, SCHEMA)
        composite, = (node["inputs"] for node in graph.values() if node["class_type"] == "ImageCompositeMasked")
        original = graph[composite["destination"][0]]
        self.assertEqual(original["class_type"], "RepeatImageBatch")
        self.assertEqual(original["inputs"]["image"], [composite["mask"][0], 0])
        size, port = original["inputs"]["amount"]
        self.assertEqual(port, 2)
        self.assertEqual(graph[size], {"class_type": "GetImageSize", "inputs": {"image": composite["source"]}})

    def test_painted_area_saves_png_without_an_eight_bit_round_trip(self):
        doc = json.loads((make.PACK / (comfy_workflows.PAINTED + ".json")).read_text(encoding="utf-8"))
        graph = make.prompt_from_template(doc, SCHEMA)
        save = graph[str(next(node["id"] for node in doc["nodes"] if node.get("title") == "Save changed picture"))]
        self.assertEqual(save["class_type"], "SaveImageAdvanced")
        self.assertEqual(save["inputs"]["format"], "png")
        self.assertEqual(save["inputs"]["format.bit_depth"], "16-bit")

    def test_picture_inputs_can_load_small_grayscale_and_preserve_a_painted_original(self):
        for workflow in make.all_workflows():
            if workflow.name in comfy_workflows.DRAFT_NAMES.values():
                continue
            with self.subTest(template=workflow.name):
                painted = workflow.name == comfy_workflows.PAINTED
                kind = "ArtpipeLoadPaintedImage" if painted else "ArtpipeLoadImage"
                self.assertEqual(sum(row["class_type"] == kind for row in workflow.graph.data.values()), 1)
                self.assertTrue(SCHEMA[kind]["input"]["required"]["image"][1]["image_upload"])
                if painted:
                    self.assertEqual(SCHEMA[kind]["input"]["optional"]["original"][1]["default"], "Use the painted file")

    def test_the_upload_button_comes_after_the_other_fields_as_in_the_page(self):
        for name in comfy_workflows.PAINTED, comfy_workflows.FOREGROUND:
            with self.subTest(template=name):
                doc = json.loads((make.PACK / (name + ".json")).read_text(encoding="utf-8"))
                values, = (node["widgets_values"] for node in doc["nodes"] if node["type"].startswith("ArtpipeLoad"))
                self.assertEqual(values[1:], ["Use the painted file", "image"] if name == comfy_workflows.PAINTED else ["image"])

    def test_cutout_output_and_previews_apply_the_input_alpha(self):
        for name in (comfy_workflows.FOREGROUND, comfy_workflows.NAMED):
            with self.subTest(template=name):
                doc = json.loads((make.PACK / (name + ".json")).read_text(encoding="utf-8"))
                graph = make.prompt_from_template(doc, SCHEMA)
                original, = (key for key, node in graph.items() if node["class_type"] == "ArtpipeLoadImage")
                join, = (node["inputs"] for node in graph.values() if node["class_type"] == "JoinImageWithAlpha")
                mask, = (node["inputs"]["mask"] for key, node in graph.items() if key == join["alpha"][0])
                combined = graph[mask[0]]
                self.assertEqual(combined["class_type"], "MaskComposite")
                self.assertEqual(combined["inputs"]["operation"], "multiply")
                input_alpha = graph[combined["inputs"]["source"][0]]
                self.assertEqual(input_alpha, {"class_type": "InvertMask", "inputs": {"mask": [original, 1]}})
                previews = [node["inputs"]["mask"] for node in graph.values()
                            if node["class_type"] == "ImageCompositeMasked"]
                self.assertEqual(previews, [mask, mask])

    def test_the_windows_setup_check_fits_the_shipped_cutouts(self):
        """The live check swaps the picture and the detector of each cutout, then reads one file and two previews."""
        for name, detector in ((comfy_workflows.NAMED, "SAM3_Detect"), (comfy_workflows.FOREGROUND, "RemoveBackground")):
            with self.subTest(template=name):
                doc = json.loads((make.PACK / f"{name}.json").read_text(encoding="utf-8"))
                graph = make.prompt_from_template(doc, SCHEMA)
                smoke.use_picture(graph, "own.png")
                smoke.use_known_mask(graph, detector, "mask.png")
                pictures = [node["inputs"]["image"] for node in graph.values() if node["class_type"] in make.IMAGE_LOADERS]
                self.assertEqual(pictures, ["own.png"])
                kinds = [node["class_type"] for node in graph.values()]
                self.assertEqual([kinds.count(kind) for kind in ("LoadImageMask", "SaveImage", "PreviewImage")], [1, 1, 2])
                self.assertFalse({detector, "CheckpointLoaderSimple", "CLIPTextEncode", "LoadBackgroundRemovalModel"} & set(kinds))
                for node in graph.values():
                    for value in node["inputs"].values():
                        if make.link(value):
                            self.assertIn(value[0], graph)

    def test_first_note_says_where_each_model_file_comes_from(self):
        for filename in sorted(make.PACK.glob("*.json")):
            doc = json.loads(filename.read_text(encoding="utf-8"))
            note, = (node["widgets_values"][0] for node in doc["nodes"] if node["type"] == "MarkdownNote")
            files = {value for node in doc["nodes"] if node["type"] not in {"Note", "MarkdownNote"}
                     for value in node["widgets_values"] if isinstance(value, str) and value.endswith(".safetensors")}
            with self.subTest(template=filename.stem):
                self.assertTrue(files)
                self.assertIn("On Windows", note)
                for name in files:
                    self.assertRegex(note, rf"- `{re.escape(name)}` in `\w+` from \[[^]]+\]\(https://huggingface\.co/[^/)]+/[^/)]+\)")

    def test_images_in_the_pack(self):
        from PIL import Image, ImageChops

        with Image.open(make.PACK.parent / comfy_workflows.SAMPLE) as original, \
                Image.open(make.PACK.parent / comfy_workflows.MASKED_SAMPLE) as painted:
            self.assertEqual((original.mode, painted.mode), ("RGB", "RGBA"))
            self.assertEqual(painted.getchannel("A").getextrema(), (0, 255))
            self.assertIsNone(ImageChops.difference(original, painted.convert("RGB")).getbbox())
        thumbnails = {path.stem: path for path in make.PACK.glob("*.jpg")}
        self.assertEqual(set(thumbnails), set(comfy_workflows.TITLES))
        for path in thumbnails.values():
            self.assertLess(path.stat().st_size, 100_000)
            with Image.open(path) as thumb:
                self.assertEqual(thumb.format, "JPEG")
                self.assertLessEqual(max(thumb.size), 640)


class ManagedPack(unittest.TestCase):
    def test_image_workers_select_the_installed_windows_ml_python(self):
        import cutout
        import segment

        with tempfile.TemporaryDirectory() as home:
            python = Path(home) / "comfyui/.venv/Scripts/python.exe"
            python.parent.mkdir(parents=True)
            python.touch()
            with (mock.patch.dict(os.environ, {"ARTPIPE_HOME": home, "ARTPIPE_ML_PYTHON": ""}),
                  mock.patch.object(comfy_launch, "PYTHON", Path("Scripts/python.exe"))):
                self.assertEqual(cutout.ml_python(), python)
                self.assertEqual(segment.ml_python(), python)

    def test_pack_config_is_specific_to_checkout_and_port(self):
        with tempfile.TemporaryDirectory() as home:
            files = {}
            for checkout in ("one", "two"):
                (Path(home, checkout) / comfy_launch.PACK).mkdir(parents=True)
                for port in (8188, 8190):
                    files[checkout, port] = Path(comfy_launch.start_flags(
                        Path(home, "comfyui"), [], Path(home, checkout), home, port)[1])
            self.assertEqual(len(set(files.values())), 4)
            for (checkout, _), path in files.items():
                self.assertEqual(json.loads(path.read_text())["artpipe_templates"]["custom_nodes"],
                                 str(Path(home, checkout, comfy_launch.PACK)))

    def test_start_takes_the_pack_of_the_checkout_that_asked(self):
        with mock.patch.dict(os.environ):
            os.environ.pop(comfy_launch.PACK_FROM, None)
            self.assertEqual(comfy_launch.checkout(), ROOT)
            self.assertEqual(comfy_launch.handed_on()[comfy_launch.PACK_FROM], str(ROOT))
            self.assertEqual(comfy_launch.pack_note(), {})
            with tempfile.TemporaryDirectory() as other:
                os.environ[comfy_launch.PACK_FROM] = other
                self.assertEqual(comfy_launch.checkout(), Path(other))
                self.assertIn(other, comfy_launch.pack_note()["workflow_templates"])

    def test_pack_loads_beside_pinned_nodes_with_an_example(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {comfy_launch.PACK_ENV: ""}):
            comfy = Path(home, "comfyui")
            (comfy / "custom_nodes/ComfyUI-Manager").mkdir(parents=True)
            flags = comfy_launch.start_flags(comfy, [], ROOT, home, 8188)
            self.assertEqual(flags[0], "--extra-model-paths-config")
            row = json.loads(Path(flags[1]).read_text())["artpipe_templates"]
            self.assertEqual((row["base_path"], row["custom_nodes"]), (home, str(ROOT / "comfyui_nodes")))
            self.assertEqual(flags[2:], ["--disable-all-custom-nodes", "--whitelist-custom-nodes", "Artpipe"])
            self.assertEqual([p.name for p in (comfy / "custom_nodes").iterdir()], ["ComfyUI-Manager"])
            for name in (comfy_workflows.SAMPLE, comfy_workflows.MASKED_SAMPLE):
                copied = comfy / "input" / name
                self.assertEqual(copied.read_bytes(), (ROOT / "comfyui_nodes/Artpipe" / name).read_bytes())
            sample = comfy / "input" / comfy_workflows.SAMPLE
            sample.write_bytes(b"user picture")
            comfy_launch.start_flags(comfy, [], ROOT, home, 8188)
            self.assertEqual(sample.read_bytes(), b"user picture")
            other = comfy / "other"
            comfy_launch.start_flags(comfy, ["--input-directory", str(other)], ROOT, home, 8189)
            self.assertTrue((other / sample.name).is_file())

    def test_pack_can_be_left_out(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {comfy_launch.PACK_ENV: "0"}):
            self.assertEqual(comfy_launch.start_flags(Path(home, "comfyui"), [], ROOT, home, 8188), [])


if __name__ == "__main__":
    unittest.main()
