"""Contract, geometry, decal, diorama-upgrade, and fast headless Blender shadow tests for shadowproxy.

Run with the configured project interpreter.
    python -B -m unittest discover -s eval/artpipe -p test_shadowproxy.py -v
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import capacity
import contract
import glbcheck
import main
import render_lock
import runs
import shadowproxy
import spatial
import steer


class _IsolatedHomeMixin:
    """Give every test its own temporary ARTPIPE_HOME and lock path."""

    def setUp(self):
        super().setUp()
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self._home_td = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self._home_td.cleanup)
        self.artpipe_home = Path(self._home_td.name)
        env_patch = mock.patch.dict(os.environ, {"ARTPIPE_HOME": str(self.artpipe_home)})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        lock_patch = mock.patch.object(render_lock, "LOCK_PATH", self.artpipe_home / "data/artpipe/render.lock")
        lock_patch.start()
        self.addCleanup(lock_patch.stop)


def _make_sprite_fixtures(folder: Path, size: int = 64) -> tuple[Path, Path, Path]:
    """Create a compact RGBA standing silhouette with margins, plus depth and normal PNGs."""
    w = h = size
    yy, xx = np.mgrid[0:h, 0:w]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    # Standing silhouette with transparent margins on all four sides.
    y_top = int(round(h * 0.125))
    y_mid = int(round(h * 0.34375))
    y_bot = int(round(h * 0.875))
    x_l = int(round(w * 0.3125))
    x_r = int(round(w * 0.6875))
    cx = (w - 1) * 0.5
    rx = max(1.0, (x_r - x_l) * 0.5)
    ry = max(1.0, float(y_mid - y_top))

    body = (yy >= y_mid) & (yy <= y_bot) & (xx >= x_l) & (xx <= x_r)
    cap = (yy >= y_top) & (yy < y_mid) & (((xx - cx) / rx) ** 2 + ((yy - y_mid) / ry) ** 2 <= 1.0)
    mask = body | cap

    rgba[mask] = (175, 145, 115, 255)
    sprite_path = folder / "sprite.png"
    Image.fromarray(rgba, mode="RGBA").save(sprite_path)

    # Smooth cylindrical/domed depth map: brightest down vertical centerline, darker at edges.
    dx = (xx - cx) / rx
    dy = (yy - (y_top + y_bot) * 0.5) / max(1.0, (y_bot - y_top) * 0.5)
    depth_f = np.clip(1.0 - 0.65 * dx * dx - 0.25 * dy * dy, 0.0, 1.0)
    depth_u8 = np.where(mask, np.round(depth_f * 255.0), 0).astype(np.uint8)
    depth_path = folder / "depth.png"
    Image.fromarray(depth_u8, mode="L").save(depth_path)

    # Tangent-space OpenGL (+Y up) normal map matching the rounded cylindrical relief.
    nx = np.clip(dx * 0.75, -0.9, 0.9)
    ny = np.clip(-dy * 0.35, -0.9, 0.9)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.05, 1.0))
    nrm_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    nrm_rgb[:, :, 0] = np.where(mask, np.round((nx * 0.5 + 0.5) * 255.0), 128).astype(np.uint8)
    nrm_rgb[:, :, 1] = np.where(mask, np.round((ny * 0.5 + 0.5) * 255.0), 128).astype(np.uint8)
    nrm_rgb[:, :, 2] = np.where(mask, np.round((nz * 0.5 + 0.5) * 255.0), 255).astype(np.uint8)
    normal_path = folder / "normal.png"
    Image.fromarray(nrm_rgb, mode="RGB").save(normal_path)

    return sprite_path, depth_path, normal_path


def _make_split_foot_sprite(folder: Path, size: int = 64) -> Path:
    """Create a compact RGBA sprite with two separated feet at the bottom row."""
    w = h = size
    yy, xx = np.mgrid[0:h, 0:w]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    torso = (yy >= int(h * 0.19)) & (yy <= int(h * 0.61)) & (xx >= int(w * 0.30)) & (xx <= int(w * 0.70))
    left_leg = (yy > int(h * 0.61)) & (yy <= int(h * 0.88)) & (xx >= int(w * 0.30)) & (xx <= int(w * 0.43))
    right_leg = (yy > int(h * 0.61)) & (yy <= int(h * 0.88)) & (xx >= int(w * 0.57)) & (xx <= int(w * 0.70))
    rgba[torso | left_leg | right_leg] = (140, 160, 185, 255)
    path = folder / "two_legs.png"
    Image.fromarray(rgba, mode="RGBA").save(path)
    return path


class ShadowProxyContractTests(_IsolatedHomeMixin, unittest.TestCase):
    def test_describe_route_and_dependencies(self):
        desc = contract.describe()["shadowproxy"]
        self.assertEqual(desc["required"], ["input"])
        self.assertEqual(set(desc["fields"]), set(shadowproxy.FIELDS.split()))
        self.assertEqual(desc["defaults"], shadowproxy.DEFAULTS)
        self.assertNotIn("engine_templates", desc["defaults"])
        self.assertEqual(desc["choices"], shadowproxy.CHOICES)
        default_outputs = contract.outputs({"id": "s", "kind": "shadowproxy", "input": "$sprite"}, {})
        self.assertEqual(set(default_outputs), {"", "proxy.glb", "contact_shadow.png", "shadowproxy.json", "card.glb"})

        route = steer.route("shadowproxy", main.KINDS, main.ROUTE)
        self.assertEqual(route["steps"], ["shadowproxy"])
        self.assertEqual(route["guides"], ["docs/artpipe/kinds/shadowproxy.md"])

        job = main.validate({"goal": "shadowproxy", "input": "$sprite"}, slots={})
        deps = steer.dependencies(job["steps"], [])
        self.assertEqual(deps["packages"], ["PIL", "numpy"])
        self.assertFalse(deps["blender"])
        self.assertFalse(deps["nodes"])

    def test_cli_describe_compact_json(self):
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["art", "describe", "shadowproxy", "--full"]), contextlib.redirect_stdout(buf):
            code = main.cli()
        self.assertEqual(code, 0)
        out = buf.getvalue()
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertEqual(out, json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
        spec = data["step_fields"]["shadowproxy"]
        self.assertEqual(spec["required"], ["input"])
        for key in ("proxy", "decal_mode", "decal_softness", "decal_size", "lit_card", "diorama", "normal", "depth"):
            self.assertIn(key, spec["fields"])

    def test_example_workflow_plans_offline(self):
        workflow_path = ROOT / "workflows/artpipe/shadowproxy.json"
        self.assertTrue(workflow_path.is_file())
        planned = main.plan(main.read_job("workflows/artpipe/shadowproxy.json"))
        self.assertTrue(planned["ok"])
        self.assertEqual(
            [s["kind"] for s in planned["steps"]],
            ["prop", "depth", "normalmap", "shadowproxy"],
        )

    def test_validation_rejects_bad_parameters(self):
        base = {"id": "s", "kind": "shadowproxy", "input": "$sprite"}
        bad_cases = [
            ("proxy", "sphere"),
            ("height", 0),
            ("thickness", -0.1),
            ("cross_planes", 1),
            ("cross_planes", 7),
            ("capsule_segments", 4),
            ("max_triangles", 8),
            ("alpha_threshold", 0.0),
            ("alpha_threshold", 1.0),
            ("decal_mode", "box"),
            ("decal_size", 16),
            ("decal_softness", -0.1),
            ("decal_softness", 1.5),
            ("decal_opacity", 0.0),
            ("decal_scale", 0.05),
            ("lit_card", "yes"),
            ("alpha_cutoff", 1.0),
            ("roughness", 1.5),
            ("filter", "cubic"),
            ("engine_templates", True),
            ("normals", ["$n0"]),
            ("unknown_key", 123),
        ]
        for key, value in bad_cases:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                main.validate({"steps": [{**base, key: value}]}, slots={})


class ShadowProxyGenerationTests(_IsolatedHomeMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        cls._fixture_td = tempfile.TemporaryDirectory(dir=tmp_root)
        cls.fixture_dir = Path(cls._fixture_td.name)
        cls.sprite, cls.depth, cls.normal = _make_sprite_fixtures(cls.fixture_dir, size=64)
        cls.two_legs = _make_split_foot_sprite(cls.fixture_dir, size=64)

    @classmethod
    def tearDownClass(cls):
        cls._fixture_td.cleanup()

    def setUp(self):
        super().setUp()
        self.work = self.artpipe_home / "work"
        self.work.mkdir()

    def _run_step(self, **kwargs) -> tuple[Path, dict]:
        dest = self.work / f"out_{kwargs.get('proxy', 'hull')}_{kwargs.get('decal_mode', 'radial')}_{len(list(self.work.iterdir()))}"
        job = {"id": "shadow", "kind": "shadowproxy", "input": str(self.sprite), "decal_size": 64, **kwargs}
        out = shadowproxy.shadowproxy(job, dest, lambda p: Path(p), None)
        meta = json.loads((dest / "shadowproxy.json").read_text(encoding="utf-8"))
        return out, meta

    def test_all_three_proxy_modes_pass_glbcheck_and_engine_flags(self):
        for mode in ("crossed", "hull", "capsule"):
            with self.subTest(mode=mode):
                extra = {"depth": str(self.depth)} if mode == "hull" else {}
                out, meta = self._run_step(
                    proxy=mode, height=1.2, thickness=0.28, lit_card=(mode == "hull"),
                    normal=str(self.normal) if mode == "hull" else None, **extra
                )
                report = glbcheck.inspect_glb(out, max_triangles=1500)
                self.assertTrue(report["ok"], report["errors"])
                self.assertTrue(report["self_contained"]["ok"])
                self.assertEqual(report["warnings"], [])
                topo = report["geometry"]["topology"]
                self.assertEqual(topo["nonmanifold_edges"], 0)
                self.assertEqual(topo["degenerate_triangles"], 0)
                if mode in ("hull", "capsule"):
                    self.assertEqual(topo["open_edges"], 0, f"{mode} proxy must be watertight")
                bounds = report["bounds"]
                self.assertAlmostEqual(bounds["min"][1], 0.0, delta=1e-4)
                self.assertAlmostEqual(bounds["max"][1], 1.2, delta=1e-4)
                self.assertAlmostEqual(bounds["min"][0], -bounds["max"][0], delta=1e-4)
                self.assertAlmostEqual(bounds["min"][2], -bounds["max"][2], delta=1e-4)

                # Verify neutral GLB shadow-only extras.
                doc, _, _ = glbcheck._parse_glb_container(out)
                extras = doc["nodes"][0]["extras"]
                self.assertEqual(extras["artpipe_role"], "shadow_proxy")
                self.assertEqual(extras["cast_shadow"], "shadows_only")
                self.assertEqual(meta["proxy"]["mode"], mode)
                self.assertEqual(meta["proxy"]["cast_shadow"], "shadows_only")

    def test_hull_with_and_without_depth_map_and_two_legs(self):
        out_edt, meta_edt = self._run_step(proxy="hull", thickness=0.3, lit_card=False)
        out_dep, meta_dep = self._run_step(
            proxy="hull", depth=str(self.depth), thickness=0.3, lit_card=False
        )
        self.assertEqual(meta_edt["proxy"]["depth_source"], "alpha_edt")
        self.assertEqual(meta_dep["proxy"]["depth_source"], "map")
        for out in (out_edt, out_dep):
            rep = glbcheck.inspect_glb(out, max_triangles=1500)
            self.assertEqual(rep["geometry"]["topology"]["open_edges"], 0)
            self.assertEqual(rep["geometry"]["topology"]["nonmanifold_edges"], 0)
            self.assertEqual(rep["geometry"]["topology"]["degenerate_triangles"], 0)

        dest_legs = self.work / "out_legs"
        out_legs = shadowproxy.shadowproxy(
            {
                "id": "legs", "kind": "shadowproxy", "input": str(self.two_legs),
                "proxy": "hull", "height": 1.0, "decal_size": 64, "lit_card": False,
            },
            dest_legs,
            lambda p: Path(p),
            None,
        )
        rep_legs = glbcheck.inspect_glb(out_legs, max_triangles=1500)
        self.assertEqual(rep_legs["geometry"]["topology"]["open_edges"], 0)
        self.assertEqual(rep_legs["geometry"]["topology"]["nonmanifold_edges"], 0)
        self.assertAlmostEqual(rep_legs["bounds"]["min"][1], 0.0, delta=1e-4)

    def test_contact_shadow_decals_non_empty_with_soft_falloff(self):
        with Image.open(self.sprite) as im:
            alpha_full = np.asarray(im.convert("RGBA").getchannel("A"), dtype=np.float64) / 255.0
        ys, xs = np.nonzero(alpha_full >= 0.5)
        alpha_crop = alpha_full[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
        with Image.open(self.depth) as dm:
            depth_full = np.asarray(dm.convert("L"), dtype=np.float64) / 255.0
        depth_crop = depth_full[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]

        for mode in ("radial", "alpha"):
            for softness in (0.15, 0.75):
                with self.subTest(mode=mode, softness=softness):
                    decal_path = self.work / f"decal_{mode}_{int(softness * 100)}.png"
                    info = shadowproxy.build_contact_decal(
                        alpha_crop,
                        depth_crop,
                        decal_path,
                        mode=mode,
                        size=64,
                        softness=softness,
                        opacity=0.8,
                        scale=1.2,
                        world_w=0.55,
                        thickness=0.25,
                    )
                    with Image.open(decal_path) as im:
                        self.assertEqual(im.mode, "RGBA")
                        self.assertEqual(im.size, (64, 64))
                        arr = np.asarray(im)
                    rgb = arr[:, :, :3]
                    alpha = arr[:, :, 3]
                    self.assertEqual(int(rgb.max()), 0)
                    max_a = int(alpha.max())
                    self.assertGreaterEqual(max_a, 180)
                    # Border must stay strictly zero (no edge clipping).
                    self.assertEqual(int(alpha[0, :].max()), 0)
                    self.assertEqual(int(alpha[-1, :].max()), 0)
                    self.assertEqual(int(alpha[:, 0].max()), 0)
                    self.assertEqual(int(alpha[:, -1].max()), 0)
                    # Soft falloff: substantial count of intermediate translucent pixels.
                    mid = ((alpha > 10) & (alpha < max_a - 10)).sum()
                    self.assertGreater(int(mid), 100, f"{mode} decal lacks soft falloff")
                    # Center must be darker than outer ring.
                    center_a = float(alpha[29:35, 29:35].mean())
                    outer_a = float(alpha[2:7, 29:35].mean())
                    self.assertGreater(center_a, outer_a + 100.0)
                    self.assertEqual(info["size"], [64, 64])

    def test_lit_card_and_diorama_mask_upgrade_with_normals(self):
        # Single lit card with and without normal map.
        out_with_n, meta_with_n = self._run_step(
            proxy="crossed", normal=str(self.normal), lit_card=True,
            alpha_cutoff=0.45, roughness=0.75, filter="nearest"
        )
        card_path = out_with_n.parent / "card.glb"
        rep = glbcheck.inspect_glb(card_path)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["materials"]["unlit"], 0)
        self.assertEqual(rep["materials"]["alpha_modes"], {"MASK": 1})
        doc, _, _ = glbcheck._parse_glb_container(card_path)
        self.assertIn("normalTexture", doc["materials"][0])
        self.assertAlmostEqual(doc["materials"][0]["alphaCutoff"], 0.45, places=4)
        self.assertEqual(doc["samplers"][0]["magFilter"], 9728)
        self.assertIn("TANGENT", rep["geometry"]["attributes"])
        self.assertTrue(meta_with_n["lit_card"]["has_normal_texture"])

        out_no_n, meta_no_n = self._run_step(proxy="crossed", lit_card=True)
        doc_no_n, _, _ = glbcheck._parse_glb_container(out_no_n.parent / "card.glb")
        self.assertNotIn("normalTexture", doc_no_n["materials"][0])
        self.assertFalse(meta_no_n["lit_card"]["has_normal_texture"])

        # Build a real 2-layer unlit BLEND diorama via spatial.scene_cards and upgrade it.
        bg = Image.new("RGBA", (64, 64), (60, 80, 100, 255))
        bg_path = self.work / "bg.png"
        bg.save(bg_path)
        diorama_dir = self.work / "parallax_src"
        diorama_dir.mkdir()
        diorama_glb = spatial.scene_cards(
            {"kind": "parallax", "layers": [str(bg_path), str(self.sprite)], "depths": [2.0, 0.0]},
            diorama_dir,
            lambda p: Path(p),
        )
        before = glbcheck.inspect_glb(diorama_glb)
        self.assertEqual(before["materials"]["unlit"], 2)
        self.assertEqual(before["materials"]["alpha_modes"].get("BLEND"), 1)

        out_dio, meta_dio = self._run_step(
            proxy="crossed",
            lit_card=False,
            diorama=str(diorama_glb),
            normals=[None, str(self.normal)],
            alpha_cutoff=0.5,
            roughness=0.8,
            filter="nearest",
        )
        upgraded = out_dio.parent / "diorama_lit.glb"
        after = glbcheck.inspect_glb(upgraded)
        self.assertTrue(after["ok"])
        self.assertEqual(after["materials"]["unlit"], 0)
        self.assertNotIn("BLEND", after["materials"]["alpha_modes"])
        self.assertEqual(after["materials"]["alpha_modes"].get("MASK"), 1)
        self.assertEqual(after["materials"]["alpha_modes"].get("OPAQUE"), 1)
        doc_up, _, _ = glbcheck._parse_glb_container(upgraded)
        self.assertNotIn("normalTexture", doc_up["materials"][0])
        self.assertIn("normalTexture", doc_up["materials"][1])
        self.assertNotIn("KHR_materials_unlit", doc_up.get("extensionsUsed", []))
        self.assertEqual(meta_dio["diorama_upgrade"]["normals_embedded"], 1)

    def test_cli_make_and_bundle_end_to_end(self):
        rel_sprite = self.sprite.relative_to(self.fixture_dir).as_posix()
        rel_depth = self.depth.relative_to(self.fixture_dir).as_posix()
        rel_normal = self.normal.relative_to(self.fixture_dir).as_posix()
        settings = {
            "input": rel_sprite,
            "depth": rel_depth,
            "normal": rel_normal,
            "proxy": "hull",
            "decal_mode": "alpha",
            "decal_size": 64,
            "lit_card": True,
        }
        buf = io.StringIO()
        with (
            mock.patch.object(main, "ROOT", self.fixture_dir),
            mock.patch.object(main, "OUT", self.fixture_dir / "output/artpipe"),
            mock.patch.object(main, "api", side_effect=AssertionError("unexpected ComfyUI call")),
            mock.patch.object(sys, "argv", ["art", "make", "shadowproxy", json.dumps(settings)]),
            contextlib.redirect_stdout(buf),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = main.cli()
        self.assertEqual(code, 0, buf.getvalue())
        res = json.loads(buf.getvalue())
        self.assertTrue(res["ok"], res)
        rec = runs.Run(self.fixture_dir, res["manifest"], home=self.fixture_dir)
        staged = rec.bundle(["asset"])
        review = json.loads((self.fixture_dir / staged["review"]).read_text(encoding="utf-8"))
        files = set(review["assets"][0]["files"])
        self.assertEqual(
            files,
            {"proxy.glb", "contact_shadow.png", "shadowproxy.json", "card.glb"},
        )


BLENDER_SHADOW_HARNESS = textwrap.dedent(
    """
    import json
    import math
    from pathlib import Path
    import sys

    import bpy
    from mathutils import Vector

    dest = Path(sys.argv[sys.argv.index("--") + 1])
    cfg = json.loads((dest / "render_cfg.json").read_text(encoding="utf-8"))

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=True)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 2
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.transparent_max_bounces = 2
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = cfg["threads"]
    scene.render.resolution_percentage = 100
    scene.render.resolution_x = cfg["size"]
    scene.render.resolution_y = cfg["size"]
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.use_persistent_data = True
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.world.use_nodes = False
    scene.world.color = (0.04, 0.04, 0.04)
    try:
        scene.view_settings.view_transform = "Standard"
    except TypeError:
        pass

    # Ground floor at z = 0.0
    bpy.ops.mesh.primitive_plane_add(size=16.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    fmat = bpy.data.materials.new("FloorMat")
    if fmat.node_tree is None:
        fmat.use_nodes = True
    bsdf = fmat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.95, 0.95, 0.95, 1.0)
    bsdf.inputs["Roughness"].default_value = 1.0
    floor.data.materials.append(fmat)

    # Import shadow-only proxy GLB once and reuse across both directional light angles.
    before = set(scene.objects)
    res = bpy.ops.import_scene.gltf(filepath=cfg["proxy_glb"])
    if "FINISHED" not in res:
        raise RuntimeError(f"Failed importing {cfg['proxy_glb']}")
    for obj in [o for o in scene.objects if o not in before and o.type == "MESH"]:
        obj.visible_camera = False
        obj.visible_diffuse = False
        obj.visible_glossy = False
        obj.visible_transmission = False
        obj.visible_shadow = True

    sun_data = bpy.data.lights.new("Sun", "SUN")
    sun_data.angle = math.radians(0.4)
    sun = bpy.data.objects.new("Sun", sun_data)
    scene.collection.objects.link(sun)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    cam.rotation_euler = (0.0, 0.0, 0.0)
    scene.camera = cam

    for case in cfg["cases"]:
        az = math.radians(case["azimuth_deg"])
        el = math.radians(case["elevation_deg"])
        ray = Vector((math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), -math.sin(el))).normalized()
        sun_data.energy = 6.0 / max(math.sin(el), 0.15)
        sun.rotation_euler = ray.to_track_quat("-Z", "Y").to_euler()
        cam_data.ortho_scale = case["ortho_scale"]
        cx, cy = case["center"]
        cam.location = (cx, cy, 5.0)
        scene.render.filepath = case["out_png"]
        bpy.ops.render.render(write_still=True)
    """
)


class ShadowProxyBlenderTests(_IsolatedHomeMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cmd = capacity.blender_command()
        except (RuntimeError, ValueError) as exc:
            raise unittest.SkipTest(f"Blender unavailable: {exc}") from exc
        # Avoid spawning a separate Blender startup just to check availability.
        if len(cmd) > 1 and Path(cmd[0]).name == "flatpak":
            info = subprocess.run([cmd[0], "info", "org.blender.Blender"], capture_output=True, timeout=300)
            if info.returncode:
                raise unittest.SkipTest("Flatpak org.blender.Blender unavailable")

    def test_45_and_grazing_85_degree_floor_shadows_attached_and_unbroken(self):
        work = self.artpipe_home / "blender_test"
        work.mkdir()
        sprite, depth, _ = _make_sprite_fixtures(work, size=64)

        step_dir = work / "step_hull"
        shadowproxy.shadowproxy(
            {
                "id": "hull",
                "kind": "shadowproxy",
                "input": str(sprite),
                "depth": str(depth),
                "proxy": "hull",
                "height": 1.0,
                "thickness": 0.28,
                "decal_size": 64,
                "lit_card": False,
            },
            step_dir,
            lambda p: Path(p),
            None,
        )

        size = 64
        render_dir = work / "renders"
        render_dir.mkdir()
        cases = [
            {
                "name": "hull_45deg",
                "azimuth_deg": 25.0,
                "elevation_deg": 45.0,
                "ortho_scale": 3.2,
                "center": [0.3, 0.5],
                "out_png": str(render_dir / "hull_45deg.png"),
            },
            {
                "name": "hull_85deg_grazing",
                "azimuth_deg": 85.0,
                "elevation_deg": 35.0,
                "ortho_scale": 3.6,
                "center": [0.6, 0.1],
                "out_png": str(render_dir / "hull_85deg_grazing.png"),
            },
        ]

        script_path = work / "harness.py"
        script_path.write_text(BLENDER_SHADOW_HARNESS, encoding="utf-8")
        (work / "render_cfg.json").write_text(
            json.dumps(
                {
                    "size": size,
                    "threads": capacity.threads(8),
                    "proxy_glb": str(step_dir / "proxy.glb"),
                    "cases": cases,
                }
            ),
            encoding="utf-8",
        )

        base = self.artpipe_home / "blender_env"
        variables = {
            "TMPDIR": "tmp", "TEMP": "tmp", "TMP": "tmp",
            "XDG_CACHE_HOME": "cache", "XDG_CONFIG_HOME": "config", "XDG_DATA_HOME": "data",
            "BLENDER_USER_CONFIG": "config", "BLENDER_USER_SCRIPTS": "scripts",
            "BLENDER_USER_EXTENSIONS": "extensions", "PYTHONPYCACHEPREFIX": "cache/pycache",
        }
        env = {k: str(base / v) for k, v in variables.items()}
        for d in env.values():
            Path(d).mkdir(parents=True, exist_ok=True)
        env["OCIO"] = str(ROOT / "tools/artpipe/sprite.ocio")
        env["ARTPIPE_HOME"] = str(self.artpipe_home)
        cmd = capacity.blender_command(env=env, root=ROOT) + [
            "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
            "--python", str(script_path), "--", str(work),
        ]
        proc = subprocess.run(cmd, env={**os.environ, **env}, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stdout[-1500:] + proc.stderr[-1500:])

        def sample_world_luma(img_arr: np.ndarray, wx: float, wy: float, ortho_scale: float, center: list[float]) -> float:
            cx, cy = center
            px = (wx - (cx - ortho_scale * 0.5)) / ortho_scale * (size - 1)
            py = ((cy + ortho_scale * 0.5) - wy) / ortho_scale * (size - 1)
            ix = int(round(px))
            iy = int(round(py))
            self.assertTrue(0 <= ix < size and 0 <= iy < size, f"Sample ({wx},{wy}) out of bounds")
            return float(img_arr[iy, ix].mean()) / 255.0

        for case in cases:
            name = case["name"]
            with self.subTest(case=name):
                png = Path(case["out_png"])
                self.assertTrue(png.is_file(), f"Missing render {png}")
                with Image.open(png) as im:
                    arr = np.asarray(im.convert("RGB"), dtype=np.float64)

                az = math.radians(case["azimuth_deg"])
                el = math.radians(case["elevation_deg"])
                dir_x, dir_y = math.sin(az), math.cos(az)
                perp_x, perp_y = -dir_y, dir_x
                shadow_len = min(1.0 / math.tan(el), 2.2)
                ortho_scale = case["ortho_scale"]
                center = case["center"]

                lit_samples = [
                    sample_world_luma(arr, -0.8 * dir_x + s * 0.9 * perp_x, -0.8 * dir_y + s * 0.9 * perp_y, ortho_scale, center)
                    for s in (-1.0, 1.0)
                ]
                lit_floor = max(lit_samples)
                self.assertGreater(lit_floor, 0.70, f"{name}: lit floor too dark ({lit_floor:.3f})")

                shadow_thresh = lit_floor * 0.55
                ts = np.linspace(0.03, 0.70 * shadow_len, 16)
                ray_lumas = [
                    sample_world_luma(arr, float(t) * dir_x, float(t) * dir_y, ortho_scale, center)
                    for t in ts
                ]
                self.assertLess(
                    ray_lumas[0],
                    shadow_thresh,
                    f"{name}: floating gap at base (t=0.03 luma={ray_lumas[0]:.3f}, lit={lit_floor:.3f})",
                )
                self.assertLess(
                    max(ray_lumas),
                    shadow_thresh,
                    f"{name}: broken shadow along ray (max={max(ray_lumas):.3f}, thresh={shadow_thresh:.3f})",
                )

                if case["azimuth_deg"] >= 80.0:
                    mid_t = 0.35 * shadow_len
                    offsets = np.linspace(-0.45, 0.45, 25)
                    dark_pts = [
                        off for off in offsets
                        if sample_world_luma(
                            arr,
                            mid_t * dir_x + float(off) * perp_x,
                            mid_t * dir_y + float(off) * perp_y,
                            ortho_scale,
                            center,
                        ) < shadow_thresh
                    ]
                    width_m = (max(dark_pts) - min(dark_pts)) if len(dark_pts) >= 2 else 0.0
                    self.assertGreaterEqual(
                        width_m,
                        0.14,
                        f"{name}: grazing 85 deg shadow collapsed (width={width_m:.3f}m)",
                    )


if __name__ == "__main__":
    unittest.main()
