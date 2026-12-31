"""Offline procedural T-pose fixture and rig/skin integrity checks."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import capacity
import contract
import glbcheck
import loose_cloth
import main
import rigging
import spatial
from test_retarget import RetargetChecks


HUMANOID = """
import bpy, json, sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, sys.argv[-2])
import rig_scene, retarget_scene, rigging
dest = Path(sys.argv[-1])
bpy.ops.wm.read_factory_settings(use_empty=True)
def part(center, dimensions):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    bpy.context.object.dimensions = dimensions
part((0, 0, 1.26), (.4, .22, .7))
part((0, 0, 1.82), (.33, .28, .36))
for side in (-1, 1):
    part((side * .6, 0, 1.56), (.8, .13, .14))
    part((side * .11, 0, .5), (.16, .18, .92))
    part((side * .11, -.08, .05), (.16, .32, .1))
bpy.ops.export_scene.gltf(filepath=str(dest / 'body.glb'), export_animations=False)
# Reuse this session for a nearest-face test on unlike topologies.
from deformation_scene import transfer_shapes
def triangle(name, size, height):
    data = bpy.data.meshes.new(name)
    data.from_pydata([(0,0,height), (size,0,height), (0,size,height)], [], [(0,1,2)])
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    return obj
body = triangle('Body', 1, 0)
cloth = triangle('Cloth', .25, .1)
body.shape_key_add(name='Basis')
body.shape_key_add(name='Lift').data[1].co.z = 1
cloth.vertex_groups.new(name='Joint').add([1], .75, 'REPLACE')
report = transfer_shapes(body, [cloth], ['Lift'])
assert abs(cloth.data.shape_keys.key_blocks['Lift'].data[1].co.z - .35) < 1e-6
assert abs(cloth.vertex_groups['Joint'].weight(1) - .75) < 1e-6
assert abs(report['max_surface_distance_m'] - .1) < 1e-6
assert report['targets'][0]['full_intersections'] == 0
assert len(list(rig_scene.islands(cloth.data))) == 1
if (dest / 'source.bvh').exists():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_anim.bvh(filepath=str(dest / 'source.bvh'), update_scene_fps=True)
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 5
    bpy.ops.export_scene.fbx(filepath=str(dest / 'source.fbx'), add_leaf_bones=False,
                             bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                             bake_anim_simplify_factor=0)
for name, job in json.loads((dest / 'cases.json').read_text()).items():
    folder = dest / name
    folder.mkdir()
    kind = job['kind']
    if job.get('motion', '').endswith('.glb'):
        rigging.select_clip(Path(job['motion']), folder, job)
    (folder / (kind + '.json')).write_text(json.dumps(job))
    if name in ('reject', 'relax'):
        with patch.object(rig_scene, 'voxel_proxy', side_effect=RuntimeError('empty proxy')):
            rig_scene.main(folder)
    elif name == 'proxy':
        # Simulate a partial heat solution, then use real voxel heat and Data Transfer.
        direct = rig_scene.heat
        def partial(obj, rig):
            if obj.name == 'Binding proxy':
                return direct(obj, rig)
            obj.vertex_groups.new(name='hips').add([0], 1., 'REPLACE')
        def geometry(objects):
            return [([v.co[:] for v in o.data.vertices], [p.vertices[:] for p in o.data.polygons],
                     [[d.uv[:] for d in layer.data] for layer in o.data.uv_layers]) for o in objects]
        bind = rig_scene.bind
        def checked(objects, rig, job):
            before = geometry(objects)
            result = bind(objects, rig, job)
            assert geometry(objects) == before, 'Proxy altered the original mesh'
            return result
        with patch.object(rig_scene, 'heat', partial), patch.object(rig_scene, 'bind', checked):
            rig_scene.main(folder)
    else:
        (rig_scene if kind == 'rig' else retarget_scene).main(folder)
    if name == 'bound':
        rig = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE')
        original = {}
        for i, bone in enumerate(rig.data.bones):
            original[f'bone_{i}'] = bone.name
            bone.name = f'bone_{i}'
        guessed = retarget_scene.infer_biped(rig)
        roles = {original[k]: v for k, v in guessed.items()}
        (folder / 'roles.json').write_text(json.dumps(roles))
"""

BVH = """HIERARCHY
ROOT Hips
{
 OFFSET 0 1 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT Chest
 {
  OFFSET 0 0.35 0
  CHANNELS 3 Zrotation Xrotation Yrotation
  JOINT LeftArm
  {
   OFFSET 0.2 0.2 0
   CHANNELS 3 Zrotation Xrotation Yrotation
   End Site
   {
    OFFSET 0.4 0 0
   }
  }
 }
}
MOTION
Frames: 5
Frame Time: 0.25
0 0 0 0 0 0 0 0 0 0 0 0
1 0 0 0 0 0 0 10 0 0 0 0
2 0.1 0 0 0 0 0 15 0 45 0 0
3 0 0 0 0 0 0 10 0 0 0 0
4 0.2 0 0 0 0 0 0 0 5 0 0
"""


class Fixture(unittest.TestCase):
    """Share the bound body and Blender session across rigging and retargeting."""
    cases = {}

    @classmethod
    def setUpClass(cls):
        if not capacity.blender_available():
            raise unittest.SkipTest("Blender unavailable")
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=tmp)
        cls.addClassCleanup(folder.cleanup)
        cls.dest = Path(folder.name)
        cls.body = cls.dest / "body.glb"
        cls.rigged = cls.dest / "bound/rigged.glb"
        cases = {"bound": {"kind": "rig", "skeleton": "humanoid", "skinning": "distance",
                           "max_influences": 2}, **cls.cases}
        jobs = {}
        (cls.dest / "source.bvh").write_text(BVH)
        for name, spec in cases.items():
            rigging.validate(spec)
            kind = spec["kind"]
            job = {**rigging.DEFAULTS[kind], **spec, "seed": 19,
                   "input": str(cls.body if kind == "rig" else cls.rigged)}
            if kind == "retarget":
                job["motion"] = str(cls.dest / job["motion"])
            jobs[name] = job
        (cls.dest / "cases.json").write_text(json.dumps(jobs))
        env = {"OCIO": str(ROOT / "tools/artpipe/sprite.ocio"), "TMPDIR": str(cls.dest),
               "XDG_CACHE_HOME": str(cls.dest)}
        cmd = capacity.blender_command(env=env, root=ROOT)
        cmd += ["-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                "--python-expr", HUMANOID, "--", str(ROOT / "tools/artpipe"), str(cls.dest)]
        result = subprocess.run(cmd, env={**os.environ, **env}, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=300)
        if result.returncode:
            if "org.blender.Blender" in result.stdout and "not installed" in result.stdout:
                raise unittest.SkipTest("Blender unavailable")
            raise RuntimeError(result.stdout)


class ContractTests(unittest.TestCase):
    def test_chain(self):
        doc = main.validate({"steps": [
            {"id": "mesh", "kind": "meshprep", "input": "$input"},
            {"id": "rig", "kind": "rig", "input": "@mesh", "skeleton": "humanoid"},
            {"id": "walk", "kind": "retarget", "input": "@rig/rigged.glb", "library": "walk"},
            {"id": "dirsprite", "kind": "dirsprite", "input": "@walk/animated.glb", "require_animation": True},
        ]}, slots={})
        req = main.steer.dependencies(doc["steps"], [])
        self.assertTrue(req["blender"])
        self.assertFalse(req["nodes"])
        self.assertIn("numpy", req["packages"])
        self.assertEqual([row["group"] for row in req["files"]], ["motions"])
        self.assertEqual(rigging.required_files([{"kind": "rig"}] * 2)[0]["group"], "unirig")
        self.assertTrue(rigging.needs_unirig({"kind": "rig"}))
        self.assertFalse(rigging.needs_unirig(doc["steps"][1]))
        self.assertIn("template", contract.describe()["rig"]["fields"])

    def test_reject_bad_settings(self):
        for bad in ({"max_influences": True}, {"max_influences": 9}, {"skinning": "off"},
                    {"max_fallback_fraction": -1}, {"max_fallback_fraction": 1.1},
                    {"max_fallback_fraction": True}, {"max_fallback_fraction": float("nan")},
                    {"proxy_resolution": 0}, {"proxy_resolution": 129}, {"proxy_resolution": 64.0},
                    {"skeleton": "invalid"}, {"template": [{"name": "a", "parent": 0,
                     "head": [0, 0, 0], "tail": [1, 0, 0]}]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                main.validate({"goal": "rig", "input": "$mesh", **bad}, slots={})
        with self.assertRaisesRegex(ValueError, "static"):
            main.validate({"steps": [{"id": "a", "kind": "rig", "input": "$mesh"},
                                     {"id": "b", "kind": "dirsprite", "require_animation": True, "input": "@a"}]}, slots={})
        # The file extension alone cannot distinguish a mesh, a rig and motion.
        for source, target, reason in (
            ("meshprep", {"kind": "retarget", "input": "@a", "library": "walk"}, "rigged GLB"),
            ("rig", {"kind": "rig", "input": "@a"}, "static GLB"),
            ("rig", {"kind": "retarget", "input": "$body", "motion": "@a"}, "animated GLB"),
        ):
            with self.subTest(source=source, target=target), self.assertRaisesRegex(ValueError, reason):
                main.validate({"steps": [{"id": "a", "kind": source, "input": "$mesh"},
                                         {"id": "b", **target}]}, slots={})


class RigTests(RetargetChecks, Fixture):
    cases = {
        **RetargetChecks.motion_cases,
        "heat": {"kind": "rig", "max_influences": 1, "template": [
            {"name": "base", "parent": None, "head": [0, 0, .1], "tail": [0, 0, 1]},
            {"name": "top", "parent": 0, "head": [0, 0, 1], "tail": [0, 0, 2]}]},
        "rigid": {"kind": "rig", "skeleton": "humanoid", "skinning": "rigid"},
        "eight": {"kind": "rig", "skeleton": "humanoid", "skinning": "distance", "max_influences": 8},
        "proxy": {"kind": "rig", "skeleton": "humanoid", "proxy_resolution": 32},
        "reject": {"kind": "rig", "skeleton": "humanoid", "skinning": "proxy",
                   "max_fallback_fraction": 0.05},
        "relax": {"kind": "rig", "skeleton": "humanoid", "skinning": "proxy"},
    }

    def test_pose_clip_from_skin(self):
        import dirsprite
        import glb_animation

        source = self.dest / "heat/rigged.glb"
        job = dict(kind="dirsprite", poses={"rest": {}, "bend": {"top": [15, 0, 0]}},
                   clips=[{"name": "tilt", "keys": ["rest", "bend", "rest"]}], directions=1)
        dirsprite.validate(job)
        target = self.dest / "keyed.glb"
        doc = glb_animation.skin(source)
        glb_animation.animate(source, doc, target, glb_animation.posed(job, doc))
        info = glbcheck.inspect_glb(target, require_skin=True, require_animation=True)
        self.assertTrue(info["ok"])
        self.assertEqual(dirsprite.select_clips(job, spatial.glb_info(target))[0]["end"], 2)

    def test_skin(self):
        info = glbcheck.inspect_glb(self.rigged, require_skin=True)
        self.assertEqual(info["skin"]["max_influences"], 2)
        self.assertLess(info["skin"]["max_weight_error"], 1e-5)
        self.assertIn("JOINTS_0", info["geometry"]["attributes"])
        self.assertEqual(info["action_readiness"]["joint_count"], 16)
        original = glbcheck.inspect_glb(self.body)["bounds"]["size"]
        for start, end in zip(original, info["bounds"]["size"]):
            self.assertAlmostEqual(start, end, places=5)
        with self.assertRaisesRegex(ValueError, "skin"):
            glbcheck.inspect_glb(self.body, require_skin=True)

    def test_template_heat(self):
        path = self.dest / "heat/rigged.glb"
        info = glbcheck.inspect_glb(path, require_skin=True)
        self.assertEqual(info["skin"]["max_influences"], 1)
        self.assertEqual(info["action_readiness"]["joint_count"], 2)

    def test_heat_fallback_warning(self):
        path = self.dest / "warning"
        path.mkdir()
        (path / "glbcheck.json").write_text('{"warnings":["topology"]}')
        (path / "skeleton.json").write_text('{"heat_fallback":2,"vertices":8}')
        topology, fallback = rigging.warnings(path)
        self.assertEqual(topology, "topology")
        self.assertIn("2 of 8 vertices", fallback)

    def test_skin_that_comes_apart_is_a_warning_with_another_way_to_bind(self):
        path = self.dest / "bend"
        path.mkdir()
        (path / "glbcheck.json").write_text("{}")

        def notes(torn, **counts):
            (path / "skeleton.json").write_text(json.dumps({
                "heat_fallback": 0, "vertices": 8, "binding": {"counts": counts},
                "bend": {"share": .01, "joints": {"bone_30": torn, "bone_26": torn / 2, "bone_1": .01}}}))
            return rigging.warnings(path)
        self.assertEqual(notes(.02, heat=8), [])
        message, = notes(.13, heat=8, proxy=0)
        self.assertIn("up to 13% of the skin", message)
        self.assertNotIn("bone_1.", message)
        self.assertIn("bone_30, bone_26", message)
        self.assertIn("skinning=proxy", message)
        self.assertIn("skinning=distance", notes(.13, proxy=8)[0])

    def test_a_template_that_misses_the_figure_is_a_warning(self):
        path = self.dest / "misfit"
        path.mkdir()
        (path / "glbcheck.json").write_text("{}")
        (path / "skeleton.json").write_text('{"heat_fallback":0,"vertices":8,"off_body":["hand.l","hand.r"]}')
        message, = rigging.warnings(path)
        self.assertIn("hand.l, hand.r lie outside it", message)

    def test_rigid_and_second_weight_set(self):
        for case, count in (("rigid", 1), ("eight", 8)):
            with self.subTest(case=case):
                info = glbcheck.inspect_glb(self.dest / case / "rigged.glb", require_skin=True)
                self.assertEqual(info["skin"]["max_influences"], count)
                self.assertLess(info["skin"]["max_weight_error"], 1e-5)
                check = rigging.check_binding(self.dest / case)
                self.assertEqual(check["fractions"]["rigid" if case == "rigid" else "distance"], 1)
                self.assertEqual(check["fallback_fraction"], 0)

    def test_a_mesh_that_heat_covers_in_part_takes_all_weights_from_the_proxy(self):
        dest = self.dest / "proxy"
        report = json.loads((dest / "skeleton.json").read_text())
        self.assertTrue(report["proxy"]["watertight"])
        check = rigging.check_binding(dest)
        self.assertEqual(check["counts"]["heat"], 0)
        self.assertEqual(check["counts"]["proxy"], report["vertices"])
        self.assertAlmostEqual(sum(check["fractions"].values()), 1)
        self.assertEqual(check["fallback_fraction"], 0)
        output = glbcheck.inspect_glb(dest / "rigged.glb", require_skin=True)
        original = glbcheck.inspect_glb(self.body)
        self.assertEqual(output["geometry"]["triangles"], original["geometry"]["triangles"])
        self.assertEqual(output["bounds"], original["bounds"])

    def test_fallback_gate_and_override(self):
        rejected = self.dest / "reject"
        self.assertFalse((rejected / "rigged.glb").exists())
        report = json.loads((rejected / "skeleton.json").read_text())
        self.assertEqual(report["issues"], ["empty proxy"])
        self.assertFalse(report["binding"]["ok"])
        with patch("spatial.run_blender"), self.assertRaisesRegex(ValueError, "max_fallback_fraction"):
            spatial.spatial(dict(self.cases["reject"], input=str(self.body)), rejected, Path, self.fail)
        permitted = self.dest / "relax"
        check = rigging.check_binding(permitted)
        self.assertIsNone(check["max_fallback_fraction"])
        self.assertEqual(check["fallback_fraction"], 1.)
        glbcheck.inspect_glb(permitted / "rigged.glb", require_skin=True)

    def test_corrupt_skin(self):
        for error in ("weights", "index", "Cycle", "JOINTS_0"):
            doc, blob, _ = glbcheck._parse_glb_container(self.rigged)
            blob = bytearray(blob)
            attrs = doc["meshes"][0]["primitives"][0]["attributes"]
            if error == "Cycle":
                root = doc["skins"][0]["joints"][0]
                doc["nodes"][root].setdefault("children", []).append(root)
            elif error == "JOINTS_0":
                del attrs["WEIGHTS_0"]
            else:
                field = "WEIGHTS_0" if error == "weights" else "JOINTS_0"
                arr = glbcheck._read_accessor_array(attrs[field], doc["accessors"], doc["bufferViews"], [blob])
                arr[0] = 0 if error == "weights" else 255
            header = json.dumps(doc).encode()
            header += b" " * (-len(header) % 4)
            invalid = self.dest / "invalid.glb"
            invalid.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(blob),
                                            len(header), b"JSON") + header +
                                struct.pack("<I4s", len(blob), b"BIN\0") + blob)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                glbcheck.inspect_glb(invalid, require_skin=True)


class RigBoundaryContractTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        self.source = self.dest / "rest.glb"
        self.ready = {"skin_count": 0, "animation_count": 0, "morph_target_primitives": 0}
        self.morph = {"name": "Open", "input": "expression", "pairs": [[0, 2]]}

    def test_doctor_refuses_an_existing_figure_from_its_header(self):
        import job_fit

        part = {"attributes": {"POSITION": 0}}
        plain = {"asset": {"version": "2.0"}, "meshes": [{"primitives": [part]}]}
        morph = {**plain, "meshes": [{"primitives": [part]}, {"primitives": [{**part, "targets": [{"POSITION": 0}]}]}]}
        skin = {**plain, "skins": [{"joints": [0]}]}
        static = "Rig needs a static GLB without skins, animations or morph targets"
        target = self.dest / "expression.glb"
        existing = {"skeleton": "existing", "morph_targets": [self.morph]}
        rest = "Supply an unanimated rest skin without existing morphs"
        plan = {"rest": self.source, "expression": target}
        for figure, expression, extra, reason in (
                (plain, None, {}, None), (morph, None, {}, static), (skin, None, {}, static),
                ({**plain, "animations": [{}]}, None, {}, static),
                (plain, plain, existing, "Supply a GLB with a skin for skeleton=existing"),
                (skin, None, existing, None), ({**morph, **skin, "meshes": morph["meshes"]}, None, existing, rest),
                (skin, plain, existing, None), (skin, morph, existing, "Expected static expression meshes"),
                ({**plain, "meshes": 3}, None, {}, None), (None, None, {}, None)):
            with self.subTest(figure=figure, expression=expression, extra=extra):
                for path, doc in ((self.source, figure), (target, expression)):
                    path.unlink(missing_ok=True)
                    if doc:
                        rigging.write_glb(path, doc, None)

                def find(name):
                    return plan[name] if plan[name].is_file() else None

                rows = [{"id": "cut", "verdict": "now", "reason": "CPU step"}, {"id": "rig", "verdict": "now", "reason": "fits"}]
                steps = [{"kind": "cutout", "input": "rest"}, {"kind": "rig", "input": "rest", **extra}]
                with patch.object(Path, "read_bytes", side_effect=AssertionError("Only the header may be read")):
                    refused = job_fit.refuse_inputs(rows, steps, find)
                self.assertEqual(refused, ["rig"] if reason else [])
                self.assertEqual([(r["verdict"], r["reason"]) for r in rows],
                                 [("now", "CPU step"), ("never", reason) if reason else ("now", "fits")])

    def test_plan_and_doctor_name_the_refused_figure_only_when_it_exists(self):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(folder.cleanup)
        source = Path(folder.name) / "figure.glb"
        rigging.write_glb(source, {"asset": {"version": "2.0"}, "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0}, "targets": [{"POSITION": 0}]}]}]}, None)
        find = main.input_finder(main.Bindings(ROOT, main.OUT.parents[1]))
        name = source.relative_to(ROOT).as_posix()
        self.assertEqual(find(name), source)
        for later in ("@mesh", "@mesh/prop.glb", "$figure", "@gone-run:mesh", name + ".missing"):
            self.assertIsNone(find(later), later)
        step = {"id": "bones", "kind": "rig", "input": name, "skeleton": "humanoid", "seed": 1}
        info = main.doctor(False, [step])
        self.assertEqual([(r["verdict"], r["reason"]) for r in info["runnability"]],
                         [("never", "Rig needs a static GLB without skins, animations or morph targets")])
        self.assertFalse(info["ok"])
        self.assertIn("an input file cannot be used (see runnability)", info["not_ok"])

    def test_defaults_and_described_values_match_offline_step_contract(self):
        self.assertEqual(rigging.DEFAULTS["retarget"], {
            "auto_map": True, "reference_pose": "rest", "root_motion": True, "loop": False,
            "fps": 24, "scale": 1., "strict_topology": False, "cloth": True,
        })
        rig = rigging.OPTIONS["rig"]
        self.assertEqual(rig["skinning"], ["heat", "proxy", "distance", "rigid", "island"])
        self.assertIn("neutral vertex order", rig["morph_targets"])
        self.assertIn("16..128", rig["proxy_resolution"])
        self.assertIn("0..1", rig["max_fallback_fraction"])
        self.assertEqual(rig["seed"], "nonnegative 63-bit integer")
        retarget = rigging.OPTIONS["retarget"]
        self.assertIn("BVH, FBX or GLB", retarget["motion"])
        self.assertIn("target name overrides", retarget["bone_map"])
        self.assertIn("non-manifold edges", retarget["strict_topology"])

    def test_morphs_keep_zero_vertex_indices_and_exact_utf8_name_limit(self):
        valid = {"kind": "rig", "skeleton": "existing", "morph_targets": [dict(self.morph, name="é" * 31 + "x")]}
        rigging.validate(valid)
        for target in (dict(self.morph, name="é" * 32), dict(self.morph, name="Basis")):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "unique morph names up to 63 bytes"):
                rigging.validate(dict(valid, morph_targets=[target]))
        with self.assertRaisesRegex(ValueError, "unique morph"):
            rigging.validate(dict(valid, morph_targets=[self.morph, self.morph]))
        with self.assertRaisesRegex(ValueError, "nonnegative vertex indices"):
            rigging.validate(dict(valid, morph_targets=[dict(self.morph, pairs=[[-1, 0]])]))
        for extra in ({}, {"rigid_parts": {}}, {"max_fallback_fraction": 0}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "existing with morph_targets and no binding"):
                rigging.validate({"kind": "rig", "skeleton": "existing",
                                  "morph_targets": [self.morph] if extra else [], **extra})
        with self.assertRaisesRegex(ValueError, "proxy_resolution must be an integer in 16..128"):
            rigging.validate({"kind": "rig", "proxy_resolution": 15})

    def test_ordered_template_rejects_bad_keys_duplicate_names_and_self_parenting(self):
        root = {"name": "root", "parent": None, "head": [0, 0, 0], "tail": [0, 1, 0]}
        child = dict(root, name="child", parent=0, head=[0, 1, 0], tail=[0, 2, 0])
        rigging.validate({"kind": "rig", "template": [root, child]})
        invalid = [
            ([dict(root, extra=True)], "Each template bone needs name, parent, head and tail"),
            ([root, dict(child, parent=1)], "earlier bone index"),
            ([root, dict(child, name="root")], "unique template names"),
            ([dict(root, name="")], "unique template names"),
        ]
        for template, message in invalid:
            with self.subTest(template=template), self.assertRaisesRegex(ValueError, message):
                rigging.validate({"kind": "rig", "template": template})

    def test_retarget_rejects_invalid_motion_and_options_independently(self):
        motion = {"kind": "retarget", "motion": "walk.bvh"}
        rigging.validate(dict(motion, fps=1000, trim=[0, 1], scale=.125, bone_map={"Root": "Hips"}, auto_map=False))
        invalid = [
            ({"kind": "retarget"}, "Supply either motion or library"),
            ({"kind": "retarget", "library": "walk", "clip": "custom"},
             "Use a library ID from ./art motions list without clip"),
            (dict(motion, clip="walk"), "Use a nonempty clip name with a GLB or FBX"),
            (dict(motion, motion="walk.fbx", clip=" "), "Use a nonempty clip name with a GLB or FBX"),
            (dict(motion, contacts=[{"joint": "toe", "start": 2, "end": 1}]), "inclusive contact frames"),
            (dict(motion, root_motion=1), "root_motion must be boolean"),
            (dict(motion, auto_map=1), "auto_map must be boolean"),
            (dict(motion, strict_topology=1), "strict_topology must be boolean"),
            (dict(motion, bone_map={"root": "hips", "torso": "hips"}), "one-to-one bone_map"),
            (dict(motion, bone_map={"": "hips"}), "one-to-one bone_map"),
            (dict(motion, trim=[1, 1]), "trim must be"),
            (dict(motion, trim=[0, 2, 4]), "trim must be"),
            (dict(motion, fps=0), "fps must be an integer in 1..1000"),
            (dict(motion, fps=1.), "fps must be an integer in 1..1000"),
            (dict(motion, scale=0), "scale must be positive"),
            (dict(motion, arms="down"), "arms must be hang or clip"),
            (dict(motion, arms="hang", reference_pose="first"), "arms:hang needs reference_pose rest"),
        ]
        for job, message in invalid:
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, message):
                rigging.validate(job)

    def test_runtime_layout_and_dependency_records(self):
        from unittest.mock import call
        import motions

        with patch.object(rigging, "runtime_path", side_effect=lambda path: self.dest / path) as runtime_path:
            python, source, weights = rigging.runtime()
        self.assertEqual((python, source, weights), (
            self.dest / "packages/unirig/.venv/bin/python",
            self.dest / "packages/unirig/src",
            self.dest / "models/unirig/skeleton.ckpt",
        ))
        self.assertEqual(runtime_path.call_args_list, [call("packages/unirig"), call(rigging.CHECKPOINT)])
        self.assertEqual(rigging.required_files([{"kind": "rig"}, {"kind": "retarget", "library": "walk"}]), [
            {"group": "unirig", "path": "models/unirig/skeleton.ckpt", "bytes": 1439617174,
             "source": rigging.MODEL, "sha256": "d8cf9b42d56e7bc316d293597ecf8c4c39a8631cdd44a261ecf388242fabd0f4",
             "license": "MIT"},
            {"group": "motions", "path": motions.PACK, "bytes": motions.SIZE,
             "source": motions.SOURCE, "sha256": motions.SHA256, "license": "CC0-1.0"},
        ])
        self.assertEqual(rigging.required_files([{"kind": "rig", "template": []}, {"kind": "retarget", "motion": "x"}]), [])

        requirements = [python, source / "src/model/unirig_ar.py"]
        for name in ("torch", "torch_cluster", "transformers", "lightning", "trimesh"):
            requirements.append(python.parents[1] / "lib/python3.12/site-packages" / name / "__init__.py")
        with patch.object(rigging, "runtime", return_value=(python, source, weights)):
            self.assertEqual(rigging.problems([{"kind": "rig"}, {"kind": "rig", "device": "cpu"}]),
                             ["packages/unirig-cuda (run ./art setup --tools --stage unirig-cuda)",
                              "packages/unirig (run ./art setup --tools --stage unirig)"])
        rig_doc = (Path(__file__).resolve().parents[2] / "docs/artpipe/kinds/rig.md").read_text(encoding="utf-8")
        self.assertIn("./art setup --tools --stage unirig", rig_doc)
        self.assertNotIn("install_unirig.py", rig_doc)
        with patch.object(rigging, "runtime", return_value=(python, source, weights)):
            for path in requirements:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            self.assertEqual(rigging.problems([{"kind": "rig"}]), [])
            for path in requirements:
                with self.subTest(missing=path.name):
                    path.unlink()
                    self.assertEqual(len(rigging.problems([{"kind": "rig"}])), 1)
                    path.touch()

    def test_gltf_clip_selection_requires_one_named_embedded_action(self):
        doc = {"asset": {"version": "2.0"}, "animations": [{"name": "walk"}, {"name": "run"}]}
        rigging.write_glb(self.source, doc, None)
        with self.assertRaisesRegex(ValueError, "Expected one GLB action. Select a unique clip by name"):
            rigging.select_clip(self.source, self.dest, {})
        job = {"clip": "run"}
        rigging.select_clip(self.source, self.dest, job)
        selected, blob, _ = glbcheck._parse_glb_container(self.dest / "motion.glb")
        self.assertEqual(selected["animations"], [{"name": "run"}])
        self.assertIsNone(blob)
        self.assertEqual(job["clip"], "run")

    def inspect(self, path, **kwargs):
        return {"action_readiness": self.ready}

    def finish_binding(self, count):
        (self.dest / "skeleton.json").write_text(json.dumps({"binding": {"ok": True}}))

        def report(job, dest, resolve, render, **_):
            self.assertEqual(job, {"input": str(dest / "rigged.glb"), "require_skin": True})
            self.assertEqual((resolve, render), (Path, None))
            (dest / "glbcheck.json").write_text(json.dumps({"skin": {"max_influences": count}}))

        self.enterContext(patch.object(spatial, "run_blender"))
        self.enterContext(patch.object(glbcheck, "glbcheck", side_effect=report))

    def test_execute_template_preserves_influence_limit_and_checks_blender_output(self):
        self.enterContext(patch.object(glbcheck, "inspect_glb", side_effect=self.inspect))
        self.finish_binding(3)
        template = [{"name": "root", "parent": None, "head": [0, 0, 0], "tail": [0, 1, 0]}]
        job = {"kind": "rig", "template": template, "max_influences": 3}
        self.assertEqual(rigging.execute(job, self.dest, self.source, Path), self.dest / "rigged.glb")
        options = json.loads((self.dest / "rig.json").read_text())
        self.assertEqual((options["input"], options["template"], options["max_influences"]), (str(self.source), template, 3))
        self.assertNotIn("skeleton", options)
        spatial.run_blender.assert_called_once_with(self.dest, "rig_scene.py")
        with self.assertRaisesRegex(ValueError, "Export exceeds max_influences"):
            rigging.execute(dict(job, max_influences=2), self.dest, self.source, Path)

    def test_existing_morph_requires_rest_skin_and_static_expression_and_cleans_preparation(self):
        import morph_targets

        self.ready["skin_count"] = 1
        expression = self.dest / "expression.glb"
        expression_state = {"skin_count": 0, "animation_count": 0, "morph_target_primitives": 0}

        def inspect(path, **kwargs):
            if path == self.source:
                self.assertEqual(kwargs, {"require_skin": True, "check_quality": False})
                return {"action_readiness": self.ready}
            self.assertEqual(path, expression)
            self.assertEqual(kwargs, {"check_quality": False})
            return {"action_readiness": expression_state}

        def prepare(base, targets, prepared):
            self.assertEqual((base, targets, prepared), (
                self.source, [dict(self.morph, input=str(expression))], self.dest / "registered.glb",
            ))
            prepared.write_bytes(b"registered")
            return {"targets": 1}

        self.enterContext(patch.object(glbcheck, "inspect_glb", side_effect=inspect))
        self.enterContext(patch.object(morph_targets, "prepare", side_effect=prepare))
        self.finish_binding(5)
        def resolve_expression(ref):
            self.assertEqual(ref, "expression")
            return expression

        job = {"kind": "rig", "skeleton": "existing", "morph_targets": [self.morph]}
        path = rigging.execute(job, self.dest, self.source, resolve_expression)
        self.assertEqual(job["morph_targets"], [self.morph])
        self.assertEqual(path.read_bytes(), b"registered")
        self.assertFalse((self.dest / "registered.glb").exists())
        opts = json.loads((self.dest / "rig.json").read_text())
        self.assertEqual((opts["skeleton"], opts["morph_report"]), ("existing", {"targets": 1}))

        self.ready["animation_count"] = 1
        with self.assertRaisesRegex(ValueError, "Supply an unanimated rest skin without existing morphs"):
            rigging.execute(job, self.dest, self.source, resolve_expression)
        self.ready["animation_count"] = 0
        expression_state["skin_count"] = 1
        with self.assertRaisesRegex(ValueError, "Expected static expression meshes"):
            rigging.execute(job, self.dest, self.source, resolve_expression)
        spatial.run_blender.assert_called_once()

    def test_retarget_motion_resolution_contacts_and_output_validation(self):
        from unittest.mock import Mock
        import contacts
        import motions
        import retarget_skin

        self.ready["skin_count"] = 1
        library = self.dest / "library.glb"
        rigging.write_glb(library, {"asset": {"version": "2.0"}, "animations": [{"name": motions.CLIPS["walk"]}]}, None)

        def blender(dest, script):
            self.assertEqual((dest, script), (self.dest, "retarget_scene.py"))
            options = json.loads((dest / "retarget.json").read_text())
            self.assertEqual((options["motion"], options["input"], options["strict_topology"]),
                             (str(library), str(self.source), True))
            self.assertTrue((dest / "motion.glb").is_file())
            (dest / "mapping.json").write_text(json.dumps({
                "clip": "walk", "root": "hips", "frames": 5, "displacement": [7, 8, 9],
            }))

        job = {"kind": "retarget", "library": "walk", "strict_topology": True,
               "contacts": [{"joint": "toe", "start": 0, "end": 4}]}
        original = {"action_readiness": self.ready}
        resolver = Mock(return_value=library)
        with (patch.object(glbcheck, "inspect_glb", return_value=original) as inspect,
              patch.object(motions, "resolve", return_value=library) as resolve_library,
              patch.object(spatial, "run_blender", side_effect=blender),
              patch.object(contacts, "repair", return_value=({"root_displacement_m": [1, 2, 3]}, None)) as repair,
              patch.object(loose_cloth, "repair", return_value={"cloth": False}) as hang,
              patch.object(retarget_skin, "check_output") as check):
            path = rigging.execute(job, self.dest, self.source, resolver)
            self.assertEqual(path, self.dest / "animated.glb")
            resolve_library.assert_called_once_with(rigging.runtime_home, "walk")
            resolver.assert_not_called()
            inspect.assert_called_once_with(self.source, require_skin=True, check_quality=False)
            check.assert_called_once_with(self.source, original, path, self.dest, True)
            self.assertEqual(repair.call_args.args[2:], ("walk", "hips", 5))
            hang.assert_called_once_with(path, "walk", 5, 24, False)
            self.assertFalse((self.dest / "motion.glb").exists())
            report = json.loads((self.dest / "mapping.json").read_text())
            self.assertEqual((report["displacement"], report["source_displacement"]), ([1, -3, 2], [7, 8, 9]))
            self.assertEqual(report["cloth"], {"cloth": False})

            self.assertEqual(json.loads((self.dest / "retarget.json").read_text())["stride"], motions.STRIDE["walk"])
            arms = lambda: json.loads((self.dest / "retarget.json").read_text())["arms"]
            self.assertEqual(arms(), "hang")
            for more, expected in ((dict(arms="clip"), "clip"), (dict(reference_pose="first"), "clip")):
                rigging.execute(dict(job, cloth=False, **more), self.dest, self.source, resolver)
                self.assertEqual(arms(), expected)
            with patch.object(motions, "HANG", set()):      # a clip whose arms are not to hang, such as the run
                rigging.execute(dict(job, cloth=False), self.dest, self.source, resolver)
            self.assertEqual(arms(), "clip")

            raw_job = dict(job, motion="resolve-me")
            raw_job.pop("library")
            raw_job["cloth"] = False
            rigging.execute(raw_job, self.dest, self.source, resolver)
            resolver.assert_called_once_with("resolve-me")
            hang.assert_called_once()

    def test_unirig_pipeline_uses_local_dependencies_and_reports_launch_errors(self):
        from unittest.mock import Mock

        self.enterContext(patch.object(glbcheck, "inspect_glb", side_effect=self.inspect))
        self.finish_binding(3)
        python = self.dest / "python"
        src = self.dest / "uni"
        weights = self.dest / "weights"
        weights.write_bytes(b"unused")
        job = {"kind": "rig", "seed": 19, "device": "cpu"}
        with (patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}),
              patch.object(rigging, "runtime", return_value=(python, src, weights)),
              patch.object(rigging, "predict_on_card", return_value="no card here") as card,
              patch.object(rigging, "problems") as missing,
              patch.object(rigging.capacity, "threads", return_value=3) as threads,
              patch("weight_pins.file_digest") as checksum,
              patch.object(rigging.subprocess, "run") as command):
            missing.return_value = ["runtime module"]
            checksum.return_value = ("changed", 6)
            with self.assertRaisesRegex(ValueError,
                                        "Missing or changed dependencies: runtime module, models/unirig/skeleton.ckpt"):
                rigging.execute(job, self.dest, self.source, Path)
            checksum.assert_called_once_with(rigging.runtime_home, weights, expected=rigging.WEIGHTS)
            command.assert_not_called()

            missing.return_value = []
            checksum.return_value = (rigging.WEIGHTS, 6)
            command.return_value = Mock(returncode=2)
            with self.assertRaisesRegex(RuntimeError, "UniRig failed. See .*unirig.log"):
                rigging.execute(job, self.dest, self.source, Path)
            args, kwargs = command.call_args
            self.assertEqual(args[0], [python, "-B", Path(rigging.__file__).with_name("unirig_predict.py"), self.dest, weights])
            self.assertEqual((kwargs["cwd"], kwargs["stderr"]), (src, subprocess.STDOUT))
            expected_env = {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "PYTHONPATH": ""}
            self.assertEqual({name: kwargs["env"][name] for name in expected_env}, expected_env)
            opts = json.loads((self.dest / "rig.json").read_text())
            self.assertEqual((opts["seed"], opts["threads"], opts["device"], opts["unirig"]), (
                19, 3, "cpu", {"commit": rigging.SOURCE_REV, "sha256": rigging.WEIGHTS, "weights_license": "MIT"},
            ))
            threads.assert_called_once_with(8)
            spatial.run_blender.assert_not_called()

            card.assert_not_called()
            command.reset_mock()
            with patch("ways.to_install", return_value=None), \
                    self.assertRaisesRegex(RuntimeError, "no card here.*device=cpu"):      # never the processor by itself
                rigging.predict(self.dest, weights, {"device": "cuda"})
            card.assert_called_once_with(self.dest, weights)
            command.assert_not_called()
            command.return_value = Mock(returncode=0)
            rigging.predict(self.dest, weights, {"device": "cpu"})
            command.assert_called_once()

    def test_the_card_is_held_only_while_the_model_runs(self):
        from contextlib import contextmanager
        import sys
        import broker_runner
        import comfy_server
        import gpu_admission
        import setup_settings
        import step_measure
        import weight_cache

        events, worker, need = [], self.dest / "unirig_predict.py", rigging.CARD_MIB

        @contextmanager
        def lease(job, *args, **kwargs):
            self.assertEqual((self.dest / "loaded").read_text(), "yes")     # the model is in memory by now
            events.append("lease")
            try:
                yield
                events.append("released")
            except Exception as exc:
                events.append(type(exc).__name__)
                raise

        def write(end):
            worker.write_text("import sys\nfrom pathlib import Path\ndest = Path(sys.argv[1])\nprint('chatter')\n"
                              "(dest / 'loaded').write_text('yes')\nprint('ready', flush=True)\n"
                              "assert sys.stdin.readline() == 'go\\n'\n" + end)
        with (patch.object(rigging, "runtime", return_value=(Path(sys.executable), self.dest, None)),
              patch.object(rigging, "complete", return_value=True) as complete,
              patch.object(rigging, "__file__", str(self.dest / "rigging.py")),
              patch.object(setup_settings, "configured_gpu_device", return_value=None) as device,
              patch.object(weight_cache, "warm", side_effect=lambda _: events.append("warm")),
              patch.object(step_measure, "peak", side_effect=lambda v: events.append(v)),
              patch.object(gpu_admission, "physical_sample", side_effect=[None] + [{"free_vram_mib": 500}] * 9),
              patch.object(comfy_server, "make_room", side_effect=lambda free, need: events.append((free(), need))),
              patch.object(broker_runner, "gpu", lease)):
            write("print('more chatter')\nprint('peak', 12.5)\n")
            self.assertIsNone(rigging.predict_on_card(self.dest, self.source))
            self.assertEqual(events, ["warm", "lease", (need, need), 12.5, "released"])
            events.clear()
            write("raise SystemExit('CUDA out of memory')\n")            # another program may be gone the second time
            self.assertIn("unirig_card.log", rigging.predict_on_card(self.dest, self.source))
            self.assertIn("out of memory", (self.dest / "unirig_card.log").read_text())
            self.assertEqual(events, ["warm", "lease", (500, need), "CardError"] * 2)
            events.clear()
            write("raise SystemExit('wrong driver')\n")
            self.assertIn("unirig_card.log", rigging.predict_on_card(self.dest, self.source))
            self.assertEqual(events, ["warm", "lease", (500, need), "CardError"])
            events.clear()
            worker.write_text("raise SystemExit('no such library')\n")
            self.assertIn("failed on the card", rigging.predict_on_card(self.dest, self.source))
            device.return_value = "cpu"
            self.assertIn("gpu_device", rigging.predict_on_card(self.dest, self.source))
            device.return_value, complete.return_value = None, False
            self.assertIn("not installed", rigging.predict_on_card(self.dest, self.source))
            self.assertNotIn("lease", events)

    def test_plan_declares_the_card_only_for_the_card_version(self):
        import job_fit
        host = {"device_resolution": {"device": {"vram_mib": 16000, "free_mib": 4000}}, "ram_mib": 64000,
                "ram_available_mib": 32000}
        steps = [{"id": "a", "kind": "rig"}, {"id": "b", "kind": "rig", "device": "cpu"},
                 {"id": "c", "kind": "rig", "skeleton": "humanoid"}]
        with patch.object(rigging, "no_card", return_value="none"):      # what is installed changes nothing
            card, cpu, template = job_fit.rows(steps, host, [], lambda step: "blender")
        self.assertEqual((card["vram_mib"], card["verdict"]), (rigging.CARD_MIB, "here"))
        self.assertEqual(card["options"], [{"device": "cpu"}])
        self.assertEqual([(r["vram_mib"], r["verdict"]) for r in (cpu, template)], [(0, "now")] * 2)

    def test_time_estimates_separate_the_ways_to_find_joints(self):
        import job_timing
        import step_measure
        steps = [{"kind": "rig", "id": "a"}, {"kind": "rig", "id": "b", "device": "cpu"},
                 {"kind": "rig", "id": "c", "skeleton": "humanoid"}]
        with patch.object(rigging, "no_card", return_value=None):
            keys = list(step_measure.identities(steps, lambda _: "blender", self.dest))
            self.assertEqual([k[1] for k in keys], ["unirig-cuda", "unirig-cpu", "template"])
            rows = job_timing.estimate(steps, lambda _: "blender", home=self.dest)["steps"]
        card, processor, template = (r["seconds"] for r in rows)
        self.assertGreater(processor[0], card[1])
        self.assertLess(template[1], card[1])
        with patch.object(rigging, "no_card", return_value="none"):
            self.assertEqual(rigging.method({"kind": "rig"}), "unirig-cuda")
