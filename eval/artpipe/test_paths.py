"""Exercise runtime discovery and checkout isolation without a server or weights."""

import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/artpipe")]

import art
import main
import paths

def setUpModule():
    """These queues are real: how much memory other programs leave free on this machine must not decide."""
    unittest.enterModuleContext(mock.patch("host_info._physical_ram_mib", return_value=64000))


class ModelStoreTests(unittest.TestCase):
    def test_publish_without_hard_links_never_overwrites_the_first_writer(self):
        import errno

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(
                os, "link", side_effect=PermissionError(errno.EPERM, "unsupported")):
            first, second, target = [Path(folder) / name for name in ("first", "second", "target")]
            first.write_bytes(b"winner")
            second.write_bytes(b"loser")
            paths.publish_new(first, target)
            with self.assertRaises(FileExistsError):
                paths.publish_new(second, target)
            self.assertEqual(target.read_bytes(), b"winner")
            self.assertEqual(second.read_bytes(), b"loser")

    def test_pinned_root_store_and_local_precedence(self):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            home = Path(folder)
            local = home / "comfyui/models/vae/test.safetensors"
            shared = home / "models/vae/test.safetensors"
            store = home / "workflows/artpipe/models"
            for path in (local.parent, shared.parent, store):
                path.mkdir(parents=True)
            shared.write_bytes(b"small")
            config = home / "comfyui/extra_model_paths.yaml"
            config.write_text(json.dumps({"artpipe": {"base_path": "..", "vae": "models/vae"}}))
            pin = hashlib.sha256(config.read_bytes()).hexdigest()
            lock = home / "comfyui.lock.json"
            rel = local.relative_to(home)
            with (mock.patch.object(paths, "runtime_home", home),
                  mock.patch.object(main.profiles, "runtime_home", home),
                  mock.patch.object(main.profiles, "STORE", store),
                  mock.patch.object(main.profiles, "ROOT", home)):
                self.assertEqual(paths.runtime_path(rel), local)
                lock.write_text(json.dumps({"extra_model_paths_sha256": pin}))
                self.assertEqual(paths.runtime_path(rel), shared)
                main.profiles.register("custom", "klein", {"files": {"vae": shared.name}})
                info = main.profiles.catalog("custom", discover=True)
                self.assertEqual(info["unclassified"]["vae"], [shared.name])
                self.assertEqual(info["pins"]["vae"]["sha256"], main.sha(shared))
                local.write_bytes(b"original")
                self.assertEqual(paths.runtime_path(rel), local)
                local.unlink()
                config.write_text("{}")
                self.assertEqual(paths.runtime_path(rel), local)


@unittest.skipUnless(shutil.which("git"), "Git is needed to create the test worktree")
class WorktreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        sandbox = tempfile.TemporaryDirectory(dir=tmp)
        cls.addClassCleanup(sandbox.cleanup)
        cls.base = Path(sandbox.name)
        cls.repo = cls.base / "repo"
        cls.tree = cls.base / "linked checkout"
        tools = cls.repo / "tools/artpipe"
        tools.mkdir(parents=True)
        for name in ("paths.py", "no_servers.py", "startup_env.py", "probe.py", "render_lock.py"):
            shutil.copyfile(ROOT / "tools/artpipe" / name, tools / name)

        def git(*args):
            subprocess.run(["git", *args], cwd=cls.repo, check=True, capture_output=True,
                           env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})

        git("init", "-q")
        git("add", "tools")
        git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
            "commit", "--no-gpg-sign", "-qm", "Fixture")
        git("worktree", "add", "--detach", str(cls.tree))

    def test_main_and_worktree_share_one_lock_without_git_on_path(self):
        comfy = self.repo / "comfyui/main.py"
        comfy.parent.mkdir(exist_ok=True)
        comfy.touch()
        for root in (self.repo, self.tree):
            with self.subTest(root=root):
                env = dict(os.environ, ARTPIPE_HOME="", PATH="")
                result = subprocess.check_output(
                    [sys.executable, "-B", "-I", "-S", "-c",
                     'import sys, json; sys.path.insert(0, "tools/artpipe"); '
                     'import probe, render_lock; '
                     'print(json.dumps(dict(probe.runtime_info(), lock=str(render_lock.LOCK_PATH))))'],
                    cwd=root, env=env, text=True)
                self.assertEqual(json.loads(result), {
                    "code_root": str(root), "runtime_home": str(self.repo),
                    "comfyui_installed": True, "lock": str(self.repo / "data/artpipe/render.lock"),
                })

    def test_interpreter_selection_and_override(self):
        shared = self.repo / "comfyui/.venv/bin/python"
        alternate = self.base / "other/.venv/bin/python"
        for path in (shared, alternate):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.assertEqual(art.find_python(self.tree, {}, in_venv=False), shared)
        env = {"ARTPIPE_HOME": str(self.base / "other")}
        for root in (self.repo, self.tree):
            self.assertEqual(paths.resolve_runtime_home(root, env), self.base / "other")
            self.assertEqual(art.find_python(root, env, in_venv=False), alternate)
        self.assertEqual(art.build_env(self.tree, env)["TMPDIR"], str(self.tree / "data/artpipe/tmp"))

    def test_independent_cli_interpreter_is_selected_in_the_worktree_only_after_publication(self):
        shared = self.repo / "comfyui/.venv/bin/python"
        staged = self.repo / "packages/cli-3.12.16/bin/python"
        for path in (shared, staged):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.assertEqual(art.find_python(self.tree, {}, in_venv=False), shared)
        active = self.repo / "packages/cli"
        staged.parents[1].rename(active)
        self.addCleanup(shutil.rmtree, active)
        for root in (self.repo, self.tree):
            self.assertEqual(art.find_python(root, {}, in_venv=False), active / "bin/python")
            self.assertEqual(art.find_python(root, {"ARTPIPE_PYTHON": str(shared)}, in_venv=False),
                             shared)

    def test_the_small_cli_stage_never_takes_the_place_of_an_installed_comfyui(self):
        home = self.base / "fresh"
        env = {"ARTPIPE_HOME": str(home)}
        small, full = home / "packages/cli/bin/python", home / "comfyui/.venv/bin/python"
        small.parent.mkdir(parents=True)
        small.touch()
        (home / "packages/cli/.artpipe.json").write_text("{}")
        self.assertEqual(art.find_python(self.repo, env, in_venv=False), small)
        full.parent.mkdir(parents=True)
        full.touch()
        self.assertEqual(art.find_python(self.repo, env, in_venv=False), full)

    def test_relative_gitdir_absolute_commondir_and_broken_metadata(self):
        root = self.base / "standalone"
        root.mkdir()
        self.assertEqual(paths.resolve_runtime_home(root, {}), root)
        marker = root / ".git"
        marker.write_text("gitdir: ../admin\n")
        admin = self.base / "admin"
        admin.mkdir()
        (admin / "commondir").write_text(str(self.repo / ".git") + "\n")
        self.assertEqual(paths.resolve_runtime_home(root, {}), self.repo)
        (admin / "commondir").write_text("missing\n")
        for value in ("gitdir: ../admin", "gitdir: no-such-dir", "invalid"):
            marker.write_text(value)
            with self.subTest(value=value), self.assertWarnsRegex(RuntimeWarning, "gitdir.*Falling back"):
                self.assertEqual(paths.resolve_runtime_home(root, {}), root)
        self.assertEqual(paths.resolve_runtime_home(root, {"ARTPIPE_HOME": "../other"}), self.base / "other")

    def test_staged_dev_checkouts_use_the_canonical_queue_home(self):
        canonical = self.base / "canonical"
        canonical.mkdir()
        (canonical / "art.py").touch()
        source = self.repo.parent / "runtime/ready/source"
        source.parent.mkdir(parents=True)
        source.write_text(str(canonical) + "\n")
        self.addCleanup(source.unlink)
        for root in (self.repo, self.tree):
            self.assertEqual(paths.resolve_runtime_home(root, {}), canonical)
            self.assertEqual(paths.resolve_runtime_home(root, {"ARTPIPE_HOME": str(root)}), root)
        (canonical / "art.py").unlink()
        with self.assertRaisesRegex(ValueError, "Invalid canonical"):
            paths.resolve_runtime_home(self.tree, {})

    def test_registration_keeps_local_records_in_runtime_home(self):
        store = self.tree / "workflows/artpipe/models"
        store.mkdir(parents=True)
        weight = self.repo / "comfyui/models/checkpoints/example.safetensors"
        weight.parent.mkdir(parents=True)
        weight.write_bytes(b"test weight")
        with (mock.patch.object(main, "ROOT", self.tree),
              mock.patch.object(main.profiles, "ROOT", self.tree),
              mock.patch.object(main.profiles, "STORE", store),
              mock.patch.object(main.profiles, "runtime_home", self.repo)):
            with self.assertRaises(ValueError):
                main.local(weight)
            main.profiles.register("custom", "sdxl", {"files": {"checkpoint": weight.name}})
            info = main.profiles.catalog("custom", discover=True)
            self.assertEqual(info["unclassified"]["checkpoints"], [weight.name])
            self.assertEqual(info["pins"]["checkpoint"]["sha256"], main.sha(weight))
            self.assertTrue((self.repo / "data/artpipe/models/records/custom.json").is_file())
            self.assertFalse((store / "custom.json").exists())
            self.assertFalse((self.repo / "workflows").exists())
            self.assertFalse((self.tree / "comfyui").exists())

    def test_server_owns_uploads_and_outputs_stay_local(self):
        source = self.tree / "input.png"
        source.write_bytes(b"test input")
        name = main.sha(source) + ".png"
        dest = self.tree / "output/artpipe/run/step"
        dest.mkdir(parents=True)
        result = self.repo / "comfyui/output/artpipe/run/step/pass-01_00001.png"
        result.parent.mkdir(parents=True, exist_ok=True)
        result.write_bytes(b"test output")
        graph = {"1": {"class_type": "LoadImage", "inputs": {"image": source.name}}}
        with (mock.patch.object(main, "ROOT", self.tree),
              mock.patch.object(paths, "runtime_home", self.repo),
              mock.patch.object(main.comfy_server, "LOCAL", False),
              mock.patch.object(main, "event"), mock.patch.object(main, "render_lock"),
              mock.patch.object(main, "api", side_effect=[
                  {"name": name, "subfolder": "artpipe"}, {}, {"prompt_id": "id"},
                  {"id": {"status": {"status_str": "success"}}}, {},
              ]) as api):
            nodes = {"LoadImage": {"input": {"required": {"image": ["STRING"]}}}}
            output = main.execute(graph, dest, {"graphs": []}, lambda: None, nodes,
                                  {"kind": "depth"}, "manifest.json", None, None)
        upload = api.call_args_list[0]
        self.assertEqual(upload.args[0], "/upload/image")
        self.assertIn(source.read_bytes(), upload.args[1])
        self.assertIn("multipart/form-data", upload.kwargs["content_type"])
        sent = json.loads((dest / "pass-01.api.json").read_text())
        self.assertEqual(sent["1"]["inputs"]["image"], "artpipe/" + name)
        self.assertEqual(graph["1"]["inputs"]["image"], source.name)
        self.assertFalse((self.repo / "comfyui/input").exists())
        self.assertFalse((self.tree / "comfyui").exists())
        self.assertEqual(output, dest / "pass-01.png")
        self.assertEqual(output.read_bytes(), result.read_bytes())

    def test_pose_retry_stages_the_original_control_on_each_pass(self):
        import pose_check

        dest = self.tree / "output/artpipe/retry/pose"
        dest.mkdir(parents=True)
        source = dest / "control.png"
        source.write_bytes(b"generated skeleton")
        name = main.sha(source) + ".png"
        folder = self.repo / "comfyui/output/artpipe/retry/pose"
        folder.mkdir(parents=True)
        for n in (1, 2):
            (folder / f"pass-{n:02d}_00001.png").write_text(str(n))
        graph = {"1": {"class_type": "LoadImage", "inputs": {"image": str(source)}},
                 "2": {"class_type": "KSampler", "inputs": {"seed": 7}}}
        report = {"graphs": []}
        step = {"kind": "pose", "seed": 7, "width": 448, "height": 640}

        def render(g):
            return main.execute(g, dest, report, lambda: None, {}, step, "manifest.json", None, None)

        with (mock.patch.object(main, "ROOT", self.tree),
              mock.patch.object(paths, "runtime_home", self.repo),
              mock.patch.object(main.comfy_server, "SHARED_FILES", True),
              mock.patch.object(main.comfy_graphs, "load_nodes"),
              mock.patch.object(main.comfy_graphs, "validate_graph", return_value=[]),
              mock.patch.object(main.contract, "BATCHED", ()),
              mock.patch.object(main, "submit"), mock.patch.object(main, "render_lock"),
              mock.patch.object(main, "api", return_value={"name": name, "subfolder": "artpipe"}),
              mock.patch.object(pose_check, "look", side_effect=[
                  {"ok": False, "off": .4, "joints": {}}, {"ok": True, "off": 0, "joints": {}}])):
            chosen = pose_check.draw(step, [], dest, render, graph, get=lambda: (object(), None))
        self.assertEqual(chosen.read_text(), "2")
        for n in (1, 2):
            sent = json.loads((dest / f"pass-{n:02d}.api.json").read_text())
            self.assertEqual(sent["1"]["inputs"]["image"], "artpipe/" + name)
            self.assertEqual(sent["2"]["inputs"]["seed"], 6 + n)
        self.assertEqual(graph["1"]["inputs"]["image"], str(source))

    def test_a_song_stopped_in_its_third_take_goes_on_with_the_first_two(self):
        import sound

        job = {"id": "song", "kind": "music", "prompt": "Folk guitar", "key": "A major", "seconds": 4, "seed": 9}
        seeds = [9 + n * sound.KEY_RETRY_SEED_OFFSET for n in range(4)]
        sent = []

        def run(name, previous, stop):
            dest = self.tree / "output/artpipe" / name / "song"
            dest.mkdir(parents=True)
            report = {"graphs": []}

            def submit(graph, entry, *_):
                entry["prompt_id"] = f"{name}-{len(report['graphs'])}"
                if len(report["graphs"]) == stop:
                    raise KeyboardInterrupt
                sent.append(graph["6"]["inputs"]["seed"])
                target = self.repo / "comfyui/output" / graph["8"]["inputs"]["filename_prefix"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.with_name(target.name + "_00001.flac").write_text(str(sent[-1]))

            with mock.patch.object(main, "submit", side_effect=submit):
                try:
                    for seed in seeds:
                        out = main.execute(sound.audio_graph(dict(job, seed=seed))[0], dest, report, lambda: None, {}, job,
                                           name, None, previous)
                        self.assertEqual(out.read_text(), str(seed))
                except KeyboardInterrupt:
                    pass
            return SimpleNamespace(unfinished=[{"id": "song", "graphs": report["graphs"]}], folder=dest.parent, manifest=name)

        with (mock.patch.object(main, "ROOT", self.tree), mock.patch.object(paths, "runtime_home", self.repo),
              mock.patch.object(main, "local", side_effect=Path),
              mock.patch.object(main.comfy_server, "SHARED_FILES", True),
              mock.patch.object(main.comfy_server, "prompt_state",
                                side_effect=lambda key: ("error" if key == "one-3" else "success", None)),
              mock.patch.object(main.comfy_graphs, "load_nodes"),
              mock.patch.object(main.comfy_graphs, "validate_graph", return_value=[]),
              mock.patch.object(main.contract, "BATCHED", ())):
            run("two", run("one", None, stop=3), stop=None)
        self.assertEqual(sent, seeds)


class PathContractTests(unittest.TestCase):
    def test_windows_layer_filename_is_refused_before_creating_the_pack(self):
        import layerset
        import numpy as np

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "layerset"
            layers = layerset.LayerSet(4, 4)
            layers.add("part?one", np.full((4, 4, 4), 255, dtype=np.uint8), id="part")
            with mock.patch.object(paths, "os", wraps=os) as windows:
                windows.name = "nt"
                with self.assertRaisesRegex(ValueError, "layer 'part\\?one'.*Windows filenames"):
                    layers.save(target, masks=False)
            self.assertFalse(target.exists())

    def setUp(self):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        sandbox = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(sandbox.cleanup)
        self.base = Path(sandbox.name).resolve()

    def test_common_dir_without_head_falls_back_to_checkout(self):
        root = self.base / "standalone"
        root.mkdir()
        (root / ".git").write_text("gitdir: ../admin\n")
        (self.base / "admin/nested/.git").mkdir(parents=True)
        (self.base / "admin/commondir").write_text("nested/.git\n")
        with self.assertWarnsRegex(RuntimeWarning, "gitdir.*Falling back"):
            self.assertEqual(paths.resolve_runtime_home(root, {}), root)

    def test_contained_accepts_project_paths_when_the_checkout_is_the_cwd(self):
        target = ROOT / "eval/artpipe/test_paths.py"
        previous = Path.cwd()
        os.chdir(ROOT)
        self.addCleanup(os.chdir, previous)
        self.assertEqual(paths.contained(ROOT / "eval/artpipe", "test_paths.py"), target)

    def test_find_command_accepts_both_packaged_ktx_layouts(self):
        home = self.base / "home"
        home.mkdir()
        primary = home / paths.PACKAGE_COMMANDS["ktx"][0]
        primary.parent.mkdir(parents=True)
        primary.touch(mode=0o700)
        self.assertEqual(paths.find_command("ktx", home=home), str(primary))
        primary.unlink()
        alternate = home / paths.PACKAGE_COMMANDS["ktx"][1]
        alternate.touch(mode=0o700)
        self.assertEqual(paths.find_command("ktx", home=home), str(alternate))

    def test_package_path_uses_only_the_copy_named_for_this_home(self):
        with tempfile.TemporaryDirectory() as tmp:
            home, copy = Path(tmp) / "home", Path(tmp) / "copy"
            copy.mkdir()
            installed = home / "packages/voice"
            for named, expected in (({}, installed), ({installed: copy}, copy),
                                    ({installed: Path(tmp) / "gone"}, installed),
                                    ({Path(tmp) / "other/packages/voice": copy}, installed)):
                value = json.dumps({str(k): str(v) for k, v in named.items()})
                with self.subTest(named=value), mock.patch.dict(os.environ, ARTPIPE_PACKAGE_COPIES=value):
                    self.assertEqual(paths.package_path(home, "voice"), expected)

    def test_runtime_path_rejects_paths_outside_the_home(self):
        home = self.base / "home"
        home.mkdir()
        outside = self.base / "outside.bin"
        outside.write_bytes(b"not a weight")
        with mock.patch.object(paths, "runtime_home", home):
            with self.assertRaises(ValueError):
                paths.runtime_path("../outside.bin")
            alias = home / "comfyui/models/vae/alias.bin"
            alias.parent.mkdir(parents=True)
            alias.symlink_to(outside)
            with self.assertRaises(ValueError):
                paths.runtime_path("comfyui/models/vae/alias.bin")

    def test_shared_models_honours_only_a_canonical_local_lock(self):
        home = self.base / "home"
        home.mkdir()
        (home / "comfyui").mkdir()
        config = home / "comfyui/extra_model_paths.yaml"
        config.write_text(json.dumps({"artpipe": {"base_path": "..", "vae": "models/vae"}}))
        digest = hashlib.sha256(config.read_bytes()).hexdigest()
        local_lock = home / "data/artpipe/comfy/comfyui.lock.json"
        local_lock.parent.mkdir(parents=True)
        local_lock.write_text(json.dumps({"extra_model_paths_sha256": digest}))
        (home / "comfyui.lock.json").write_text(json.dumps({"extra_model_paths_sha256": "stale"}))
        self.assertEqual(paths.shared_models(home, "vae"), home / "models" / "vae")
        replaced = self.base / "replaced-lock.json"
        replaced.write_text(json.dumps({"extra_model_paths_sha256": digest}))
        local_lock.unlink()
        local_lock.symlink_to(replaced)
        self.assertIsNone(paths.shared_models(home, "vae"))

    def test_shared_models_ignores_a_symlinked_config(self):
        home = self.base / "home"
        home.mkdir()
        (home / "comfyui").mkdir()
        config = home / "comfyui/extra_model_paths.yaml"
        config.write_text(json.dumps({"artpipe": {"base_path": "..", "vae": "models/vae"}}))
        real = self.base / "installed.json"
        real.write_bytes(config.read_bytes())
        config.unlink()
        config.symlink_to(real)
        (home / "comfyui.lock.json").write_text(json.dumps(
            {"extra_model_paths_sha256": hashlib.sha256(real.read_bytes()).hexdigest()}))
        self.assertIsNone(paths.shared_models(home, "vae"))

    def test_shared_output_resolves_by_run(self):
        root = self.base / "tree"
        home = self.base / "home"
        root.mkdir()
        home.mkdir()
        store = paths.Store(root, home)
        (root / "output/artpipe/other").mkdir(parents=True)
        (home / "output/artpipe/take").mkdir(parents=True)
        name = "output/artpipe/take/a.png"
        self.assertEqual(store.local(name), home / name)

    def test_printed_paths_can_be_opened_from_caller_cwd(self):
        import execution

        root = self.base / "worktree"
        home = self.base / "runtime"
        caller = self.base / "elsewhere"
        for d in (root, home, caller):
            d.mkdir()
        store = paths.Store(root, home)
        sample = home / "output/artpipe/take/step/out.png"
        sample.parent.mkdir(parents=True)
        sample.write_bytes(b"ok")

        # Same checkout and cwd stays concise relative.
        self.assertEqual(paths.Store(home, home).openable(sample, cwd=home), "output/artpipe/take/step/out.png")
        # Shared runtime from a worktree returns an absolute path even if cwd is home.
        from_root = store.openable(sample, cwd=root)
        self.assertTrue(Path(from_root).is_absolute())
        self.assertTrue(Path(from_root).is_file())
        self.assertEqual(Path(from_root).resolve(), sample)
        from_home = store.openable(sample, cwd=home)
        self.assertTrue(Path(from_home).is_absolute())
        # Calling from another directory returns an openable path from that directory.
        from_caller = store.openable(sample, cwd=caller)
        self.assertTrue(Path(from_caller).is_absolute())
        self.assertEqual(Path(from_caller).resolve(), sample)

        # End-to-end plan --save, run, status, status --full, and bundle from worktree with home != root.
        out = home / "output/artpipe"
        out.mkdir(parents=True, exist_ok=True)
        events = []

        def fake_dispatch(j, dest, resolve, render, route, report, state, *args, **kwargs):
            (dest / "atlas.json").write_text("{}", encoding="utf-8")
            target = dest / "atlas.png"
            target.write_bytes(b"png")
            return target, {"path": main.rel(target), "sha256": main.sha(target)}

        with (mock.patch.object(main, "ROOT", root), mock.patch.object(main, "OUT", out),
              mock.patch.object(execution, "dispatch", side_effect=fake_dispatch),
              mock.patch.object(main, "event", side_effect=lambda **kw: events.append(kw)),
              mock.patch.dict(os.environ, {"ARTPIPE_CALLER_CWD": str(root)})):
            planned = main.plan({"goal": "fx", "preset": "burst", "seed": 1}, save="openable_take")
            self.assertTrue(Path(planned["job"]).is_absolute())
            self.assertTrue(Path(planned["job"]).is_file())
            ran = main.run({"steps": [{"id": "burst", "kind": "particles", "preset": "burst", "seed": 1}]})
            self.assertTrue(Path(ran["manifest"]).is_absolute())
            self.assertTrue(Path(ran["results"]["burst"]).is_absolute())
            # On-disk manifest stays portable.
            on_disk = json.loads(Path(ran["manifest"]).read_text(encoding="utf-8"))
            self.assertTrue(on_disk["manifest"].startswith("output/artpipe/"))
            # Progress events printed openable paths.
            self.assertTrue(Path(events[0]["manifest"]).is_absolute())
            self.assertTrue(Path(events[-1]["result"]).is_absolute())
            # Status, status --full, and bundle also return absolute openable paths.
            st = main.statuses(SimpleNamespace(manifest=[on_disk["id"]], wait=None, max_bytes=2048,
                                               outputs=False, full=False))
            self.assertTrue(Path(st["manifest"]).is_absolute())
            self.assertTrue(Path(st["results"]["burst"]).is_absolute())
            full = main.statuses(SimpleNamespace(manifest=[on_disk["id"]], wait=None, max_bytes=2048,
                                                 outputs=False, full=True))
            self.assertTrue(Path(full["manifest"]).is_absolute())
            self.assertTrue(Path(full["steps"][0]["result"]["path"]).is_absolute())
            self.assertTrue(Path(full["steps"][0]["result"]["path"]).is_file())
            bundled = main.Run(root, on_disk["id"], home).bundle(["burst"])
            self.assertTrue(Path(bundled["review"]).is_absolute())
            self.assertTrue(Path(bundled["review"]).is_file())

    def test_save_taken_names_free_alternative(self):
        root = self.base / "repo"
        out = root / "output/artpipe"
        out.mkdir(parents=True)
        with mock.patch.object(main, "ROOT", root), mock.patch.object(main, "OUT", out):
            first = main.plan({"goal": "fx", "preset": "burst", "seed": 1}, save="drafts1")
            self.assertTrue(first["saved"])
            self.assertNotIn("saved_as", first)
            second = main.plan({"goal": "fx", "preset": "burst", "seed": 2}, save="drafts1")
            self.assertTrue(second["saved"])
            self.assertEqual(second["saved_as"], "drafts1-2")
            self.assertIn("drafts1 was taken; saved as drafts1-2", second["save_note"])
            self.assertEqual(second["next"], "./art doctor --job drafts1-2")
            third = main.plan({"goal": "fx", "preset": "burst", "seed": 3}, save="drafts1")
            self.assertTrue(third["saved"])
            self.assertEqual(third["saved_as"], "drafts1-3")
            self.assertEqual(main.read_job("drafts1")["steps"][0]["seed"], 1)
            self.assertEqual(main.read_job("drafts1-2")["steps"][0]["seed"], 2)
            self.assertEqual(main.read_job("drafts1-3")["steps"][0]["seed"], 3)

    def test_saved_job_short_name_does_not_resolve_to_an_existing_root_path(self):
        root = self.base / "repo"
        root.mkdir()
        (root / "take").write_text(json.dumps({"goal": "fx", "seed": 11}), encoding="utf-8")
        (root / "take-2").mkdir()
        with mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"):
            plan = main.plan({"goal": "fx", "seed": 17}, save="take")
            self.assertEqual(plan.get("saved_as"), "take-3")
            self.assertEqual(plan["next"], "./art doctor --job take-3")
            self.assertEqual(main.read_job("take-3")["steps"][0]["seed"], 17)
            self.assertEqual(main.read_job("take")["seed"], 11)

    def test_plan_stops_when_the_job_folder_is_a_file(self):
        root = self.base / "repo"
        (root / "data/artpipe").mkdir(parents=True)
        (root / "data/artpipe/jobs").write_text("mine")
        tries = mock.Mock(side_effect=[1, 2, AssertionError("Saving must not try for ever")])
        with (mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"),
              mock.patch.object(main.secrets, "token_hex", side_effect=lambda size: f"{tries():032x}"),
              self.assertRaises(FileExistsError)):
            main.plan({"goal": "fx", "seed": 17}, save="take")
        self.assertEqual((root / "data/artpipe/jobs").read_text(), "mine")

    def test_plan_reports_full_disk_when_it_cannot_create_the_save_file(self):
        root = self.base / "repo"
        root.mkdir()
        original_open = Path.open

        def open_file(path, mode="r", *args, **kwargs):
            if mode == "x" and path.parent == root / "data/artpipe/jobs":
                raise OSError(errno.ENOSPC, "No space left on device", path)
            return original_open(path, mode, *args, **kwargs)

        with mock.patch.multiple(main, ROOT=root, OUT=root / "output/artpipe"), mock.patch.object(Path, "open", open_file):
            with self.assertRaisesRegex(OSError, "Free space or raise the quota for saved job") as failed:
                main.plan({"goal": "fx", "seed": 17}, save="take")
        self.assertFalse(failed.exception.saved)
        self.assertEqual(list((root / "data/artpipe/jobs").iterdir()), [])

    @unittest.skipUnless(os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"), "requires POSIX image intake")
    def test_plan_preserves_display_orientation_of_an_external_photo(self):
        from PIL import Image

        root = self.base / "repo"
        root.mkdir()
        source = self.base / "photo tournée.jpg"
        original = Image.new("RGB", (32, 16), "blue")
        original.paste("red", (0, 0, 16, 16))
        exif = original.getexif()
        exif[274] = 6
        original.save(source, exif=exif)
        with mock.patch.object(main, "ROOT", root), mock.patch.object(main, "OUT", root / "output/artpipe"):
            planned = main.plan({"goal": "normalmap", "input": str(source), "seed": 17})
            copied = main.local(planned["copied_inputs"][0]["to"])
            with Image.open(copied) as imported:
                self.assertEqual(imported.size, (16, 32))
                self.assertGreater(imported.getpixel((8, 8))[0], 240)
                self.assertGreater(imported.getpixel((8, 24))[2], 240)
                self.assertNotIn(274, imported.getexif())

    def test_plan_does_not_retry_when_the_jobs_directory_is_a_file(self):
        root = self.base / "repo"
        out = root / "output/artpipe"
        out.mkdir(parents=True)
        jobs = root / main.JOB_DIRECTORY
        jobs.parent.mkdir(parents=True)
        jobs.write_text("existing document\n", encoding="utf-8")
        with (mock.patch.object(main, "ROOT", root), mock.patch.object(main, "OUT", out),
              mock.patch.object(main, "_free_save_name", side_effect=["take", AssertionError("retried the name")]),
              self.assertRaises(FileExistsError) as failure):
            main.plan({"goal": "fx", "seed": 17}, save="take")
        self.assertIs(failure.exception.saved, False)
        self.assertEqual(jobs.read_text(encoding="utf-8"), "existing document\n")

    @unittest.skipUnless(os.name == "posix", "automatic outside input staging requires openat")
    def test_external_png_import_preserves_sixteen_bit_grayscale_and_its_transparent_level(self):
        from io import BytesIO
        from PIL import Image
        import struct

        original = self.base / "gray.png"
        samples = [0, 4096, 32768, 65535]
        Image.frombytes("I;16", (4, 1), struct.pack("<4H", *samples)).save(original, transparency=0)
        with Image.open(BytesIO(main._external_image(original))) as staged:
            self.assertEqual([staged.getpixel((i, 0)) for i in range(4)], samples)
            self.assertEqual(staged.info["transparency"], 0)

    def test_plan_copies_external_plain_files_and_refuses_links_and_folders(self):
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo

        root = self.base / "repo"
        out = root / "output/artpipe"
        out.mkdir(parents=True)
        ext = self.base / "outside"
        ext.mkdir()
        plain = ext / "mask.png"
        metadata = PngInfo()
        metadata.add_text("comment", "private fixture metadata")
        Image.new("RGB", (32, 32), (100, 120, 140)).save(plain, pnginfo=metadata)
        fake = ext / "fake.png"
        fake.write_text("private fixture text")
        huge = ext / "huge.png"
        with huge.open("wb") as stream:
            stream.truncate(main._EXTERNAL_IMAGE_BYTES + 1)
        link = ext / "link.png"
        link.symlink_to(plain)
        linked_dir = self.base / "outside_link"
        linked_dir.symlink_to(ext)
        with mock.patch.object(main, "ROOT", root), mock.patch.object(main, "OUT", out):
            # Plain file in brief and in explicit steps is copied into data/artpipe/jobs/inputs.
            planned = main.plan({"goal": "normalmap", "input": str(plain), "seed": 17}, save="ext_job")
            self.assertTrue(planned["ok"])
            self.assertTrue(planned["saved"])
            self.assertEqual(len(planned["copied_inputs"]), 1)
            self.assertEqual(planned["copied_inputs"][0]["from"], str(plain))
            copied = main.local(planned["copied_inputs"][0]["to"])
            self.assertTrue(copied.is_file())
            self.assertIn("data/artpipe/jobs/inputs", copied.as_posix())
            with Image.open(copied) as imported:
                self.assertEqual(imported.getpixel((0, 0)), (100, 120, 140))
                self.assertNotIn("comment", imported.info)
            saved_doc = main.read_job("ext_job")
            self.assertTrue(saved_doc["steps"][0]["input"].startswith("data/artpipe/jobs/inputs/"))
            # The caller's goal stays, so what it leaves open is asked for as with a file inside the checkout.
            shutil.copyfile(plain, root / "inside.png")
            for brief in ({"goal": "detail", "part": "face", "prompt": "a face", "engine": "sdxl"},
                          {"goal": "detail", "part": "face", "prompt": "a face", "engine": "sdxl", "seed": 3}):
                asked = [main.plan({**brief, "input": where}) for where in ("inside.png", str(plain))]
                with self.subTest(brief=brief):
                    self.assertEqual([row.get("code") for row in asked], ["choose_settings"] * 2)
                    self.assertEqual(asked[1]["error"], asked[0]["error"])
                    self.assertIn("denoise", asked[1]["error"])
            # Words that happen to equal the path are no input and stay.
            worded, _ = main._stage_external_inputs({"goal": "edit", "input": str(plain), "prompt": str(plain), "seed": 3})
            self.assertEqual(worded["steps"][0]["prompt"], str(plain))
            self.assertTrue(worded["steps"][0]["input"].startswith("data/artpipe/jobs/inputs/"))
            # Symlinks, folders, and files inside symlinked folders stay refused.
            for bad in (link, ext, linked_dir / "mask.png"):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "File must be under"):
                    main.plan({"steps": [{"id": "nm", "kind": "normalmap", "input": str(bad), "seed": 17}]})
            for bad, message in ((fake, "readable PNG"), (huge, "over 64 MiB")):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, message):
                    main.plan({"goal": "normalmap", "input": str(bad)})
            if Path("/dev/null").exists():
                self.assertIsNone(main._external_image(Path("/dev/null")))


class LauncherContractTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "code"
        self.root.mkdir()
        self.runtime = self.base / "runtime"
        self.runtime.mkdir()

    def test_windows_nested_cli_uses_python_without_shell_quoting(self):
        root = self.base / "folder with spaces é"
        job = '{"label":"two words & snow 雪"}'
        expected = [sys.executable, "-X", "utf8", str(root / "art.py"), "plan", job]
        with mock.patch.object(paths, "os", wraps=os) as windows:
            windows.name = "nt"
            self.assertEqual(paths.cli_command("plan", job, root=root), expected)
            self.assertEqual(paths.cli_command("plan", job, root=root, executable=root / "art"), expected)
            self.assertEqual(paths.cli_command("plan", job, root=root, executable="custom.exe"),
                             ["custom.exe", "plan", job])

    def test_launcher_environment_uses_local_tool_and_runtime_paths(self):
        scratch = self.base / "scratch"
        tools = self.base / "tools"
        for leaf in ("blender", "ffmpeg/bin", "uv"):
            (tools / "packages" / leaf).mkdir(parents=True)
        prior = self.base / "existing"
        env = {"ARTPIPE_HOME": str(self.runtime), "PATH": str(prior), "PYTHONPATH": f"first{os.pathsep}{os.pathsep}last"}
        result = art.build_env(self.root, env, scratch=scratch, tools=tools)
        self.assertEqual(result["PATH"].split(os.pathsep),
                         [str(tools / "packages" / name) for name in ("blender", "ffmpeg/bin", "uv")] + [str(prior)])
        self.assertEqual(result["PYTHONPATH"].split(os.pathsep), [str(self.root / "tools/artpipe"), "first", "last"])
        cache = self.runtime / "data/artpipe/cache"
        tmp = scratch / "data/artpipe/tmp"
        for key, expected in {
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HOME": str(cache / "hf"), "TORCH_HOME": str(cache / "torch"),
            "XDG_CACHE_HOME": str(cache), "TMPDIR": str(tmp), "TMP": str(tmp), "TEMP": str(tmp),
        }.items():
            with self.subTest(key=key):
                self.assertEqual(result[key], expected)
        self.assertEqual(env["PATH"], str(prior))
        self.assertEqual(art.build_env(self.root, env)["PATH"], str(prior))
        already = os.pathsep.join([str(prior), str(self.root / "tools/artpipe")])
        self.assertEqual(art.build_env(self.root, dict(env, PYTHONPATH=already))["PYTHONPATH"], already)
        if os.name == "posix":
            package = tools / "packages/uv"
            package.rename(tools / "packages/original")
            package.symlink_to(tools / "packages/original", target_is_directory=True)
            self.assertNotIn(str(package), art.build_env(self.root, env, tools=tools)["PATH"].split(os.pathsep))
        with mock.patch.dict(os.environ, {"ARTPIPE_HOME": str(self.runtime)}, clear=True):
            self.assertEqual(art.build_env(self.root, None)["ARTPIPE_HOME"], str(self.runtime))

    def test_launcher_ensure_dirs_creates_scratch_and_shared_cache_twice(self):
        with mock.patch.dict(os.environ, {"ARTPIPE_HOME": str(self.runtime)}, clear=True):
            art.ensure_dirs(self.root)
            art.ensure_dirs(self.root)
        self.assertTrue((self.root / "data/artpipe/tmp").is_dir())
        self.assertEqual({p.name for p in (self.runtime / "data/artpipe/cache").iterdir()}, {"hf", "torch"})

    def test_launcher_interpreter_order_and_explicit_overrides_across_platform_layouts(self):
        env = {"ARTPIPE_HOME": str(self.runtime)}
        fallback = self.base / "current"
        local = self.runtime / ".venv/bin/python"
        windows = self.runtime / "comfyui/.venv/Scripts/python.exe"
        comfy = self.runtime / "comfyui/.venv/bin/python"
        for path in (local, windows, comfy):
            path.parent.mkdir(parents=True, exist_ok=True)
        local.touch()
        self.assertEqual(art.find_python(self.root, env, current_executable=fallback, in_venv=False, platform_name="posix"),
                         local)
        windows.touch()
        self.assertEqual(art.find_python(self.root, env, in_venv=False, platform_name="posix"), windows)
        comfy.touch()
        with (mock.patch.object(art.sys, "prefix", "/fake/env"),
              mock.patch.object(art.sys, "base_prefix", "/fake/base")):
            self.assertEqual(art.find_python(self.root, env, current_executable=fallback), fallback)
        with mock.patch.object(art, "os", wraps=os) as system:
            system.name = "nt"
            self.assertEqual(art.find_python(self.root, env, in_venv=False), windows)
        for platform, preferred in (("posix", comfy), ("nt", windows)):
            with self.subTest(platform=platform):
                self.assertEqual(art.find_python(self.root, env, in_venv=False, platform_name=platform), preferred)
                self.assertEqual(art.find_python(self.root, env, in_venv=True, current_executable=fallback,
                                                 platform_name=platform), fallback)
        windows.unlink()
        self.assertEqual(art.find_python(self.root, env, in_venv=False, platform_name="nt"), comfy)
        comfy.unlink()
        local.unlink()
        self.assertEqual(art.find_python(self.root, env, current_executable=fallback, platform_name="posix", in_venv=False),
                         fallback)
        with mock.patch.object(art.shutil, "which", return_value=str(fallback)):
            self.assertEqual(art.find_python(self.root, dict(env, ARTPIPE_PYTHON=" fixture "), in_venv=True), fallback)
            self.assertEqual(art.find_python(self.root, dict(env, ARTPIPE_PYTHON=str(windows)), in_venv=True), fallback)
            local.touch()
            self.assertEqual(art.find_python(self.root, dict(env, ARTPIPE_PYTHON=str(local))), local)
        with mock.patch.object(art.shutil, "which", return_value=None):
            self.assertEqual(art.find_python(self.root, dict(env, ARTPIPE_PYTHON="missing")), Path("missing"))

    def test_launcher_main_uses_public_argv_and_local_disposable_runtime(self):
        disposable = self.root / "data/artpipe/tmp/fixture"
        commands = [("status",), ("describe", "edit")]
        for runtime, scratch in ((disposable, disposable), (self.runtime, self.root),
                                 (self.root / "ordinary-runtime", self.root)):
            with (mock.patch.object(art, "ROOT", self.root), mock.patch.object(art, "runtime_home", runtime),
                  mock.patch.object(art, "ensure_dirs") as ensure,
                  mock.patch.object(art, "build_env", return_value={"ARTPIPE_HOME": "fixture"}) as env,
                  mock.patch.object(art, "launch", return_value=51) as launch,
                  mock.patch.object(art.time, "monotonic", return_value=1.42),
                  mock.patch.object(art.sys, "argv", ["art.py", *commands[1]])):
                self.assertEqual(art.main(commands[0], in_venv=False), 51)
                self.assertEqual(art.main(), 51)
                self.assertEqual(ensure.call_args_list, [mock.call(scratch)] * 2)
                self.assertEqual(env.call_args_list, [mock.call(self.root, scratch=scratch)] * 2)
                self.assertEqual(launch.call_args_list, [
                    mock.call(list(commands[0]), {"ARTPIPE_HOME": "fixture"}, 1.42, False),
                    mock.call(list(commands[1]), {"ARTPIPE_HOME": "fixture"}, 1.42, None),
                ])

    def test_launcher_exec_protocol_keeps_signals_local_and_reports_missing_python(self):
        from contextlib import redirect_stderr
        from io import StringIO

        exe = self.base / "python"
        exe.touch()
        script = self.root / "tools/artpipe/main.py"
        class ExecCalled(Exception):
            pass

        with (mock.patch.object(art, "ROOT", self.root), mock.patch.object(art, "runtime_home", self.runtime),
              mock.patch.object(art, "find_python", return_value=exe),
              mock.patch.object(art, "os", wraps=os) as system,
              mock.patch.object(art.subprocess, "run", return_value=subprocess.CompletedProcess([], 43)) as run):
            system.name = "posix"
            system.chdir.return_value = None
            system.execve.side_effect = ExecCalled
            for name in ("run", "make", "retry"):
                with self.subTest(name=name), self.assertRaises(ExecCalled):
                    art.launch([name, "sample.json"], {}, 1., False)
                system.execve.assert_called_with(exe, [str(exe), "-B", "-s", str(script), name, "sample.json"],
                                                 {"ARTPIPE_HOME": str(self.runtime)})
            self.assertEqual(system.chdir.call_args_list, [mock.call(self.root)] * 3)
            run.assert_not_called()
            self.assertEqual(art.launch(["describe", "edit"], {}, 1., False), 43)
            system.name = "nt"
            self.assertEqual(art.launch(["run", "sample.json"], {}, 1., False), 43)
            self.assertEqual(run.call_args_list, [
                mock.call([str(exe), "-B", "-s", str(script), "describe", "edit"], cwd=str(self.root),
                          env={"ARTPIPE_HOME": str(self.runtime)}),
                mock.call([str(exe), "-X", "utf8", "-B", "-s", str(script), "run", "sample.json"],
                          cwd=str(self.root), env={"ARTPIPE_HOME": str(self.runtime), "PYTHONUTF8": "1"}),
            ])
            exe.unlink()
            stderr = StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(art.launch(["setup"], {}, 1., False), 1)
            self.assertEqual(stderr.getvalue(), f"art.py: Python interpreter not found: {exe}\n")

    def test_launcher_script_imports_local_paths_and_preserves_child_json(self):
        tools = self.root / "tools/artpipe"
        tools.mkdir(parents=True)
        shutil.copyfile(ROOT / "art.py", self.root / "art.py")
        for name in ("paths.py", "no_servers.py", "startup_env.py"):
            shutil.copyfile(ROOT / "tools/artpipe" / name, tools / name)
        (self.root / "paths.py").write_text("raise RuntimeError('incorrect import precedence')\n")
        (tools / "main.py").write_text(
            "import json, os, sys\n"
            "print(json.dumps({'argv': sys.argv[1:], 'home': os.environ['ARTPIPE_HOME'], "
            "'no_user_site': sys.flags.no_user_site, 'no_bytecode': sys.dont_write_bytecode}))\n")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ARTPIPE_CANONICAL", "PYTHONHOME")}
        env.update(ARTPIPE_HOME=str(self.runtime), ARTPIPE_PYTHON=sys.executable)
        child = subprocess.run([sys.executable, "-S", str(self.root / "art.py"), "describe", "edit"],
                               cwd=self.base, env=env, capture_output=True, text=True, check=True)
        self.assertEqual(child.stderr, "")
        self.assertEqual(child.stdout.count("\n"), 1)
        self.assertEqual(json.loads(child.stdout), {"argv": ["describe", "edit"], "home": str(self.runtime),
                                                   "no_user_site": 1, "no_bytecode": True})
