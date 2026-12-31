"""Exercise local runtime staging with tiny fixtures and no live services."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import socket
import sqlite3
import subprocess
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


class StagingTests(unittest.TestCase):
    def setUp(self):
        # It writes out every drive of the computer, so a slow copy elsewhere would hold the tests up for minutes.
        self.enterContext(mock.patch("os.sync"))
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name) / "dev"
        self.home = Path(folder.name) / "shared"
        self.runtime = self.base / "runtime"
        self.ready = self.runtime / "ready"
        self.ready.mkdir(parents=True)
        (self.ready / "source").write_text(str(self.home))
        (self.ready / "cli").touch()
        self.weight = self.home / "models/family/weight.bin"
        self.weight.parent.mkdir(parents=True)
        self.weight.write_bytes(b"original")
        (self.home / "art.py").touch()
        env = mock.patch.dict(os.environ, ARTPIPE_DEV_ROOT=str(self.base),
                              ARTPIPE_CANONICAL=str(self.home), ARTPIPE_NVME="1")
        env.start()
        self.addCleanup(env.stop)
        self.stage = runpy.run_path(str(ROOT / "tools/dev/nvme-stage"))
        self.launch = runpy.run_path(str(ROOT / "tools/dev/nvme-art"))

    def test_only_verified_unchanged_weights_are_bound(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.stage["models"]()
        mounts = self.launch["model_mounts"]
        copy = self.runtime / "weights/models/family/weight.bin"
        self.assertEqual(copy.read_bytes(), self.weight.read_bytes())
        self.assertEqual(list(mounts(self.runtime, self.home)), [("--ro-bind", copy, self.weight)])
        self.weight.write_bytes(b"replaced model")
        self.assertEqual(list(mounts(self.runtime, self.home)), [])
        index = self.ready / "models.json"
        index.write_text(json.dumps({"models/../output/file": {}}))
        with self.assertRaises(SystemExit):
            list(mounts(self.runtime, self.home))

    def test_home_comes_from_the_receipt_and_aliases_are_resolved(self):
        alias = self.home.with_name("alias")
        alias.symlink_to(self.home)
        find = self.launch["canonical_home"]
        with mock.patch.dict(os.environ, ARTPIPE_CANONICAL=str(alias)):
            self.assertEqual(find(self.runtime), self.home.resolve())
        with mock.patch.dict(os.environ):
            os.environ.pop("ARTPIPE_CANONICAL")
            (self.ready / "source").write_text(f"{alias}\n")
            self.assertEqual(find(self.runtime), self.home.resolve())

    def test_launcher_names_the_required_roots_without_a_stage(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("ARTPIPE_DEV_ROOT", None)
            with self.assertRaisesRegex(SystemExit, "set ARTPIPE_DEV_ROOT"):
                self.launch["main"]([])
            os.environ.pop("ARTPIPE_CANONICAL", None)
            with self.assertRaisesRegex(SystemExit, "set ARTPIPE_CANONICAL"):
                self.launch["canonical_home"](self.base / "absent")

    def test_sync_accepts_an_alias_of_the_shared_home(self):
        alias = self.home.with_name("alias")
        alias.symlink_to(self.home)
        repo = self.base / "repo"
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        run = lambda *args: subprocess.run(args, check=True, capture_output=True, text=True, env=dict(
            env, ARTPIPE_CANONICAL=str(alias)))
        run("git", "init", "-qb", "main", self.home)
        run("git", "-C", self.home, "add", "art.py")
        run("git", "-C", self.home, "-c", "user.name=F", "-c", "user.email=f@example.invalid",
            "commit", "--no-gpg-sign", "-qm", "Fixture")
        run("git", "clone", "-q", self.home, repo)
        run("git", "-C", self.home, "-c", "user.name=F", "-c", "user.email=f@example.invalid",
            "commit", "--no-gpg-sign", "--allow-empty", "-qm", "Next")
        run(ROOT / "tools/dev/nvme-sync", "refresh")
        heads = {run("git", "-C", path, "rev-parse", "HEAD").stdout for path in (self.home, repo)}
        self.assertEqual(len(heads), 1)

    def test_failed_verification_preserves_previous_copy(self):
        copy = self.runtime / "old"
        copy.write_bytes(b"old")
        copy_model = self.stage["copy_model"]
        with mock.patch.dict(copy_model.__globals__, digest=mock.Mock(side_effect=["one", "two"])):
            with self.assertRaises(RuntimeError):
                copy_model(self.weight, copy)
        self.assertEqual(copy.read_bytes(), b"old")
        self.assertFalse((self.ready / "models.json").exists())

    def test_selected_models_use_profile_pins_without_replacing_other_records(self):
        index = self.ready / "models.json"
        index.write_text(json.dumps({"models/family/existing.bin": {"sha256": "preserve"}}))
        sibling = self.weight.with_name("unselected.bin")
        sibling.write_bytes(b"unselected")
        wrong = self.weight.with_name("wrong.bin")
        wrong.write_bytes(b"wrong")
        sha = hashlib.sha256(self.weight.read_bytes()).hexdigest()
        profile = self.base / "repo/workflows/artpipe/models/variant.json"
        profile.parent.mkdir(parents=True)
        profile.write_text(json.dumps({"record": "model", "origin": "shipped", "files": {
            "encoder": {"file": self.weight.name, "pin": {"bytes": 8, "sha256": sha}},
            "denoiser": {"file": wrong.name, "pin": {"bytes": 5, "sha256": "0" * 64}},
        }}))
        select = self.stage["selected_models"]
        selection = [Path("models/family/weight.bin"), Path("models/family/wrong.bin"), Path("models/../art.py")]
        with contextlib.redirect_stdout(io.StringIO()) as report:
            self.assertFalse(select(selection, [], 60))
        entries = [json.loads(line) for line in report.getvalue().splitlines()]
        self.assertEqual([entry["status"] for entry in entries], ["copied", "skipped", "skipped"])
        self.assertIn("SHA-256", entries[1]["error"])
        records = json.loads(index.read_text())
        self.assertEqual(set(records), {"models/family/existing.bin", "models/family/weight.bin"})
        self.assertEqual(records["models/family/weight.bin"]["sha256"], sha)
        self.assertFalse((self.runtime / "weights/models/family/wrong.bin").exists())
        self.assertFalse((self.runtime / "weights/models/family/unselected.bin").exists())

    def pin(self, path, contents, url=None):
        lock = self.base / "repo/workflows/artpipe/weights.lock.json"
        lock.parent.mkdir(parents=True, exist_ok=True)
        entries = json.loads(lock.read_text()) if lock.is_file() else []
        sha = hashlib.sha256(contents).hexdigest()
        entries.append({"path": str(path), "bytes": len(contents), "sha256": sha, "url": url})
        lock.write_text(json.dumps(entries))
        return sha

    def test_select_registers_an_existing_copy_without_reading_content(self):
        path = self.weight.relative_to(self.home)
        raw = self.weight.read_bytes()
        sha = self.pin(path, raw, "https://example.invalid/weights.bin")
        copy = self.runtime / "weights" / path
        copy.parent.mkdir(parents=True)
        copy.write_bytes(raw)
        before = self.weight.stat()
        select = self.stage["selected_models"]
        with (mock.patch.dict(select.__globals__, digest=mock.Mock(return_value=sha)) as env,
              mock.patch("subprocess.run") as download, contextlib.redirect_stdout(io.StringIO()) as out):
            self.assertTrue(select([path], [], 60))
            env["digest"].assert_called_once_with(copy)
            download.assert_not_called()
        self.assertEqual(json.loads(out.getvalue())["status"], "registered")
        self.assertEqual(copy.stat().st_mtime_ns, before.st_mtime_ns)
        self.assertEqual(list(self.launch["model_mounts"](self.runtime, self.home)),
                         [("--ro-bind", copy, self.weight)])

    def test_select_downloads_from_a_public_pin_and_verifies_before_publishing(self):
        path = self.weight.relative_to(self.home)
        raw = b"download"
        url = "https://example.invalid/weights.bin"
        sha = self.pin(path, raw, url)
        select = self.stage["selected_models"]

        def download(args, *, check):
            self.assertEqual(args[-1], url)
            self.assertEqual(args[:2], ["curl", "-q"])
            Path(args[args.index("--output") + 1]).write_bytes(raw)
            return subprocess.CompletedProcess(args, 0)

        with (mock.patch("subprocess.run", side_effect=download), contextlib.redirect_stdout(io.StringIO()) as out,
              mock.patch.dict(select.__globals__, copy_model=mock.Mock(side_effect=AssertionError("Content read")))):
            self.assertTrue(select([path], [], 60))
        report = json.loads(out.getvalue())
        self.assertEqual((report["status"], report["sha256"]), ("downloaded", sha))
        self.assertEqual((self.runtime / "weights" / path).read_bytes(), raw)
        self.assertEqual(list(self.launch["model_mounts"](self.runtime, self.home)),
                         [("--ro-bind", self.runtime / "weights" / path, self.weight)])

    def test_select_reuses_a_verified_mirror_when_content_original_is_absent(self):
        path = self.weight.relative_to(self.home)
        raw = self.weight.read_bytes()
        self.pin(path, raw, "https://example.invalid/weights.bin")
        self.weight.unlink()
        cached = self.runtime / "weights" / "comfyui" / path
        cached.parent.mkdir(parents=True)
        cached.write_bytes(raw)
        with (mock.patch("subprocess.run") as download, contextlib.redirect_stdout(io.StringIO())):
            self.assertTrue(self.stage["selected_models"]([path], [], 60))
        download.assert_not_called()
        record = json.loads((self.ready / "models.json").read_text())[str(path)]
        self.assertEqual(record["storage"], "nvme-only")
        self.assertTrue((self.base / path).samefile(cached))
        self.assertEqual(self.launch["local_weight"](self.runtime, self.home, path, record), self.base / path)

    def test_bad_download_never_falls_back_to_content(self):
        path = self.weight.relative_to(self.home)
        self.pin(path, self.weight.read_bytes(), "https://example.invalid/weights.bin")
        select = self.stage["selected_models"]

        def download(args, *, check):
            Path(args[args.index("--output") + 1]).write_bytes(b"bad sha!")
            return subprocess.CompletedProcess(args, 0)

        with (mock.patch("subprocess.run", side_effect=download), contextlib.redirect_stdout(io.StringIO()) as out,
              mock.patch.dict(select.__globals__, copy_model=mock.Mock(side_effect=AssertionError("Content read")))):
            self.assertFalse(select([path], [], 60))
        self.assertIn("SHA-256", json.loads(out.getvalue())["error"])
        self.assertFalse((self.ready / "models.json").exists())
        self.assertEqual(list((self.runtime / "weights" / path.parent).iterdir()), [])

    def test_plain_models_prints_plan_and_keeps_completed_rows_on_error(self):
        second = self.weight.with_name("z.bin")
        second.write_bytes(b"other")
        models = self.stage["models"]
        copy_model = models.__globals__["copy_model"]
        published = self.ready / "models.json"

        def interrupted(path, copy):
            if path == second:
                self.assertIn("models/family/weight.bin", json.loads(published.read_text()))
                raise RuntimeError("simulated interruption")
            return copy_model(path, copy)

        with (mock.patch.dict(models.__globals__, copy_model=interrupted),
              contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaisesRegex(RuntimeError, "interruption")):
            models()
        self.assertIn("GB planned to copy", out.getvalue().splitlines()[0])
        self.assertEqual(set(json.loads(published.read_text())), {"models/family/weight.bin"})

    def test_selected_copy_paces_reads_and_yields_while_a_gpu_loader_is_reading(self):
        clock = 10.0

        def sleep(seconds):
            nonlocal clock
            clock += seconds

        pace = self.stage["WeightCopyPace"](self.home, 60)
        with (mock.patch("time.monotonic", side_effect=lambda: clock),
              mock.patch("time.sleep", side_effect=sleep) as sleeps,
              mock.patch.object(pace, "gpu_loading", side_effect=[True, False]),
              contextlib.redirect_stderr(io.StringIO())):
            started = pace.before_read()
            self.assertEqual(started, 10.5)
            pace.after_read(started, 60_000_000)
        self.assertEqual(sleeps.call_args_list, [mock.call(.5), mock.call(1)])

    def test_pacer_uses_live_lease_weights_to_detect_shared_drive_loading(self):
        db = self.home / "data/artpipe/broker.sqlite3"
        db.parent.mkdir(parents=True)
        with contextlib.closing(sqlite3.connect(db)) as queue, queue:
            queue.execute("CREATE TABLE jobs(state, job, process, usage)")
            queue.execute("INSERT INTO jobs VALUES('leased', ?, ?, '{}')", (
                json.dumps({"weights": {"models/family/weight.bin": 8}}),
                json.dumps({"host": socket.gethostname(), "pid": os.getpid()})))
        pace = self.stage["WeightCopyPace"](self.home, 60)
        with mock.patch.object(pace, "reading_model", return_value=False):
            self.assertTrue(pace.gpu_loading())
            with contextlib.closing(sqlite3.connect(db)) as queue, queue:
                queue.execute("UPDATE jobs SET state='running'")
            self.assertFalse(pace.gpu_loading())

    def test_selected_diffusion_hardlink_alias_uses_the_verified_nvme_file(self):
        canonical = Path("comfyui/models/diffusion_models/network.safetensors")
        alias = Path("comfyui/models/unet/network.safetensors")
        for rel in (canonical, alias):
            (self.home / rel).parent.mkdir(parents=True)
        raw = b"pinned weights"
        (self.home / canonical).write_bytes(raw)
        os.link(self.home / canonical, self.home / alias)
        lock = self.base / "repo/workflows/artpipe/weights.lock.json"
        lock.parent.mkdir(parents=True)
        lock.write_text(json.dumps([{"path": str(canonical), "bytes": len(raw),
                                     "sha256": hashlib.sha256(raw).hexdigest()}]))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertTrue(self.stage["selected_models"]([canonical, alias], [], 60))
        self.assertEqual([json.loads(line)["status"] for line in out.getvalue().splitlines()], ["copied", "linked alias"])
        self.assertTrue((self.runtime / "weights" / canonical).samefile(self.runtime / "weights" / alias))

    def test_local_originals_require_matching_pins_and_unchanged_files(self):
        root = self.base / "repo"
        folder = self.base / "models/family"
        folder.mkdir(parents=True)
        loader = self.home / "comfyui/models/family"
        loader.mkdir(parents=True)
        (loader / "legacy").symlink_to("../../../models/family/weight.bin")
        path = folder / "new.safetensors"
        path.write_bytes(b"pinned")
        sha = hashlib.sha256(b"pinned").hexdigest()
        (folder / "wrong.bin").write_bytes(b"other")
        (folder / "unknown.bin").write_bytes(b"pinned")
        (folder / "link.bin").symlink_to(path)
        (folder / "pending.partial").write_bytes(b"pinned")
        (folder / "weight.bin").write_bytes(b"pinned")
        lock = root / "tools/artpipe/capabilities/example/install.lock.json"
        lock.parent.mkdir(parents=True)
        lock.write_text(json.dumps([{"path": f"comfyui/models/family/{p.name}", "sha256": sha}
                                    for p in folder.iterdir() if p.name != "unknown.bin"]))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.stage["models"]()
        records = json.loads((self.ready / "models.json").read_text())
        self.assertEqual(set(records), {"models/family/weight.bin", "models/family/new.safetensors"})
        entry = records["models/family/new.safetensors"]
        self.assertEqual((entry["storage"], entry["source"], entry["pin"]), ("nvme-only", str(path), str(lock)))
        mounts = self.launch["model_mounts"]
        bindings = list(mounts(self.runtime, self.home))
        for parent in (self.weight.parent, loader):
            self.assertIn(("--tmpfs", parent), bindings)
            self.assertIn(("--ro-bind", path, parent / path.name), bindings)
            self.assertIn(("--remount-ro", parent), bindings)
            self.assertFalse((parent / path.name).exists())
        self.assertIn(("--symlink", "../../../models/family/weight.bin", loader / "legacy"), bindings)
        install = self.launch["install_pins"](self.runtime, self.home)
        self.assertEqual(install, {"models/family/new.safetensors": sha})

        def git_path(option):
            return root / ".git" if option == "--git-common-dir" else Path.cwd()

        main = self.launch["main"]
        with mock.patch.dict(main.__globals__, git_path=git_path), mock.patch("os.execvp"):
            for command in (["route", "score"], ["plan", "score"], ["install", "--dry-run", "music"]):
                with self.subTest(command=command):
                    main(command)
                    self.assertEqual(os.environ["ARTPIPE_HOME"], str(self.home))
                    self.assertEqual(json.loads(os.environ["ARTPIPE_STAGED_PINS"]), install)
                    self.assertIn(str(self.base / "models"), os.environ["ARTPIPE_EXTRA_MODELS"])
        path.write_bytes(b"edited")
        os.utime(path, ns=(entry["mtime"], entry["mtime"]))
        self.assertFalse(any(path in binding for binding in mounts(self.runtime, self.home)))

    def test_reviewed_checkout_and_license_pins_respect_loader_directory_links(self):
        extra = self.base / "repo/.worktrees/repo/worker"
        doc = extra / "docs/artpipe/LICENSES.md"
        doc.parent.mkdir(parents=True)
        src = self.base / "models/family/new.bin"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"new")
        sha = hashlib.sha256(b"new").hexdigest()
        alias = src.with_name("local.gguf")
        alias.write_bytes(b"new")
        doc.write_text(f"| [New](https://example.org/split_files/family/new.bin) | MIT | 3 | `{sha}` |\n"
                       f"| [Renamed](https://example.org/vendor.gguf) | MIT | 3 | `{sha}` |\n")
        loader = self.home / "comfyui/models/family"
        loader.parent.mkdir(parents=True)
        loader.symlink_to(self.weight.parent, target_is_directory=True)
        with contextlib.redirect_stdout(io.StringIO()):
            self.stage["models"]([extra])
        mounts = self.launch["model_mounts"]
        target = self.weight.parent / src.name
        self.assertEqual([b for b in mounts(self.runtime, self.home) if src in b], [("--ro-bind", src, target)])
        self.assertEqual(self.launch["install_pins"](self.runtime, self.home)["models/family/local.gguf"], sha)
        target.write_bytes(b"new canonical")
        self.assertFalse(any(src in binding for binding in mounts(self.runtime, self.home)))
        with self.assertRaises(ValueError):
            self.stage["model_pins"]([self.home.parent])

    def test_optional_packages_must_match_freeze_before_install(self):
        site = self.runtime / "cli/lib/python3.12/site-packages"
        site.mkdir(parents=True)
        fallback = site / "artpipe-runtime.pth"
        fallback.write_text("unchanged")
        (self.base / "frozen.txt").write_text("torch==1\n")
        (self.runtime / "ml-pins.txt").write_text("torch==2\n")
        with mock.patch("subprocess.check_call") as call, self.assertRaises(SystemExit):
            self.stage["install_ml"]()
        call.assert_not_called()
        self.assertEqual(fallback.read_text(), "unchanged")

    def test_installed_copy_hands_over_to_the_checkout_launcher(self):
        # A launcher installed outside the checkout can lag behind it, for
        # example missing the model views that `set replay` needs.
        checkout = self.base / "repo/.worktrees/branch"
        launcher = checkout / "tools/dev/nvme-art"
        launcher.parent.mkdir(parents=True)
        launcher.write_text("# newer launcher\n")

        def git_path(option):
            return self.base / "repo/.git" if option == "--git-common-dir" else checkout

        main = self.launch["main"]
        old = os.getcwd()
        os.chdir(checkout)
        self.addCleanup(os.chdir, old)
        with mock.patch.dict(main.__globals__, git_path=git_path), \
                mock.patch("os.execv") as handover, mock.patch("os.execvp") as execute:
            main(["set", "replay", "x"])
            handover.assert_called_once()
            self.assertEqual(handover.call_args.args[1][-4:], [str(launcher), "set", "replay", "x"])
            execute.assert_not_called()
            handover.reset_mock()
            launcher.write_bytes((ROOT / "tools/dev/nvme-art").read_bytes())
            main(["set", "replay", "x"])
            handover.assert_not_called()
            execute.assert_called_once()

    def test_a_model_check_is_used_again_until_something_changes(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.stage["models"]()
        launch, copy = self.launch, self.runtime / "weights/models/family/weight.bin"
        checked, real = launch["checked_model_mounts"], launch["model_mounts"]
        ran = []

        def look():
            ran.clear()
            with mock.patch.dict(checked.__globals__, model_mounts=lambda *a: ran.append(1) or real(*a)):
                rows = [tuple(map(str, row)) for row in checked(self.runtime, self.home)]
            self.assertEqual(rows, [tuple(map(str, row)) for row in real(self.runtime, self.home)])
            return bool(ran)

        with mock.patch.dict(os.environ):
            os.environ.pop("ARTPIPE_NVME_VIEW", None)
            self.assertTrue(look())
            self.assertFalse(look())
            (self.weight.parent / "new.bin").touch()            # a model that somebody installs
            self.assertTrue(look())
            self.assertFalse(look())
            replacement = self.weight.with_name("part")
            replacement.write_bytes(b"replaced model")
            replacement.replace(self.weight)                    # and one that is replaced
            self.assertTrue(look())
            self.assertFalse(look())
            os.utime(copy, (1, 1))                              # the local copy
            self.assertTrue(look())
            index = self.ready / "models.json"
            index.write_text(index.read_text() + "\n")          # the records
            self.assertTrue(look())
            self.assertFalse(look())
            with mock.patch("time.time", return_value=launch["time"].time() + launch["VIEW_SECONDS"] + 1):
                self.assertTrue(look())
            (self.runtime / "model-view.json").write_text("torn")
            self.assertTrue(look())
            os.environ["ARTPIPE_NVME_VIEW"] = str(self.home)
            self.assertTrue(look())

    def test_the_server_finds_local_files_without_the_shared_drive(self):
        canonical, copies = self.home, self.runtime / "weights"
        family = self.weight.parent
        (family / "alias.bin").symlink_to("weight.bin")
        (family / "unstaged.bin").touch()
        (canonical / "models/other").mkdir()
        output, cache = canonical / "comfyui/output", canonical / "data/artpipe/cache"
        output.mkdir(parents=True)
        cache.mkdir(parents=True)
        only_local = canonical / "models/new/only.bin"
        mounts = ["--ro-bind", copies / "weight.bin", self.weight, "--ro-bind", copies / "only.bin", only_local,
                  "--bind", copies / "cache", cache, "--ro-bind", canonical / "models/other", canonical / "models/other"]
        view = self.launch["server_view"]
        with mock.patch.object(Path, "is_mount", lambda path: path == canonical):
            built = list(map(str, view(canonical, mounts)))
            self.assertEqual(view(canonical, mounts[-3:]), mounts[-3:])
        rows, words = {}, iter(built)
        for flag in words:
            source = next(words) if flag in ("--ro-bind", "--bind", "--symlink") else None
            rows.setdefault(next(words), []).append((flag, source))
        self.assertEqual(rows.pop(str(canonical)), [("--tmpfs", None), ("--dir", None), ("--remount-ro", None)])
        self.assertEqual(built[-2:], ["--remount-ro", str(canonical)])
        for path, row in {
                family: ("--dir", None), self.weight: ("--ro-bind", str(copies / "weight.bin")),
                family / "alias.bin": ("--symlink", "weight.bin"),
                family / "unstaged.bin": ("--bind", str(family / "unstaged.bin")),
                only_local.parent: ("--dir", None), only_local: ("--ro-bind", str(copies / "only.bin")),
                canonical / "models/other": ("--bind", str(canonical / "models/other")),
                canonical / "comfyui": ("--bind", str(canonical / "comfyui")),
                canonical / "data": ("--bind", str(canonical / "data")),
                cache: ("--bind", str(copies / "cache"))}.items():
            with self.subTest(path=path):
                self.assertEqual(rows[str(path)], [row])
        # Copies on the same drive as the installation gain nothing from it.
        with mock.patch.object(Path, "is_mount", lambda path: path == canonical.parent):
            self.assertIs(view(canonical, mounts), mounts)

    def test_shared_home_and_server_interpreter(self):
        def git_path(option):
            return self.base / "repo/.git" if option == "--git-common-dir" else Path.cwd()

        main = self.launch["main"]
        canonical = self.home / "comfyui/.venv/bin/python"
        with contextlib.redirect_stdout(io.StringIO()):
            self.stage["models"]()
        with mock.patch.dict(main.__globals__, git_path=git_path), mock.patch("os.execvp") as execute:
            main(["route"])
            self.assertEqual(os.environ["ARTPIPE_HOME"], str(self.base / "repo"))
            main(["route", "background"])
            self.assertEqual(os.environ["ARTPIPE_HOME"], str(self.home))
            self.assertEqual(json.loads(os.environ["ARTPIPE_STAGED_PINS"]),
                             self.launch["install_pins"](self.runtime, self.home))
            self.assertIn(str(self.runtime / "weights/models"), os.environ["ARTPIPE_EXTRA_MODELS"])
            main(["describe", "background"])
            self.assertEqual(os.environ["ARTPIPE_HOME"], str(self.base / "repo"))
            execute.assert_called_with("./art", ["./art", "describe", "background"])
            main(["describe", "interpolate"])
            self.assertEqual(os.environ["ARTPIPE_HOME"], str(self.home))
            execute.assert_called_with("./art", ["./art", "describe", "interpolate"])
            main(["describe", "background", "--full"])
            self.assertEqual(os.environ["ARTPIPE_HOME"], str(self.home))
            self.assertIn(self.weight, execute.call_args.args[1])
            main(["inspect", "image.png"])
            execute.assert_called_with("./art", ["./art", "inspect", "image.png"])
            for args, python in ((["inspect", "image.png", "--vision"], self.runtime / "cli/bin/python"),
                                 (["run", "job"], self.runtime / "cli/bin/python"),
                                 (["queue", "run"], self.runtime / "cli/bin/python"),
                                 (["comfy", "start"], canonical)):
                main(args)
                self.assertEqual(os.environ["ARTPIPE_HOME"], str(self.home))
                self.assertEqual(os.environ["ARTPIPE_PYTHON"], str(python))
                self.assertEqual(execute.call_args.args[0], "bwrap")
                self.assertIn(self.weight, execute.call_args.args[1])
            for args in (["install"], ["comfy", "stage"]):
                main(args)
                execute.assert_called_with("./art", ["./art", *args])
            main(["test", "--changed"])
            self.assertEqual(execute.call_args.args[1][-3:], ["./tools/dev/art-dev", "test", "--changed"])
            with mock.patch.dict(os.environ, ARTPIPE_NVME="0"):
                main(["run", "job"])
                self.assertEqual(os.environ["ARTPIPE_PYTHON"], str(canonical))
            # SAM 3 and other model workers use the staged Torch copy only once it exists.
            ml_python = "ARTPIPE_ML_PYTHON"
            self.assertNotIn(ml_python, os.environ)
            (self.runtime / "ml").mkdir()
            main(["run", "job"])
            self.assertEqual(os.environ.get(ml_python), str(self.runtime / "cli/bin/python"))
            main(["check"])
            self.assertNotIn(ml_python, os.environ)
            with mock.patch.dict(os.environ, ARTPIPE_NVME="0"):
                main(["run", "job"])
                self.assertNotIn(ml_python, os.environ)

    def test_snapshot_project_without_git_uses_the_same_verified_models(self):
        project = self.base / "project"
        script = project / "tools/artpipe/main.py"
        script.parent.mkdir(parents=True)
        script.touch()
        (project / "art.py").touch()
        with contextlib.redirect_stdout(io.StringIO()):
            self.stage["models"]()
        main = self.launch["main"]
        old = os.getcwd()
        os.chdir(project)
        self.addCleanup(os.chdir, old)
        with (mock.patch.dict(main.__globals__, git_path=mock.Mock(side_effect=AssertionError)),
              mock.patch("os.execvp") as execute):
            main(["inspect", "image.png", "--vision-mode", "gate"])
        self.assertEqual(os.environ["ARTPIPE_HOME"], str(self.home))
        self.assertEqual(os.environ["ARTPIPE_NVME_VIEW"], str(self.home))
        self.assertEqual(os.environ["ARTPIPE_EXTRA_MODELS"].split(os.pathsep),
                         [str(self.base / "models"), str(self.runtime / "weights/models")])
        self.assertEqual(execute.call_args.args[0], "bwrap")
        self.assertIn(self.weight, execute.call_args.args[1])
        self.assertEqual(execute.call_args.args[1][-5:], ["./art", "inspect", "image.png", "--vision-mode", "gate"])
        # The watermark model reads from the local copy as well. Checks without a model skip the view.
        for checks, staged in (("basics,watermark", True), ("basics,palette", False)):
            with (mock.patch.dict(main.__globals__, git_path=mock.Mock(side_effect=AssertionError)),
                  mock.patch("os.execvp") as execute):
                main(["inspect", "image.png", "--checks", checks])
            self.assertEqual(self.weight in execute.call_args.args[1], staged, checks)

    def test_bare_run_only_enters_a_view_for_its_own_runtime(self):
        from art import enter_runtime_view

        (self.ready / "models.json").write_text("{}")
        with (mock.patch("shutil.which", return_value="/usr/bin/bwrap"),
              mock.patch("os.chdir"),
              mock.patch("os.execve") as execute):
            enter_runtime_view(ROOT, self.base / "different-install", ["run", "job"])
            enter_runtime_view(ROOT, self.home, ["install", "--job", "job"])
            enter_runtime_view(ROOT, self.home, ["inspect", "image.png"])
            execute.assert_not_called()
            enter_runtime_view(ROOT, self.home, ["run", "job"])
            self.assertEqual(execute.call_args.args[1][-2:], ["run", "job"])
            self.assertEqual(execute.call_args.args[2]["ARTPIPE_CANONICAL"], str(self.home))
            self.assertEqual(execute.call_args.args[2]["ARTPIPE_NVME_VIEW"], str(self.home))
            with mock.patch.dict(os.environ, ARTPIPE_NVME_VIEW=str(self.home)):
                enter_runtime_view(ROOT, self.home, ["run", "job"])
            execute.assert_called_once()

    def comfy_install(self):
        core = self.home / "comfyui"
        python = self.home / "data/artpipe/comfy/python/cpython/bin/python3"
        for path, text in {
                self.home / "comfyui.lock.json": "{}", python: "interpreter", core / "main.py": "print()",
                core / "comfy/ops.py": "ops", core / ".git/HEAD": "aaaa", core / ".venv/pyvenv.cfg": "home",
                core / ".venv/lib/python3.12/site-packages/torch-2.dist-info/METADATA": "torch",
                core / "custom_nodes/node/.git/HEAD": "bbbb", core / "custom_nodes/node/run.py": "node",
                core / "models/family/live.txt": "live", core / "user/state.txt": "live",
                core / "input/in.txt": "live", core / "output/out.txt": "live"}.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (core / ".venv/bin").mkdir()
        (core / ".venv/bin/python").symlink_to(python)
        return core

    def stage_comfy(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.stage["comfy"]()
        return list(self.launch["comfy_mounts"](self.runtime, self.home))

    def test_comfy_launch_ignores_live_directories_in_a_ready_copy(self):
        core = self.comfy_install()
        expected = self.stage_comfy()
        stamp = self.launch["comfy_stamp"](self.home)
        copy = self.runtime / "comfy-install" / stamp / "comfyui"
        for name in self.launch["COMFY_LIVE"]:
            (core / name).mkdir(exist_ok=True)
            (copy / name).mkdir(exist_ok=True)
        (copy / "input" / "3d").mkdir()

        self.assertEqual(list(self.launch["comfy_mounts"](self.runtime, self.home)), expected)

    def test_comfy_copy_covers_the_install_and_leaves_live_folders_shared(self):
        core = self.comfy_install()
        mounts = self.stage_comfy()
        targets = {target for _, _, target in mounts}
        self.assertEqual(targets, {core / name for name in (".git", ".venv", "comfy", "custom_nodes", "main.py")}
                         | {self.home / "data/artpipe/comfy/python"})
        self.assertTrue(all(kind == "--ro-bind" for kind, _, _ in mounts))
        for _, source, target in mounts:
            for original in [target, *target.rglob("*")]:
                copy = source / original.relative_to(target)
                if original.is_symlink():
                    self.assertEqual(os.readlink(copy), os.readlink(original))
                elif original.is_file():
                    self.assertEqual(copy.read_bytes(), original.read_bytes())
                    self.assertEqual(copy.stat().st_mtime_ns, original.stat().st_mtime_ns)

    def test_any_install_change_drops_the_comfy_copy(self):
        core = self.comfy_install()
        site = core / ".venv/lib/python3.12/site-packages"
        mounts = lambda: list(self.launch["comfy_mounts"](self.runtime, self.home))
        self.assertTrue(self.stage_comfy())
        (core / "user/new.txt").write_text("a live folder may change")
        (core / "temp").mkdir()
        self.assertTrue(mounts())
        for path, text in ((self.home / "comfyui.lock.json", '{"new": 1}'), (core / ".git/HEAD", "cccc"),
                           (core / "custom_nodes/node/.git/HEAD", "dddd"), (core / "extra_model_paths.yaml", "x")):
            before = path.read_text() if path.exists() else None
            path.write_text(text)
            with self.subTest(path=path.name), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(mounts(), [])
                self.assertIn("shared drive", err.getvalue())
            path.unlink() if before is None else path.write_text(before)
            self.assertTrue(mounts())
        with contextlib.redirect_stderr(io.StringIO()):
            (site / "torch-2.dist-info").rename(site / "torch-3.dist-info")
            self.assertEqual(mounts(), [])
            (site / "torch-3.dist-info").rename(site / "torch-2.dist-info")
            next(self.ready.glob("comfy-*")).unlink()  # the rollback
            self.assertEqual(mounts(), [])

    def test_interrupted_comfy_copy_is_not_used_and_continues(self):
        self.comfy_install()
        real, calls = self.stage["copy_model"], []

        def broken(original, copy, sync=True):
            calls.append(str(original))
            if len(calls) == 4:
                raise OSError("drive went away")
            return real(original, copy, sync)

        with mock.patch.dict(self.stage["comfy"].__globals__, copy_model=broken), self.assertRaises(OSError):
            self.stage["comfy"]()
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(list(self.launch["comfy_mounts"](self.runtime, self.home)), [])
        done = calls[:3]
        calls.clear()
        with mock.patch.dict(self.stage["comfy"].__globals__, copy_model=broken):
            calls.extend([""] * 10)
            self.assertTrue(self.stage_comfy())
        self.assertFalse(set(done) & set(calls))

    def test_workers_learn_the_real_path_of_bound_packages_only(self):
        def git_path(option):
            return self.base / "repo/.git" if option == "--git-common-dir" else Path.cwd()

        for name in ("same", "stale"):
            original, copy = self.home / "packages" / name, self.runtime / "packages" / name
            original.mkdir(parents=True)
            copy.mkdir(parents=True)
            (self.runtime / "ready" / f"packages-{name}").touch()
            stamp = original.stat().st_mtime_ns
            os.utime(copy, ns=(stamp, stamp + (name == "stale") * 10**9))
        main, key = self.launch["main"], "ARTPIPE_PACKAGE_COPIES"
        with mock.patch.dict(main.__globals__, git_path=git_path), mock.patch("os.execvp") as execute:
            main(["run", "job"])
            named = json.loads(os.environ[key])
            self.assertEqual(named, {str(self.home / "packages/same"): str(self.runtime / "packages/same")})
            self.assertIn(self.runtime / "packages/same", execute.call_args.args[1])
            for args in (["check"], ["install"], ["route"]):
                main(args)
                self.assertNotIn(key, os.environ)

    def test_render_clients_see_python_copy_and_maintenance_sees_original(self):
        core = self.comfy_install()
        self.stage_comfy()
        with contextlib.redirect_stdout(io.StringIO()):
            self.stage["models"]()

        def git_path(option):
            return self.base / "repo/.git" if option == "--git-common-dir" else Path.cwd()

        main = self.launch["main"]
        python = self.home / self.launch["COMFY_PYTHON"]
        workers = (["run", "job"], ["make", "illustration"], ["retry", "job"], ["samples"], ["queue", "run"])
        servers = (["comfy", "start"], ["comfy", "sandbox", "run"], ["comfy", "sandbox", "canary"])
        with mock.patch.dict(main.__globals__, git_path=git_path), mock.patch("os.execvp") as execute:
            for args in (*workers, *servers):
                main(args)
                self.assertNotIn(core / ".venv", execute.call_args.args[1])
            (self.runtime / "ready/use-comfy-copy").touch()
            for args in (*workers, *servers):
                with self.subTest(args=args):
                    main(args)
                    argv = execute.call_args.args[1]
                    self.assertIn(core / ".venv", argv)
                    self.assertIn(python, argv)
                    self.assertEqual(core / "main.py" in argv, args in servers)
                    self.assertNotIn(core / "user", argv)
            for args in (["comfy", "install"], ["comfy", "update"], ["comfy", "node", "add"], ["comfy", "verify"],
                         ["comfy", "sandbox", "prepare"], ["comfy", "sandbox", "promote"],
                         ["comfy", "snapshot"], ["comfy", "rollback"], ["comfy", "selfcontain"]):
                with self.subTest(args=args):
                    main(args)
                    self.assertNotIn(core / ".venv", execute.call_args.args[1])
                    self.assertNotIn(python, execute.call_args.args[1])
            with mock.patch.dict(os.environ, ARTPIPE_NVME="0"):
                for args in (*workers, *servers):
                    main(args)
                    self.assertNotIn(core / ".venv", execute.call_args.args[1])

    def test_matching_sandbox_uses_mirrored_core_and_keeps_trial_node_dependencies(self):
        self.comfy_install()
        lock = {"comfyui": {"commit": "aaaa"}, "custom_nodes": {}, "pip_freeze_sha256": "freeze"}
        (self.home / "comfyui.lock.json").write_text(json.dumps(lock))
        self.stage_comfy()
        private = self.home / "data/artpipe/comfy/sandbox"
        target = private / "comfyui"
        for name in (".venv", "comfy", "custom_nodes", "user"):
            (target / name).mkdir(parents=True)
        (target / "main.py").touch()
        state = private / "state.json"

        def targets():
            return {dest for _, _, dest in self.launch["comfy_mounts"](self.runtime, self.home, sandbox=True)
                    if dest.parent == target}

        with mock.patch("subprocess.check_output", return_value="aaaa\n") as git:
            state.write_text(json.dumps({"lock": lock, "nodes": {"experiment": {}}}))
            self.assertEqual(targets(), {target / "main.py", target / "comfy"})
            state.write_text(json.dumps({"lock": lock, "nodes": {}}))
            self.assertEqual(targets(), {target / "main.py", target / "comfy", target / ".venv"})
            git.return_value = "different\n"
            self.assertFalse(targets())

    def test_private_sandbox_copy_includes_trial_nodes_and_their_venv(self):
        core = self.home / self.launch["SANDBOX"] / "comfyui"
        site = core / ".venv/lib/python3.12/site-packages"
        lock = {"comfyui": {"commit": "aaaa"}, "custom_nodes": {}, "pip_freeze_sha256": "freeze"}
        state = {"lock": lock, "nodes": {"experiment": {"commit": "experiment-v1"}}, "runs": 0}
        for path, contents in {
            core.parent / "state.json": json.dumps(state),
            core / ".venv/pyvenv.cfg": "fixture python",
            site / "experiment_dependency.py": "fixture dependency",
            core / "custom_nodes/experiment/__init__.py": "experiment",
            core / "main.py": "main",
            core / "output/keep.png": "mutable",
            core / "extra_model_paths.yaml": "mutable",
        }.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
        mounts = self.launch["sandbox_install_mounts"]
        with mock.patch("subprocess.check_output", return_value="aaaa\n") as git, (
            contextlib.redirect_stdout(io.StringIO())
        ):
            self.assertEqual(list(mounts(self.runtime, self.home)), [])
            self.stage["sandbox"]()
            bound = {target: staged for _, staged, target in mounts(self.runtime, self.home)}
            self.assertEqual(set(bound), {core / name for name in (".venv", "custom_nodes", "main.py")})
            self.assertEqual((bound[core / ".venv"] / "lib/python3.12/site-packages/experiment_dependency.py").read_text(),
                             "fixture dependency")
            state["runs"] = 1
            (core.parent / "state.json").write_text(json.dumps(state))
            self.assertEqual(len(list(mounts(self.runtime, self.home))), 3)
            state["nodes"]["experiment"]["commit"] = "experiment-v2"
            (core.parent / "state.json").write_text(json.dumps(state))
            self.assertEqual(list(mounts(self.runtime, self.home)), [])
            self.stage["sandbox"]()
            self.assertEqual(len(list(mounts(self.runtime, self.home))), 3)
            git.return_value = "different\n"
            self.assertEqual(list(mounts(self.runtime, self.home)), [])
