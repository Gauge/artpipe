"""Check showcase staleness against a tiny, local Git history."""

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which("git"), "Git unavailable")
class ShowcaseStalenessTests(unittest.TestCase):
    def test_code_changes_exclude_documentation_and_accept_examples_without_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            repo = root / "git"
            repo.mkdir()
            home = root / "runtime"
            source = "tools/artpipe/capabilities/lathe/plan.py"
            manifest = "tools/artpipe/capabilities/lathe/manifest.json"

            def write(base, relative, contents):
                p = base / relative
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(contents, encoding="utf8")
                return p

            def git(*args, day=1):
                when = f"2025-01-{day:02d}T09:30:00+00:00"
                process = subprocess.run(["git", "-C", str(repo), *args], check=True, text=True, capture_output=True,
                                         env={**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when})
                return process.stdout.strip()

            with patch.dict(os.environ, ARTPIPE_HOME=str(home), GIT_CONFIG_GLOBAL=str(root / "no-gitconfig"),
                            GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0"):
                git("init", "-b", "main")
                git("config", "user.name", "Fixture Author")
                git("config", "user.email", "author@example.invalid")
                original = {"kind": "lathe", "summary": "Original words"}
                paths = [write(repo, source, "SIDES = 8\n"), write(repo, manifest, json.dumps(original))]
                fingerprints = {p.relative_to(repo).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
                git("add", ".")
                git("commit", "-m", "First version")
                write(repo, source, "SIDES = 12\n")
                git("commit", "-am", "Update sides", day=2)
                behavior_sha = git("rev-parse", "--short", "HEAD")
                write(repo, manifest, json.dumps(dict(original, summary="Revised copy")))
                git("commit", "-am", "Edit description", day=3)

                runs = "output/artpipe/20250101T093000Z-ab/manifest.json"
                write(home, runs, json.dumps({"tools": fingerprints}))
                write(home, "prop.glb", "fixture")
                write(home, "output/showcase/lathe/showcase.json", json.dumps({"examples": [
                    {"id": "known", "outputs": [{"path": "prop.glb"}], "inputs": [{"path": "missing"}],
                     "run": runs, "result": "works", "use_case": "Vessel", "style": "minimal"},
                    {"id": "manual", "outputs": [{"path": "prop.glb"}], "result": "works"},
                ]}))
                write(home, "output/validation/indreview/ratings.jsonl",
                      json.dumps({"kind": "lathe", "id": "known", "rating": "good", "defect": "edge"}) + "\n")
                script = ROOT / "tools/dev/showcase/staleness.py"
                with patch.object(sys, "argv", [str(script), str(repo)]), redirect_stdout(io.StringIO()) as report:
                    runpy.run_path(str(script), run_name="__main__")
            known, manual = json.loads(report.getvalue())
            self.assertEqual(known, {
                "kind": "lathe", "id": "known", "area": "3D environments", "made": "2025-01-01T09:30:00+00:00",
                "code": {"when": "2025-01-02T09:30:00+00:00", "sha": behavior_sha, "subject": "Update sides"},
                "code_changed": [source], "code_stale": True, "missing": ["missing"], "result": "works",
                "rating": "good", "defect": "edge", "style": "minimal", "use_case": "Vessel",
            })
            self.assertEqual((manual["id"], manual["made"], manual["code_changed"], manual["code_stale"], manual["missing"]),
                             ("manual", None, None, False, []))
