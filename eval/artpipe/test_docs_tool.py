"""The docs tool: front matter, caps, links, privacy, coverage and the stale queue."""

import contextlib
import io
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))
import docs_tool


def page(audience="dev", covers="[]", verified="unverified", body="# T\nRead when: testing.\n"):
    return f"---\naudience: {audience}\ncovers: {covers}  # code\nverified: {verified}\n---\n{body}"


# A protected policy line, a rewording of it close enough for the lint to name it as the closest line,
# and a second protected line to move the first past.
POLICY_LINE = "Keep at most one render pass open per model. <!-- policy -->"
POLICY_REWORDED = "Keep one render pass open per model. <!-- policy -->"
POLICY_SECOND = "Record the seed beside every take. <!-- policy -->"


class DocsToolTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def put(self, rel, text):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def lint(self):
        (self.root / "docs/dev").mkdir(parents=True, exist_ok=True)
        (self.root / "docs/artpipe").mkdir(parents=True, exist_ok=True)
        return docs_tool.lint(self.root)

    def test_capability_rules_name_the_reviewed_removals_and_check_destinations(self):
        cases = (
            ("layerfind", "Unanswered paint stays attached to its rest layer."),
            ("meshfix", "It keeps the base colour only: relief, gloss and glow maps are lost."),
        )
        for kind, rule in cases:
            with self.subTest(kind=kind):
                folder = f"tools/artpipe/capabilities/{kind}"
                manifest = f"{folder}/manifest.json"
                record = f"{folder}/doc-rules.json"
                original = json.loads((ROOT / manifest).read_text(encoding="utf-8"))
                pins = json.loads((ROOT / record).read_text(encoding="utf-8"))
                rule_id = next(key for key, label in pins["rules"].items() if label == rule)
                self.put(manifest, json.dumps(original))
                self.put(record, json.dumps(pins))
                self.assertEqual(self.lint()["problems"], [])

                compact = original | {"short_guide": True, "guide_doc": "Read the full description.",
                                      "doc": original["doc"].replace(rule, "")}
                self.put(manifest, json.dumps(compact))
                problems = self.lint()["problems"]
                self.assertEqual(len(problems), 1)
                self.assertIn(f"Rule {rule_id} was removed or changed: {rule!r}", problems[0])

                target = f"docs/artpipe/{kind}.md"
                pins["moves"] = {rule_id: {"at": f"{target}#review", "text": rule}}
                self.put(record, json.dumps(pins))
                self.put(target, f"# Topic\n## Other\n{rule}\n\n## Review\nInspect the result.\n")
                self.assertIn("the confirmed text is missing", self.lint()["problems"][0])
                self.put(target, f"# Topic\n## Review\n{rule}\n")
                self.assertEqual(self.lint()["problems"], [])

    def test_game_specific_purpose_is_rejected_in_openings_and_help(self):
        for name in ("README.md", "AGENTS.md", "docs/artpipe/README.md"):
            self.put(name, "# Artpipe\n\nLocal game asset production.\n")
        with mock.patch.object(docs_tool, "art_parser", return_value={
            "description": "Make art for video games.", "flags": [], "subs": {},
        }):
            problems = [p for p in self.lint()["problems"] if "project-wide purpose" in p]
        self.assertEqual({p.split(":")[0] for p in problems},
                         {"README.md", "AGENTS.md", "docs/artpipe/README.md", "./art --help"})

    def test_unclosed_front_matter_and_word_boundaries_around_comments(self):
        text = "---\naudience: dev\n# A page without a closing delimiter\n"
        self.assertEqual(docs_tool.parse(text), (None, text))
        self.assertEqual(docs_tool.listy("['tools/x.py', \"eval/y.py\"]"), ["tools/x.py", "eval/y.py"])
        self.assertEqual(docs_tool.listy("tools/[ab]"), ["tools/[ab]"])
        self.assertEqual(docs_tool.words("before<!-- internal\nwords -->after"), 2)
        self.put("docs/dev/target.md", "# Heading\n")
        self.assertEqual(docs_tool.link_problems(self.root, "docs/dev/entry.md", "[local](target.md#heading)"), [])

    def test_ignored_product_paths_are_allowed_only_in_root_checkout(self):
        self.git("init", "-q")
        self.put(".gitignore", "eval/tmp/\n")
        self.put("tools/visible.py", "pass\n")
        subdir = self.root / "docs/dev"
        subdir.mkdir(parents=True)
        self.assertIs(docs_tool.path_exists(self.root, "eval/tmp/results.json"), True)
        self.assertIs(docs_tool.path_exists(self.root, "tools/visible.py"), True)
        self.assertIs(docs_tool.path_exists(subdir, "eval/tmp/results.json"), False)
        self.assertIs(docs_tool.path_exists(self.root, "tools/missing.py"), False)

    def test_parser_failure_keeps_only_last_300_stderr_characters(self):
        self.put("tools/artpipe/main.py", "import sys\nsys.stderr.write('z' + 'x' * 300)\nraise SystemExit(7)\n")
        with self.assertRaises(RuntimeError) as failure:
            docs_tool.art_parser(self.root)
        self.assertEqual(str(failure.exception), "cannot read the ./art parser: " + "x" * 300)

    def test_git_failures_have_operation_and_stderr_context(self):
        with mock.patch.object(docs_tool, "git", side_effect=[
            SimpleNamespace(returncode=0, stdout=str(self.root)),
            SimpleNamespace(returncode=1, stderr=""),
        ]):
            self.assertEqual(docs_tool.policy_base(self.root), (None, "no merge-base with main: git failed"))
        for helper, prefix in ((docs_tool.base_policy_lines, "git grep on fixture failed:"),
                               (docs_tool.policy_approvals, "git log fixture..HEAD failed:")):
            with self.subTest(helper=helper), mock.patch.object(docs_tool, "git",
                                                               return_value=SimpleNamespace(returncode=2, stderr="\nmissing revision  ")):
                with self.assertRaises(RuntimeError) as failure:
                    helper(self.root, "fixture")
                self.assertEqual(str(failure.exception), prefix + " missing revision")

    def test_history_counts_from_first_line_and_handles_unclosed_front_matter(self):
        for text, hits in (
            ("Previously, the queue ran first.\nNow it starts immediately.", [1, 2]),
            ("---\nPreviously, the queue ran first.\nNow it starts immediately.", [2, 3]),
            ("---\nverified: previously\n---\nPreviously, the queue ran first.\nNow it starts immediately.", [4, 5]),
            ("---\n---\nPreviously, the queue ran first.\nNow it starts immediately.", [3, 4]),
            ("---\n---\nPreviously, the queue ran first.\n---\nNow it starts immediately.", [3, 5]),
        ):
            with self.subTest(text=text):
                self.assertEqual(docs_tool.history_warnings("fixture.md", text),
                                 [f"fixture.md:{hits[0]}: previously", f"fixture.md:{hits[1]}: now"])

    def test_history_report_uses_caller_environment_and_protects_tracked_files(self):
        self.git("init", "-q")
        self.put("tools/keep.py", "pass\n")
        self.git("add", "tools/keep.py")
        self.put("AGENTS.md", "# Untracked policy fixture\n")
        _, refusal = docs_tool.report_target(self.root, "AGENTS.md", cwd=self.root)
        self.assertIn("that is a page", refusal)
        self.put("docs/dev/entry.md", page(body="# T\nRead when: checking.\nNow use this command.\n"))
        with mock.patch.dict(os.environ, {"ARTPIPE_CALLER_CWD": str(self.root / "tools")}):
            args = SimpleNamespace(lint=False, coverage=False, stale=False, history_report="keep.py")
            blocked = docs_tool.command(args, self.root)
            self.assertFalse(blocked["ok"])
            self.assertIn("Git already tracks it", blocked["error"])
            self.assertEqual((self.root / "tools/keep.py").read_text(), "pass\n")
            args.history_report = "new/subdir/report.txt"
            self.assertEqual(docs_tool.command(args, self.root)["history_report"],
                             {"path": str(self.root / "tools/new/subdir/report.txt"), "hits": 1})
        inline = self.run_report("-")
        self.assertEqual(inline["history_report"]["hits"], 1)
        self.assertIn("markdown", inline["history_report"])

    def test_double_star_covers_shallow_and_nested_files(self):
        glob = ["tools/**/rules_*.py"]
        self.assertIs(docs_tool.covered("tools/rules_a.py", glob), True)
        self.assertIs(docs_tool.covered("tools/one/two/rules_b.py", glob), True)
        self.assertIs(docs_tool.covered("tools/one/b.py", glob), False)

    def test_coverage_includes_commands_and_routes_from_checkout_cli(self):
        self.put("art.py", "import sys\n"
                           "print('usage: art {status,check}' if sys.argv[1] == '--help' else "
                           "'{\"blocks\":{\"sprite\":{\"animate\":\"moves\"}},\"kinds\":{\"image\":[\"resize\"]}}')\n")
        self.put("docs/artpipe/START.md", page("caller", body="# T\nRead when: checking.\nUse status.\n"))
        self.put("docs/dev/map/one.md", page(covers="[tools/dev]"))
        self.put("tools/dev/one.py", "x = 1\n")
        self.assertEqual(docs_tool.command_names(self.root), ["animate", "check", "resize", "status"])
        self.assertEqual(docs_tool.coverage(self.root), {"ok": True, "map_docs": 1, "modules": 1,
                                                        "uncovered_modules": [],
                                                        "unmentioned_commands": ["animate", "check", "resize"]})
        self.put("art.py", "raise SystemExit(1)\n")
        self.assertIsNone(docs_tool.run_art(self.root, "--help"))

    def test_stale_skips_blob_ids_and_counts_binary_diffs_as_zero(self):
        self.git("init", "-q")
        self.put("tools/first.py", "pass\n")
        self.put("tools/second.py", "pass\n")
        self.put("tools/nested/third.py", "pass\n")
        blob = self.root / "tools/payload.bin"
        blob.write_bytes(b"\x00first")
        self.git("add", "-A")
        self.git("commit", "-qm", "start")
        base = docs_tool.git(self.root, "rev-parse", "HEAD").stdout.strip()
        blob_sha = docs_tool.git(self.root, "rev-parse", "HEAD:tools/payload.bin").stdout.strip()
        self.put("docs/dev/blob.md", page(covers="[tools/first.py]", verified=blob_sha))
        self.put("docs/dev/glob.md", page(covers="[tools/**/first.py, tools/**/third.py, tools/payload.bin]", verified=base))
        self.put("docs/dev/shallow.md", page(covers="[tools/**/first.py]", verified=base))
        self.put("tools/first.py", "pass\nvalue = 1\n")
        self.put("tools/nested/third.py", "pass\n")
        blob.write_bytes(b"\x00second")
        self.git("add", "-A")
        self.git("commit", "-qm", "edit")
        self.assertEqual(docs_tool.stale(self.root), {
            "ok": True, "stale": [
                {"doc": "docs/dev/glob.md", "lines_changed": 1, "files": ["tools/first.py", "tools/payload.bin"]},
                {"doc": "docs/dev/shallow.md", "lines_changed": 1, "files": ["tools/first.py"]},
            ],
            "no_verified_commit": ["docs/dev/blob.md"],
        })

    def test_stale_reports_a_covered_file_renamed_to_an_uncovered_path(self):
        self.git("init", "-q")
        self.put("tools/before.py", "sample = 2\n")
        self.git("add", "-A")
        self.git("commit", "-qm", "start")
        base = docs_tool.git(self.root, "rev-parse", "HEAD").stdout.strip()
        self.put("docs/dev/source.md", page(covers="[tools/before.py]", verified=base))
        self.git("mv", "tools/before.py", "tools/after.py")
        self.git("commit", "-qm", "move")
        self.assertEqual(docs_tool.stale(self.root)["stale"],
                         [{"doc": "docs/dev/source.md", "lines_changed": 1, "files": ["tools/before.py"]}])

    def test_command_can_combine_lint_coverage_and_stale_results(self):
        self.put("docs/dev/a.md", page(body="# T\nRead when: testing.\n[Missing](bad.md)\n"))
        args = SimpleNamespace(lint=True, coverage=True, stale=True)
        result = docs_tool.command(args, self.root)
        self.assertEqual(set(result), {"ok", "lint", "coverage", "stale"})
        self.assertFalse(result["ok"])
        self.assertEqual(result["lint"]["problems"], ["docs/dev/a.md: link target missing: bad.md (line 3)"])
        self.assertEqual(result["coverage"]["modules"], 0)
        self.assertEqual(result["stale"], {"ok": True, "stale": [], "no_verified_commit": ["docs/dev/a.md"]})

    def test_bare_test_commands_in_code_are_flagged_and_other_python_uses_are_not(self):
        bad = ["`python -m unittest test_x`", "`python3 -m unittest discover`", "`pytest eval`",
               "```sh\ncd eval/artpipe && python3.12 -m pytest -q\n```"]
        for number, snippet in enumerate(bad):
            self.put(f"docs/dev/bad{number}.md", page(body=f"# T\nRead when: x.\n{snippet}\n"))
        self.put("docs/dev/old.md", "# Old\nRun `python -m unittest test_y`.\n")
        self.put("docs/artpipe/ok.md", page("caller", body=(
            "# T\nRead when: x.\nUse `python3 tools/artpipe/paths.py`, `python -I x.py`, `python art.py check`,\n"
            "`\"$PY\" -m unittest test_x` and `$ARTPIPE_DEV_ROOT/venv/bin/python -m unittest test_x`.\n"
            "Prose may say we do not use pytest or python -m unittest outside code.\n")))
        problems = [p for p in self.lint()["problems"] if "bare test command" in p]
        self.assertEqual(sorted(p.split(":")[0] for p in problems),
                         [f"docs/dev/bad{n}.md" for n in range(4)] + ["docs/dev/old.md"], problems)
        self.assertTrue(all('"$PY"' in p and "docs/dev/README.md" in p for p in problems))

    def test_repo_paths_in_code_and_covers_must_exist(self):
        self.put("tools/artpipe/real.py", "")
        self.put("tools/artpipe/capabilities/cutout/manifest.json", "{}")
        self.put("eval/artpipe/test_a.py", "")
        self.put("docs/dev/bad.md", page(covers="[tools/artpipe/real.py, tools/artpipe/gone.py]", body=(
            "# T\nRead when: x.\nSee `tools/artpipe/missing.py` and `tools/artpipe/none*.py`.\n"
            "```sh\n\"$PY\" eval/artpipe/nope/run.py --out x\n```\n")))
        self.put("docs/dev/ok.md", page(covers="[tools/artpipe/real.py, tools/artpipe/capabilities/]", body=(
            "# T\nRead when: x.\nUse `tools/artpipe/real.py:12`, `tools/artpipe/re*.py`, `eval/**/test_*.py`,\n"
            "`tools/artpipe/capabilities/<kind>/manifest.json`, `tools/artpipe/capabilities/KIND/`,\n"
            "`$D/repo/tools/x.py`, `../tools/x.py` and `docs/dev/ok.md`.\n"
            "Prose may name tools/resources or docs/whatever outside code.\n")))
        problems = [p for p in self.lint()["problems"] if "does not exist" in p]
        self.assertEqual(sorted(problems), sorted([
            "docs/dev/bad.md: covers path does not exist: tools/artpipe/gone.py",
            "docs/dev/bad.md: path does not exist: tools/artpipe/missing.py (line 3)",
            "docs/dev/bad.md: path does not exist: tools/artpipe/none*.py (line 3)",
            "docs/dev/bad.md: path does not exist: eval/artpipe/nope/run.py (line 5)",
        ]))

    def test_art_commands_and_flags_must_exist_in_the_parser(self):
        self.put("tools/artpipe/main.py", (
            "import argparse\n"
            "class Parser(argparse.ArgumentParser):\n    pass\n"
            "def main():\n"
            "    ap = Parser()\n    sub = ap.add_subparsers(dest='command')\n"
            "    st = sub.add_parser('status')\n    st.add_argument('manifest')\n"
            "    st.add_argument('--outputs', action='store_true')\n"
            "    sub.add_parser('recover').add_argument('--save')\n"
            "    queue = sub.add_parser('queue').add_subparsers(dest='action')\n"
            "    queue.add_parser('add').add_argument('--retries')\n"
            "    return ap.parse_args()\n"))
        self.put("docs/dev/bad.md", page(body=(
            "# T\nRead when: x.\nRun `./art recover M --priority 1` or `./art bench config`.\n"
            "```sh\n./art queue add J --retries 2 --wait\npython art.py status M --outputs=1 --tail\n```\n")))
        self.put("docs/dev/ok.md", page(body=(
            "# T\nRead when: x.\n`./art status M --outputs`, `./art KIND --anything`, `./art <command> --help`,\n"
            "`./art recover M --save retry1 && tools/dev/art-dev test --changed`, `./art queue add J --retries 1`\n"
            "and prose: `./art recover M` with `--priority` belongs to run.\n")))
        problems = [p for p in self.lint()["problems"] if "./art" in p]
        self.assertEqual(sorted(problems), sorted([
            "docs/dev/bad.md: ./art recover does not accept --priority (line 3)",
            "docs/dev/bad.md: ./art has no command 'bench' (line 3)",
            "docs/dev/bad.md: ./art queue add does not accept --wait (line 5)",
            "docs/dev/bad.md: ./art status does not accept --tail (line 6)",
        ]))

    def test_hard_rules_stay_verbatim_and_required_sentences_stay_present(self):
        rules = ["Never commit models, outputs or secrets, add a remote or push.", "Never clear another job.",
                 "Preserve sources and accepted takes."]
        privacy = ("Nothing in `docs/artpipe/` names owner machines, paths, hostnames, IP addresses, "
                   "GPU products or named characters.")
        self.put("AGENTS.md", "Preserve sources and accepted takes. Never clear another job.\n"
                              "Commit only your own reviewed files locally with Git. Never commit models, outputs or\n"
                              "secrets, add a remote or push.\n")
        self.put("docs/dev/README.md", page(body=(
            "# T\nRead when: x.\n- Preserve sources and takes.\n"
            "- Never commit models, outputs, secrets, a remote or push.\n"
            "- Never stop, restart or clear it while another job uses it.\n")))
        self.put("docs/dev/process/DOCS.md", page(body="# T\nRead when: x.\nThe privacy lint checks caller docs.\n"))
        self.put("docs/dev/ok.md", page(body=(
            "# T\nRead when: x.\nCommit on this branch; do not merge into main. Never commit models,\n"
            "outputs or secrets, add a remote or push. Never stop it while another job uses it. Never clear\n"
            "another job.\n")))
        self.put("docs/dev/plain.md", page(body="# T\nRead when: x.\nClean the scratch folder after a run.\n"))
        problems = self.lint()["problems"]
        self.assertEqual(sorted(problems), sorted(
            [f"docs/dev/README.md: restates an AGENTS.md hard rule without its exact sentence: {s!r}" for s in rules]
            + [f"docs/dev/process/DOCS.md: lacks the required sentence: {privacy!r}"]))
        self.put("AGENTS.md", "Preserve sources and takes.\n")
        stale = [p for p in self.lint()["problems"] if "no longer in AGENTS.md" in p]
        self.assertEqual(len(stale), 3, stale)

    def policy_repo(self, pages, message="docs: state the rules"):
        """A Git checkout with `pages` committed on main and HEAD on a branch off it, as a task starts."""
        for rel, text in pages.items():
            self.put(rel, text)
        self.git("init", "-q")
        self.git("branch", "-M", "main")
        self.git("add", "-A")
        self.git("commit", "-qm", message)
        self.git("checkout", "-q", "-b", "work")

    def changed(self, found):
        """The policy_changed problems of a lint result."""
        return [p for p in found["problems"] if "policy_changed" in p]

    def test_an_unchanged_protected_policy_line_passes(self):
        self.policy_repo({"docs/dev/p.md": page(body=f"# T\nRead when: x.\n{POLICY_LINE}\n")})
        found = self.lint()
        self.assertTrue(found["ok"], found["problems"])
        self.assertEqual((found["policy"]["skipped"], found["policy"]["protected_lines"],
                          found["policy"]["approved_commits"]), ("", 1, []))
        self.assertRegex(found["policy"]["base"], r"^[0-9a-f]{40}$")

    def test_protected_lines_are_read_from_agents_and_from_both_doc_trees(self):
        rels = ("AGENTS.md", "docs/artpipe/r.md", "docs/dev/p.md")
        pages = {"AGENTS.md": f"# A\n{POLICY_LINE}\n"}
        for rel in rels[1:]:
            pages[rel] = page("caller" if rel.startswith("docs/artpipe/") else "dev",
                              body=f"# T\nRead when: x.\n{POLICY_LINE}\n")
        self.policy_repo(pages)
        for rel in rels:
            with self.subTest(rel):
                self.put(rel, (self.root / rel).read_text(encoding="utf-8").replace(POLICY_LINE, POLICY_REWORDED))
                self.assertIn(rel, [p.split(":")[0] for p in self.changed(self.lint())])
        self.assertEqual(sorted({p.split(":")[0] for p in self.changed(self.lint())}), sorted(rels))

    def test_rewording_or_deleting_a_protected_policy_line_fails(self):
        self.policy_repo({"docs/dev/p.md": page(body=f"# T\nRead when: x.\n{POLICY_LINE}\n")})
        cases = (("reworded", f"# T\nRead when: x.\n{POLICY_REWORDED}\n", POLICY_REWORDED),
                 ("deleted", "# T\nRead when: x.\nClean the scratch folder after a run.\n", "no similar line"))
        for expect, body, named in cases:
            with self.subTest(expect):
                self.put("docs/dev/p.md", page(body=body))
                found = self.lint()
                self.assertFalse(found["ok"], found)
                hits = self.changed(found)
                self.assertEqual(len(hits), 1, found["problems"])
                self.assertIn("docs/dev/p.md: policy_changed", hits[0])
                self.assertIn(POLICY_LINE, hits[0])  # the line the merge-base carried is named
                self.assertIn(named, hits[0])  # and the closest line the page has

    def test_moving_a_protected_policy_line_inside_its_page_passes(self):
        self.policy_repo({"docs/dev/p.md": page(body=f"# T\nRead when: x.\n{POLICY_LINE}\n{POLICY_SECOND}\n")})
        self.put("docs/dev/p.md", page(body=f"# T\nRead when: x.\n{POLICY_SECOND}\n\n## Later\n{POLICY_LINE}\n"))
        found = self.lint()
        self.assertTrue(found["ok"], found["problems"])
        self.assertEqual(found["policy"]["protected_lines"], 2)

    def test_an_owner_approved_commit_allows_a_protected_policy_line_to_change(self):
        self.policy_repo({"docs/dev/p.md": page(body=f"# T\nRead when: x.\n{POLICY_LINE}\n")})
        self.put("docs/dev/p.md", page(body=f"# T\nRead when: x.\n{POLICY_REWORDED}\n"))
        self.git("add", "-A")
        self.git("commit", "-qm", "docs: state the render pass rule")
        self.assertEqual(len(self.changed(self.lint())), 1)  # the escape needs its phrase in the message
        self.put("docs/dev/p.md", page(body=f"# T\nRead when: x.\n{POLICY_REWORDED}\n{POLICY_SECOND}\n"))
        self.git("add", "-A")
        self.git("commit", "-qm", "docs: the owner reworded the rule\n\npolicy-change: owner-approved")
        found = self.lint()
        self.assertTrue(found["ok"], found["problems"])
        self.assertEqual(len(found["policy"]["approved_commits"]), 1)

    def test_the_policy_check_skips_when_git_or_main_is_missing(self):
        self.put("docs/dev/p.md", page(body=f"# T\nRead when: x.\n{POLICY_LINE}\n"))
        for label, why in (("no checkout", "not the top of a Git checkout"), ("no git binary", "git is unavailable"),
                           ("no main", "merge-base")):
            with self.subTest(label):
                if label == "no main":
                    self.git("init", "-q")
                    self.git("add", "-A")
                    self.git("commit", "-qm", "base")
                    self.git("branch", "-M", "trunk")  # a checkout with no main to merge against
                saved = os.environ.get("PATH", "")
                if label == "no git binary":
                    os.environ["PATH"] = str(self.root / "no-such-bin")
                try:
                    found = self.lint()
                finally:
                    os.environ["PATH"] = saved
                self.assertTrue(found["ok"], found["problems"])
                self.assertIn(why, found["policy"]["skipped"])
                self.assertEqual(found["policy"]["protected_lines"], 0)

    def test_a_root_inside_another_checkout_does_not_read_that_checkout(self):
        self.policy_repo({"docs/dev/p.md": page(body=f"# T\nRead when: x.\n{POLICY_LINE}\n")})
        inner = self.root / "data" / "copy"
        (inner / "docs/dev").mkdir(parents=True)
        (inner / "docs/dev/p.md").write_text(page(body="# T\nRead when: x.\nNo rule here.\n"), encoding="utf-8")
        found = docs_tool.policy_problems(inner)
        self.assertEqual(found[0], [])
        self.assertIn("not the top", found[1]["skipped"])

    def test_a_task_branch_off_a_main_without_marked_lines_passes(self):
        self.policy_repo({"docs/dev/p.md": page(body="# T\nRead when: x.\nKeep at most one render pass open.\n")})
        self.put("docs/dev/p.md", page(body=f"# T\nRead when: x.\n{POLICY_LINE}\n"))  # the task marks a line
        found = self.lint()
        self.assertTrue(found["ok"], found["problems"])
        self.assertEqual((found["policy"]["skipped"], found["policy"]["protected_lines"]), ("", 0))

    def test_the_integrator_merge_of_an_approved_branch_passes(self):
        """The merge flow: an integration branch off main merges a task branch whose approved commit rewords a line."""
        self.policy_repo({"docs/dev/p.md": page(body=f"# T\nRead when: x.\n{POLICY_LINE}\n")})
        self.put("docs/dev/p.md", page(body=f"# T\nRead when: x.\n{POLICY_REWORDED}\n"))
        self.git("commit", "-qam", "docs: the owner reworded the rule\n\npolicy-change: owner-approved")
        self.git("checkout", "-q", "-b", "integration/x", "main")
        self.git("merge", "--no-ff", "-q", "-m", "Merge work", "work")
        self.assertTrue(self.lint()["ok"])
        self.git("checkout", "-q", "main")  # landed: main moves to the merge and the check compares main with itself
        self.git("merge", "--ff-only", "-q", "integration/x")
        found = self.lint()
        self.assertTrue(found["ok"], found["problems"])
        self.assertEqual(found["policy"]["approved_commits"], [])

    def test_parse_reads_lists_and_strips_comments(self):
        meta, body = docs_tool.parse(page(covers="[a.py, b/]"))
        self.assertEqual(docs_tool.listy(meta["covers"]), ["a.py", "b/"])
        self.assertTrue(body.startswith("# T"))
        self.assertEqual(docs_tool.parse("# plain\n")[0], None)

    def test_clean_docs_pass_and_old_docs_are_counted_not_failed(self):
        self.put("docs/dev/A.md", page())
        self.put("docs/dev/old.md", "# Old\nno front matter\n")
        result = self.lint()
        self.assertTrue(result["ok"], result)
        self.assertEqual((result["checked"], result["unmigrated"]), (1, 1))

    def test_links_need_their_heading_and_stay_out_of_archive_and_ledger(self):
        self.put("docs/dev/archive/old.md", "# Old\n[gone](nowhere.md)\n")
        self.put("docs/artpipe/LICENSES.md", "# Ledger\n")
        self.put("docs/dev/a.md", page(body="# T\nRead when: x.\n## Two `words` here\n[ok](#two-words-here)\n"
                                            "[bad](#three)\n[old](archive/old.md)\n"))
        self.put("docs/artpipe/b.md", page("caller", body="# T\nRead when: x.\n[terms](LICENSES.md)\n"))
        self.assertEqual(self.lint()["problems"], [
            "docs/dev/a.md: no heading for link: #three (line 5)",
            "docs/dev/a.md: links to the archive: archive/old.md (line 6)",
            "docs/artpipe/b.md: sends callers to LICENSES.md; name ./art licenses or ./art models (line 3)"])

    def test_each_defect_is_reported(self):
        cases = {
            "does not match its tree": ("docs/dev/a.md", page(audience="caller")),
            "lacks verified": ("docs/dev/b.md", "---\naudience: dev\ncovers: []\n---\n# T\nRead when: x.\n"),
            "missing title": ("docs/dev/c.md", page(body="Read when: x.\n")),
            "Read when": ("docs/dev/d.md", page(body="# T\ntext\n")),
            "link target missing": ("docs/dev/e.md", page(body="# T\nRead when: x.\n[x](nope.md)\n")),
            "exceeds the 1500": ("docs/dev/f.md", page(body="# T\nRead when: x.\n" + "word " * 1501)),
            "exceeds the 800": ("docs/dev/README.md", page(body="# T\nRead when: x.\n" + "word " * 801)),
            "owner path": ("docs/artpipe/g.md", page("caller", body="# T\nRead when: x.\nSee /home/someone/x\n")),
            "gpu product": ("docs/artpipe/h.md", page("caller", body="# T\nRead when: x.\nRuns on an RTX card\n")),
            "ip address": ("docs/artpipe/i.md", page("caller", body="# T\nRead when: x.\nhost 192.168.1.20\n")),
            "evidence-style": ("docs/dev/j.md", page(body="# T\nRead when: x.\n| run | 2026-12-16 |\n")),
        }
        for expect, (rel, text) in cases.items():
            with self.subTest(expect):
                self.put(rel, text)
                found = self.lint()
                self.assertFalse(found["ok"])
                self.assertTrue(any(expect in p and rel in p for p in found["problems"]), found["problems"])
                (self.root / rel).unlink()

    def test_allowed_content_is_not_flagged(self):
        self.put("docs/artpipe/ok.md", page("caller", body=(
            "# T\nRead when: x.\nUse 127.0.0.1:8188 and [web](https://example.org/x).\n"
            "```\n[bad](missing.md)\n```\n<!-- todo: " + "word " * 2000 + " -->\n")))
        result = self.lint()
        self.assertTrue(result["ok"], result["problems"])

    def test_coverage_lists_modules_outside_map_covers(self):
        self.put("tools/artpipe/a.py", "")
        self.put("tools/artpipe/b_one.py", "")
        self.put("tools/dev/c.py", "")
        self.put("tools/dev/test_c.py", "")
        self.put("docs/dev/map/x.md", page(covers="[tools/artpipe/a.py, tools/artpipe/b_*.py]"))
        self.put("docs/dev/other.md", page(covers="[tools/dev/]"))
        found = docs_tool.coverage(self.root)
        self.assertEqual(found["uncovered_modules"], ["tools/dev/c.py"])
        self.assertEqual(found["modules"], 3)

    def test_unmentioned_commands_come_from_source_without_a_runtime(self):
        self.put("tools/artpipe/main.py", 'sub.add_parser("alpha")\nsub.add_parser("beta")\n')
        self.put("docs/artpipe/R.md", page("caller", body="# T\nRead when: x.\nRun `./art alpha`.\n"))
        self.assertEqual(docs_tool.coverage(self.root)["unmentioned_commands"], ["beta"])

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                       check=True, capture_output=True)

    def test_stale_queue_sorts_by_size_and_ignores_uncovered_changes(self):
        self.git("init", "-q")
        self.put("tools/artpipe/small.py", "a\n")
        self.put("tools/artpipe/big.py", "a\n")
        self.put("tools/artpipe/other.py", "a\n")
        self.git("add", "-A")
        self.git("commit", "-qm", "one")
        base = subprocess.run(["git", "-C", str(self.root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        self.put("docs/dev/s.md", page(covers="[tools/artpipe/small.py]", verified=base))
        self.put("docs/dev/b.md", page(covers="[tools/artpipe/big.py]", verified=base))
        self.put("docs/dev/g.md", page(covers="[tools/artpipe/sma*.py]", verified=base))
        self.put("docs/dev/o.md", page(covers="[tools/artpipe/small.py]", verified="unverified"))
        self.put("tools/artpipe/small.py", "a\nb\n")
        self.put("tools/artpipe/big.py", "a\n" + "x\n" * 9)
        self.put("tools/artpipe/other.py", "changed\n")
        self.git("add", "-A")
        self.git("commit", "-qm", "two")
        found = docs_tool.stale(self.root)
        self.assertEqual([row["doc"] for row in found["stale"]], ["docs/dev/b.md", "docs/dev/g.md", "docs/dev/s.md"])
        self.assertEqual(found["stale"][0]["files"], ["tools/artpipe/big.py"])
        self.assertEqual(found["no_verified_commit"], ["docs/dev/o.md"])

    def test_history_phrases_are_warnings_not_problems(self):
        rules = " ".join(sentence for _, sentence in docs_tool.HARD_RULES)
        self.put("AGENTS.md", f"# A\nThe lock is no longer optional. {rules}\n")
        self.put("docs/dev/h.md", page(body=(
            "# T\nRead when: x.\nThe queue now holds jobs. It was formerly a list.\n"
            "This line is not frozen anymore. <!-- history-ok -->\n"
            "Run `now` or `used to` as code. The flag is used to pick a model.\n"
            "```\npreviously\n```\nIt used to fail.\n")))
        self.put("docs/artpipe/h.md", page("caller", body="# T\nRead when: x.\nAs of v2 the step is new: faster.\n"))
        found = self.lint()
        self.assertTrue(found["ok"], found["problems"])
        hits = sorted(found["warnings"])
        self.assertEqual(hits, ["AGENTS.md:2: no longer", "docs/artpipe/h.md:8: as of", "docs/artpipe/h.md:8: new:",
                                "docs/dev/h.md:14: used to", "docs/dev/h.md:8: formerly", "docs/dev/h.md:8: now"])
        report = docs_tool.history_report(found["warnings"])
        self.assertIn("## docs/dev/h.md\n\n- line 8: now\n- line 8: formerly\n- line 14: used to", report)

    def run_report(self, path, cwd=None):
        """The docs command as `--history-report`; docs_tool.STDOUT ("-") stands for no PATH at all."""
        return docs_tool.command(SimpleNamespace(lint=False, coverage=False, stale=False, history_report=path),
                                 self.root, cwd=cwd or self.root)

    def test_style_lint_finds_dates_work_names_and_blind_references(self):
        self.put("tools/artpipe/capabilities/finder/README.md", (
            "# Find objects\n"
            "On 2026-12-30, `team/x11-finder` passed Round 4b.\n"
            "See above for the shipset. Use the usual fallback.\n"
            "A canary is a small job that checks an install. Run the canary.\n"
            "Choose round 2 in the saved layer report.\n"
            "Read [the report](https://example.test/2026-12-30).\n"
            "On 30 December 2026, branch `trial/topic` passed round 2 of the audit.\n"
        ))
        found = self.lint()
        rel = "tools/artpipe/capabilities/finder/README.md"
        expected = [(2, "2026-12-30"), (2, "team/x11-finder"), (2, "Round 4b"),
                    (7, "30 December 2026"), (7, "branch `trial/topic`"), (7, "round 2 of the audit")]
        self.assertEqual(found["warnings"], [f"{rel}:{line}: {hit}" for line, hit in expected])
        self.assertEqual(found["blind_references"], [f"{rel}:3: {hit}" for hit in
                         ("see above", "the usual fallback", "unexplained shipset")])

    def test_style_lint_leaves_legal_text_comments_and_quoted_output_alone(self):
        quoted = (
            "~~~text\nPreviously run on 2026-12-30. See above.\n~~~\n"
            "> <!-- output -->\n> Previous run on Dec 30, 2026. See above for the shipset.\n"
            "<!--\nNow on `team/x11-finder`. Use the usual way.\n-->\n"
            "A peel pass means removing the visible foreground from the source.\n"
            "Use [`./art describe finder`](#finder) for inputs. Select round 2 for a preview.\n"
        )
        self.put("README.md", quoted)
        self.put("docs/artpipe/LICENSES.md", "The shipset used to be licensed as of 2026-12-30.\n")
        self.put("THIRD_PARTY_NOTICES.md", "See above for the shipset terms dated 2026-12-30.\n")
        found = self.lint()
        self.assertEqual(found["warnings"], [])
        self.assertEqual(found["blind_references"], [])

    def written(self):
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                      if p.is_file() and ".git" not in p.relative_to(self.root).parts)

    def test_history_report_returns_markdown_in_the_json_when_path_is_omitted(self):
        self.put("docs/dev/h.md", page(body="# T\nRead when: x.\nThe queue now holds jobs.\n"))
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            found = self.run_report(docs_tool.STDOUT)
        self.assertTrue(found["ok"], found)
        self.assertEqual(shown.getvalue(), "")  # stdout stays one JSON object, printed by dev_main.cli
        self.assertEqual(found["history_report"]["hits"], 1)
        text = found["history_report"]["markdown"]
        self.assertTrue(text.startswith("# History phrase hits"), text)
        self.assertIn("## docs/dev/h.md\n\n- line 8: now", text)
        self.assertEqual(self.written(), ["docs/dev/h.md"])

    def test_history_report_refuses_a_page_or_a_tracked_file(self):
        self.git("init", "-q")
        self.put("docs/dev/keep.md", page(body="# T\nRead when: x.\n"))
        self.put("AGENTS.md", "# A\n")
        self.git("add", "-A")
        self.git("commit", "-qm", "one")
        self.put("docs/dev/scratch.md", "untracked\n")
        kept = (self.root / "docs/dev/keep.md").read_text(encoding="utf-8")
        agents = (self.root / "AGENTS.md").read_text(encoding="utf-8")
        for rel in ("docs/dev/keep.md", "AGENTS.md", "docs/dev/scratch.md", "docs/dev/new/deep.md"):
            with self.subTest(rel):
                found = self.run_report(rel)
                self.assertFalse(found["ok"], found)
                self.assertIn(f"refusing to write the history report to {rel}", found["error"])
                self.assertFalse(found["history_report"]["written"])
        self.assertEqual(self.written(), ["AGENTS.md", "docs/dev/keep.md", "docs/dev/scratch.md"])
        self.assertEqual((self.root / "docs/dev/keep.md").read_text(encoding="utf-8"), kept)
        self.assertEqual((self.root / "AGENTS.md").read_text(encoding="utf-8"), agents)

    def test_history_report_reads_a_relative_path_from_the_callers_directory(self):
        self.put("docs/dev/h.md", page(body="# T\nRead when: x.\nThe queue now holds jobs.\n"))
        (self.root / "eval").mkdir()
        found = self.run_report("hits.md", cwd=self.root / "eval")
        self.assertTrue(found["ok"], found)
        self.assertTrue((self.root / "eval/hits.md").is_file())
        self.assertFalse((self.root / "hits.md").exists())
        refused = self.run_report("h.md", cwd=self.root / "docs/dev")  # relative to a docs folder: still a page
        self.assertFalse(refused["ok"], refused)
        self.assertIn("refusing to write the history report to docs/dev/h.md", refused["error"])

    def test_history_report_writes_a_new_file_outside_docs(self):
        self.put("docs/dev/h.md", page(body="# T\nRead when: x.\nThe queue now holds jobs.\n"))
        found = self.run_report("reports/history.md")
        self.assertTrue(found["ok"], found)
        self.assertEqual(found["history_report"], {"path": str(self.root / "reports/history.md"), "hits": 1})
        self.assertIn("## docs/dev/h.md\n\n- line 8: now", (self.root / "reports/history.md").read_text(encoding="utf-8"))
        self.assertTrue(self.run_report("reports/history.md")["ok"])  # untracked and not a page: overwriting is fine
        self.assertEqual(self.written(), ["docs/dev/h.md", "reports/history.md"])

    def test_parser_reuses_the_loaded_cli_from_this_checkout(self):
        import main

        with mock.patch.object(docs_tool.subprocess, "run", side_effect=AssertionError("unexpected parser process")):
            result = docs_tool.art_parser(ROOT)
        self.assertEqual(result["description"], main.build_parser().description)
        self.assertIn("--core", result["subs"]["check"]["flags"])

    def test_this_repository_lints_clean_and_fast(self):
        # CPU seconds of this process and the children lint waits for: wall time grows with other load.
        def cpu():
            t = os.times()
            return t.user + t.system + t.children_user + t.children_system

        started = cpu()
        found = docs_tool.lint(ROOT)
        self.assertEqual(found["problems"], [])
        self.assertLess(cpu() - started, 2)


if __name__ == "__main__":
    unittest.main()
