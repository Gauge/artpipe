"""Review every removal in tools/artpipe. The inventory is a multiset, not a filename exemption."""
import ast
from collections import Counter
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2] / "tools/artpipe"
INVENTORY = Path(__file__).with_name("file_deletions.txt")
PRIMITIVES = {"unlink", "rmdir", "removedirs", "rmtree", "remove_tree", "send2trash", "DeleteFile"}
COMMAND = re.compile(r"(?:^|[;&|\s])(?:[\w/.-]*/)?(?:rm|rmdir|unlink|remove-item|erase|del|rd|trash|shred)\s+"
                     r"|\bfind\s+[^;&|\n]*?-delete\b|\brsync\s+[^;&|\n]*?--delete\b", re.I)
SCRIPT_DELETE = re.compile(r"\b(?:rm|unlink|rmdir)(?:Sync)?\s*\(|\]::Delete\s*\(", re.I)


def calls(text, filename):
    if not filename.lower().endswith((".py", ".pyw")):
        for line in text.splitlines():
            if line.lstrip().startswith(("#", "//")):
                continue
            for _ in range(len(COMMAND.findall(line)) + len(SCRIPT_DELETE.findall(line))):
                yield f"{filename}  <script>  {line.strip()}"
        return
    if not re.search(r"unlink|rmdir|remove|rmtree|send2trash|DeleteFile|subprocess|system|popen|execv|spawn", text, re.I):
        return
    tree = ast.parse(text, filename)
    aliases = {}
    commands = {}

    def name(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return name(node.value) + "." + node.attr
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            if isinstance(node.args[1], ast.Constant):
                return name(node.args[0]) + "." + str(node.args[1].value)
        return ""

    def removes(value):
        return value.split(".")[-1] in PRIMITIVES or value in ("os.remove", "posix.remove", "nt.remove")

    def bind(target, value):
        if isinstance(target, (ast.List, ast.Tuple)) and isinstance(value, (ast.List, ast.Tuple)):
            for part, item in zip(target.elts, value.elts):
                bind(part, item)
        if isinstance(target, ast.Name):
            operation = name(value)
            literal = commands.get(value.id) if isinstance(value, ast.Name) else value
            if removes(operation) or operation.partition(".")[0] in {"os", "posix", "nt", "subprocess", "shutil"}:
                aliases[target.id] = operation
            if isinstance(literal, (ast.List, ast.Tuple, ast.Constant, ast.JoinedStr)):
                commands[target.id] = literal

    def walk(node, scope):
        nonlocal aliases, commands
        outer = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = (*scope, node.name)
            outer = aliases, commands
            aliases, commands = aliases.copy(), commands.copy()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for entry in node.names:
                path = f"{node.module}.{entry.name}" if isinstance(node, ast.ImportFrom) else entry.name
                aliases[entry.asname or entry.name] = path
        if isinstance(node, ast.Assign):
            for target in node.targets:
                bind(target, node.value)
        if isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            bind(node.target, node.value)
        if isinstance(node, ast.Call):
            operation = name(node.func)
            if node.args and (operation == "functools.partial" or operation.endswith((".callback", ".register", ".addCleanup"))):
                operation = name(node.args[0])
            count = int(removes(operation))
            if operation.startswith(("subprocess.", "os.system", "os.popen", "os.exec", "os.spawn")):
                arg = next(iter(node.args), next((k.value for k in node.keywords if k.arg == "args"), None))
                if isinstance(arg, ast.Name):
                    arg = commands.get(arg.id)
                if arg is not None:
                    literals = [p.value for p in ast.walk(arg) if isinstance(p, ast.Constant) and isinstance(p.value, str)]
                    count += len(COMMAND.findall(" ".join(literals) + " "))
            for _ in range(count):
                yield f"{filename}  {'.'.join(scope) or '<module>'}  {ast.unparse(node)}"
        for child in ast.iter_child_nodes(node):
            yield from walk(child, scope)
        if outer is not None:
            aliases, commands = outer
    yield from walk(tree, ())


def inventory():
    for path in sorted(ROOT.rglob("*")):
        if path.suffix.lower() in {".py", ".pyw", ".sh", ".bash", ".ps1", ".bat", ".cmd", ".js", ".mjs", ".cjs", ".ts"}:
            yield from calls(path.read_text(encoding="utf-8"), path.relative_to(ROOT).as_posix())


class FileDeletions(unittest.TestCase):
    def test_no_unreviewed_or_duplicate_removals(self):
        expected = Counter(line for line in INVENTORY.read_text(encoding="utf-8").splitlines()
                           if line and not line.startswith("#"))
        actual = Counter(inventory())
        self.assertFalse(actual - expected, f"Review the owner and containment of new removals: {actual - expected}")
        self.assertFalse(expected - actual, f"Remove stale approvals: {expected - actual}")

    def test_aliases_recursive_removal_and_identical_siblings_count(self):
        cases = ["import os as o; o.remove(p)", "from os import unlink as erase; erase(p)",
                 "import shutil as sh; sh.rmtree(p)", "from shutil import rmtree as clean; clean(p)",
                 "os.removedirs(p)", "Path(p).rmdir()", "p.unlink(missing_ok=True)",
                 "drop = os.remove; drop(p)", "getattr(os, 'remove')(p)",
                 "undo.callback(p.unlink)", "from shutil import rmtree as clear; stack.callback(clear, p)",
                 "import os; disk = os; disk.remove(p)", "from os import remove as destroy; destroy(p)",
                 "from pathlib import Path; erase = Path.unlink; erase(p)", "drop = p.unlink; drop()",
                 "from subprocess import run as call; command = ['rm', '-rf', p]; call(command)",
                 "subprocess.run(['rm', '-rf', p])", "os.system('find . -delete')"]
        for source in cases:
            with self.subTest(source=source):
                one = Counter(calls(source, "x.py"))
                self.assertEqual(one.total(), 1)
                self.assertEqual(Counter(calls(source + "\n" + source, "x.py")) - one, one)
        self.assertEqual(len(list(calls("Remove-Item -LiteralPath $work", "x.ps1"))), 1)
        self.assertEqual(len(list(calls("fs.rmSync(path, {recursive: true})", "x.js"))), 1)

    def test_typed_unpacking_shell_and_scoped_aliases(self):
        for source in ("import os; drop: object = os.remove; drop(p)",
                       "import os; drop, other = os.remove, None; drop(p)",
                       "import subprocess; launch = subprocess.run; launch(['rm', p])",
                       "import os as disk\ndef local():\n    import sys as disk\ndisk.remove(p)"):
            with self.subTest(source=source):
                self.assertEqual(Counter(calls(source, "x.py")).total(), 1)

    def test_every_shell_occurrence_counts(self):
        for source, suffix in (("os.system('rm a; rm a')", "py"),
                               ("subprocess.run(['sh', '-c', 'rm a; rm a'])", "py"),
                               ("rm a; rm a", "sh"), ("find a -delete; find a -delete", "sh"),
                               ("fs.rmSync(p); fs.rmSync(p)", "js")):
            with self.subTest(source=source):
                self.assertEqual(Counter(calls(source, "x." + suffix)).total(), 2)
