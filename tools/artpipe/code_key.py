"""Hash the source files behind a cached stage, so that no version number needs counting by hand."""
import ast
from functools import lru_cache
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _module(parts):
    """The own files that importing a dotted name reads."""
    files = [ROOT.joinpath(*parts[:n], "__init__.py") for n in range(1, len(parts) + 1)]
    if parts:
        files.append(ROOT.joinpath(*parts).with_suffix(".py"))
    return {path for path in files if path.is_file()}


@lru_cache(None)
def _uses(path):
    """Own files named by one source file: imports at its head, then imports inside functions and Blender scripts."""
    head, late = set(), set()

    def visit(node, inside):
        for child in ast.iter_child_nodes(node):
            found = late if inside else head
            if isinstance(child, ast.Import):
                for alias in child.names:
                    found.update(_module(alias.name.split(".")))
            elif isinstance(child, ast.ImportFrom):
                base = list(path.relative_to(ROOT).parent.parts) if child.level else []
                base = base[:len(base) - max(0, child.level - 1)] + (child.module.split(".") if child.module else [])
                for alias in child.names:
                    found.update(_module([*base, alias.name]) | _module(base))
            elif isinstance(child, ast.Constant) and isinstance(child.value, str) and child.value.endswith(".py"):
                if "\n" not in child.value and (ROOT / child.value).is_file():
                    late.add(ROOT / child.value)
            visit(child, inside or isinstance(child, (ast.FunctionDef, ast.Lambda)))

    visit(ast.parse(path.read_text()), False)
    return head, late


def sources(*files):
    """The given files and the own files they reach.

    Imports at the head of a file always count. Imports inside a function and Blender scripts count for the given files
    and for their own package. Shared tools import half of Artpipe that way for work this stage never asks for.
    """
    files = [Path(file).resolve() for file in files]
    packages = {file.parent for file in files if file.parent != ROOT}
    seen, todo = set(), list(files)
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        head, late = _uses(path)
        todo += head
        if path in files or packages & set(path.parents):
            todo += late
    return sorted(seen)


@lru_cache(None)
def code_key(*files):
    digest = hashlib.sha256()
    for path in sources(*files):
        digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()
