"""Names a function may read before it has assigned them.

Every branch of every function is walked on the syntax tree, nothing is run. A place it names can still be safe, because it
does not see that two conditions belong together. So the places read by hand are kept in assigned_reviewed.txt beside this
file, and `./art check` names every other one.

    python tools/dev/assigned.py [ROOT]     prints each place as `file function() name  line`
"""

import ast
import gc
from pathlib import Path
import sys

FN = (ast.FunctionDef, ast.AsyncFunctionDef)
DEAD = None  # the state of a point that cannot be reached; elsewhere it is the set of names surely assigned


def kids(node):
    """The child nodes that can hold names, kept on the node because each is visited several times."""
    if "kids" not in node.__dict__:
        found = []
        for value in [v for k, v in node.__dict__.items() if type(v) is list or isinstance(v, ast.AST)]:
            found += [
                v
                for v in (value if type(value) is list else [value])
                if isinstance(v, ast.AST) and not isinstance(v, (ast.Constant, ast.expr_context, ast.operator, ast.cmpop))
            ]
        node.kids = found
    return node.kids


def walk(node):
    todo = [node]
    while todo:
        node = todo.pop()
        yield node
        todo += kids(node)


def join(*states):
    live = [s for s in states if s is not DEAD]
    if not live:
        return DEAD
    out = live[0]
    for s in live[1:]:
        out = out & s
    return out


def targets(t):
    return {n.id for n in walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}


NORETURN = {"exit", "_exit"}


class Flow:
    """Walks one function. hits: {name: first line that may read it too early}."""

    def __init__(self, fn):
        self.fn, self.hits = fn, {}
        a = fn.args
        self.params = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs} | {x.arg for x in (a.vararg, a.kwarg) if x}
        self.locals = unsure(fn, self.params)
        self.loops = []
        self.trys = []

    def use(self, name, st, line):
        if st is not DEAD and name in self.locals and name not in st:
            self.hits.setdefault(name, line)

    # expressions: returns (state if true, state if false)
    def cond(self, e, st):
        if st is DEAD:
            return DEAD, DEAD
        if isinstance(e, ast.BoolOp):
            if isinstance(e.op, ast.And):
                t, fs = st, []
                for v in e.values:
                    t, f = self.cond(v, t)
                    fs.append(f)
                return t, join(*fs)
            f, ts = st, []
            for v in e.values:
                t, f = self.cond(v, f)
                ts.append(t)
            return join(*ts), f
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            t, f = self.cond(e.operand, st)
            return f, t
        if isinstance(e, ast.Constant):
            return (st, DEAD) if e.value else (DEAD, st)
        s = self.ex(e, st)
        return s, s

    def ex(self, e, st):
        if e is None or st is DEAD:
            return st
        if isinstance(e, ast.Name):
            if isinstance(e.ctx, ast.Load):
                self.use(e.id, st, e.lineno)
                return st
            if isinstance(e.ctx, ast.Store):
                return st | {e.id}
            self.use(e.id, st, e.lineno)
            return st - {e.id}
        if isinstance(e, ast.NamedExpr):
            return self.ex(e.value, st) | {e.target.id}
        if isinstance(e, ast.BoolOp):
            return join(*self.cond(e, st))
        if isinstance(e, ast.IfExp):
            t, f = self.cond(e.test, st)
            return join(self.ex(e.body, t), self.ex(e.orelse, f))
        if isinstance(e, ast.Lambda):
            for d in e.args.defaults + [k for k in e.args.kw_defaults if k]:
                st = self.ex(d, st)
            return st
        if isinstance(e, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            inner = self.ex(e.generators[0].iter, st)
            first = inner
            for i, g in enumerate(e.generators):
                if i:
                    inner = self.ex(g.iter, inner)
                inner = inner | targets(g.target)
                for c in g.ifs:
                    inner, _ = self.cond(c, inner)
            for p in [e.key, e.value] if isinstance(e, ast.DictComp) else [e.elt]:
                self.ex(p, inner)
            return first
        for c in kids(e):
            if isinstance(c, (ast.expr, ast.keyword, ast.FormattedValue, ast.Slice)):
                st = self.ex(c, st)
        return st

    def block(self, body, st):
        for s in body:
            if st is DEAD:
                return DEAD
            for t in self.trys:
                t.append(st)  # an exception may start before this statement
            st = self.stmt(s, st)
        return st

    def stmt(self, s, st):
        if isinstance(s, FN):
            for d in s.decorator_list + s.args.defaults + [k for k in s.args.kw_defaults if k]:
                st = self.ex(d, st)
            return st | {s.name}
        if isinstance(s, ast.ClassDef):
            return st | {s.name}
        if isinstance(s, (ast.Import, ast.ImportFrom)):
            return st | {(x.asname or x.name.split(".")[0]) for x in s.names}
        if isinstance(s, ast.If):
            t, f = self.cond(s.test, st)
            return join(self.block(s.body, t), self.block(s.orelse, f))
        if isinstance(s, (ast.For, ast.AsyncFor)):
            st = self.ex(s.iter, st)
            brk = []
            self.loops.append(brk)
            for t in self.trys:
                t.append(st)
            self.block(s.body, self.ex(s.target, st))
            self.loops.pop()
            return join(self.block(s.orelse, st), *brk)
        if isinstance(s, ast.While):
            t, f = self.cond(s.test, st)
            brk = []
            self.loops.append(brk)
            self.block(s.body, t)
            self.loops.pop()
            return join(self.block(s.orelse, f), *brk)
        if isinstance(s, (ast.Try, ast.TryStar)):
            seen = [st]
            self.trys.append(seen)
            after = self.block(s.body, st)
            self.trys.pop()
            start = join(*seen)
            ends = []
            caught = []
            self.trys.append(caught)
            for h in s.handlers:
                b = start if start is DEAD else self.ex(h.type, start)
                if h.name and b is not DEAD:
                    b = b | {h.name}
                r = self.block(h.body, b)
                ends.append(r - {h.name} if h.name and r is not DEAD else r)
            normal = self.block(s.orelse, after)
            self.trys.pop()
            out = join(normal, *ends)
            if s.finalbody:
                self.block(s.finalbody, join(start, out, *caught))
                return self.block(s.finalbody, out)
            return out
        if isinstance(s, (ast.With, ast.AsyncWith)):
            swallow = False
            for i in s.items:
                st = self.ex(i.context_expr, st)
                if i.optional_vars:
                    st = self.ex(i.optional_vars, st)
                swallow |= "suppress" in ast.dump(i.context_expr)
            r = self.block(s.body, st)
            return join(r, st) if swallow else r
        if isinstance(s, ast.Return):
            self.ex(s.value, st)
            return DEAD
        if isinstance(s, ast.Raise):
            self.ex(s.exc, self.ex(s.cause, st))
            return DEAD
        if isinstance(s, ast.Break):
            self.loops[-1].append(st)
            return DEAD
        if isinstance(s, ast.Continue):
            return DEAD
        if isinstance(s, ast.Assign):
            st = self.ex(s.value, st)
            for t in s.targets:
                st = self.ex(t, st)
            return st
        if isinstance(s, ast.AugAssign):
            if isinstance(s.target, ast.Name):
                self.use(s.target.id, st, s.lineno)
            st = self.ex(s.value, st)
            return self.ex(s.target, st)
        if isinstance(s, ast.AnnAssign):
            st = self.ex(s.value, st)
            return self.ex(s.target, st) if s.value else st
        if isinstance(s, ast.Match):
            st = self.ex(s.subject, st)
            outs = []
            wild = False
            for c in s.cases:
                b = st | {n.name for n in walk(c.pattern) if isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name}
                if c.guard:
                    b = self.ex(c.guard, b)
                elif isinstance(c.pattern, ast.MatchAs) and c.pattern.pattern is None:
                    wild = True
                outs.append(self.block(c.body, b))
            return join(*outs, *([] if wild else [st]))
        if isinstance(s, ast.Expr):
            st = self.ex(s.value, st)
            v = s.value
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr in NORETURN:
                return DEAD
            return st
        for c in kids(s):
            if isinstance(c, ast.expr):
                st = self.ex(c, st)
        return st


COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def unsure(fn, params):
    """The locals that a plain look at positions cannot clear: a read is safe behind an assignment in the same or an outer block."""
    stored, outer, deleted, reads, spans = set(), set(), set(), {}, {}

    def span(names, start, block):
        for name in names:
            spans.setdefault(name, []).append((start, (block[-1].end_lineno, block[-1].end_col_offset)))

    def end(node):
        return node.end_lineno, node.end_col_offset

    def visit(node, inside=False):
        """inside: within a comprehension, whose own names are no locals of the function"""
        for block in (
            (node.body, node.orelse, node.finalbody)
            if isinstance(node, ast.Try)
            else [b for b in (getattr(node, "body", None), getattr(node, "orelse", None)) if type(b) is list]
        ):
            for s in block:
                if isinstance(s, ast.Assign):
                    span({n for t in s.targets for n in targets(t)}, end(s), block)
                elif isinstance(s, ast.AnnAssign) and s.value:
                    span(targets(s.target), end(s), block)
                elif isinstance(s, (ast.Import, ast.ImportFrom)):
                    span({(x.asname or x.name.split(".")[0]) for x in s.names}, end(s), block)
                elif isinstance(s, FN + (ast.ClassDef,)):
                    span({s.name}, end(s), block)
        if isinstance(node, (ast.For, ast.AsyncFor)):
            span(targets(node.target), end(node.target), node.body)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars:
                    span(targets(item.optional_vars), end(item.optional_vars), node.body)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            stored.add(node.name)
            span({node.name}, (node.lineno, node.col_offset), node.body)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            reads.setdefault(node.target.id, []).append((node.lineno, node.col_offset))
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            stored.add(node.name)
        for child in kids(node):
            if isinstance(child, ast.Name):
                if isinstance(child.ctx, ast.Load):
                    reads.setdefault(child.id, []).append((child.lineno, child.col_offset))
                else:
                    if not inside:
                        stored.add(child.id)
                    if isinstance(child.ctx, ast.Del):
                        deleted.add(child.id)
            elif isinstance(child, FN + (ast.Lambda,)):  # only its defaults are read here
                if isinstance(child, FN):
                    stored.add(child.name)
                for part in [*getattr(child, "decorator_list", ()), *child.args.defaults, *child.args.kw_defaults]:
                    if part:
                        visit(ast.Expr(part), inside)
            elif isinstance(child, ast.ClassDef):
                stored.add(child.name)
            elif isinstance(child, (ast.Import, ast.ImportFrom)):
                stored.update((x.asname or x.name.split(".")[0]) for x in child.names)
            elif isinstance(child, (ast.Global, ast.Nonlocal)):
                outer.update(child.names)
            elif isinstance(child, ast.NamedExpr):
                stored.add(child.target.id)
                visit(ast.Expr(child.value), inside)
            else:
                visit(child, inside or isinstance(child, COMPREHENSIONS))

    visit(fn)
    return {
        name
        for name in (stored | params) - outer
        if name in reads
        and (
            name in deleted
            or name not in params
            and any(not any(a <= at < b for a, b in spans.get(name, ())) for at in reads[name])
        )
    }


def places(root):
    """{(file, function, name): line} for tools/artpipe and art.py."""
    root, found, collecting = Path(root), {}, gc.isenabled()
    gc.disable()  # looking for garbage among the many tree nodes takes a third of the time
    try:
        return _places(root, found)
    finally:
        if collecting:
            gc.enable()


def _places(root, found):
    for path in [*sorted((root / "tools/artpipe").rglob("*.py")), root / "art.py"]:
        for fn in walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(fn, FN):
                flow = Flow(fn)
                if flow.locals:
                    flow.block(fn.body, frozenset(flow.params))
                    for name, line in flow.hits.items():
                        found.setdefault((path.relative_to(root).as_posix(), fn.name, name), line)
    return found


def problems(root, reviewed=Path(__file__).with_name("assigned_reviewed.txt")):
    """What `./art check` reports: places nobody has read, and places on the list that are gone."""
    known = {line for line in reviewed.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")}
    found = {f"{path} {function}() {name}": line for (path, function, name), line in places(root).items()}
    return [f"{place} may have no value yet at line {line}" for place, line in sorted(found.items()) if place not in known] + [
        f"{place} is gone, take it out of {reviewed.name}" for place in sorted(known - found.keys())]


if __name__ == "__main__":
    for (path, function, name), line in sorted(places(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parents[2]).items()):
        print(f"{path} {function}() {name}  {line}")
