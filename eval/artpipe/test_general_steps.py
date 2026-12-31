"""The steps after the list of a character decide by what they measure, never by the name of a garment or of an example.

python eval/artpipe/test_general_steps.py [CHECKOUT] prints every place that branches on such a name."""
import ast
import hashlib
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
# Everything that works on a figure once its list stands. New files that fit a pattern are read by themselves.
STEPS = ("six_*.py", "item_*.py", "band_*.py", "garment_*.py", "peel*.py", "beard_*.py", "crown.py", "lens.py", "dress_weights.py", "surface*.py",
         *(f"capabilities/{k}/**/*.py" for k in ("undress", "greybody", "basemesh", "charrig", "charbase", "charpaint", "openends", "objectviews", "refsheet",
                                               "dresslook", "objectfit", "dress_stack", "driver", "garmentextract")))
NAMES = re.compile(r"""(?<![a-z])(aprons?|tunics?|coats?|robes?|skirts?|shirts?|blouses?|trousers?|pants|breeches|leggings|jeans|boots?|shoes?|slippers?|sandals?|socks?|stockings?
    |gloves?|gauntlets?|belts?|capes?|cloaks?|ponchos?|mantles?|hoods?|scarf|scarves|hats?|helmets?|jackets?|cardigans?|sweaters?|vests?|waistcoats?|dress|dresses|gowns?|corsets?
    |collars?|lapels?|cuffs?|sleeves?|bracers?|pauldrons?|pouch|pouches|chokers?|yokes?)(?![a-z])""", re.I | re.X)
# Names of the figures the steps were tried on, as the start of their sha256, so that the names themselves stand nowhere.
EXAMPLES = {"b84a0623d2249a5d", "be839e7071167274", "10b848355141348d"}
# No other place is allowed. The reading step (wardrobe) is not among STEPS, and words of a material are not among NAMES: both may decide by words.
# Places that still stand, by file. Both lists became empty in round 279 and stay empty.
# NAMED reads a name or an id. GIVEN asks for a kind that an earlier step gave, but the kind is only another word for a garment
# (mantle, boots, cuff). A kind that says how a thing sits or behaves (band, wrap, plate, hangs free, encloses a foot) is no place at all.
NAMED = {}
GIVEN = {}
KIND = re.compile(r"kind|mode|\bform\b|role")
SEARCH = {"search", "match", "fullmatch", "findall", "finditer", "split", "sub", "startswith", "endswith", "compile"}


def words(node):
    """the names of things in the texts of a node. A name with an underscore is a field, a long text is told to a model."""
    out = set()
    fields = {id(k) for n in ast.walk(node) for k in ([n.slice] if isinstance(n, ast.Subscript) else n.args[:1] if isinstance(n, ast.Call) and getattr(n.func, "attr", "") in ("get", "pop") else ())}
    for c in ast.walk(node):
        if id(c) in fields:                                          # row["belt"] reads a field, it asks for no name
            continue
        if isinstance(c, ast.Constant) and isinstance(c.value, str) and len(c.value) < 400 and not re.fullmatch(r"\w*_\w*", c.value) and " " not in c.value.strip():
            out |= {m.lower() for m in NAMES.findall(re.sub(r"\\[bsw]", " ", c.value))}
    return out


def branches(text):
    """[(line, names, asks for a given kind)]: comparisons, searches and tables whose outcome depends on the name of a thing"""
    tree, tables, out = ast.parse(text), {}, {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.value, (ast.Tuple, ast.List, ast.Set, ast.Dict, ast.Constant, ast.Call)):
            keys = ast.Tuple(elts=[k for k in n.value.keys if k], ctx=ast.Load()) if isinstance(n.value, ast.Dict) else n.value
            if found := words(keys):
                tables |= {t.id: found for t in n.targets if isinstance(t, ast.Name)}

    def named(node):
        return words(node).union(*(tables.get(x.id, ()) for x in ast.walk(node) if isinstance(x, ast.Name)))
    for n in ast.walk(tree):
        found = set()
        if isinstance(n, ast.Compare):
            found = named(n)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            if n.func.attr in SEARCH and n.func.attr != "compile":
                found = named(n.func.value).union(*map(named, n.args))
            elif n.func.attr == "get" and isinstance(n.func.value, (ast.Name, ast.Dict)):
                found = named(n.func.value)
        elif isinstance(n, ast.Subscript) and isinstance(n.value, (ast.Name, ast.Dict)):
            found = named(n.value)
        elif isinstance(n, ast.match_case):
            found = words(n.pattern)
        if found:
            line = getattr(n, "lineno", None) or n.pattern.lineno
            old = out.setdefault(line, [set(), True])
            old[0].update(found)
            old[1] &= isinstance(n, ast.match_case) or bool(KIND.search(ast.unparse(n)))
    return sorted((line, sorted(found), kind) for line, (found, kind) in out.items())


def examples(text):
    return sorted({w for w in re.findall(r"[a-z]{4,}", text.lower()) if hashlib.sha256(w.encode()).hexdigest()[:16] in EXAMPLES})


def files(root):
    base = Path(root) / "tools/artpipe"
    return sorted({p for pattern in STEPS for p in base.glob(pattern)}), base


def places(root):
    """{file: [(line, names, asks for a given kind)]}"""
    found, base = files(root)
    out = {}
    for p in found:
        text = p.read_text(encoding="utf-8")
        if rows := branches(text):
            out[p.relative_to(base).as_posix()] = rows
    return out


def count(rows, kind):
    return {name: n for name, found in rows.items() if (n := sum(k == kind for *_, k in found))}


class General(unittest.TestCase):
    def test_no_step_after_the_list_branches_on_the_name_of_a_thing(self):
        now, wrong = places(ROOT), []
        for kind, allowed in ((False, NAMED), (True, GIVEN)):
            for name, n in count(now, kind).items():
                if n > allowed.get(name, 0):
                    wrong.append(f"{name}: {n} places, {allowed.get(name, 0)} allowed in {'GIVEN' if kind else 'NAMED'}: " + "; ".join(f"line {l} {', '.join(w)}" for l, w, k in now[name] if k == kind))
        self.assertFalse(wrong, "\nA step asks for the name of a garment. Decide by something it measures instead (open at the back, hangs free, stiff, goes round a limb, one of a pair),"
                                " or let the list say that property.\nAll places: python eval/artpipe/test_general_steps.py\n" + "\n".join(wrong))

    def test_the_lists_of_open_places_only_shrink(self):
        now = places(ROOT)
        for kind, allowed in ((False, NAMED), (True, GIVEN)):
            have = count(now, kind)
            less = {n: have.get(n, 0) for n, k in allowed.items() if have.get(n, 0) < k}
            self.assertFalse(less, f"Fewer places than {'GIVEN' if kind else 'NAMED'} says. Write the new numbers there and take out files with 0: {less}")

    def test_no_step_knows_an_example(self):
        found, base = files(ROOT)
        named = {p.relative_to(base).as_posix(): e for p in found if (e := examples(p.read_text(encoding="utf-8")))}
        self.assertFalse(named, f"These files name a figure the steps were tried on. Take the name and what depends on it out: {named}")

    def test_what_counts_as_a_branch(self):
        for text in ('if x == "apron": pass', 'a = "boots" in kinds', 'import re\nre.search(r"\\b(coat|robe)s?\\b", x)', 'P = ("cuffs", "hat")\nif x in P: pass',
                     'T = {"skirt": 3}\nT[x]', 'T = {"skirt": 3}\nT.get(x, 1)', 'import re\nR = re.compile("shoe|boot")\nR.search(x)', 'x.startswith("belt")',
                     'match x:\n    case "hood": pass'):
            self.assertTrue(branches(text), text)
        for text in ('say("The apron hangs free.")', 'if "belt_from" in row: pass', 'if row["belt"] > 3 or row.get("belt"): pass', 'x = {"id": "apron"}', 'if x == "hangs": pass', 'if x == "address": pass', 'boots = 3\nif boots > 2: pass'):
            self.assertFalse(branches(text), text)

    def test_a_given_kind_is_told_from_a_name(self):
        self.assertEqual([k for *_, k in branches('if row["kind"] == "boots": pass\nif "boot" in row["id"]: pass')], [True, False])

    def test_a_new_file_of_a_step_is_read(self):
        with tempfile.TemporaryDirectory() as d:
            new = Path(d) / "tools/artpipe/capabilities/objectfit/deep/new.py"
            new.parent.mkdir(parents=True)
            new.write_text('if name == "tunic":\n    pass\n', encoding="utf-8")
            self.assertEqual(places(d), {"capabilities/objectfit/deep/new.py": [(1, ["tunic"], False)]})


if __name__ == "__main__":
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir() or len(sys.argv) == 1:
        rows = places(sys.argv[1] if len(sys.argv) > 1 else ROOT)
        for name, found in sorted(rows.items(), key=lambda r: -len(r[1])):
            for kind in (False, True):
                if mine := [f"{n} {'/'.join(w)}" for n, w, k in found if k == kind]:
                    print(f"{len(mine):3} {'given' if kind else 'named'} {name}: " + "; ".join(mine))
        print(f"named {sum(count(rows, False).values())}, given {sum(count(rows, True).values())}, in {len(rows)} files")
    else:
        unittest.main()
