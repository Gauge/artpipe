"""Pass rates per image group from build.json files, and the reasons images stayed unresolved.

  python eval/artpipe/refset/report.py BUILD_DIR [BUILD_DIR...] > table.md
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def group_of(name):
    for prefix, group in (("body_", "body"), ("base_", "base"), ("head_", "head"), ("expr_", "expression"),
                          ("hand_", "hands"), ("foot_", "feet"), ("rom_", "rom"), ("item_", "items"),
                          ("layer_", "layers"), ("swatch_", "materials"), ("element_", "element inventory")):
        if name.startswith(prefix):
            return group
    return "other"


def main(dirs):
    rows = defaultdict(lambda: {"images": 0, "first": 0, "retry": 0, "unresolved": 0, "reasons": Counter()})
    lines = []
    for d in dirs:
        log = json.loads((Path(d) / "build.json").read_text())
        for name, rec in log["accepted"].items():
            r = rows[group_of(name)]
            r["images"] += 1
            r["first" if rec.get("attempt", 0) == 0 else "retry"] += 1
        for name, rec in log["unresolved"].items():
            r = rows[group_of(name)]
            r["images"] += 1
            r["unresolved"] += 1
            # element-gate reasons read "ELEMENT:KIND:VIEW note": count them by kind and view
            r["reasons"].update(":".join(x.split(" ", 1)[0].split(":")[1:]) if x.count(":") >= 2 else x
                                for x in rec["reasons"])
        lines.append(f"- `{d}`: {len(log['accepted'])} accepted, {len(log['unresolved'])} unresolved, "
                     f"complete={log.get('complete')}")
    print("| group | images | pass first try | pass after retry | unresolved | main failing checks |")
    print("|---|---|---|---|---|---|")
    for g, r in sorted(rows.items()):
        top = ", ".join(f"{k} ({v})" for k, v in r["reasons"].most_common(4))
        print(f"| {g} | {r['images']} | {r['first']} | {r['retry']} | {r['unresolved']} | {top} |")
    print()
    print("\n".join(lines))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Pass rates per image group from build.json files, and the reasons images stayed unresolved.",
    )
    ap.add_argument("build_dir", nargs="+", metavar="BUILD_DIR", help="Refset build directory containing build.json")
    return ap.parse_args(argv)


if __name__ == "__main__":
    main(parse_args().build_dir)
