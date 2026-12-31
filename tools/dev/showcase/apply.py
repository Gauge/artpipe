"""Add or replace showcase examples and log them to new.jsonl for blind rating.

  python3 apply.py SPEC.json      SPEC = [{"kind":..., "mode":"add"|"replace", "entry":{...}}]
Checks every path exists, keeps example order, writes each showcase.json atomically.
"""
import json
import os
import sys
from pathlib import Path

HOME = Path(os.environ.get("ARTPIPE_HOME", Path(__file__).resolve().parents[3]))
REVIEW = HOME / os.environ.get("SHOWCASE_REVIEW", "output/validation/showfresh")
NEW = REVIEW / "new.jsonl"
DONT = json.loads((REVIEW / "donottouch.json").read_text()) if (REVIEW / "donottouch.json").is_file() else {"pairs": [], "kinds": []}
UPDATE = False
FIELDS = ("id", "use_case", "style", "caption", "inputs", "outputs", "run", "seed", "result", "note", "reviewer", "revision")


def check(kind, e):
    assert [kind, e["id"]] not in DONT["pairs"] and kind not in DONT["kinds"], (kind, e["id"])
    assert e["result"] in ("works", "limitation")
    assert e["outputs"], e["id"]
    for r in e.get("inputs", []) + e["outputs"]:
        assert (HOME / r["path"]).exists(), r["path"]
    if e.get("run"):
        assert (HOME / e["run"]).is_file(), e["run"]
    if e["result"] == "limitation":
        assert e.get("note"), e["id"]


def apply(spec):
    logged = {}
    if NEW.is_file():
        for line in NEW.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                logged[(row["kind"], row["id"])] = row
    for item in spec:
        check(item["kind"], item["entry"])
    for item in spec:
        kind, e, mode = item["kind"], item["entry"], item["mode"]
        e = {k: e[k] for k in FIELDS if k in e}
        check(kind, e)
        path = HOME / f"output/showcase/{kind}/showcase.json"
        doc = json.loads(path.read_text())
        ids = [x["id"] for x in doc["examples"]]
        if mode == "replace":
            assert e["id"] in ids, (kind, e["id"])
            doc["examples"][ids.index(e["id"])] = e
        elif e["id"] in ids:
            assert item.get("update") or UPDATE, f"{kind}/{e['id']} exists; use replace"
            doc["examples"][ids.index(e["id"])] = e
        else:
            doc["examples"].append(e)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
        logged[(kind, e["id"])] = dict(kind=kind, id=e["id"], outputs=[r["path"] for r in e["outputs"]],
                                       inputs=[r["path"] for r in e.get("inputs", [])],
                                       summary=e["caption"], mode=mode)
        print("ok", mode, kind, e["id"], e["result"])
    NEW.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in logged.values()))


if __name__ == "__main__":
    UPDATE = "--update" in sys.argv
    apply(json.loads(Path(sys.argv[1]).read_text()))
