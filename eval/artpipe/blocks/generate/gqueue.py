"""The vision-review queue of the generate bench: every stored render with its brief, recipe and seed, for a later reviewer pass.

    python gqueue.py [--results DIR ...] [--out PATH]

One JSON line per distinct render (a render several recipes share is one line naming them all): the render path (under the runtime
home), the final prompt and style phrase that were sent, the brief's style, subject, cluster, split and requested text, the recipe(s),
the seed, and, given `--results` folders, the bench's measured verdict for it. A reviewer reads `image`, `prompt` and `style_text`, answers
`QUESTIONS`, and writes `{id, answers}` lines to a file of its own; nothing here waits for it. No reviewer is configured yet, so the
bench's own verdicts stand until one is validated against planted defects.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3] / "tools/artpipe"))
import gbriefs  # noqa: E402
import paths as art_paths  # noqa: E402
import suite  # noqa: E402

QUESTIONS = {
    "subject": "Does the image show the subject the prompt names (whole, one of it unless the prompt asks for several)? yes / no / partly",
    "style": "Does the image look like the style phrase (medium, line, colour treatment)? yes / no / partly",
    "text": "Lettering briefs only: does the image read exactly the requested words, spelled correctly? yes / no",
    "defects": "Any visible defect a game artist would reject: extra or missing limbs, melted detail, cropped subject, stray text, seams? list or none",
    "usable": "Would you use it as a first draft without regenerating? yes / no",
}


def verdicts(dirs) -> dict:
    out = {}
    for d in dirs:
        f = Path(d) / "results.jsonl"
        for line in f.read_text().split("\n") if f.is_file() else []:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("render") and r.get("expect") == "pass" and r.get("engine") not in ("zplants", "zlearned"):
                bad = [c["name"] for c in r.get("checks", []) if not c["pass"]]
                out[(r["engine"], r["render"])] = {"pass": bool(r.get("pass")), "failed": bad}
    return out


def build(results=()) -> list[dict]:
    store = suite.RenderStore()
    seen: dict = {}
    judged = verdicts(results)
    root = art_paths.runtime_home
    for brief in gbriefs.briefs() + gbriefs.briefs("held1"):
        for engine in suite.RECIPES:
            rec = suite.RECIPES[engine]
            if rec.get("arm"):
                continue  # the reference arm draws reference briefs, which are not in this list
            if "styles" in rec and brief["style"] not in rec["styles"]:
                continue
            if "clusters" in rec and brief.get("cluster") not in rec["clusters"]:
                continue
            for rank, seed in enumerate(suite.SEEDS):
                p = store.path(engine, seed, brief, adopt=False) / "out.png"
                if not p.is_file():
                    continue
                key = (p.parent.name if not rec.get("finish") else f"{engine}:{p.parent.name}")
                line = seen.setdefault(key, {
                    "id": key, "image": str(p.relative_to(root)), "brief": brief["id"], "split": brief["split"], "style": brief["style"],
                    "subject": brief["subject"], "cluster": brief.get("cluster"), "text": brief.get("text"), "seed": seed,
                    "prompt": suite.prompt_for(engine, brief, rank), "style_text": suite.style_for(engine, brief, rank),
                    "size": brief["size"], "recipes": [], "verdicts": {}})
                line["recipes"].append(engine)
                if (engine, p.parent.name) in judged:
                    line["verdicts"][engine] = judged[(engine, p.parent.name)]
    return list(seen.values())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="*", default=[])
    ap.add_argument("--out", default=str(art_paths.runtime_home / "output/blocks/generate/vision_queue.jsonl"))
    a = ap.parse_args(argv)
    rows = build(a.results)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    Path(a.out).with_suffix(".questions.json").write_text(json.dumps(QUESTIONS, indent=1) + "\n")
    print(f"{len(rows)} renders queued in {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
