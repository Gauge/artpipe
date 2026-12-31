"""Normalize recorded observations, retaining provenance and unscored reviews."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import re

import gallery
from paths import contained
from step_cache import digest


def read(path):
    try:
        return path.read_text(encoding="utf8", errors="replace")
    except FileNotFoundError:
        return ""


def verdict(value):
    return {"works": "pass", "works with defects": "partial", "broken": "fail",
            "pass": "pass", "partial": "partial", "fail": "fail",
            "good": "pass", "needs work": "partial", "reject": "fail"}.get(str(value).strip("* .").lower())


def step_id(path):
    parts = Path(path).parts
    return "/".join(parts[:4]) if parts[:2] == ("output", "artpipe") else path


def documents(home, folder, name):
    def load(path):
        if not path.parent.is_symlink() and not path.is_symlink():
            return gallery._read_json(path)

    # Overlap metadata reads on the shared disk. Keep the number of live
    # manifests bounded even if a read stalls.
    paths = sorted(d / name for d in contained(home, folder).glob("*"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(0, len(paths), 32):
            batch = paths[i:i+32]
            for path, data in zip(batch, pool.map(load, batch)):
                if isinstance(data, dict):
                    yield path, data


def manifests(home):
    """Use recorded file identities and text, never run IDs or seeds as inputs."""
    steps = {}
    for path, data in documents(home, "output/artpipe", "manifest.json"):
        specs = {s["id"]: s for s in data.get("job", {}).get("steps", []) if "id" in s}
        revision = data.get("code_revision") or data.get("code_sha256")
        if not revision and data.get("tools"):
            revision = digest(data["tools"])
        for row in data.get("steps", []):
            sid = row.get("id")
            spec = specs.get(sid, {})
            if not sid:
                continue
            result = row.get("result") or {}
            files = sorted(str(v.get("sha256") or v["path"])
                           for v in (row.get("inputs") or {}).values()
                           if isinstance(v, dict) and (v.get("sha256") or v.get("path")))
            texts = {k: spec[k] for k in ("prompt", "text") if spec.get(k)}
            identity = digest([files, texts]) if files or texts else None
            steps[f"output/artpipe/{path.parent.name}/{sid}"] = dict(
                kind=spec.get("kind") or row.get("kind"), revision=revision, input=identity,
                output=result.get("path"), health=row.get("health") or result.get("health"))
    return steps


def audit_priorities(text):
    return re.findall(r"^(\d+)\. \*\*([\w-]+)\*\* — (.+)$", text, re.M)


def context(home, records):
    folder = contained(home, "data/artpipe/tmp")
    audit = read(folder / "purpose-audit.md")
    for name, group in re.findall(r"<td>([\w-]+)</td><td>([A-Z]+)</td>", audit):
        records[name]["purpose_class"] = group
    for rank, name, note in audit_priorities(audit):
        records[name]["audit_rank"] = int(rank)
        records[name]["follow_ups"].append(dict(report="purpose-audit.md", note=note))
    for target, note in re.findall(r"^\| (R[^|]+) \| [^|]+ \| ([^|]+) \|", read(folder / "discover.md"), re.M):
        for name in set(target.lower().split()) & records.keys():
            records[name]["follow_ups"].append(dict(report="discover.md", note=gallery._strip_md(note)))
    for name, note in re.findall(r"^- \x60([\w-]+)\x60 — (.+)$", read(folder / "discover2.md"), re.M):
        records[name]["follow_ups"].append(dict(report="discover2.md", note=note))


def reviews(home, steps, add):
    battery = contained(home, "output/battery/ratings.csv")
    copies = set()
    if battery.is_file():
        with battery.open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                path = row.get("source")
                if not path or not row.get("kind") or path in copies:
                    continue
                copies.add(path)
                add(row["kind"], "battery", path, row.get("verdict"), row.get("note"),
                    report="output/battery/ratings.csv", case=row.get("case"),
                    style=row.get("style_tag"), subject=row.get("subject_tag"),
                    requested=row.get("owner") == "True")
    for report, data in documents(home, "output/review", "review.json"):
        for row in data.get("assets", []):
            if not row.get("reviewed") or not row.get("kind"):
                continue
            sid = row.get("id", "")
            root = Path(data.get("manifest") or report.relative_to(home)).parent / sid
            path = row.get("source") or steps.get(root.as_posix(), {}).get("output") or root.as_posix()
            human = gallery.is_human_review(
                True, row.get("reviewer") or data.get("reviewer"), data.get("state"),
                reviewer_type=row.get("reviewer_type") or data.get("reviewer_type"),
                human_reviewed=row.get("human_reviewed", data.get("human_reviewed")))
            if path in copies and not human and row.get("rubric"):
                continue
            add(row["kind"], "human" if human else "agent", path, row.get("verdict"),
                row.get("defects"), report=report.relative_to(home).as_posix(),
                revision=(row.get("provenance") or {}).get("code_sha256"),
                reviewer=row.get("reviewer") or data.get("reviewer"))


def slice_report(path, text, report, add):
    meta = gallery._read_json(path.with_name("REVIEW.json")) or {}
    runs = dict(re.findall(r"(\w+) = (\d{8}T\d{6}Z-[\da-f]+)", text))
    for headers, rows in gallery._parse_md_tables(text):
        if headers != ["Step", "Kind", "Inputs", "Result", "Seconds", "Output"]:
            continue
        for row in rows:
            if len(row) != 6:
                continue
            _, kind, inputs, status, _, output = row
            key, _, tail = output.partition("/")
            run = meta.get("runs", {}).get(key, {})
            base = Path(run["manifest"]).parent if run.get("manifest") else Path("output/artpipe") / runs.get(key, key)
            add(kind, "e2e", (base / tail).as_posix(), status,
                run.get("defects") if status != "works" else None, report=report,
                revision=meta.get("commit"), references=inputs if inputs != "-" else None)


# Finding names in the independent seeded recheck, not guesses from free prose.
FINDINGS = {"Spritesheet alpha": "vid2sheet", "Outpaint": "outpaint", "Sky depth": "depth",
            "Blank face": "character", "Identity background": "edit", "Pose drift": "pose",
            "Recolor at 0.48": "img2img", "Model, reconstruct and clay": "mesh",
            "Gameprop": "meshprep", "Torn solid and intentional opening": "glbcheck"}


def validation(home, steps, records, add):
    root = contained(home, "output/validation")
    paths = set(gallery._scan_validation_reports(home))
    paths.update(root.glob("*/*.md"))
    paths.update(root.glob("*/*/*.md"))
    paths.add(root / "fixes/INDEPENDENT.md")
    for path in sorted(paths):
        if not path.is_relative_to(root) or path.resolve() != path:
            continue
        text = read(path)
        report = path.relative_to(home).as_posix()
        if path.parent.name == "e2e-slice":
            if path.name == "REPORT.md":
                slice_report(path, text, report, add)
            continue
        provenance = gallery._read_json(path.with_name("provenance.json")) or {}
        if not isinstance(provenance, dict):
            provenance = {}
        for headers, rows in gallery._parse_md_tables(text):
            for cells in rows:
                row = dict(zip(map(str.lower, headers), cells))
                if row.get("finding") in FINDINGS and "seeded verdict" in row:
                    name = FINDINGS[row["finding"]]
                    seeded = row["seeded verdict"].replace("*", "")
                    status = "partial" if seeded.startswith("Partly fixed") else "pass" if seeded.startswith("Fixed") else None
                    add(name, "validation", "", status, seeded, report=report, finding=row["finding"])
                    records[name]["follow_ups"].append(dict(report=report, note=row["broader results and limits"]))
                    continue
                raw = row.get("status") or row.get("verdict") or row.get("grade")
                if not verdict(raw) or not row.get("output"):
                    continue
                label = row.get("kind") or row.get("workflow", "")
                links = gallery.MD_LINK_RE.findall(label)
                key = links[0][1].split("/")[0] if links else gallery._strip_md(label).lower()
                info = provenance.get(key, {})
                links = gallery.MD_LINK_RE.findall(row["output"])
                output = gallery._strip_md(row["output"])
                if links:
                    output = (path.parent.relative_to(home) / links[0][1]).as_posix()
                # Map a validation copy to the original primary step if recorded.
                for result in info.get("results", []):
                    if output.endswith("/" + "/".join(Path(result).parts[-2:])):
                        output = result
                        break
                kind = steps.get(step_id(output), {}).get("kind") or gallery.WORKFLOW_KIND_HINTS.get(key, key)
                if kind:
                    add(kind, "validation", output, raw, row.get("review"), report=report,
                        revision=info.get("head"), workflow=key)
        # Link prose-only reports through explicit run/step IDs. Do not
        # infer the outcome from words somewhere else in the document.
        for run, sid in re.findall(r"(\d{8}T\d{6}Z-[\da-f]+)/([\w-]+)/", text):
            kind = steps.get(f"output/artpipe/{run}/{sid}", {}).get("kind")
            if kind and report not in records[kind]["reports"]:
                records[kind]["reports"].append(report)
        section = ""
        all_pass = False
        for line in text.splitlines():
            if line.startswith("## "):
                section = line[3:].split(" — ")[0].strip(" *\x60").lower().replace(" ", "")
                all_pass = False
                if section in records and report not in records[section]["reports"]:
                    records[section]["reports"].append(report)
            if re.match(r"Works end to end on (\d+)/\1 cases\.", line):
                all_pass = True
            match = re.match(r"- (Works with defects|Works|Broken|Partial)[.,] (.*)", line, re.I)
            output = re.search(r"(\d{8}T\d{6}Z-[\da-f]+/[\w-]+/[^ \x60]*)", line)
            if not output or section not in records:
                continue
            name = "output/artpipe/" + output[1]
            if match:
                add(section, "validation", name, match[1], match[2], report=report)
            elif all_pass and line.startswith("- ") and steps.get(step_id(name), {}).get("kind") == section:
                add(section, "validation", name, "works", line, report=report)


def collect(home, kinds):
    steps = manifests(home)
    records = defaultdict(lambda: dict(observations=[], follow_ups=[], reports=[]))
    for kind in kinds:
        records[kind]
    context(home, records)

    def add(kind, source, path, result, note, **fields):
        step = steps.get(step_id(path), {})
        if path.endswith("/") and step.get("output"):
            path = step["output"]
        fields.update(source=source, path=path, verdict=verdict(result), note=note,
                      input=step.get("input"), revision=fields.get("revision") or step.get("revision"))
        records[kind]["observations"].append({k: v for k, v in fields.items() if v})

    reviews(home, steps, add)
    validation(home, steps, records, add)
    for key, step in steps.items():
        if step["kind"] and isinstance(step["health"], dict) and step["health"]:
            add(step["kind"], "health", step["output"] or key, None, None, health=step["health"])
    return records
