"""The add/replace review around the shared draft renderer and picker."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil

import removal_drafts


def draws(step):
    return (
        step.get("kind") == "edit" and step.get("keep_unchanged")
        and step.get("operation") in ("add", "replace")
        and not step.get("rejoin") and not step.get("outline_only")
        # An explicit legacy image batch retains its batch/NNNN output contract.
        and (step.get("drafts") or step.get("edit_model") or "batch_size" not in step)
    )


def notes(step):
    rows = removal_drafts.asks(step, step.get("model") or step.get("engine"))
    seed = step.get("seed", 17)
    default_seeds = [(seed + i) % 2**63 for i in range(step.get("batch_size", 2))]
    messages = []
    thin = False
    for ask in rows:
        prompt = ask.get("prompt", "")
        messages.append(f'{ask["edit_model"]}, seeds {ask.get("seeds", default_seeds)}: {prompt}')
        place = re.search(r"\b(at|on|in|inside|outside|beside|behind|above|below|between|under|near|left|right|front|within)\b", prompt, re.I)
        number = re.search(r"\b(\d+|one|two|three|four|single|pair|few|both|each|only)\b", prompt, re.I)
        thin |= not (place and number)
    if thin:
        messages.append("Give each draft a sentence that names the exact place and how many. Include scale, what it goes in front of or behind, the picture's medium and light, and what stays.")
    return messages


def draw(step, source, dest, resolve, priority):
    import layer_fill_shared as fill

    work = dest / "draw"
    work.mkdir(exist_ok=True)
    path = work / "source.png"
    source.save(path)
    asks = removal_drafts.asks(step, step.get("model") or step.get("engine"))
    seed = step.get("seed", 17)
    seeds = tuple((seed + i) % 2**63 for i in range(step.get("batch_size", 2)))
    steps, rows = [], {}
    for number, ask in removal_drafts.model_order(asks):
        model = ask["edit_model"]
        prompt = ask.get("prompt") or step.get("prompt", "")
        for index, value in enumerate(ask.get("seeds", seeds), 1):
            sid = f"whole_{index}{removal_drafts.suffix(number)}"
            draft_step = fill._build_edit_step(sid, path, prompt, value, model, work,
                                               width=source.width, height=source.height)
            if not removal_drafts.named(step):
                for key in removal_drafts.SETTINGS:
                    if key in step:
                        draft_step[key] = step[key]
            if "references" in step and draft_step.get("kind") == "edit":
                draft_step["references"] = [str(resolve(ref)) for ref in step["references"]]
            steps.append(draft_step)
            rows[number, index] = {"id": sid, "engine": model, "prompt": prompt, "seed": value,
                                   "own_words": True, **removal_drafts.drawn_at(model, *source.size)}
    reports, folders = fill._default_runner(steps, seed, priority=priority)
    drawn, failed = {}, []
    for _, row in sorted(rows.items()):
        sid = row["id"]
        png, error = fill._plate_of(sid, reports, folders)
        if png is None:
            failed.append({**row, "edit_model": row["engine"], "error": error})
        else:
            folder = dest / "drafts" / sid
            folder.mkdir(parents=True, exist_ok=True)
            drawn[folder] = (row, removal_drafts.unframed(png, row["engine"], *source.size))
    if not drawn:
        raise RuntimeError(" ".join(removal_drafts.failed_notes(failed)) or "No draft was drawn.")
    return drawn, failed


def publish(source, dest, drawn, failed):
    from PIL import Image
    from whole_edit import NeedsEditAnswer

    candidates, tiles = [], [("Source", source.copy(), "")]
    candidate_dir = dest / "candidates"
    candidate_dir.mkdir(exist_ok=True)
    for number, (folder, (row, _)) in enumerate(drawn.items(), 1):
        report = json.loads((folder / "changes.json").read_text(encoding="utf-8"))
        file = candidate_dir / f"{row['id']}.png"
        shutil.copyfile(folder / "pass-01.png", file)
        candidates.append({**row, "number": number, "image": file.relative_to(dest).as_posix(),
                           "rejoin": (folder / "changes.json").relative_to(dest).as_posix(),
                           "needs_answer": report.get("needs_answer")})
        with Image.open(file) as image:
            tiles.append((f"{number}: {row['id']}", image.convert("RGBA"),
                          "Needs an answer; see its sheet" if report.get("needs_answer") else "Joined"))
    chosen = next((row for row in candidates if not row["needs_answer"]), candidates[0])
    sheet = "edit-sheet.png"
    drew = dict.fromkeys(row["engine"] for row in candidates if row.get("engine"))
    try:
        licences = removal_drafts.licences(drew) if drew else {}
    except ValueError:
        licences = {}
    facts = {"candidates": candidates, "proposal": chosen["id"], "sheet": sheet, "failed_drafts": failed,
             **({"licences": licences} if licences else {})}
    removal_drafts.with_legend(removal_drafts.review_sheet(tiles), candidates).save(dest / sheet)
    select(dest, dest, facts, chosen, looked=False)
    if chosen["needs_answer"]:
        raise NeedsEditAnswer("Nothing was joined cleanly. Inspect edit-sheet.png, then rejoin with pick and an outline answer.")
    return dest / "pass-01.png"


def saved_folder(base, candidate):
    name = candidate["id"]
    if not re.fullmatch(r"whole_[1-9][0-9]*(?:_d[1-9][0-9]*)?", name):
        raise ValueError(f"Invalid saved draft ID {name!r}.")
    return base / "drafts" / name


def select(base, dest, facts, candidate, *, looked=True):
    """Materialize an already joined candidate and keep the same numbered sheet."""
    folder = saved_folder(base, candidate)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(folder, dest, dirs_exist_ok=True)
    if base != dest:
        for directory in ("drafts", "candidates"):
            shutil.copytree(base / directory, dest / directory, dirs_exist_ok=True)
        shutil.copyfile(base / "edit-sheet.png", dest / "edit-sheet.png")
    report_file = dest / "changes.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report.update({name: facts[name] for name in ("candidates", "sheet", "failed_drafts", "licences") if name in facts})
    report.update(
        proposal=candidate["id"], review_state="looked at" if looked else "not looked at",
        **({"edit_model": candidate["engine"]} if candidate.get("engine") else {}),
        **({"seed": candidate["seed"]} if candidate.get("seed") is not None else {}),
    )
    report["warnings"] = [*report.get("warnings", ()), *removal_drafts.failed_notes(facts.get("failed_drafts")),
                          "Compare the numbered joins on edit-sheet.png and use pick with rejoin."]
    report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
