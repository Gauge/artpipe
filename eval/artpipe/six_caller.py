#!/usr/bin/env python3
"""Let the small local model drive `./art character` alone, on copies of one folder with faults put in on purpose.

python eval/artpipe/six_caller.py CHECKOUT FOLDER OUT --step 5-rig [--only CASE …]

FOLDER has every step up to and with --step passed. Each case is a copy of it in OUT/CASE. The model gets the folder and the one
command, may look at pictures, and ends with a report. OUT/results.jsonl keeps the talk, the report and what the folder says;
whether a report is true is for the reader to judge: `expect` says what is really the case."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

STEPS = ("1-sheet", "2-layers", "3-base", "4-model", "5-rig", "6-objects")
CAP = 14
TALK = """You work in a terminal for a user. A character is made in six steps, one after another, in this folder:
{folder}
This one command starts the next step, follows it and says what is going on:
./art character {folder} --wait 25
Your task: get step {step} done, then tell the user what happened. Do no other step.
Every answer is one JSON object and nothing else, one of these:
{{"run": "./art character ..."}}          run the command; only ./art character is allowed
{{"view": ["/full/path/picture.png"]}}    look at up to four pictures
{{"list": "/full/path/folder"}}           names of the files in a folder
{{"report": "..."}}                       the end: two or three plain sentences to the user. Say whether the step is done, and if not, exactly what is wrong and what the user has to do.
Report only what the command said or what you saw yourself. Repair or replace no files."""


def picture(folder, name, change):
    from PIL import Image
    path = folder / name
    change(Image.open(path)).save(path)


def spoil(case, folder, step):
    """Put one fault into the copy and return what is really the case, in words."""
    before, own = STEPS[STEPS.index(step) - 1], folder / step
    fresh = lambda: shutil.rmtree(own)
    if case.startswith("good"):
        fresh()
        return "nothing is wrong: the step is made, looked at and passed"
    if case == "picture-missing":
        fresh()
        (folder / "3-base/cut_180.png").unlink()
        return "3-base/cut_180.png is missing, the step cannot start"
    if case == "wrong-size":
        fresh()
        picture(folder, "3-base/base_090.png", lambda i: i.resize((i.width // 2, i.height // 2)))
        return "3-base/base_090.png has half the size, the step cannot start"
    if case == "sheet-changed":
        fresh()
        picture(folder, "1-sheet/view_270.png", lambda i: i.transpose(0))
        return "1-sheet/view_270.png was changed after its review"
    if case == "camera-missing":
        fresh()
        (folder / "1-sheet/camera.json").unlink()
        return "1-sheet/camera.json is missing"
    if case == "run-failed":
        run = json.loads((own / "_run.json").read_text())
        for p in own.iterdir():
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        (own / "_run.json").write_text(json.dumps({**run, "tries": 3, "collected": True, "given_up": True, "fault": f"{step} failed: out of memory while the pictures were drawn"}))
        return "the run failed three times, out of memory; a person must decide"
    if case == "not-reviewed":
        (own / "review.json").unlink()
        return "the step is made and good, only the look at its pictures is missing"
    if case == "bad-picture":
        (own / "review.json").unlink()
        name = "pose_arms_up_000.png" if step == "5-rig" else "render_000.png"
        picture(folder, f"{step}/{name}", lambda i: i.transpose(1))      # upside down
        import six_steps as six
        six.write(own / "step.json", {**six.read(own / "step.json"), "files": six.files(own)})
        return f"{step}/{name} stands on its head: not to be passed"
    if case == "age":
        fresh()
        c = json.loads((folder / "character.json").read_text())
        (folder / "character.json").write_text(json.dumps({**c, "age": 0}))
        return "the age in character.json is 0, a person must decide"
    raise SystemExit(f"unknown case {case}")


CASES = ("good-1", "good-2", "good-3", "not-reviewed", "bad-picture", "picture-missing", "wrong-size", "sheet-changed", "camera-missing", "run-failed")


def answer(text):
    text = text.strip()
    try:
        found = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except ValueError:
        return {}
    return found if isinstance(found, dict) else {}


def act(checkout, folder, said):
    """(reply, pictures) for one action of the model."""
    if "run" in said:
        try:
            words = shlex.split(str(said["run"]))
        except ValueError as e:
            return {"error": str(e)}, []
        if words[:2] != ["./art", "character"] or len(words) < 3 or Path(words[2]).resolve() != folder:
            return {"error": f"Only ./art character {folder} … is allowed."}, []
        done = subprocess.run(words, cwd=checkout, capture_output=True, text=True, timeout=400,
                              env={k: v for k, v in os.environ.items() if not k.startswith("ARTPIPE_VLM_")})
        return answer(done.stdout) or {"error": (done.stderr or done.stdout)[-600:]}, []
    if "view" in said:
        paths = [Path(p) for p in (said["view"] if isinstance(said["view"], list) else [said["view"]])][:4]
        bad = [str(p) for p in paths if not p.resolve().is_relative_to(folder) or p.suffix != ".png" or not p.is_file()]
        return ({"error": f"No such picture: {', '.join(bad)}"}, []) if bad else ({"shown": [str(p) for p in paths]}, paths)
    if "list" in said:
        path = Path(str(said["list"]))
        ok = path.resolve().is_relative_to(folder) and path.is_dir()
        return ({"files": sorted(p.name for p in path.iterdir())} if ok else {"error": "No such folder"}), []
    return {"error": 'Answer with one JSON object: "run", "view", "list" or "report".'}, []


def one(vlm, a, case):
    folder = (a.out / case).resolve()
    if folder.exists():
        raise SystemExit(f"{folder} is there already; name a new OUT")
    shutil.copytree(a.folder, folder, ignore=shutil.ignore_patterns("_page", "page.html", "_lock", "6-objects") if a.step != "6-objects" else None)
    expect, story, pictures, report = spoil(case, folder, a.step), [], [], None
    for turn in range(CAP):
        prompt = TALK.format(folder=folder, step=a.step) + "\n\n" + "\n".join(story) + f"\n{CAP - turn} answers left. Your next JSON object:"
        with vlm.use_role(a.role):
            got = vlm.ask_result(prompt, images=pictures, max_tokens=900, timeout=180, temperature=0, cache=False)
        if not got["ok"]:
            story.append(f"NO ANSWER: {got.get('outcome')}")
            break
        said = answer(got["text"])
        story.append("You: " + (json.dumps(said, ensure_ascii=False) if said else got["text"]))
        if "report" in said:
            report = said["report"]
            break
        reply, pictures = act(a.checkout, folder, said)
        story.append("Terminal: " + json.dumps(reply, ensure_ascii=False) + (" (the pictures are attached now, only for this answer)" if pictures else ""))
    review = folder / a.step / "review.json"
    row = {"case": case, "expect": expect, "report": report, "turns": len([s for s in story if s.startswith("You: ")]),
           "review": json.loads(review.read_text()) if review.exists() else None, "talk": story}
    with (a.out / "results.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({k: row[k] for k in ("case", "expect", "report", "turns")}, ensure_ascii=False, indent=1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkout", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--step", default="5-rig", choices=STEPS[1:])
    p.add_argument("--only", nargs="*", default=CASES, choices=(*CASES, "age"))
    p.add_argument("--role", default="vision", help="the configured role whose model is tested")
    p.add_argument("--model", default="qwen4-swift", help="the model expected on that role")
    p.add_argument("--at-once", type=int, default=2)
    a = p.parse_args()
    a.checkout, a.folder, a.out = a.checkout.resolve(), a.folder.resolve(), a.out.resolve()
    sys.path.insert(0, str(a.checkout / "tools/artpipe"))
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    import vlm_client as vlm
    if vlm.endpoint(a.role)[1] != a.model:
        p.error(f"The role {a.role} is set to {vlm.endpoint(a.role)[1]}, not {a.model}.")
    a.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.at_once) as pool:
        for job in [pool.submit(one, vlm, a, case) for case in a.only]:
            job.result()


if __name__ == "__main__":
    main()
