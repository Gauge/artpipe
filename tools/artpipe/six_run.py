"""One command for all six steps: check, start the first missing step as an ordinary run, collect it, say what is missing.

A step's recipe is workflows/artpipe/six/STEP.json: an ordinary job plus `deliver`, which names the run's files that belong
into the step's folder. docs/artpipe/SIX-STEPS.md describes it.
"""
import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import held
from owned_paths import check_tree, component, destination, spare, unlinked
from paths import code_root, runtime_home
import six_page
import six_steps as six
from six_look import looks

RECIPES = Path("workflows/artpipe/six")
SIDES = {"front": "000", "left": "090", "back": "180", "right": "270"}
SILENT = 20      # minutes
ACTIVE = ("queued", "running", "waiting")
WAIT = 25        # seconds: many callers end a command after 30
ONLY_WAIT = "It is working: only wait, do not start it again"


def art(*args, text=None, card=True):
    """Artpipe's own command line, answered as JSON. card=False: the command finds the graphics card of its run by itself."""
    env = dict(os.environ)
    if not card:
        env.pop("ARTPIPE_GPU_DEVICE", None)
        if env.pop("ARTPIPE_CARD_UUID", None):      # then Artpipe itself had narrowed the cards to the one named
            env.pop("CUDA_VISIBLE_DEVICES", None)
    done = subprocess.run([sys.executable, str(code_root / "art.py"), *map(str, args)], input=text, capture_output=True, text=True, cwd=code_root, env=env)
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {"ok": False, "error": (done.stderr or done.stdout).strip()[-400:] or f"./art {args[0]} gave no answer"}


def fill(value, words, layers=()):
    """Put the character's own words into {name} places; a place alone keeps its type. List entries marked each=layers repeat."""
    if isinstance(value, dict):
        filled = {k: fill(v, words, layers) for k, v in value.items()}
        # {"if_there": path} is an input only some figures have; without the file the whole field goes
        return {k: v["if_there"] if isinstance(v, dict) and set(v) == {"if_there"} else v for k, v in filled.items()
                if not (isinstance(v, dict) and set(v) == {"if_there"} and not (code_root / v["if_there"]).exists()) and not (v == [] and optional(value[k]))}
    if isinstance(value, list):
        return list(rows(value, words, layers))
    if not isinstance(value, str):
        return value
    if (one := re.fullmatch(r"\{(\w+)\}", value)) and one[1] in words:
        return words[one[1]]
    return re.sub(r"\{(\w+)\}", lambda m: str(words[m[1]]) if m[1] in words else m[0], value)


def optional(items):
    """A list of pictures only some layers have: when none has one, the whole field goes."""
    return bool(items) and all(isinstance(x, dict) and isinstance(x.get("value"), dict) and set(x["value"]) == {"if_there"} for x in items)


def rows(items, words, layers):
    """Repeat an item marked each=layers once per layer; {"each": "layers", "value": X} gives the plain X."""
    for item in items:
        if isinstance(item, dict) and "unless_there" in item:      # a step that makes what the user may have put there
            if (code_root / fill(item["unless_there"], words)).exists():
                continue
            item = {k: v for k, v in item.items() if k != "unless_there"}
        if isinstance(item, dict) and "where" in item:      # an entry for some layers only
            if any(words.get(k) != v for k, v in item["where"].items()):
                continue
            item = {k: v for k, v in item.items() if k != "where"}
        if not isinstance(item, dict) or item.get("each") != "layers":
            yield fill(item, words, layers)
            continue
        item = {k: v for k, v in item.items() if k != "each"}
        for i, layer in enumerate(layers):
            own = {**words, **{k: v for k, v in layer.items() if k != "id"}, "layer": layer["id"], "seed": words["seed"] + i}
            made = fill(item["value"] if set(item) == {"value"} else item, own, layers)
            if isinstance(made, dict) and set(made) == {"if_there"}:      # not every layer has every picture
                if not (code_root / made["if_there"]).exists():
                    continue
                made = made["if_there"]
            yield made


def recipe(root, step, seed, staged):
    data, c = json.loads((code_root / RECIPES / f"{step}.json").read_text(encoding="utf-8")), six.read(root / "character.json")
    source = root / "2-layers/step.json" if step not in six.STEPS[:2] else root / "character.json"
    layers = six.read(source).get("layers", [])
    words = {**{k: v for k, v in c.items() if k != "steps"}, "root": staged, "seed": seed, "camera": f"{staged}/{six.last_camera(root).name}/camera.json"}
    given = code_root / staged / "_body"
    one = (given / "body.npz").exists() and not any(given.glob("*.png"))
    words["body"] = f"{staged}/_body" + ("/body.npz" if one else "") if given.exists() else "@body/body.npz"
    steps = list(rows(data["steps"], words, layers))
    if step == six.STEPS[0]:
        sampling = c.get("sheet_sampling", {})
        if not isinstance(sampling, dict):
            raise ValueError("Set sheet_sampling to an object in character.json.")
        for sheet in steps:
            if sheet["kind"] == "refsheet":
                sheet.update({key: sampling[key] for key in ("steps", "sampler", "scheduler", "cfg")
                              if sampling.get(key) is not None})
    return {"steps": steps, "deliver": list(rows(data["deliver"], words, layers)), "own": fill(data.get("own", {}), words, layers)}


def sheet_choice(steps):
    import choice
    for sheet in steps:
        if sheet["kind"] != "refsheet":
            continue
        engine = sheet.get("edit_engine") or "klein"
        sampling = {key: sheet[key] for key in ("steps", "sampler", "scheduler", "cfg") if sheet.get(key) is not None}
        view = dict(kind="character", engine=engine, width=832, height=1216, **sampling)
        if missing := choice.missing(view):
            return {"ok": False, "code": "choose_settings",
                    "say": f"Set {', '.join(missing)} in sheet_sampling in character.json, then run ./art character again.",
                    "set": {"sheet_sampling": dict.fromkeys(missing, "?")}, "liked": choice.liked(view, engine)}


def place_of(root):
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(six.read(root / "character.json")["id"]))


def body_of_old(root):
    """what to say when the user's own body is left aside"""
    folder = root / "_body"
    has = folder.is_dir() and any(p.is_file() and p.name[0] != "_" for p in folder.glob("*"))
    return "" if not has or given_body(root) else " The body in _body belongs to an older sheet and is not used, step 2 makes one. To keep yours, copy it there again now."


def lists_itself(root):
    """why step 2 cannot begin without a list of clothes, or nothing"""
    if six.read(root / "character.json").get("layers"):
        return ""
    import vlm_client
    from capabilities.wardrobe.run import NO_MODEL
    return "" if vlm_client.configured("vision") else NO_MODEL


def given_body(root):
    """The grey body somebody put into _body, as long as it belongs to the present sheet; else None and step 2 makes one."""
    folder, sheet = root / "_body", root / "1-sheet"
    files = [p for p in folder.glob("*") if p.is_file() and p.name[0] != "_"] if folder.is_dir() else []
    if not files:
        return None
    if not (sheet / "step.json").exists():
        return folder
    mark, now = folder / "_sheet.json", {n: h for n, h in six.files(sheet).items() if n == "camera.json" or n.startswith("view_")}
    if mark.exists():
        return folder if six.read(mark) == now else None
    made = datetime.fromisoformat(six.read(sheet / "step.json")["made"]).timestamp()
    if max(p.stat().st_mtime for p in files) < made:
        return None
    six.write(mark, now)      # from here on it is known which sheet it was made for
    return folder


def _source(root):
    tree = code_root / "output/six"
    if root.absolute().is_relative_to(tree) or root.resolve().is_relative_to(tree.resolve()):
        raise six.Fault("output/six is where the program works with copies. Move the character folder outside output/six", "stop")
    unlinked(root)
    unlinked(root / "character.json")
    destination(code_root, "output/six")


def _preflight(root, *, claim=False):
    """Check ownership and all possible writes together, including files changed before stage()."""
    try:
        _source(root)
        six_page.preflight(root)
        unlinked(root / "_rows.json")
        for name in (*six.STEPS, "_model", "_body", "_given"):
            check_tree(root / name, protected="character.json")
        if not (root / "character.json").is_file():
            if claim:
                raise six.Fault("character.json is missing", "stop")
            return
        name = place_of(root)
        if not name or name.casefold() == "_locks":
            raise ValueError("Choose another id in character.json")
        target = Path("output/six") / name
        copies = destination(code_root, target)
        _check_copies(root, copies, claim)
        return target
    except (OSError, ValueError) as error:
        raise six.Fault(str(error), "stop") from error


def _check_copies(root, copies, claim):
    source = root.resolve()
    mark = copies / "_folder.txt"
    if copies.exists() and any(copies.iterdir()):
        unlinked(mark)
        if not mark.is_file():
            raise ValueError(f"{copies} contains files without a staging marker. Choose another id in character.json")
        other = mark.read_text(encoding="utf-8").removesuffix("\n")
        if not other or Path(other).resolve() != source:
            raise ValueError(f"{other or 'Another folder'} has the same id {copies.name}, their files would mix. Give one of them another id in character.json")
        check_tree(copies)
        for path in copies.rglob("character.json"):
            if path.parent == copies:
                continue
            # These two capabilities stage private character descriptions of
            # their own below a hash key. Neither directory is a stage target.
            parts = path.relative_to(copies).parts
            if ((len(parts) == 3 and parts[0] == "_undress" and re.fullmatch("[a-f0-9]{12}", parts[1]))
                    or (len(parts) == 4 and parts[0] == "_dress" and re.fullmatch("[a-f0-9]{24}", parts[1])
                        and re.fullmatch("input(-before(-[0-9]+)?)?", parts[2]))):
                marker = copies / parts[0] / parts[1] / ".artpipe-work"
                if marker.is_file() and marker.read_text(encoding="utf-8") == parts[0][1:]:
                    continue
            raise ValueError(f"Move the character folder {path.parent} outside output/six")
        if (copies / "character.json").exists() and place_of(copies) != copies.name:
            raise ValueError(f"Move the character folder {copies} outside output/six")
        for path in (copies / "_running").glob("*.json"):
            owner = six.read(path).get("folder")
            if not isinstance(owner, str) or not owner or Path(owner).resolve() != source:
                raise ValueError(f"{path} belongs to another character folder. Choose another id in character.json")
    elif claim:
        copies.mkdir(parents=True, exist_ok=True)
        with mark.open("x", encoding="utf-8") as saved:
            saved.write(f"{source}\n")


def stage(root, step):
    """Copy what earlier steps delivered to where jobs may read and Git never looks. Unchanged files stay."""
    target = _preflight(root, claim=True)
    copies = code_root / target
    # The folder marker identifies the character. Only unchanged files recorded
    # in the copy manifest may be removed or replaced on the next refresh.
    ledger = copies / "_copies.json"
    saved = six.read(ledger) if ledger.exists() else {}
    if ledger.exists() and (saved.get("source") != str(root.resolve()) or not isinstance(saved.get("files"), dict)):
        raise six.Fault(f"Unrecognized staging record in {copies}. Choose another id", "stop")
    before = saved.get("files", {})
    directories = set(saved.get("directories", ()))
    wanted = {}
    earlier = six.STEPS[:six.STEPS.index(step)]
    for name in earlier:
        folder = root / name
        for file in (*six.files(folder), "step.json"):
            wanted[Path(name) / file] = folder / file

    def include(name, folder):
        if folder and folder.is_dir():
            for path in folder.rglob("*"):
                if path.is_file():
                    wanted[Path(name) / path.relative_to(folder)] = path

    body = given_body(root) or (root / "2-layers/_body" if len(earlier) > 1 else None)
    include("_body", body)
    for name in ("_given", "_model"):
        include(name, root / name)
    if step == six.STEPS[-1]:
        for path in (root / "2-layers").glob("*/_*"):
            if path.name in ("_straight", "_large"):
                include(path.relative_to(root), path)
        labels = Path("2-layers/_work/00-dressed/labels")
        include(labels, root / labels)
    for path in (root / step).glob("*/_*"):
        if path.name in ("_shape", "_fitting"):
            include(path.relative_to(root), path)

    description = {k: v for k, v in six.read(root / "character.json").items() if k != "steps"}
    current = {rel.as_posix(): six.digest(path) for rel, path in wanted.items()}
    current["character.json"] = sha256((json.dumps(description, indent=1, ensure_ascii=False) + "\n").encode()).hexdigest()
    retained = {}
    stale = []
    for key in before.keys() | current.keys():
        rel = Path(key)
        try:
            dest = destination(copies, rel)
        except ValueError as error:
            raise six.Fault(str(error), "stop") from error
        if rel.parts[0] not in (*six.STEPS, "_body", "_given", "_model") and key != "character.json":
            raise six.Fault(f"Invalid staging entry {key}", "stop")
        if dest.exists() and (not dest.is_file() or key not in before or six.digest(dest) != before[key]):
            raise six.Fault(f"Unrecognized or edited copy {dest}. Choose another id in character.json", "stop")
        if key not in current:
            if rel.parts[0] in (*earlier, "_body", "_given", "_model") or (
                    rel.parts[0] == step and len(rel.parts) > 2 and rel.parts[2] in ("_shape", "_fitting")):
                if dest.exists():
                    stale.append(dest)
            else:
                retained[key] = before[key]

    # No recursive cleanup. A new file in an otherwise owned folder stays intact.
    for dest in stale:
        dest.unlink()
        parent = dest.parent
        while parent != copies and parent.relative_to(copies).as_posix() in directories and not any(parent.iterdir()):
            parent.rmdir()
            directories.remove(parent.relative_to(copies).as_posix())
            parent = parent.parent
    for rel, source in wanted.items():
        dest = copies / rel
        if not dest.exists() or before[rel.as_posix()] != current[rel.as_posix()]:
            for parent in reversed(rel.parents):
                folder = copies / parent
                if not folder.exists():
                    folder.mkdir()
                    directories.add(parent.as_posix())
            shutil.copyfile(source, dest)
    six.write(copies / "character.json", description)
    six.write(ledger, {"source": str(root.resolve()), "directories": sorted(directories), "files": {**retained, **current}})
    return target.as_posix()


def record(root, what):
    """Where a run is noted a second time, outside the character's folder: a caller may tidy up there while it works."""
    return code_root / "output/six" / place_of(root) / "_running" / f"{component(what)}.json"


def note(root, what, path, run):
    """Write a run into the character's folder and beside the work; the second note goes once the run is collected."""
    _preflight(root, claim=not run["collected"])
    six.write(path, run)
    if run["collected"]:
        record(root, what).unlink(missing_ok=True)
    else:
        record(root, what).parent.mkdir(parents=True, exist_ok=True)
        six.write(record(root, what), {**run, "folder": str(root)})


def manifest_of(job, since):
    """The manifest of a job whose start was cut off before it could be written down."""
    for path in (runtime_home / "output/artpipe").glob("*/manifest.json"):
        try:
            if path.parent.stat().st_mtime >= since - 5 and json.loads(path.read_text(encoding="utf-8")).get("job_name") == job:
                return path.relative_to(runtime_home).as_posix()
        except (OSError, ValueError):
            continue
    return None


def living(root, what):
    """A run of this step that works, or has finished and waits to be collected, though the character's folder may not know it. One that ended otherwise is forgotten."""
    path = record(root, what)
    if not path.exists():
        return None
    _preflight(root)
    run, since = six.read(path), path.stat().st_mtime
    folder, job = Path(run.pop("folder")), run.pop("job", None)
    if folder != root and (folder / "character.json").exists():
        return None      # another folder with the same id; stage() says so
    until = time.monotonic() + (10 if time.time() - since < 60 else 0)
    while "manifest" not in run:
        if found := manifest_of(job, since):
            run["manifest"] = found
        elif time.monotonic() >= until:
            break
        else:
            time.sleep(1)
    if "manifest" in run and look(run).get("state") in (*ACTIVE, "ok"):
        return run
    path.unlink()
    return None


def found_again(root, what, path):
    """Take up a living run that the character's folder does not know. True when there is one."""
    if (path.exists() and not six.read(path)["collected"]) or not (run := living(root, what)):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    note(root, what, path, run)
    return True


def launch(root, what, steps, run):
    name = f"six-{re.sub(r'[^a-z0-9]+', '-', str(six.read(root / 'character.json')['id']).lower())}-{what}"
    n = 1
    while (runtime_home / f"data/artpipe/jobs/{name}-{n}.json").exists():
        n += 1
    answer = art("plan", "-", "--save", f"{name}-{n}", text=json.dumps({"steps": steps}))
    if not answer.get("ok"):
        return answer
    _preflight(root, claim=True)
    kept = record(root, what)
    kept.parent.mkdir(parents=True, exist_ok=True)
    six.write(kept, {**run, "folder": str(root), "job": f"{name}-{n}"})      # before the start: this command may be ended in the middle of it
    answer = art("run", f"{name}-{n}", "--detach")
    if not answer.get("manifest"):
        kept.unlink(missing_ok=True)
    return answer


def raw(root):
    """{object: digest of its raw shape}: what the fitting of step 6 has to work with"""
    place = root / six.STEPS[-1]
    return {p.parent.parent.name + ("" if p.parent.name == "_shape" else " fitting"): six.digest(p) for p in (*sorted(place.glob("*/_shape/surface.glb")), *sorted(place.glob("*/_fitting/color.glb")))}


def start(root, step):
    folder = root / step
    if not (code_root / RECIPES / f"{step}.json").exists():
        return {"ok": False, "say": f"{step} cannot start by itself yet: {RECIPES}/{step}.json is missing."}
    for need in json.loads((code_root / RECIPES / f"{step}.json").read_text(encoding="utf-8")).get("needs", []):
        if not any((root / f).exists() for f in (need["file"], *need.get("or", ()))):
            return {"ok": False, "say": f"{step} cannot start: {need['file']} is missing. {need['say']}"}
    if step == six.STEPS[1] and (lacks := lists_itself(root)):
        return {"ok": False, "say": f"{step} cannot start. {lacks}."}      # no try is spent on it
    folder.mkdir(exist_ok=True)
    past = six.read(folder / "_run.json") if (folder / "_run.json").exists() else {}
    source = six.files(root / six.STEPS[six.STEPS.index(step) - 1]) if step != six.STEPS[0] else {}
    own_input = {"shapes": raw(root), "seen": six.seen(root)} if step == six.STEPS[-1] else {}
    tries = past.get("tries", 0) + 1 if past.get("from", {}) == source and all(past.get(k) == v for k, v in own_input.items()) else 1      # new input, new count
    try:
        place = stage(root, step)
    except six.Fault as e:
        return {"ok": False, "say": f"{step} cannot start: {e}."}
    job = recipe(root, step, six.read(root / "character.json")["seed"] + 1000 * (tries - 1), place)
    if step == six.STEPS[0] and (question := sheet_choice(job["steps"])):
        return question
    run = {"tries": tries, "from": source, "deliver": job["deliver"], "own": job["own"], "collected": False, "started": time.time(), **own_input}
    answer = launch(root, step, job["steps"], run)
    if not answer.get("manifest"):
        return {"ok": False, "say": f"{step} did not start: {answer.get('error') or answer}"}
    note(root, step, folder / "_run.json", {"manifest": answer["manifest"], **run})
    return {"ok": True, "working": True, "say": f"{step} has started" + (f" (try {tries} of {six.TRIES})" if tries > 1 else "") + "." + (body_of_old(root) if step == six.STEPS[1] else "")}


def delivered(folder, step, run):
    """Every file the recipe hands over, with its place in the folder."""
    made, pairs = (runtime_home / run["manifest"]).parent, []
    for row in run["deliver"]:
        name = row["from"]
        source, inside = (made / name[1:], made) if name.startswith("@") else (code_root / name, code_root / "output/six")
        if not source.resolve().is_relative_to(inside.resolve()):
            raise six.Fault(f"the recipe of {step} takes {name}, which is neither from its run nor from {{root}}", "stop")
        if name.startswith("@") and "/" not in name:      # a bare @id is that step's main result
            rows_ = json.loads((made / "manifest.json").read_text(encoding="utf-8"))["steps"]
            source = made / name[1:] / next(r["outputs"]["primary"]["path"] for r in rows_ if r["id"] == name[1:])
        if source.is_dir():
            pairs += [(p, folder / row["to"] / p.relative_to(source)) for p in sorted(source.rglob("*")) if p.is_file()]
        elif source.is_file():
            pairs.append((source, folder / row["to"]))
        elif row.get("if_made"):
            continue
        else:
            raise six.Fault(f"the run of {step} did not deliver {row['from']}: the recipe names a wrong file", "stop")
    for _, target in pairs:
        if not target.resolve().is_relative_to(folder.resolve()):
            raise six.Fault(f"the recipe of {step} delivers outside its folder: {target.name}", "stop")
    return pairs


def collect(root, step, run):
    """Take the finished run's files into the step's folder; an older try moves to _old."""
    folder = root / step
    pairs = delivered(folder, step, run)
    old = six.files(folder)
    if old:
        n = 1
        while (folder / f"_old-{n}").exists():
            n += 1
        (folder / f"_old-{n}").mkdir()
        for name in [*old, *(f for f in ("step.json", "review.json") if (folder / f).exists())]:
            (folder / f"_old-{n}" / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).replace(folder / f"_old-{n}" / name)
        for refused in folder.glob("*/_rejected"):      # belongs to the reason of that try
            (folder / f"_old-{n}" / refused.parent.name).mkdir(parents=True, exist_ok=True)
            refused.replace(folder / f"_old-{n}" / refused.parent.name / "_rejected")
    own = {**run["own"], **({"seen": run["seen"]} if "seen" in run else {})}      # as it was when the run started
    for source, target in pairs:
        if target == folder / "step.json":      # a kind may hand over its own fields this way
            own.update(six.read(source))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    looks(folder)
    if step == "2-layers":
        import six_rows
        own = six_rows.keep(root, own)
    six.stamp(root, step, tries=run["tries"], **{**own, "run": Path(run["manifest"]).parent.name})


def _is_windows():
    return os.name == "nt"


@contextmanager
def alone(root):
    """Lock the character's folder and its ID until this call ends."""
    if not root.is_dir():
        yield True
        return
    try:
        _source(root)
        locks = destination(code_root, "output/six/_locks")
    except (OSError, ValueError) as error:
        raise six.Fault(str(error), "stop") from error
    try:
        path = locks / f"{place_of(root)}.lock"
    except (OSError, ValueError, KeyError, TypeError):
        path = None      # no readable character.json: the answer names that
    if path:
        try:
            unlinked(path)
        except ValueError as error:
            raise six.Fault(str(error), "stop") from error
    if _is_windows():
        from render_lock import file_lock

        folder_key = sha256(os.fsencode(os.path.normcase(root.resolve()))).hexdigest()
        with ExitStack() as stack:
            try:
                stack.enter_context(file_lock(locks / f".folder-{folder_key}.lock", blocking=False, track=False))
                if path is not None:
                    stack.enter_context(file_lock(path, blocking=False, track=False))
            except BlockingIOError:
                yield False
            else:
                yield True
        return

    import fcntl

    held = [os.open(root, os.O_RDONLY)]
    try:
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            held.append(os.open(path, os.O_RDWR | os.O_CREAT, 0o666))
        try:
            for handle in held:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            free = True
        except BlockingIOError:
            free = False
        yield free
    finally:
        for handle in held:
            os.close(handle)


def real_height(root, place):
    """Height in millimetres of a limb piece: its place in the front picture, seen through the camera of the sheet."""
    camera, rect = six.camera(root / "1-sheet"), max(place["views"]["000"]["placed_rects_xywh"], key=lambda r: r[3])
    return round(1000 * rect[3] * camera["distance_m"] / camera["views"]["0"]["focal_pixels"], 1)


def listed(root):
    """the rows of the figure, outermost first: as step 2 left them, else those of character.json"""
    source = root / "2-layers/step.json" if (root / "2-layers/step.json").exists() else root / "character.json"
    return six.read(source).get("layers", [])


def objects(root):
    """Objects that need a shape from drawings and have their pictures. Yields layer, pictures, folder; without pictures, what is missing."""
    rows = listed(root)
    for layer in rows:
        layer = {"form": "object", "views": "four", "pair": False, **layer, "straight": False}
        if layer.get("undrawn") or six.way(layer, rows) != "shape":      # grown from the body, built from its surface, or laid round it as a strip
            continue
        angles = ("000",) if six.front_fitting(layer) else {"two": ("000", "180")}.get(layer["views"], six.ANGLES)
        sides = [(side, a) for side, a in SIDES.items() if a in angles]
        given, folder = root / "2-layers" / layer["id"], root / "6-objects" / layer["id"] / "_shape"
        audit = given / "_work/isolation.json"
        if audit.is_file():
            discarded = {a for a, v in six.read(audit).items() if v.get("evidence_only")}
            if discarded.intersection(a for _, a in sides):
                yield layer, "a required view is placed evidence only", folder
                continue
        gone = set()
        if layer["form"] == "object":      # a side nobody can see gets the material beside it when the shape is painted
            try:
                gone = {a for a in six.hidden(given) if not (given / f"object_{a}.png").exists()}
            except six.Fault as e:
                yield layer, str(e), folder
                continue
            if lost := gone & {"000", "090"} & {a for _, a in sides}:
                yield layer, f"a shape needs the front and the own left side; {', '.join(sorted(lost))} is hidden", folder
                continue
            sides = [s for s in sides if s[1] not in gone]
        large = {side: given / f"_large/{a}.png" for side, a in sides}      # the same views drawn bigger, for small things
        pictures = {side: given / f"object_{a}.png" for side, a in sides}
        mirror = "left" if layer["pair"] else None
        if layer["form"] == "limb":      # never the placed pictures: a leg turned outwards shows no straight boot
            if not given.is_dir():
                continue
            try:
                place = six.straight(given / "_straight")
                layer |= {"views": "four", "pair": False, "straight": True, "ends": "both" if len(set(place["openings"])) == 2 else place["openings"][0],
                          "wall": place.get("wall_mm", 3), "height": real_height(root, place), "placement": place}
            except six.Fault as e:
                yield layer, str(e), folder
                continue
            yield {**layer, "mirror": mirror}, {side: given / f"_straight/{a}.png" for side, a in SIDES.items()}, folder
            continue
        if all(p.is_file() for p in large.values()):
            pictures, layer = large, {**layer, "pair": False}      # drawn large, one of a pair stands alone
        if all(p.is_file() for p in pictures.values()):
            yield {**layer, "mirror": mirror}, pictures, folder


def resume_shape(run, state):
    """Reattach successful prompts through retry, keeping seed and original inputs."""
    if (state.get("state") != "interrupted" or state.get("runner", {}).get("alive") is not False
            or state.get("prompt_status") != "success" or len(run.get("resumed", [])) >= six.TRIES):
        return None
    answer = art("retry", run["manifest"], "--detach")
    if not answer.get("manifest"):
        raise ValueError(f"Could not resume the saved shape. {answer.get('error', '')} Run ./art retry {run['manifest']}")
    return {**run, "manifest": answer["manifest"], "resumed": [*run.get("resumed", []), run["manifest"]]}


def shapes(root, new=True):
    """The shape of each object, one after the other. It needs nothing but the object's pictures, so it runs beside the steps before."""
    path, failed, waiting = code_root / RECIPES / "6-shapes.json", [], []
    if not path.exists() or not (root / "character.json").exists():
        return None
    _preflight(root)
    for layer, pictures, folder in objects(root):
        name = layer["id"]
        if isinstance(pictures, str):
            if not folder.is_dir() or (folder / "_run.json").exists():
                failed.append(f"{name}: {pictures}")
            continue
        seen = {side: six.digest(p) for side, p in pictures.items()}
        if "placement" in layer:
            seen["placement"] = six.digest(root / "2-layers" / name / "_straight/placement.json")
        found_again(root, f"shape-{name}", folder / "_run.json")
        run = six.read(folder / "_run.json") if (folder / "_run.json").exists() else None
        by_hand = folder / "shape.json"
        if run and run["collected"] and by_hand.exists() and by_hand.stat().st_mtime_ns > (folder / "_run.json").stat().st_mtime_ns:
            run = None      # somebody finished it after our last try
        ours = run is not None
        if run and run["pictures"] != seen and run["collected"]:
            run = None      # drawn anew: start afresh
        if run and not run["collected"]:
            state = look(run)
            resumed = resume_shape(run, state)
            if resumed:
                note(root, f"shape-{name}", folder / "_run.json", resumed)
                return {"ok": True, "working": True, "say": f"Resuming the saved shape of {name} with the original seed."}
            if state.get("state") in ACTIVE:
                return {"ok": True, "working": True, "say": f"The 3D shape of {name} is being made{far(root, None, run, state)}."}
            six.spend_run(root, "6-objects", runtime_home / run["manifest"], ended=True)
            fault, given_up = None if state.get("state") == "ok" else str(state.get("error") or state.get("state") or "its run is gone"), run["tries"] >= six.TRIES
            if fault and any(s.get("id") == "cut" and s.get("state") not in ("ok", None) for s in six.read(runtime_home / run["manifest"])["steps"]):
                given_up = True      # the pictures themselves were refused: only new ones help
            if not fault:
                try:
                    keep(folder, f"shape of {name}", run)
                    finish_rigid(root, layer, folder, fresh=True)
                except six.Fault as e:
                    fault, given_up = str(e), e.verdict == "stop"
            run = {**run, "collected": True, **({"fault": fault, "given_up": given_up} if fault else {})}
            note(root, f"shape-{name}", folder / "_run.json", run)
        if run and run.get("given_up"):
            failed.append(f"{name}: {run['fault']}")
        elif run and not run.get("fault"):
            continue
        elif ours or not folder.is_dir() or not any(p.name[0] != "_" for p in folder.iterdir()):      # else somebody works there by hand
            if plate(root, layer, folder, seen):
                continue
            if not new:
                waiting.append(name)
                continue
            tries = run["tries"] + 1 if run else 1
            faults = drawn_well(root, layer, pictures)
            answer = {"ok": False, "say": faults} if faults else begin(root, layer, pictures, folder, seen, tries, path)
            if answer.get("ok"):
                return answer
            folder.mkdir(parents=True, exist_ok=True)
            six.write(folder / "_run.json", {"pictures": seen, "tries": tries, "collected": True, "fault": answer["say"], "given_up": True})
            failed.append(f"{name}: {answer['say']}")
    if failed:
        return {"ok": False, "say": "No 3D shape for " + "; ".join(failed) + "."}
    return {"ok": True, "waits": True, "say": f"The 3D shapes of {', '.join(waiting)} wait, because --no-shapes was given."} if waiting else None


def drawn_well(root, layer, pictures):
    """What is wrong with the four drawings, in words: too little detail, widths, colours or material unlike the placed object."""
    import item_review
    if len(pictures) != 4:
        return ""
    found = item_review.review([pictures[s] for s in SIDES], [root / f"2-layers/{layer['id']}/object_{a}.png" for a in SIDES.values()], symmetric=bool(layer.get("symmetric")))
    return f"its drawings in 2-layers/{layer['id']} are refused. {' '.join(found['faults']).rstrip('.')}" if found["faults"] else ""


def to_see(folder):
    """The pictures of a step that somebody has to look at, as full paths; of one with layers those of every layer."""
    return [str(p) for p in sorted(folder.rglob("*.png")) if not any(part.startswith("_") for part in p.relative_to(folder).parts)]


def plate(root, layer, folder, seen):
    """A thin hard piece is built at once from its drawings, without a card. False when it is none: then the shape model has to make it."""
    if layer["kind"] != "hard" or not (layer.get("seat_on") or layer.get("surface_mount") or layer.get("views") == "flat"):
        return False
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix="_plate-") as scratch:
        fresh = Path(scratch) / "plate"
        done = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("item_plate.py")), str(root), layer["id"], "--dest", str(fresh)], capture_output=True, text=True)
        if done.returncode or not (fresh / "shape.json").exists():
            return False
        set_aside(folder)
        for p in sorted(fresh.iterdir()):
            p.replace(folder / p.name)
    six.write(folder / "shape.json", {**six.read(folder / "shape.json"), "mirror_side": layer["mirror"], "placement": layer.get("placement")})
    finish_rigid(root, layer, folder, fresh=True)
    six.write(folder / "_run.json", {"pictures": seen, "tries": 1, "collected": True, "plate": True})      # last: a shape.json newer than this counts as made by hand
    return True


def set_aside(folder):
    """The shape that lies there moves to _old-N."""
    folder.mkdir(parents=True, exist_ok=True)
    old = [p for p in folder.iterdir() if not p.name.startswith("_")]
    if old:
        aside = folder / f"_old-{1 + sum(p.name.startswith('_old-') for p in folder.iterdir())}"
        aside.mkdir()
        for p in old:
            p.replace(aside / p.name)


def split_jobs(layer,pictures,place,steps,deliver):
    """A matching transverse shadow on opposite cards warrants separate takes."""
    if not rigid(layer) or set(pictures)!=set(SIDES) or layer.get("pair"):
        return
    template = next((s for s in steps if s.get("kind")=="mesh"),None)
    if not template:
        return
    from PIL import Image
    import item_card_fit as fit
    import item_overlap
    cards=[]
    for key in SIDES:
        im=Image.open(pictures[key]).convert("RGBA")
        if not im.getbbox():
            return
        cards.append(im.crop(im.getbbox()))
    if item_overlap.inspect(cards)["plates"]!=2:
        return
    directory=code_root/place/"split"
    directory.mkdir(exist_ok=True)
    for angle,card in zip(SIDES.values(),cards):
        card.save(directory/f"{angle}.png")
    fit.split_cards(directory,directory)
    for name in ("upper","lower"):
        fit.register(directory/name)
        sources={key:(place/"split"/name/f"{angle}.png").as_posix() for key,angle in SIDES.items()}
        steps.append({**template,**sources,"id":name,"material":"clay"})
        deliver.append({"from":f"@{name}/surface.glb","to":f"{name}.glb"})


def begin(root, layer, pictures, folder, seen, tries, path):
    if six.way(layer, listed(root)) != "shape":
        raise six.Fault(f"{layer['id']} is grown on the body and gets no 3D shape job", "stop")
    c, recipe_ = six.read(root / "character.json"), json.loads(path.read_text(encoding="utf-8"))
    place = _preflight(root, claim=True) / "shapes" / component(layer["id"])
    destination(code_root, place)
    place = spare(code_root / place).relative_to(code_root)
    (code_root / place).mkdir(parents=True)
    folder.mkdir(parents=True, exist_ok=True)
    words = {**{k: v for k, v in c.items() if k != "steps"}, **layer, "layer": layer["id"], "seed": c["seed"] + 1000 * (tries - 1)}
    for side, picture in pictures.items():
        component(side)
        shutil.copyfile(picture, code_root / place / f"{side}.png")
        words[side] = (place / f"{side}.png").as_posix()
    gone = {} if layer["straight"] or layer["views"] != "four" else SIDES.keys() - pictures.keys()
    steps = [{k: v for k, v in s.items() if k not in gone} for s in rows(recipe_["steps"], words, ())]
    run = {"pictures": seen, "tries": tries, "seed": words["seed"], "mirror_side": layer["mirror"], "placement": layer.get("placement"), "collected": False, "started": time.time(),
           "deliver": list(rows(recipe_["deliver"], words, ()))}
    split_jobs(layer,pictures,place,steps,run["deliver"])
    answer = launch(root, f"shape-{layer['id']}", steps, run)
    if not answer.get("manifest"):
        return {"ok": False, "say": str(answer.get("error") or answer)}
    note(root, f"shape-{layer['id']}", folder / "_run.json", {"manifest": answer["manifest"], **run})
    return {"ok": True, "working": True, "say": f"The 3D shape of {layer['id']} has started" + (f" (try {tries} of {six.TRIES})" if tries > 1 else "") + "."}


def keep(folder, what, run):
    """Lay a finished shape into its folder and complete shape.json with the run, the seed and the size of the raw shape."""
    pairs = delivered(folder, what, run)
    set_aside(folder)
    for source, target in pairs:
        shutil.copyfile(source, target)
    doc, get = six.model(folder / "surface.glb")
    points = [get(p["attributes"]["POSITION"]) for m in doc["meshes"] for p in m["primitives"]]
    six.write(folder / "shape.json", {**six.read(folder / "shape.json"), "run": Path(run["manifest"]).parent.name, "seed": run["seed"], "mirror_side": run["mirror_side"], "placement": run.get("placement"),
                                      "frame": "Units of the raw shape, +Y up, +Z front, +X the figure's left. Scale and place it by the source boxes.",
                                      "bounds": [[min(float(q[:, k].min()) for q in points) for k in range(3)], [max(float(q[:, k].max()) for q in points) for k in range(3)]]})


def rigid(layer):
    return layer.get("form", "object") in ("limb", "object") and layer.get("kind") != "cloth"


def finish_rigid(root, layer, folder, fresh=False):
    """Store the untouched shape and regenerate only the finish, never a new seed."""
    from tempfile import TemporaryDirectory

    if not rigid(layer):
        return
    raw = folder / "_raw"
    if fresh and raw.exists():
        raw.rename(folder / f"_raw-{time.time_ns()}")
    if not raw.exists():
        with TemporaryDirectory(dir=folder) as scratch:
            saved = Path(scratch) / "raw"
            saved.mkdir()
            for path in folder.iterdir():
                if path.is_file() and not path.name.startswith("_"):
                    shutil.copy2(path, saved / path.name)
            saved.rename(raw)
    info = six.read(raw / "shape.json") if (raw / "shape.json").exists() else {}
    if info.get("method") == "plate" and info.get("plate"):
        return {"kind": "supported_plate"}
    with TemporaryDirectory(dir=folder) as scratch:
        trial = Path(scratch) / "finish"
        try:
            import item_rigid
            report = item_rigid.finish_layer(root, layer, raw, trial)
        except (ValueError, RuntimeError, ArithmeticError, OSError, KeyError, IndexError, ImportError) as exc:
            report = {"kind": "raw", "open": [f"Kept raw shape. {type(exc).__name__} {exc}"]}
            trial = raw
        for path in trial.iterdir():
            if path.name != "shape.json" and path.is_file():
                shutil.copyfile(path, Path(scratch) / path.name)
                (Path(scratch) / path.name).replace(folder / path.name)
        if trial != raw and (folder / "painted.glb").exists():
            shutil.copyfile(folder / "color.glb", folder / "painted.glb")
        info["finish"] = report
        if "bounds" in report:
            info["bounds"] = report["bounds"]
        six.write(folder / "shape.json", info)
        return report


def finish_existing(root):
    """Explicit replay for stored shapes, including those imported before the six steps."""
    finished, missing = {}, []
    with alone(root) as mine:
        if not mine:
            return {"ok": False, "say": "Another call is working on this folder."}
        _preflight(root)
        for layer, _, folder in objects(root):
            if (folder / "_run.json").exists() and not six.read(folder / "_run.json").get("collected"):
                missing.append(layer["id"])
                continue
            if not rigid(layer):
                continue
            if not any((base / "surface.glb").exists() for base in (folder, folder / "_raw")):
                missing.append(layer["id"])
                continue
            stamp = folder / "_run.json"
            automatic = stamp.exists() and (not (folder / "shape.json").exists() or (folder / "shape.json").stat().st_mtime_ns <= stamp.stat().st_mtime_ns)
            finished[layer["id"]] = finish_rigid(root, layer, folder)
            if automatic:
                stamp.touch()      # preserve automatic invalidation when the drawings change
    return {"ok": bool(finished) and not missing, "finished": finished, "missing": missing,
            "say": f"Finished {len(finished)} stored shapes. Missing {len(missing)}."}


def look(run):
    """State of a run. An answer without a state says nothing about the run, so it never counts as a failed try."""
    state = art("status", run["manifest"], card=False)
    if state.get("state") or not (runtime_home / run["manifest"]).exists():
        return state
    raise ValueError(f"The state of {run['manifest']} could not be read: {state.get('error') or state}. Nothing was changed; call again.")


def newest(places):
    return max((p.stat().st_mtime for d in places if d.is_dir() for p in d.rglob("*") if p.is_file()), default=time.time())


def views_drawn(work, since):
    """'view 3 of 8' of a reference sheet"""
    books = [p for p in work.glob("_sheet/*/progress.json") if p.stat().st_mtime >= since]
    book = six.read(max(books, key=lambda p: p.stat().st_mtime)) if books else {"seeds": {}}
    done, warned = len(book["seeds"]), f" ({book['front_light'].rstrip('.')})" if book.get("front_light") else ""
    return (f"view {done + 1} of 8" if done < 8 else "all 8 views are drawn, the sheet is being checked") + warned


def layers_off(work):
    """'layer 2 of 9, view 180': the first layer that still lacks a picture without it"""
    books = sorted(work.glob("_undress/*/figure.json"), key=lambda p: p.stat().st_mtime)
    if not books:
        return "the layers are being prepared"
    layers = six.read(books[-1])["layers"]
    for n, layer in enumerate(layers, 1):
        for a in six.ANGLES:
            if not (books[-1].parent / "2-layers" / layer["id"] / f"without_{a}.png").exists():
                return f"layer {n} of {len(layers)}, view {a}"
    return f"all {len(layers)} layers are off, the pieces are being drawn whole and checked"


def part(root, step, run):
    """How far a working run is, from the files it has written; empty when they tell nothing."""
    work = code_root / "output/six" / place_of(root)
    try:
        rows_ = six.read(runtime_home / run["manifest"])["steps"]
        n, now = next(((n, r.get("id")) for n, r in enumerate(rows_, 1) if r.get("state") not in ("ok", "skipped")), (len(rows_), None))
        if step == six.STEPS[0]:
            return views_drawn(work, run.get("started", 0))
        if step == six.STEPS[1] and now in ("list", "body", "off"):
            return {"list": "the list of clothes", "body": "the grey body"}.get(now) or layers_off(work)
        return f"part {n} of {len(rows_)}" if len(rows_) > 1 else ""
    except (OSError, ValueError, KeyError, TypeError):
        return ""      # a file that is just being written


def far(root, step, run, state):
    """How far a run is, how long ago it wrote its last file, and what the caller should do."""
    minutes = int((time.time() - newest([(runtime_home / run["manifest"]).parent, code_root / "output/six" / place_of(root)])) / 60)
    last = f"the last new file came {minutes} minute{'s' * (minutes != 1)} ago" if minutes else "the last new file came less than a minute ago"
    if state["state"] != "running":
        return f" ({state['state']}): it waits for its turn, {last}. {ONLY_WAIT}"
    at = part(root, step, run)
    if minutes >= SILENT:      # nobody else would notice
        return f" (running): {at + ', ' if at else ''}no new file for {minutes} minutes: unless it waits for the card, it stands still and a person must look. Do not start it again"
    return f" (running): {at + ', ' if at else ''}{last}. {ONLY_WAIT}"


def stopped(root, step, why):
    return {"ok": False, "say": f"Stopped at {step}: {why}. A person must decide.",
            "after_that": f"When the cause is mended: ./art character {root} --again {step}"}


def again(root, step, keep_body=False):
    """Forget the tries of a stopped step. Its files and costs stay; the next start moves them to _old.
    keep_body: the points of the present model stay below the neck, only head, hands and paint are made anew."""
    root = Path(root).expanduser().absolute()
    if step not in six.STEPS:
        raise ValueError("Choose a character step to repeat")
    with alone(root) as mine:
        if not mine:
            raise ValueError("Another call is working on this folder.")
        if not _preflight(root):
            raise six.Fault("character.json is missing", "stop")
        _again(root, step, keep_body)


def _again(root, step, keep_body):
    from six_rows import check_list
    folder = root / step
    listed = code_root / "output/six" / place_of(root) / "_wardrobe/list.json"
    retire_list = step == "2-layers" and listed.exists()
    finish = check_list(listed) if retire_list else None
    kept = next((p for p in (folder, root / "_model") if all((p / f"model.{k}").exists() for k in ("glb", "npz"))), None)      # _model: from a repeat that did not finish
    if keep_body and (step != "4-model" or not kept):
        raise ValueError("--keep-body belongs to --again 4-model and needs the model.glb and model.npz of the body to keep")
    found_again(root, step, folder / "_run.json")
    if (folder / "_run.json").exists() and not (run := six.read(folder / "_run.json"))["collected"] and look(run).get("state") in ACTIVE:
        raise ValueError(f"{step} is still being made. {ONLY_WAIT}: ./art character {root} --wait {WAIT}")
    if step == "4-model" and not (keep_body and kept != folder):
        if (root / "_model").exists():
            (root / "_model").rename(spare(root / "_model-before"))
        if keep_body:
            (root / "_model").mkdir()
            for k in ("glb", "npz"):
                shutil.copyfile(folder / f"model.{k}", root / f"_model/model.{k}")
    (folder / "_run.json").unlink(missing_ok=True)
    record(root, step).unlink(missing_ok=True)
    if retire_list:
        listed.rename(spare(listed.with_name("list-before.json")))         # the list may be what was wrong: the vision model is asked anew
        if finish:
            finish()
    if step == six.STEPS[-1]:
        for failed in folder.glob("*/_shape/_run.json"):
            if six.read(failed).get("fault"):
                six.write(failed, {**six.read(failed), "tries": 0, "given_up": False})
    if (folder / "step.json").exists():
        six.write(folder / "step.json", {**six.read(folder / "step.json"), "tries": 0})
    if (folder / "step.json").exists():      # what somebody had accepted gives way only here, and what nobody has looked at yet too
        if (folder / "review.json").exists():
            shutil.copyfile(folder / "review.json", spare(folder / "_review-before.json"))
        six.review(root, step, "retry", "--again", f"{step} is to be made again")


def take(root, step, why):
    """Take a repair over, unless a run is working with this step's files."""
    if step not in six.STEPS:
        raise ValueError(f"Give --take a step ({', '.join(six.STEPS)}) and one sentence on what was repaired")
    with alone(root) as mine:
        if not mine:
            raise ValueError("Another call is just looking at this folder. Try again in a moment")
        _preflight(root)
        for name in six.STEPS[six.STEPS.index(step):]:
            path = root / name / "_run.json"
            found_again(root, name, path)
            if path.exists() and not six.read(path).get("collected"):
                raise ValueError(f"{name} is being made from the present files. Call ./art character {root} --wait {WAIT} until it is finished, then take the repair over")
        return six.take(root, step, why)


def fixed(step):
    """True when a step's recipe takes no new seed: from the same files it makes the same again."""
    path = code_root / RECIPES / f"{step}.json"
    return path.exists() and "{seed}" not in path.read_text(encoding="utf-8")


def passed_by(folder):
    """Who looked at a step and let it pass; empty when nobody did."""
    said = six.read(folder / "review.json") if (folder / "review.json").exists() else {}
    return str(said.get("by") or "somebody") if said.get("verdict") == "pass" else ""


def go(root, new_shapes=True):
    """One look at the folder and at most one new run. Call it again until all steps pass."""
    root = Path(root).expanduser().absolute()
    try:
        with alone(root) as mine:
            if not mine:
                return {"ok": True, "working": True, "say": "Another call is just looking at this folder. Only wait, then run the line under next.", "next": f"./art character {root} --wait {WAIT}"}
            _preflight(root)
            return turn(root, new_shapes)
    except six.Fault as error:
        return {"ok": False, "say": str(error)}


def turn(root, new_shapes=True):
    done, answer, later = six.gather(root), None, ""
    whole = held.on()
    step, again_ = done[-1]["step"], ""
    while answer is None:
        last, side = done[-1], None
        step, folder = last["step"], root / last["step"]
        if last["verdict"] != "pass" and found_again(root, step, folder / "_run.json"):
            again_ = f"A run of {step} that this folder no longer knew was found and taken up again. "
        run = six.read(folder / "_run.json") if (folder / "_run.json").exists() else None
        if last["verdict"] == "pass":
            name = six.read(root / "character.json")["id"]
            answer = {"ok": True, "say": f"All six steps of {name} pass." if whole else
                      f"The drawings, the layers and the plain figure of {name} pass. The character ends here: {held.SAID}."}
        elif run and not run["collected"]:
            state = look(run)
            if state.get("state") in ACTIVE:
                answer = {"ok": True, "working": True, "say": f"{again_}{step} is still being made{far(root, step, run, state)}."}
            else:
                six.spend_run(root, step, runtime_home / run["manifest"], ended=True)
                given_up = run["tries"] >= six.TRIES
                fault = None if state.get("state") == "ok" else f"{step} failed: {state.get('error') or state.get('state') or 'its run is gone'}"
                if not fault:
                    try:
                        collect(root, step, run)
                    except six.Fault as e:
                        fault, given_up = str(e), e.verdict == "stop"      # the same recipe would fail the same way
                note(root, step, folder / "_run.json", {**run, "collected": True, **({"fault": fault, "given_up": given_up} if fault else {})})
                if not fault:
                    done = six.gather(root)
                    continue
                if given_up:
                    answer = stopped(root, step, fault)
                else:
                    answer = start(root, step)
                    answer["say"] = f"{fault}. " + answer["say"]
        elif last["need"] == "person":
            answer = stopped(root, step, last["reason"])
        elif run and run.get("given_up"):
            answer = stopped(root, step, run["fault"])
        elif last["need"] == "look":
            answer = {"ok": True, "say": f"{last['reason']}. {step} is NOT done yet. A person or a large model has to look at every picture under look at full size, then run the line under next with a name and what was seen. "
                                         "If you are a small local model, do not do this yourself: stop here and ask your user for it.",
                      "look": to_see(folder), "next": f"./art character {root} --review {step} pass \"YOUR NAME\" \"WHAT YOU SAW\"",
                      "or": "Write retry instead of pass when something is wrong, or stop when a person must decide."}
            if small := [str(p) for p in (folder / "look.jpg", *sorted(folder.glob("[!_]*/look.jpg"))) if p.is_file()]:
                answer["look_small"] = small      # for a window that takes no large picture
            own = six.read(folder / "step.json") if step in (six.STEPS[0], six.STEPS[-1]) else {}
            if step == six.STEPS[0] and own.get("to_check"):
                answer["to_check"] = own["to_check"]
                answer["say"] = f"{step} needs a look: {' '.join(own['to_check'])} " + answer["say"]
            if step == six.STEPS[0] and own.get("front_things"):
                answer["things"] = own["front_things"]
                answer["say"] += (f" things is the list all views are drawn from, {folder / 'things.jpg'} shows each at its place. If a line is wrong: copy {folder / 'things.json'} and {folder / 'view_000.png'} (as front.png) into "
                                  f"{root / '_given'}, correct things.json there and start again with ./art character {root} --again {step}. Your list then counts, not the model's.")
            own = own if step == six.STEPS[-1] else {}
            if own.get("marks"):
                import six_marks      # needs numpy; planning works without it
                if six_marks.fits(root, own["marks"]) and own["marks"]["lines"]:
                    answer["marks"] = own["marks"]["lines"]
                    answer["say"] += " marks names what was measured on the dressed figure, a missing piece first."
            found = own.get("look_here")
            if found and found.get("rows"):
                import six_eye      # needs numpy; planning works without it
                if six_eye.fits(root, found):
                    answer["look_here"] = six_eye.lines(found)[:12]
                    answer["say"] += " look_here names the places where the vision model sees a difference from the drawings. It may be wrong: check each one yourself."
            if step == "4-model":      # no measured row sees this
                c = six.read(root / "character.json")
                answer["ask"] = f"Do the build and the apparent age of the plain dummy fit the brief: {c['words']}, {c['age']} years old? If it looks younger or slighter than the drawings, write retry; nothing may be dressed on it."
        elif last["need"] == "stamp":
            answer = {"ok": False, "say": f"{last['reason']}."}
        elif step == six.STEPS[-1] and (side := shapes(root, new_shapes)) and (side.get("working") or not (code_root / RECIPES / f"{step}.json").exists()):
            answer = side if side["ok"] else stopped(root, step, side["say"].rstrip("."))
        elif who := passed_by(folder):      # its files are work somebody accepted; a check that has changed must not cost them
            answer = {"ok": False, "say": f"{who} looked at {step} and let it pass, but it does not hold any more: {last['reason']}. It is not made again by itself. A person must decide.",
                      "after_that": f"Mend the cause, or make {step} again: ./art character {root} --again {step}"}
        elif step == six.STEPS[-1] and run and not run.get("fault") and run.get("shapes") == raw(root) and run.get("seen", six.seen(root)) == six.seen(root) and run.get("from") == six.files(root / six.STEPS[-2]):
            answer = stopped(root, step, f"{last['reason'].rstrip('.')}. {side['say'] if side else ''} Nothing new has come since the last fitting".replace("  ", " "))      # it starts again as soon as a shape comes
        elif run and not run.get("fault") and fixed(step) and run.get("from", {}) == (six.files(root / six.STEPS[six.STEPS.index(step) - 1]) if step != six.STEPS[0] else {}):
            answer = stopped(root, step, f"{last['reason']}. {step} takes no new seed, so another try would give the same")
        else:
            answer = start(root, step)
            if not answer["ok"] and not last["reason"].endswith("has not been made yet"):
                answer["say"] = f"{last['reason']}. {answer['say']}"
    if whole and step != six.STEPS[-1] and not answer.get("working") and (side := shapes(root, new_shapes)):
        later = "" if side["ok"] else f"Nothing to do with {step}; {six.STEPS[-1]} will need it: {side['say']}"
        if side["ok"]:
            answer = {**answer, "say": f"{answer['say']} Meanwhile: {side['say']}"}
        elif "after_that" not in answer and not (done[-1].get("need") == "stamp" and (root / step / "step.json").exists()):      # what holds the character up now comes alone; the page shows both
            answer = {**answer, "later": later}
        if side["ok"] and not side.get("waits") and "next" not in answer:
            answer |= {"ok": True, "working": True}
    if whole and step != six.STEPS[-1] and "after_that" not in answer and done[-1].get("need") != "stamp":
        if orphans := [name for name, why in six.absent(root).items() if "by itself" in why and "nothing makes" in why]:
            answer["later"] = f"{answer.get('later', '')} {six.STEPS[-1]} still has no object for {', '.join(orphans)}, and nothing makes them by itself.".strip()
    if waiting := [s for s in six.made() if (root / s / "_new").is_dir()]:
        answer["later"] = f"{answer.get('later', '')} {', '.join(f'{s}/_new' for s in waiting)} holds a repair that nobody has taken over yet: --take {waiting[0]} \"WHAT WAS REPAIRED\".".strip()
    if answer.get("working"):
        answer["next"] = f"./art character {root} --wait {WAIT}" + ("" if new_shapes else " --no-shapes")
    page = six_page.write(root, done, f"{answer['say']} {later}".strip()) if (root / "character.json").exists() else None
    return {**answer, "passed": [r["step"] for r in done if r["verdict"] == "pass"], **({"page": str(page)} if page else {})}


def add_parser(sub):
    whole = held.on()
    only = lambda words: words if whole else argparse.SUPPRESS
    p = sub.add_parser("character", help="make one character in six steps: call it again until all steps pass" if whole else
                       "draw one character: all sides, its layers and the plain figure; call it again until all steps pass")
    p.add_argument("folder", help="the character's folder with character.json")
    p.add_argument("--wait", type=int, default=0, metavar="SECONDS", help="wait up to this long for the running step, then say how far it is")
    p.add_argument("--finish-shapes", action="store_true", help=only("repeat just the rigid finish of step 6 on stored shapes"))
    p.add_argument("--no-shapes", action="store_true", help=only("start no 3D shapes of objects now, for quiet hours; everything else goes on"))
    p.add_argument("--again", choices=six.STEPS, metavar="STEP", help="let a stopped step start again after its cause is mended")
    p.add_argument("--keep-body", action="store_true", help=only("with --again 4-model: the body stays point for point, only head, hands and paint are made anew"))
    p.add_argument("--take", nargs=2, metavar=("STEP", "WHY"), help="take over a repair that lies in STEP/_new and keep the old files")
    p.add_argument("--rows", action="store_true", help="print the list of clothes, doubtful rows first; starts nothing")
    p.add_argument("--fix", nargs=2, metavar=("ROW", "WORDS"), help="correct one row, for example --fix feather \"over=hat\"; starts nothing")
    p.add_argument("--review", nargs=4, metavar=("STEP", "VERDICT", "BY", "REASON"), help="record what was seen: pass, retry or stop")


def command(args):
    if os.name == "nt":
        raise ValueError("The character command is unavailable on Windows.")
    root = Path(args.folder).expanduser().absolute()
    asked = [step for step in (args.again, *(args.take or ())[:1], *(args.review or ())[:1]) if step]
    held.refuse(["finish_shapes" if getattr(args, "finish_shapes", False) is True or args.keep_body else None, *asked],
                {"finish_shapes", *six.STEPS[held.STEPS:]})
    if args.review or args.fix:
        _preflight(root)
    if getattr(args, "finish_shapes", False) is True:
        if args.take or args.review or args.again:
            raise ValueError("Run --finish-shapes separately from --take, --review and --again")
        return finish_existing(root)
    if args.rows or args.fix:
        import six_rows
        said = six_rows.fix(root, *args.fix) if args.fix else ""
        answer = six_rows.listed(root)
        return {**answer, "say": f"{said} {answer['say']}".strip()}
    taken = take(root, *args.take) if args.take else ""
    if args.review:
        step, verdict, by, reason = args.review
        if step not in six.STEPS or verdict not in ("pass", "retry", "stop"):
            raise ValueError(f"Give --review a step ({', '.join(six.STEPS)}), then pass, retry or stop, a name and one sentence")
        six.review(root, step, verdict, by, reason)
    if args.keep_body and not args.again:
        raise ValueError("--keep-body belongs to --again 4-model")
    if args.again:
        again(root, args.again, args.keep_body)
    end = time.monotonic() + args.wait
    answer = go(root, not args.no_shapes)
    took = 0
    while answer.get("working") and (left := end - time.monotonic()) > took:      # no look that would end after the time given
        time.sleep(min(5, left - took))
        before = time.monotonic()
        answer = go(root, not args.no_shapes)
        took = max(took, time.monotonic() - before)
    return {**answer, "say": f"{taken} {answer['say']}"} if taken else answer
