"""One page per character, made from its folder: the six steps in pictures, their verdicts, repairs and costs."""
from html import escape
from pathlib import Path

import six_steps as six

TITLES = dict(zip(six.STEPS, ("1 Drawings from all sides", "2 Taken off, layer by layer", "3 The plain figure", "4 One 3D model", "5 Bones and face", "6 Every object in 3D")))
STYLE = """body{font:16px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1500px;padding:0 20px;color:#1c1f24;background:#fff}
h1{margin:0}h2{margin:34px 0 4px}h3{margin:14px 0 4px;font-size:16px}.row{display:flex;flex-wrap:wrap;gap:8px}
figure{margin:0;background:#c9cacc}figure img{display:block;height:250px}figcaption{font-size:13px;padding:2px 6px;background:#fff}
.pass{color:#17683a}.retry{color:#8a5a00}.stop{color:#a11d1d}.open{color:#5a6068}table{border-collapse:collapse;margin:10px 0}
td,th{border:1px solid #c8ccd2;padding:4px 10px;text-align:right}td:first-child,th:first-child{text-align:left}"""


def small(root, file):
    """A light copy of a picture for the page, made again only when the picture is newer."""
    from PIL import Image
    target = root / "_page" / (file.relative_to(root).as_posix().replace("/", "__").rsplit(".", 1)[0] + ".jpg")
    if not target.exists() or target.stat().st_mtime < file.stat().st_mtime:
        target.parent.mkdir(exist_ok=True)
        with Image.open(file) as im:
            im = im.convert("RGBA")
            im.thumbnail((900, 600))
            back = Image.new("RGBA", im.size, "#c9cacc")
            back.alpha_composite(im)
            back.convert("RGB").save(target, quality=88)
    return target.relative_to(root).as_posix()


def pictures(root, files):
    out = []
    for f in files:
        if f.is_file():
            try:
                out.append(f'<figure><a href="{escape(f.relative_to(root).as_posix())}"><img src="{escape(small(root, f))}" alt="{escape(f.stem)}"></a>'
                           f"<figcaption>{escape(f.stem.replace('_', ' '))}</figcaption></figure>")
            except OSError:
                out.append(f"<figure><figcaption>{escape(f.name)} cannot be read</figcaption></figure>")
    return f'<div class="row">{"".join(out)}</div>' if out else ""


def straight(root, folder):
    drawn = pictures(root, [folder / f"{a}.png" for a in six.ANGLES])
    return f"<p>In its own straight position, for the shape:</p>{drawn}" if drawn else "<p>Its straight position has not been drawn yet.</p>"


def refused(root, folder):
    drawn = pictures(root, [folder / f"object_{a}.png" for a in six.ANGLES])
    return f"<p>Drawn, but refused for this reason. Not used:</p>{drawn}" if drawn else ""


def shown(root, step):
    d, turn = root / step, lambda name, angles=six.ANGLES: [d / f"{name}_{a}.png" for a in angles]
    if step == "1-sheet":
        return pictures(root, turn("view", six.TURN))
    if step == "2-layers":
        known = six.read((d if (d / "step.json").exists() else root) / ("step.json" if (d / "step.json").exists() else "character.json")).get("layers", [])
        rows = known + [{"id": p.name} for p in sorted(d.iterdir()) if p.is_dir() and p.name[0] != "_" and p.name not in {r["id"] for r in known}]
        return "".join(f"<h3>{escape(str(r.get('name', r['id'])))}{escape(', ' + r['material']) if r.get('material') else ''}</h3>"
                       + (f"<p><b>No drawing of it alone:</b> {escape(str(r['undrawn']).rstrip('.'))}.</p>" + refused(root, d / r["id"] / "_rejected") if r.get("undrawn") else "")
                       + ({"close": "<p>Skin-tight: no shape from drawings, it is built from the surface of the body.</p>",
                           "beard": "<p>A beard: no shape from drawings, it is built on the face.</p>",
                           "hair": "<p>Hair as a cap with locks: no shape from drawings, it is built on the head.</p>",
                           "band": "<p>A strip: no shape from drawings, it is laid round the figure.</p>"}.get(r.get("form"), ""))
                       + pictures(root, [d / r["id"] / f"{k}_{a}.png" for k in ("object", "without", "outline") for a in six.ANGLES] + [d / r["id"] / f"{n}.png" for n in ("back", "palm", "outline_back", "outline_palm", "sample", "cap", "lock", "strip", "fitting_000", "fitting_090")])
                       + (straight(root, d / r["id"] / "_straight") if r.get("form") == "limb" else "") for r in rows if (d / r["id"]).is_dir())
    if step == "3-base":
        return pictures(root, turn("base"))
    if step == "4-model":
        return pictures(root, turn("render"))
    poses = [d / f"pose_{p}_{a}.png" for p in six.POSES for a in ("000", "090")]
    return pictures(root, (turn("turn", six.TURN) if step == "6-objects" else []) + poses)


def table(root):
    rows, show = [], lambda v, unit="": "not recorded" if v is None else f"{v:,.0f}{unit}"
    total = {"made": 0, "card_seconds": 0, "processor_seconds": 0}
    for step in six.made():
        c = six.cost(root / step)
        if c:
            for k in total:
                total[k] += c[k]
            rows.append(f"<tr><td>{TITLES[step]}</td><td>{c['made']}</td><td>{show(c['card_seconds'])}</td><td>{show(c['processor_seconds'])}</td>"
                        f"<td>{show(c['card_peak_mib'] and c['card_peak_mib'] / 1024, ' GiB') if c['card_seconds'] else 'none'}</td>"
                        f"<td>{'not recorded' if c['memory_peak_mib'] is None else format(c['memory_peak_mib'] / 1024, '.1f') + ' GiB'}</td><td>{escape(', '.join(c['cards'])) or 'none'}</td></tr>")
        else:
            rows.append(f'<tr><td>{TITLES[step]}</td><td colspan="6">not recorded</td></tr>')
    rows.append(f"<tr><td>Together</td>{''.join(f'<td>{show(v)}</td>' for v in total.values())}<td></td><td></td><td></td></tr>")
    return ("<h2>What it cost</h2><table><tr><th>Step</th><th>Pictures or shapes, with retries</th><th>Seconds on the card</th><th>Seconds on the processor</th>"
            f"<th>Most card memory</th><th>Most main memory</th><th>Card</th></tr>{''.join(rows)}</table><p>Waiting for a free card is not counted. "
            "For runs of Artpipe the card memory is what the whole card held, and the processor time is the clock time of the parts outside the picture server.</p>")


def plain(value):
    """What a step left open, in words instead of brackets."""
    if isinstance(value, dict):
        return "; ".join(f"{k}: {plain(v)}" for k, v in value.items())
    return ", ".join(plain(v) for v in value) if isinstance(value, list) else str(value)


def corrected(root):
    """Where step 4 moved the camera, a drawing did not stand where the sheet said; where it left a view out, no camera helped."""
    own = six.read(root / "4-model/step.json") if (root / "4-model/step.json").exists() else {}
    return [f"View {a}: draw again. No allowed camera makes the drawing fit, so the model was built from the other views." for a in own.get("left_out") or []] + moved(root) + high(root)


def moved(root):
    if six.last_camera(root).name != "4-model" or not (root / "3-base/camera.json").exists():
        return []
    old, new = (six.read(root / d / "camera.json") for d in ("3-base", "4-model"))
    old, new = old["views"], new.get("base_views", new["views"])
    return [f"The camera of view {a} was corrected: middle_row {old[a]['middle_row']:.0f} to {v['middle_row']:.0f}, axis_column {old[a]['axis_column']:.0f} to "
            f"{v['axis_column']:.0f}, lens {v['focal_pixels'] / old[a]['focal_pixels'] - 1:+.1%}." for a, v in new.items() if a in old and v != old[a]]


def high(root):
    folder = root / "4-model"
    if not (folder / "model.glb").exists() or "base_views" not in (six.read(folder / "camera.json") if (folder / "camera.json").exists() else {}):
        return []
    try:
        room = six.crown_room(root, folder)["000"]
    except six.Fault:      # the step's own check names what is broken
        return []
    return [f"The model's crown lies {room:.0f} pixels below the top of the drawn figure at the front. That is right under a hat or high hair, else the lens is wrong."] if room > six.HIGH else []


def more(root, step):
    if step == "6-objects":
        return [f"{name}: {why}." for name, why in six.absent(root).items()]
    return corrected(root) if step == "4-model" else []


def repaired(own):
    """Input that was repaired after this step was made and left it valid."""
    return [f"{x['step']} was repaired afterwards ({x['why']}). Its outline moved {x['outline_moved_px']} pixels at most, so this step stays valid; its colours are still the older ones."
            for x in own.get("input_changed") or []]


def left_open(own, more=()):
    rows = own.get("open") or []
    rows = [f"{k}: {plain(v)}" for k, v in rows.items()] if isinstance(rows, dict) else [plain(x) for x in rows]
    rows += more
    return f"<p>Left open by the step, look here first:</p><ul>{''.join(f'<li>{escape(r)}</li>' for r in rows)}</ul>" if rows else ""


def disagree(own):
    """which drawings contradict each other and which the model misses, in the one form of all steps"""
    def line(r):
        much = "" if r.get("difference") is None else f" ({r['difference']} {r.get('unit') or ''}, limit {r.get('limit')})".replace(" ,", ",")
        return f"<li>View {escape(' and '.join(map(str, r.get('views') or ['?'])))}, {escape(str(r.get('place', '')))}: {escape(str(r.get('what', '')))}{escape(much)}</li>"
    out = ""
    for key, head in (("drawings_disagree", "Drawings that contradict each other"), ("model_misses", "The model misses these drawings")):
        if rows := [r for r in own.get(key) or [] if isinstance(r, dict)]:
            out += f"<p><b>Needs review.</b> {head}:</p><ul>{''.join(map(line, rows))}</ul>"
    return out


def marks(root, own):
    """What was measured on the dressed figure, a missing piece first. Places to look at, never a verdict."""
    found = own.get("marks")
    if not found:
        return ""
    import six_marks      # needs numpy; planning works without it
    if not six_marks.fits(root, found):
        return "<p>The measured marks belong to an older dressed figure. Measure again: <code>python tools/artpipe/six_marks.py FOLDER</code></p>"
    if not found["lines"]:
        return "<p>Measured: every piece of the list is on the figure, the head's paint is still there, no band stands off, no hair end dissolves.</p>"
    return "<p><b>Measured on the dressed figure.</b></p><ul>" + "".join(f"<li>{escape(r)}</li>" for r in found["lines"]) + "</ul>"


def look_here(root, own, most=12):
    """Where the vision model sees a difference from the drawings. Hints for whoever looks, never a verdict."""
    found = own.get("look_here")
    if not found:
        return ""
    import six_eye      # needs numpy; planning works without it
    if not six_eye.fits(root, found):
        return "<p>What the vision model said belongs to older pictures. Ask it again: <code>python tools/artpipe/six_eye.py FOLDER</code></p>"
    rows, item = six_eye.lines(found), lambda part: "".join(f"<li>{escape(r)}</li>" for r in part)
    why = f" {escape(found['why'][:1].upper() + found['why'][1:])}." if found.get("why") else ""
    head = f"<p><b>Look here, worst first.</b> The vision model compared the figure with its drawings and answered {found['answered']} of {found.get('of', found['asked'])} questions.{why} It decides nothing and is sometimes wrong.</p>"
    return head + (f"<ul>{item(rows[:most])}</ul>" if rows else "") + (f"<details><summary>{len(rows) - most} more</summary><ul>{item(rows[most:])}</ul></details>" if rows[most:] else "")


def preflight(root):
    """Check the shared page and the private thumbnail tree before rebuilding either."""
    from owned_paths import recorded_files, report_folder
    page = recorded_files(root, "character-page", ["page.html"])
    previews = report_folder(root / "_page", "character-previews", create=False)
    return page, previews


def write(root, rows, say):
    root = Path(root)
    finish, previews = preflight(root)
    c, verdicts, body = six.read(root / "character.json"), {r["step"]: r for r in rows}, []
    for step in six.made():
        r = verdicts.get(step, {"verdict": "open", "reason": "Waits for the step before."})
        if r["reason"].endswith("has not been made yet"):
            r = {"verdict": "open", "reason": "Not made yet."}
        own = six.read(root / step / "step.json") if (root / step / "step.json").exists() else {}
        repairs = "".join(f"<li>{escape(str(x))}</li>" for x in own.get("repairs", []))
        body.append(f'<h2>{TITLES[step]}</h2><p><b class="{r["verdict"]}">{r["verdict"]}</b> {escape(r["reason"])}</p>'
                    + (f"<p>Mended by hand, a fault of this step:</p><ul>{repairs}</ul>" if repairs else "") + disagree(own) + left_open(own, [*repaired(own), *more(root, step)]) + (marks(root, own) + look_here(root, own) if step == six.STEPS[-1] else "") + (shown(root, step) if (root / step).is_dir() else ""))
    decided = "".join(f"<li>{escape(str(x))}</li>" for x in c.get("decided", []))
    text = (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{escape(str(c["id"]))} in {('three', 'six')[len(six.made()) == len(six.STEPS)]} steps</title>'
            f"<style>{STYLE}</style><h1>{escape(str(c['id']))} in {('three', 'six')[len(six.made()) == len(six.STEPS)]} steps</h1><p>{escape(str(c.get('words', '')))}</p><p><b>{escape(say)}</b></p>"
            + (f"<p>Decided:</p><ul>{decided}</ul>" if decided else "") + "".join(body) + table(root) + "</html>\n")
    from owned_paths import atomic_text
    atomic_text(root / "page.html", text)
    if (root / "_page").is_dir():
        previews()
    finish()
    return root / "page.html"
