"""Append glTF morph channels directly so original skins and clips survive."""
import json

import glb_animation
import glbcheck
import spatial
from wavcheck import read_wav16
from .plan import mouth_names, number, wanted


def timeline(step, raw, duration, rate):
    import numpy as np
    if isinstance(raw, dict):
        expected = raw.get("metadata", {}).get("duration", duration)
        if not number(expected) or abs(expected - duration) > .010001:
            raise ValueError("Mouth cue duration differs from audio")
        raw = raw.get("mouthCues")
    if not isinstance(raw, list) or not raw:
        raise ValueError("Expected lipsync mouthCues or a voice cue list")
    mapping = step["mapping"]
    names = sorted({name for row in mapping.values() for name in row})
    # One union of key times keeps all primitives, curves and expressions in sync.
    events = {0.: {}, duration: {}}
    intervals = []
    previous = 0
    last_row = {}
    for i, cue in enumerate(raw):
        if not isinstance(cue, dict):
            raise ValueError(f"Expected object at cue {i}")
        a, b = cue.get("start"), cue.get("end")
        key = cue.get("value", cue.get("text"))
        # lipsync rounds the sound's length, so its last cue can end a hair late. No key may lie past the sound.
        if i == len(raw) - 1 and number(b) and duration < b <= duration + .010001:
            b = duration
        if not number(a) or not number(b) or not previous <= a < b <= duration:
            raise ValueError(f"Cue {i} overlaps or falls outside audio")
        adjacent = a == previous
        previous = b
        if not isinstance(key, str) or (key != "X" and key not in mapping and "*" not in mapping):
            raise ValueError(f"Unmapped cue {key!r}")
        # Rhubarb's rest cue must never inherit a wildcard speaking shape.
        row = mapping.get(key, {} if key == "X" else mapping.get("*"))
        pad = min((b-a)/2, max(1/rate, step["ramp_ms"] / 1000))
        events[a] = events[b] = {}
        # Crossfade between adjacent active plateaus, never across
        # pauses or beyond speech. Zero ramp retains sample closures.
        if step["ramp_ms"] and row and last_row and adjacent:
            del events[a]
        last_row = row
        # Equal half-cue ramps can differ by a double ULP but collapse
        # on glTF's float32 clock. A sub-sample plateau has one apex.
        left, right = (a + pad, b - pad) if b-a-2*pad >= 1/rate else ((a+b)/2,) * 2
        events[left] = events[right] = row
        if row.get(step.get("jaw"), 0) > 0:
            intervals.append((a, b))
    x = sorted(events)
    curves = {name: (x, [events[t].get(name, 0) for t in x]) for name in names}
    for name, points in step["expressions"].items():
        if points[-1][0] > duration:
            raise ValueError(f"{name} key outside audio")
        curves[name] = tuple(zip(*points))
    times = np.array(sorted({v for t, _ in curves.values() for v in t}))
    # Distinct cue and expression times can share a single glTF timestamp.
    # Keep the original time for interpolation and the audio drift check.
    times = times[np.r_[True, np.diff(times.astype("<f4")) > 0]]
    values = {name: np.interp(times, t, y) for name, (t, y) in curves.items()}
    return times, values, intervals


def append_clip(source, path, times, curves, name=None, separate=None):
    doc = spatial.glb_info(source)
    if len(doc["buffers"]) != 1 or "uri" in doc["buffers"][0]:
        raise ValueError("Use a GLB with one embedded BIN chunk")
    buf = glb_animation.binary_buffer(source, doc)
    for label, group in [(name, curves), *(separate or {}).items()]:
        action = glb_animation.add_clip(doc, label or "Face", replace=label is not None,
                                        extras={"targets": sorted(group), "reference": "rest"})
        glb_animation.append_tracks(buf, doc, action, None, glb_animation.morph_tracks(doc, group), times)
    buf.write(path, doc)


def verify(path, expected, curves, rate, name="Face"):
    import numpy as np
    glbcheck.inspect_glb(path, require_animation=True, check_quality=False)  # a clip never changes the mesh
    doc, data, _ = glbcheck._parse_glb_container(path)

    def read(index):
        return glbcheck._read_accessor_array(index, doc["accessors"], doc["bufferViews"], [data])

    index, = [i for i, clip in enumerate(doc["animations"]) if clip.get("name") == name]
    clip = doc["animations"][index]
    error = 0.
    for channel in clip["channels"]:
        node = doc["nodes"][channel["target"]["node"]]
        names = doc["meshes"][node["mesh"]]["extras"]["targetNames"]
        sampler = clip["samplers"][channel["sampler"]]
        times = read(sampler["input"]).astype(float)
        values = read(sampler["output"]).reshape(len(times), len(names))
        error = max(error, float(np.max(abs(times - expected))))
        if np.any(np.diff(times) <= 0) or error > 1/rate:
            raise ValueError("Exported keys collapse or drift by more than one audio sample")
        for i, target in enumerate(names):
            if target in curves and not np.allclose(values[:, i], curves[target], atol=1e-7, rtol=0):
                raise ValueError(f"Export lost {target} timing")
    return dict(clip=index, name=name, channels=len(clip["channels"]), keys=len(expected),
                max_error_samples=error*rate)


def targets(path):
    return {name for mesh in spatial.glb_info(path)["meshes"] for name in mesh.get("extras", {}).get("targetNames", [])}


def shape(step, source, dest):
    """The head to play on: the file itself, or a copy with the jaw and blink shapes it lacks. Also what was made, and notes."""
    from . import shapes
    jaws, blinks = wanted(step)
    have, way = targets(source), step.get("shapes", "auto")
    if way == "make":
        have = have - set(jaws) - set(blinks)
    lacking = [n for n in (*jaws, *blinks) if n not in have]
    if way == "file" or not lacking:
        return source, None, shapes.judge(source, *({n for n in names if n in have} for names in (jaws, blinks)))
    import face_find
    missing = {}

    def find(picture):
        rows = face_find.find(picture)
        missing.update(rows.get("missing", {}))
        return rows
    path = dest / "shaped.glb"
    report = shapes.make(source, path, [n for n in jaws if n not in have], {n: blinks[n] for n in blinks if n not in have},
                         find=find, marks=step.get("marks"), picture=dest / "front.png")
    notes = report.pop("notes")
    if notes and "points" in missing:
        notes.append(missing["points"])
    if not report["names"] and not have & set(mouth_names(step)):
        raise ValueError(". ".join(notes))
    return (path if report["names"] else source), report, notes


def bow(times, values, report):
    """Curves of the shapes that keep a lid off the ball half way, with enough keys on every ramp to follow the arc."""
    import numpy as np
    bows = {name: extra for name, extra in (report or {}).get("bows", {}).items() if name in values}
    if not bows:
        return times, values
    more = [times]
    for name in bows:
        for i in np.flatnonzero(np.abs(np.diff(values[name])) > .05):
            more.append(np.linspace(times[i], times[i + 1], 7)[1:-1])
    all_times = np.unique(np.concatenate(more))
    all_times = all_times[np.r_[True, np.diff(all_times.astype("<f4")) > 0]]
    values = {name: np.interp(all_times, times, row) for name, row in values.items()}
    values.update({extra: 4 * values[name] * (1 - values[name]) for name, extra in bows.items()})
    return all_times, values


def warnings(step, dest):
    return json.loads((dest / "timing.json").read_text(encoding="utf-8"))["notes"]


def _run_wav2arkit(step, dest, source, pcm, rate):
    import numpy as np
    from . import wav2arkit

    duration = len(pcm) / rate
    head_targets = targets(source)
    session = wav2arkit.load_session()
    times, bs = wav2arkit.predict(session, pcm, rate)
    times, curves, notes = wav2arkit.map_to_targets(times, bs, head_targets, step.get("expressions"))
    path = dest / "face.glb"
    separate = {}
    if "expression_name" in step and step.get("expressions"):
        moving = {n: curves.pop(n) for n in list(step["expressions"]) if n in curves}
        if moving:
            separate[step["expression_name"]] = moving
    append_clip(source, path, times, curves, step.get("name"), separate)
    timing = verify(path, times, curves, rate, step.get("name", "Face"))
    for name, group in separate.items():
        timing["expression_clip"] = verify(path, times, group, rate, name)
    jaw = []
    jaw_curve = curves.get("jawOpen")
    if jaw_curve is not None and len(times) > 1:
        active = jaw_curve > 0.05
        if np.any(active):
            idx = np.flatnonzero(active)
            a, b = float(times[idx[0]]), float(times[min(len(times) - 1, idx[-1] + 1)])
            seg = pcm[round(a * rate):round(b * rate)].astype(float) / 32768
            if seg.size:
                jaw.append(dict(start=a, end=b, rms=float(np.sqrt(np.mean(seg ** 2)))))
    active_names = sorted(
        n for n, row in curves.items() if float(np.max(row) - np.min(row)) > 0.05
    )
    timing.update(
        engine="wav2arkit",
        seconds=duration,
        rate=rate,
        jaw=jaw,
        blink=step.get("expressions", {}).get(step.get("blink"), []),
        shapes=None,
        matched_targets=sorted(curves),
        active_targets=active_names,
        notes=notes,
    )
    spatial.write_json(dest / "timing.json", timing)
    return path


def run(step, dest, resolve, render):
    import numpy as np
    source = resolve(step["input"])
    glbcheck.inspect_glb(source, check_quality=False)
    pcm, rate = read_wav16(resolve(step["audio"]))
    if step.get("engine", "default") == "wav2arkit":
        return _run_wav2arkit(step, dest, source, pcm, rate)
    if "cues" not in step:
        raise ValueError("cues is required unless engine is 'wav2arkit'")
    duration = len(pcm) / rate
    raw = json.loads(resolve(step["cues"]).read_text(encoding="utf-8-sig"))
    times, curves, intervals = timeline(step, raw, duration, rate)
    path = dest / "face.glb"
    source, made, notes = shape(step, source, dest)
    if made:
        silent = [n for n in curves if n in (*wanted(step)[0], *wanted(step)[1]) and n not in targets(source)]
        curves = {n: row for n, row in curves.items() if n not in silent}
        times, curves = bow(times, curves, made)
    separate = {}
    if "expression_name" in step and set(curves) & set(mouth_names(step)):      # a silent mouth leaves one clip
        moving = {n: curves.pop(n) for n in [*step["expressions"], *(made or {}).get("bows", {}).values()] if n in curves}
        if moving:
            separate[step["expression_name"]] = moving
    append_clip(source, path, times, curves, step.get("name"), separate)
    (dest / "shaped.glb").unlink(missing_ok=True)
    timing = verify(path, times, curves, rate, step.get("name", "Face"))
    for name, group in separate.items():
        timing["expression_clip"] = verify(path, times, group, rate, name)
    jaw = []
    for a, b in intervals:
        segment = pcm[round(a*rate):round(b*rate)].astype(float) / 32768
        if not segment.size:
            raise ValueError("Jaw cue shorter than one audio sample")
        jaw.append(dict(start=a, end=b, rms=float(np.sqrt(np.mean(segment**2)))))
    timing.update(seconds=duration, rate=rate, jaw=jaw, blink=step["expressions"].get(step.get("blink"), []),
                  shapes=made, notes=notes)
    spatial.write_json(dest / "timing.json", timing)
    return path


def measure(step, path):
    rows = json.loads(path.with_name("timing.json").read_text())["jaw"]
    return {"jaw_rms": min((row["rms"] for row in rows), default=None)}
