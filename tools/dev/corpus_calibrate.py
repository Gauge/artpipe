"""Measure real Artpipe checks. A rejected case is data, a broken measurement is an error."""
import math
from pathlib import Path

import corpus


def percentile(ordered, q):
    position = (len(ordered)-1) * q
    lower = int(position)
    return ordered[lower] + (ordered[math.ceil(position)]-ordered[lower]) * (position-lower)


def summarize(records, lower_is_worse=()):
    """One vote per input. Do not impute optional, unavailable measurements as zero."""
    if not records:
        raise ValueError("Cannot calibrate without cases")
    samples = {}
    for row in records:
        for key, value in row["metrics"].items():
            if value is not None:
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"Invalid {key} for {row['id']}")
                samples.setdefault(key, []).append((value, row["id"], row["path"]))
    stats = {}
    for key, group in sorted(samples.items()):
        group.sort()
        values = [item[0] for item in group]
        worst = group[:3] if key in lower_is_worse else group[:-4:-1]
        stats[key] = dict(n=len(group), min=values[0], max=values[-1],
                          **{f"p{p}": round(percentile(values, p/100), 8) for p in (5, 50, 90, 95, 99)},
                          worst=[dict(value=v, id=i, path=p) for v, i, p in worst])
    passed = sum(r["passed"] for r in records)
    errors = sum("error" in r for r in records)
    controls = {}
    for label in ("ordinary", "defect"):
        subset = [r for r in records if ("defect" in r["tags"]) == (label == "defect")]
        if subset:
            controls[label] = {"n": len(subset), "passed": sum(r["passed"] for r in subset)}
    return dict(ok=errors == 0, n=len(records), passed=passed, errors=errors,
                pass_rate=passed/len(records), groups=controls, metrics=stats, cases=records)


def measure(cases, check, lower_is_worse=()):
    """Extension point for external checks returning (passed, numeric metrics, reasons)."""
    records = []
    for c in cases:
        row = {k: c[k] for k in ("id", "seed", "tags", "path")}
        if "sha256" in c:
            row["sha256"] = c["sha256"]
        try:
            path = corpus.verify(c)
            passed, metrics, reasons = check(c, path)
            if (type(passed) is not bool or not isinstance(metrics, dict)
                    or any(v is not None and (type(v) not in (int, float) or not math.isfinite(v))
                           for v in metrics.values())):
                raise ValueError("expected a boolean verdict and finite metrics")
            row.update(passed=passed, metrics=metrics, reasons=reasons)
        except Exception as exc:
            row.update(passed=False, metrics={}, error=f"{type(exc).__name__}: {exc}")
        records.append(row)
    return summarize(records, set(lower_is_worse))


def _normalmap(c, path):
    import normalmap
    import numpy as np

    height = normalmap.load_height(path)[0]
    normals = normalmap.height_to_normals(height)
    encoded = normalmap.encode_normals(normals)
    decoded = encoded.astype(float)/127.5-1
    error = float(abs(np.linalg.norm(decoded, axis=2)-1).max())
    # Rounding each of the three channels to 8 bits contributes at most 1/255.
    valid = (list(encoded.shape) == [*c["size"][::-1], 3] and np.isfinite(normals).all()
             and error <= math.sqrt(3)/255 + 1e-12)
    return bool(valid), {"unit_error": error}, [] if valid else ["normal encoding"]


def _image(c, path):
    from PIL import Image, ImageStat
    import numpy as np

    with Image.open(path) as im:
        spread = max(ImageStat.Stat(im.convert("RGB")).stddev)
        alpha = im.convert("RGBA").getchannel("A")
        bbox = alpha.getbbox()
        edge = bbox and alpha.getextrema()[0] < 255 and (
            0 in bbox[:2] or bbox[2] == im.width or bbox[3] == im.height)
        a = np.asarray(alpha)
        metrics = dict(spread=spread, coverage=float((a > 0).mean()), opaque=float((a >= 128).mean()),
                       touches_edge=int(bool(edge)), alpha_channel=int("A" in im.getbands()))
    return bool(bbox), metrics, [k for flag, k in ((not bbox, "empty"), (spread < 1, "nearly solid"),
                                                 (edge, "edge contact")) if flag]


def _outpaint(c, path):
    """Hold out the real margins. Compare a natural join and a controlled exposure error."""
    import numpy as np
    from PIL import Image
    from visual import _extend_edges, _outpaint_masks

    with Image.open(path) as im:
        frame = im.convert("RGBA")
    pad = min(32, frame.width//4)
    border = (pad, 0, pad, 0)
    core = frame.crop((pad, 0, frame.width-pad, frame.height))
    original = _extend_edges(core, border)

    def differences(image):
        return np.abs(np.diff(np.array(image.convert("L"), dtype=float), axis=1)).mean(axis=0)

    limit = float(np.percentile(differences(core), 95))
    result = {"interior_p95": limit}
    for key, fresh, feather in (("natural", frame, 0), ("shift", frame, 0), ("feather", frame, min(24, pad))):
        if key != "natural":
            fresh = frame.point([min(255, i+48) for i in range(256)]*3 + list(range(256)))
        _, blend = _outpaint_masks(core.size, border, 0, feather)
        out = Image.composite(fresh, original, blend)
        if out.crop((pad, 0, frame.width-pad, frame.height)).tobytes() != core.tobytes():
            raise ValueError("Changed protected core")
        jumps = differences(out)
        result[key] = float(max(jumps[pad-1], jumps[-pad]))
        result[key+"_band"] = float(max(jumps[:pad].max(), jumps[-pad:].max()))
    failed = [k for k in ("feather", "feather_band") if result[k] > limit]
    return not failed, result, failed


def _glb(c, path, strict=False):
    import glbcheck

    report, errors = glbcheck._inspect(path)
    geometry = report["geometry"]
    topo = geometry["topology"]
    n = geometry["triangles"]
    metrics = dict(triangles=n, primitives=geometry["primitives"], **topo)
    if topo["skipped_primitives"]:
        # Counts over a partial population are not comparable to complete counts.
        for key in topo.keys() - {"skipped_primitives", "checked_primitives"}:
            metrics[key] = None
    elif n:
        metrics["open_per_triangle"] = topo["open_edges"]/n
    if strict:
        from mesh_quality import quality_codes
        errors = [*errors, *quality_codes(topo, n, strict=True)]
    return not errors, metrics, errors or report["warnings"]


def _audio(c, path, mode):
    import wavcheck

    pcm, rate = wavcheck.read_wav16(path)
    opts = {"loop": "looping" in c["tags"]}
    if "bpm" in c:
        opts["bpm"] = c["bpm"]
    if mode == "wavcheck":
        info = wavcheck.analyze_pcm(pcm, rate, **opts)
        report = tech = info
    else:
        import audioqa
        if mode == "wer":
            opts.update(text=c["transcript"], language=c["language"])
        if mode == "clap":
            opts.update(prompt=c["prompt"])
        report = audioqa.inspect_audio(path, audioqa._params(dict(input=str(path), device="cpu", **opts)))
        if mode in ("wer", "clap"):
            entry, key = ("speech", "wer") if mode == "wer" else ("prompt_adherence", "similarity")
            result = report[entry]
            return result["passed"], {key: result[key]}, [] if result["passed"] else [key]
        tech = report["technical"]
    metrics = {k: tech[k] for k in ("peak", "rms", "clipped_samples", "integrated_lufs", "silence_ratio",
                                     "true_peak_dbtp") if k in tech}
    metrics["abs_dc"] = float(abs(pcm.mean(axis=0)).max() / 32768)
    if tech["mono_downmix"]:
        metrics.update({k: tech["mono_downmix"][k] for k in ("correlation", "mono_to_stereo_ratio")})
    if tech["tempo_grid"]:
        metrics["abs_drift_ms"] = abs(tech["tempo_grid"]["drift_ms"])
    if report["loop"]:
        metrics.update({k: report["loop"][k] for k in ("boundary_jump", "tail_head_rms_diff_db",
                        "spectral_similarity", "seam_spectral_flux_ratio", "seam_onset_ratio",
                        "head_tail_onset_ratio") if k in report["loop"]})
    return report["ok"], metrics, report["warnings"]


def _directions(c, path, identity=False):
    import dircheck

    report = dircheck.inspect_directions(path, directions=["left", "right"], columns=c["columns"], rows=2,
                                         normals=path.with_name("normals.png"),
                                         identity_check=identity, identity_device="cpu")
    m = report["metrics"]
    metrics = dict(height=m["silhouette"]["max_height_drift_ratio"],
                   pivot_px=m["silhouette"]["max_pivot_drift_px"], iou=m["mirror"]["min_iou"],
                   palette=m["palette"]["max_delta_e"], bad_unit=m["normals"]["max_bad_unit_ratio"],
                   bad_z=m["normals"]["max_nonpositive_nz_ratio"], timing_ms=m["timing"]["max_timing_drift_ms"])
    if identity:
        similarity = min(d["identity_mean_similarity"] for d in report["directions"].values())
        passed = "identity" in report["summary"]["passed_checks"]
        return passed, {"similarity": similarity}, [] if passed else ["identity"]
    return report["ok"], metrics, [f["message"] for f in report["hard_failures"]]


def _animation(c, path):
    import animqa
    import animqa_metrics
    from contract import _image_header

    opts = {**animqa.DEFAULTS, "directions": 2, "fps": c["fps"], "loop": c["loop"]}
    source = animqa.read_source(path, opts, Path, _image_header)
    report, _ = animqa_metrics.analyze(source, None, opts)
    tracks = report["directions"]

    def values(group, field):
        return [r[field] for t in tracks for r in t[group] if r[field] is not None]

    seams = [t["seam"] for t in tracks if t["seam"]]
    durations = [abs(a-b) for t in tracks for a, b in zip(t["timing"]["durations_ms"] or [],
                                                          t["timing"]["expected_ms"] or [])]
    metrics = dict(jitter_px=max(values("frames", "pivot_jitter_px"), default=None),
                   slide_px=max(values("transitions", "slide_px"), default=None),
                   iou=min(values("transitions", "iou")), timing_ms=max(durations, default=None),
                   seam=max((s["excess_delta"] for s in seams), default=None),
                   flow_px=max((s["flow_jump_px"] for s in seams if s["flow_jump_px"] is not None), default=None))
    # The flow backend also returns NumPy scalars for estimated contact patches.
    metrics = {k: float(v) if v is not None else None for k, v in metrics.items()}
    return not report["issues"], metrics, sorted({i["code"] for i in report["issues"]})


def _stability(c, path):
    import dircheck
    import litsprite
    import numpy as np

    frames = dircheck._load_atlas_frames(path)[0]
    delta = {}
    alpha_ok = True
    for strength in (0, .6):
        changes = []
        for start in (0, c["columns"]):
            prev = state = None
            for frame in frames[start:start+c["columns"]]:
                cfg = dict(litsprite.DEFAULTS, method="luminance", stability=strength)
                maps, state = litsprite._frame(frame, cfg, None, state)
                alpha_ok &= np.array_equal(maps["normal"][:, :, 3], frame[:, :, 3])
                current = maps["height"].astype(float)
                if prev is not None:
                    mask = (current[:, :, 3] > 0) & (prev[:, :, 3] > 0)
                    if mask.any():
                        changes.append(float(np.abs(current[:, :, 0]-prev[:, :, 0])[mask].mean()/255))
                prev = current
        if changes:
            delta["smoothed" if strength else "baseline"] = sum(changes)/len(changes)
    if delta:
        delta["change"] = delta["smoothed"]-delta["baseline"]
    return bool(alpha_ok), delta, [] if alpha_ok else ["changed alpha"]


def _integrity(c, path):
    import acceptance

    gates = acceptance.Gates({}, {})
    try:
        gates.inspect(path, solid="solid" in c["tags"])
    except acceptance.Rejected:
        pass
    metrics = {r["name"]: int(r["actual"]) if type(r["actual"]) is bool else r["actual"]
               for r in gates.results}
    failures = [r["name"] for r in gates.results if not r["ok"]]
    return not failures, metrics, failures


def run(kind, cases):
    import corpus_probes

    checks = {"normalmap": _normalmap, "image": _image, "outpaint": _outpaint,
              "rig": corpus_probes.binding, "meshstages": corpus_probes.stages,
              "audiopack": corpus_probes.mastering,
              "glbcheck": _glb, "meshquality": lambda c, p: _glb(c, p, True),
              "dircheck": _directions, "identity": lambda c, p: _directions(c, p, True),
              "animqa": _animation, "stability": _stability, "integrity": _integrity}
    if kind in ("wavcheck", "audioqa", "wer", "clap"):
        def check(case, path):
            return _audio(case, path, kind)
    elif kind in checks:
        check = checks[kind]
    else:
        raise ValueError(f"No calibration adapter for {kind}")
    return measure(cases, check, ("iou", "similarity", "mono_to_stereo_ratio", "spectral_similarity",
                                  "correlation", "rms", "peak", "visible", "decode", "audible",
                                  "finite", "nonempty", "coverage", "opaque", "spread", "alpha_channel",
                                  "min_size"))
