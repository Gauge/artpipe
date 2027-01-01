"""Structural output gates and explicitly requested plugin measurements."""
import json
import math
import operator
import re
import zipfile

import health
from step_cache import sha

# A threshold of zero is meaningful. Null disables a numerical limit.
DEFAULTS = {"nonempty": True, "decode": True, "finite": True, "visible": False, "audible": False,
            "max_clipped_samples": None, "max_open_edges": None, "max_nonmanifold_edges": None}
OPS = {"<=": operator.le, ">=": operator.ge, "==": operator.eq}


class Rejected(ValueError):
    pass


def validate(options, checks):
    if not isinstance(options, dict):
        raise ValueError("integrity must be an object")
    for key, value in options.items():
        if key in checks and checks[key].get("structural"):
            expected = True
        elif key in DEFAULTS:
            expected = DEFAULTS[key]
        else:
            raise ValueError(f"Unknown integrity check {key}")
        if type(expected) is bool:
            if type(value) is not bool:
                raise ValueError(f"integrity.{key} must be a boolean")
        elif value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"integrity.{key} expects a nonnegative integer or null")


def _blank_image(image):
    if "transparency" in image.info and "A" not in image.getbands():
        image = image.convert("RGBA")
    if "A" in image.getbands() and not image.getchannel("A").getbbox():
        return "fully transparent"
    if not (image if image.mode == "RGB" else image.convert("RGB")).getbbox():
        return "entirely black"


def verified_image(path):
    from PIL import Image

    with Image.open(path) as image:
        extension = path.suffix.lower().lstrip(".")
        if image.format != ("JPEG" if extension == "jpg" else extension.upper()):
            raise ValueError("Image format does not match extension")
        image.verify()
    return Image.open(path)


class Gates:
    def __init__(self, step, report, *, input_path=None):
        self.input_path = input_path
        self.report = report
        self.step = step
        self.overrides = step.get("integrity", {})
        self.results = report.setdefault("checks", [])
        self.target = None

    def check(self, name, actual, *, op="==", limit=True, option=None, detail=None):
        option = option or name
        enabled = self.overrides.get(option, DEFAULTS.get(option, True))
        valid = (type(actual) is type(limit) if type(limit) in (bool, str, list) else
                 type(actual) in (float, int) and math.isfinite(actual))
        row = {"name": name, "op": op, "actual": actual if valid else None, "threshold": limit}
        if self.target:
            row["file"] = self.target
        if option in self.overrides:
            row["override"] = enabled
        if enabled is False or enabled is None:
            row.update(skipped=True, ok=True)
        else:
            if type(enabled) is int:
                row["threshold"] = enabled
            row["ok"] = valid and OPS[op](actual, row["threshold"])
        if detail:
            row["detail"] = detail[:320]
        self.results.append(row)

    def enforce(self):
        failed = [row["name"] + (f" ({row['detail']})" if row.get("detail") else "") for row in self.results if not row["ok"]]
        if failed:
            raise Rejected("Failed acceptance: " + ", ".join(failed))

    def measure(self, spec, module, path):
        active = {k: r for k, r in spec["checks"].items()
                  if r.get("structural") or r.get("option") in self.step}
        if not active:
            return
        error = None
        try:
            measurements = module.measure(self.step, path)
            if not isinstance(measurements, dict):
                raise ValueError("measure must return an object")
        except Exception as exc:
            measurements, error = {}, str(exc)
        for name, rule in active.items():
            self.check(name, measurements.get(name), op=rule.get("op", "=="),
                       limit=self.step.get(rule.get("option"), True), detail=error or (measurements.get("why") or {}).get(name))
        self.enforce()

    def _health(self, path, info, **decoded):
        record = info["health"] = health.record(path, self.step, size=info.get("size"),
                                                input_path=self.input_path, **decoded)
        for key, rule in self.step.get("health", {}).get("limits", {}).items():
            for bound, limit in rule.items():
                self.check("health." + key, record["metrics"].get(key),
                           op={"min": ">=", "max": "<=", "eq": "=="}[bound], limit=limit,
                           detail=record.get("unavailable", {}).get(key))
        # Retain measurements if this or a subsequent check rejects the result.
        self.report.setdefault("result", info)

    def inspect(self, path, solid=False, leaf=None, *, primary=True, allow_empty=False):
        self.target = leaf or path.name
        if path.is_dir():
            contents = sorted(item for item in path.rglob("*") if item.is_file())
            if not allow_empty:
                self.check("nonempty", bool(contents))
                self.enforce()
            for item in contents:
                self.inspect(item, solid=solid, leaf=(path.name + "/" + item.relative_to(path).as_posix()),
                             primary=False)
            info = {"files": len(contents)}
            if primary:
                self.target = leaf or path.name
                self._health(path, info)
                self.enforce()
            return info
        info = {"bytes": path.stat().st_size, "sha256": sha(path)}
        self.check("nonempty", info["bytes"] > 0)
        warnings = []
        analysis = pcm = None
        if info["bytes"]:
            try:
                kind = path.suffix.lower()
                if kind in (".png", ".jpg", ".jpeg", ".webp", ".avif"):
                    self._image(path, info, warnings, primary)
                elif kind == ".ktx2":
                    from webformats import inspect_ktx2_header
                    ktx = inspect_ktx2_header(path)
                    info.update(size=[ktx["width"], ktx["height"]], levels=ktx["levels"],
                                supercompression=ktx["supercompression"])
                elif kind == ".wav":
                    from wavcheck import analyze_pcm, read_pcm
                    spatial = self.step.get("kind") == "spatialsound" and "stems" in self.step
                    pcm, rate, bits = read_pcm(path, multichannel=spatial)
                    analysis = analyze_pcm(pcm, rate, bits=bits, multichannel=spatial)
                    self._audio(analysis)
                elif kind == ".glb":
                    from glbcheck import _inspect
                    report, errors = _inspect(path, check_quality=False)
                    analysis = report
                    nonfinite = [e for e in errors if "non-finite" in e or "NaN or Inf" in e]
                    self.check("finite", not nonfinite, detail=" ".join(nonfinite))
                    if errors != nonfinite:
                        raise ValueError(" ".join(e for e in errors if e not in nonfinite))
                    self._geometry(report, solid)
                elif kind == ".ora":
                    with zipfile.ZipFile(path) as archive:
                        if (archive.read("mimetype") != b"image/openraster" or not archive.read("stack.xml")
                                or archive.testzip()):
                            raise ValueError("Invalid OpenRaster archive")
                elif kind == ".ttml":
                    import xml.etree.ElementTree as ET
                    analysis = path.read_text(encoding="utf-8")
                    tt = "{http://www.w3.org/ns/ttml}"
                    root = ET.fromstring(analysis)
                    if root.tag != tt + "tt" or not root.findall(".//" + tt + "p[@begin][@end]"):
                        raise ValueError("Expected timed TTML paragraphs")
                elif kind in (".srt", ".vtt"):
                    text = analysis = path.read_text(encoding="utf-8-sig")
                    if (kind == ".vtt" and not text.startswith("WEBVTT")) or not re.search(
                            r"\d\d:\d\d[,.]\d{3} --> [\d:]+[,.]\d{3}(?: region:[\w.-]+)?\n\S", text):
                        raise ValueError("Expected timed subtitle cues")
                elif kind == ".blend":
                    with path.open("rb") as stream:
                        if not stream.read(12).startswith((b"BLENDER", b"\x28\xb5\x2f\xfd", b"\x1f\x8b")):
                            raise ValueError("Invalid Blender header")
                elif kind == ".json":
                    report = analysis = json.loads(path.read_text(encoding="utf-8"))
                    try:
                        json.dumps(report, allow_nan=False)
                    except ValueError:
                        self.check("finite", False)
                    else:
                        self.check("finite", True)
                    if path.name in ("wavcheck.json", "glbcheck.json", "dircheck.json", "qa.json", "audiopack.json", "audioqa.json", "qacheck.json", "mesh.json", "quality.json", "audio.json"):
                        warnings.extend(report.get("warnings", []))
                        warnings.extend(item["message"] for item in report.get("hard_failures", [])
                                        if isinstance(item, dict) and "message" in item)
                    if path.name == "wavcheck.json":
                        self._audio(report)
                self.check("decode", True)
            except (ValueError, OSError, KeyError, TypeError, EOFError, SyntaxError, zipfile.BadZipFile) as exc:
                self.check("decode", False, detail=str(exc))
        if primary and self.step.get("kind") in ("repair", "inpaint", "outpaint", "img2img", "repaint",
                                                  "region_variant", "refset", "portraitset"):
            # A blank pass can be hidden by the unchanged pixels outside the edit mask.
            from PIL import Image

            for raw in sorted(path.parent.glob("pass-[0-9]*.png")):
                if raw == path or raw.is_symlink():
                    continue
                try:
                    with Image.open(raw) as image:
                        if reason := _blank_image(image):
                            warnings.append(f"Model output {raw.name} was {reason} before compositing")
                except (OSError, ValueError):
                    warnings.append(f"Could not read model output {raw.name}")
        if primary and "health" not in info:
            self._health(path, info, analysis=analysis, pcm=pcm)
        self.enforce()
        if warnings:
            info["warnings"] = warnings
        return info

    def _image(self, path, info, warnings, primary):
        try:
            decoded = verified_image(path)
        except ModuleNotFoundError as error:
            if (error.name != "PIL" or primary or path.name != "pieces.png"
                    or self.step.get("kind") != "printprep" or self.step.get("mode") != "export"):
                raise
            from printprep_runtime import inspect_preview

            info.update(inspect_preview(path))
            return
        with decoded as image:
            image.load()
            info.update(size=list(image.size), mode=image.mode)
            if "A" in image.getbands() or "transparency" in image.info:
                alpha = image.convert("RGBA").getchannel("A")
                bbox = alpha.getbbox()
                if "visible" in self.overrides:
                    self.check("visible", bool(bbox))
                info["alpha_bounds"] = bbox
                if bbox and alpha.getextrema()[0] < 255 and (
                        0 in bbox[:2] or bbox[2] == image.width or bbox[3] == image.height):
                    w, h = image.size
                    sides = ((0, 0, w, 1), (0, h - 1, w, h), (0, 0, 1, h), (w - 1, 0, w, h))
                    if all(alpha.crop(side).getextrema()[0] < 255 for side in sides):        # else a sheet or a ground
                        warnings.append("alpha reaches canvas edge, inspect for clipping")
            if not primary and self.step.get("kind") in ("comfygraph", "provider") and path.name in self.step.get("save", {}):
                if (reason := _blank_image(image)) and "result" in self.report:
                    self.report["result"].setdefault("warnings", []).append(f"Generated file {path.name} is {reason}")
            if primary:
                import model_profiles

                self._health(path, info, image=image)
                kind = self.step.get("kind")
                if kind in (*model_profiles.DRAW, *model_profiles.REPAIR, "pose", "edit", "upscale",
                            "cutout", "depth", "skybox", "repaint"):
                    if reason := _blank_image(image):
                        warnings.append(f"The generated image is {reason}")
                if kind in ("cutout", "depth") and self.input_path:
                    from PIL import Image

                    with Image.open(self.input_path) as source:
                        expected = source.size[::-1] if source.getexif().get(274) in (5, 6, 7, 8) else source.size
                    if image.size != expected:
                        warnings.append(f"Generated size {image.size} differs from the source {expected}")
                if kind in (*model_profiles.DRAW, "pose") and ("size" in self.step or
                        "width" in self.step and "height" in self.step):
                    expected = model_profiles.canvas_size(self.step)
                    if image.size != expected:
                        warnings.append(f"Generated size {image.size} differs from the requested {expected}")

    def _audio(self, report):
        if "audible" in self.overrides:
            self.check("audible", report["silent"] is False)
        if "max_clipped_samples" in self.overrides:
            self.check("clipped_samples", report["clipped_samples"], op="<=",
                       limit=self.overrides["max_clipped_samples"], option="max_clipped_samples")

    def _geometry(self, report, solid):
        geometry = report["geometry"]
        self.check("triangles", geometry["triangles"] > 0, option="nonempty")
        if solid:
            topology = geometry["topology"]
            complete = (not topology["skipped_primitives"] and
                        topology["checked_primitives"] == geometry["primitives"])
            for key in ("open_edges", "nonmanifold_edges"):
                option = "max_" + key
                if option in self.overrides:
                    self.check(key, topology[key] if complete else None, op="<=",
                               limit=self.overrides[option], option=option)
