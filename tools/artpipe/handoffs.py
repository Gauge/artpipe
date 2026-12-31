"""Planning facts for inputs whose producers have not necessarily run yet."""
import json
import struct

import registry


class Inputs:
    def __init__(self, used, local):
        self.used, self.local = used, local

    def source(self, ref):
        return self.used.get(ref[1:].partition("/")[0], {}) if ref.startswith("@") else {}

    def path(self, ref):
        if ref.startswith("@"):
            return self.source(ref).get("resolved", {}).get(ref)
        if not ref.startswith("$"):
            return self.local(ref)

    def image(self, ref):
        """Return known (width,height) and channel mode. Do not decode media."""
        if path := self.path(ref):
            with path.open("rb") as stream:
                header = stream.read(26)
            if len(header) == 26 and header.startswith(b"\x89PNG\r\n\x1a\n"):
                w, h, depth, color = struct.unpack_from(">IIBB", header, 16)
                mode = {0: "I;16" if depth == 16 else "L", 2: "RGB", 6: "RGBA"}.get(color)
                return (w, h), mode
        else:
            step = self.source(ref).get("step", {})
            if step.get("kind") in ("normalmap", "litsprite"):
                source = step["input"]
                size = self.image(source[0] if isinstance(source, list) else source)[0]
                return size, "RGB" if step["kind"] == "normalmap" else "RGBA"
        return None, None

    def sheet(self, ref):
        """Return exact frame count when known, and incompatible packing features."""
        if path := self.path(ref):
            if path.is_dir():
                return sum(1 for _ in path.glob("*.png")), set()
            if path.suffix.lower() != ".json":
                return None, set()
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(doc, dict):
                raise ValueError(f"{ref} must contain a sheet object")
            frames = doc.get("frames") or doc.get("uvs") or []
            if isinstance(frames, int):
                return frames, set()
            features = set()
            if (len(doc.get("meta", {}).get("pages") or doc.get("pages") or []) > 1
                    or any(doc.get("page_indices", []))):
                features.add("multiple pages")
            if "source_offsets" in doc:
                features.add("trim")
            for key in ("rotated", "trimmed"):
                if any(doc.get(key, [])) or any(isinstance(f, dict) and f.get(key) for f in frames):
                    features.add(key)
            return len(frames) or doc.get("count") or None, features
        source = self.source(ref)
        step = source.get("step", {})
        kind = source.get("kind")
        if kind in ("atlaspack", "mapatlas"):
            features = {"trim"} if step.get("trim", True) else set()
            if step.get("allow_rotation"):
                features.add("rotation")
            return None, features
        if kind in ("flipbook", "atlas", "animmeta", "sockettrack"):
            if "frames" in step:
                return len(step["frames"]), set()
            return self.sheet(step.get("target", step["input"]))
        if kind in ("particles", "animate", "vfx3d", "cutoutrig", "video"):
            return source["count"], set()
        return None, set()


def validate(step, used, local):
    kind = step["kind"]
    inputs = Inputs(used, local)
    if kind in registry.PLUGINS:
        if check := registry.hook(kind, "check_inputs"):
            check(step, inputs)
    if kind in ("animmeta", "animexport"):
        count, _ = inputs.sheet(step.get("target", step["input"]))
        if "frame_map" in step:
            source_count = inputs.sheet(step["input"])[0] if "target" in step else count
            for entry in step["frame_map"]:
                index = entry.get("source") if isinstance(entry, dict) else entry
                if source_count and index is not None and index >= source_count:
                    raise ValueError(f"frame_map source {index} outside {source_count} frames")
        if count:
            for row in step.get("clips", []) + step.get("frame_tags", []):
                if row["to"] >= count:
                    raise ValueError(f"Clip ends beyond {count} frames")
            for event in step.get("events", []):
                if event["frame"] >= count:
                    raise ValueError(f"events outside {count} frames")
            for key in ("durations_ms", "frame_map", "root_motion"):
                if key in step and len(step[key]) != count:
                    raise ValueError(f"{key} needs one value per frame ({count})")
            for key in ("sockets", "hitboxes"):
                for name, series in step.get(key, {}).items():
                    if len(series) != count:
                        raise ValueError(f"{key}.{name} needs one value per frame ({count})")
    if kind in ("atlas", "atlaspack") and "input" in step and "durations_ms" in step:
        count, _ = inputs.sheet(step["input"])
        if count and (not isinstance(step["durations_ms"], list) or len(step["durations_ms"]) != count):
            raise ValueError(f"expected one duration per frame ({count})")
