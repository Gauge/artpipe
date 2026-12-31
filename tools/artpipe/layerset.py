"""Layered result model `artpipe.layerset/1`: full-canvas RGBA layers with order, groups and completion masks.

A layer set is what layer decomposition produces and what the PSD, PNG-stack and OpenRaster exports read.
Every layer is a full-canvas straight-alpha RGBA raster aligned with the source. Per layer it records:
`name` (unique), `group` (folder path, outermost first), `z` (strict draw order, back to front), `bbox`
of its alpha, `mask` (its visible contribution in the composite, derived), `completed` (pixels that were
hidden in the source and synthesised), `blend`, `opacity`, `role`, `side`, `part` (schema id), `source`
(the step, engine, model and seed that made it) and `provenance` (edits applied since).

The rig part schema (`RIG_PARTS`) names the parts an animator moves separately, with their default groups,
draw order and parent (`RIG_PARENT`, the part each one hangs from, which gives the pivot hint). It is tool
neutral: the PSD, PNG stack, trimmed parts and OpenRaster exports suit Live2D, Spine, Inochi2D, Moho,
DragonBones, Creature and similar tools. `lint` checks the conventions their imports share: unique names,
Normal/Multiply/Additive blends, no stray islands, colour bled past the edge. Heavy imports stay inside
functions.
"""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re

from paths import entry_name, valid_layer_name

SCHEMA = "artpipe.layerset/1"
PROFILES = ("generic", "scene", "character", "coarse", "rig")
LEGACY_PROFILES = {"live2d": "rig"}
ROLES = ("background", "element", "figure", "part", "shadow", "effect")
BLENDS = ("normal", "multiply", "add", "screen")
RIG_BLENDS = ("normal", "multiply", "add")

# Rig part schema: (part id, group path, default draw rank back to front). `_l`/`_r` are the
# character's own left and right. Names are generic; a layer set may add parts outside the schema.
RIG_PARTS = (
    ("hair_back", ("rear_hair",), 0),
    ("leg_l", ("body",), 10), ("leg_r", ("body",), 10),
    ("foot_l", ("body",), 11), ("foot_r", ("body",), 11),
    ("upper_arm_back", ("body",), 12), ("forearm_back", ("body",), 13), ("hand_back", ("body",), 14),
    ("torso", ("body",), 20),
    ("neck", ("body",), 21),
    ("bottom", ("clothing",), 30), ("top", ("clothing",), 31), ("collar", ("clothing",), 32),
    ("upper_arm_l", ("body", "arm_l"), 40), ("forearm_l", ("body", "arm_l"), 41), ("hand_l", ("body", "arm_l"), 42),
    ("upper_arm_r", ("body", "arm_r"), 40), ("forearm_r", ("body", "arm_r"), 41), ("hand_r", ("body", "arm_r"), 42),
    ("sleeve_l", ("clothing",), 43), ("sleeve_r", ("clothing",), 43),
    ("ear_l", ("face",), 50), ("ear_r", ("face",), 50),
    ("face_base", ("face",), 51),
    ("cheek", ("face",), 52), ("nose", ("face",), 53),
    ("eye_white_l", ("face", "eye_l"), 60), ("iris_l", ("face", "eye_l"), 61), ("highlight_l", ("face", "eye_l"), 62),
    ("lid_lower_l", ("face", "eye_l"), 63), ("lid_upper_l", ("face", "eye_l"), 64), ("lash_l", ("face", "eye_l"), 65),
    ("eye_white_r", ("face", "eye_r"), 60), ("iris_r", ("face", "eye_r"), 61), ("highlight_r", ("face", "eye_r"), 62),
    ("lid_lower_r", ("face", "eye_r"), 63), ("lid_upper_r", ("face", "eye_r"), 64), ("lash_r", ("face", "eye_r"), 65),
    ("brow_l", ("face", "brow"), 70), ("brow_r", ("face", "brow"), 70),
    ("mouth_inside", ("face", "mouth"), 80), ("teeth", ("face", "mouth"), 81), ("tongue", ("face", "mouth"), 82),
    ("lip_lower", ("face", "mouth"), 83), ("lip_upper", ("face", "mouth"), 84),
    ("shadow_face", ("shadows",), 85),
    ("hair_side_l", ("side_hair",), 90), ("hair_side_r", ("side_hair",), 90),
    ("hair_front", ("front_hair",), 95),
    ("accessory", ("accessories",), 99),
)
RIG_INDEX = {pid: (group, rank) for pid, group, rank in RIG_PARTS}
# The part each part hangs from; the pivot hint is where the two meet (shoulder, elbow, neck).
RIG_PARENT = {
    "hair_back": "face_base", "leg_l": "torso", "leg_r": "torso", "foot_l": "leg_l", "foot_r": "leg_r",
    "upper_arm_back": "torso", "forearm_back": "upper_arm_back", "hand_back": "forearm_back",
    "neck": "torso", "bottom": "torso", "top": "torso", "collar": "neck",
    "upper_arm_l": "torso", "forearm_l": "upper_arm_l", "hand_l": "forearm_l",
    "upper_arm_r": "torso", "forearm_r": "upper_arm_r", "hand_r": "forearm_r",
    "sleeve_l": "torso", "sleeve_r": "torso", "ear_l": "face_base", "ear_r": "face_base", "face_base": "neck",
    "hair_side_l": "face_base", "hair_side_r": "face_base", "hair_front": "face_base",
}


# The coarse parts the finder itself asks for, on the same scale.
COARSE_RANK = {"leg": 10, "arm": 40, "hand": 42, "face": 51, "hair": 95}


def schema_rank(stem):
    """The usual place of a part of this program's own vocabulary, given the id it was asked by (never a caller's name)."""
    if stem in COARSE_RANK:
        return COARSE_RANK[stem]
    return next((RIG_INDEX[k][1] for k in (stem, f"{stem}_l") if k in RIG_INDEX), None)


def schema_part(name: str):
    """Return the rig schema id a layer name maps to (`iris_l`, `ribbon_2` -> None), or None."""
    if name in RIG_INDEX:
        return name
    base = re.sub(r"_\d+$", "", name)
    return base if base in RIG_INDEX else None


def _made_mask(made):
    import numpy as np

    arr = np.asarray(made)
    if arr.ndim != 2:
        raise ValueError(f"made mask must be 2D, got shape {arr.shape}")
    if arr.dtype not in (np.uint8, np.uint16):
        if not np.issubdtype(arr.dtype, np.integer) or int(arr.min()) < 0 or int(arr.max()) > 65535:
            raise ValueError("made mask values must be integers in 0..65535")
        arr = arr.astype(np.uint8 if int(arr.max()) <= 255 else np.uint16)
    return np.ascontiguousarray(arr)


_made_u8 = _made_mask


def _depth_u16(depth):
    import numpy as np

    arr = np.asarray(depth)
    if arr.ndim != 2:
        raise ValueError(f"depth map must be 2D, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)) or float(arr.min()) < -1e-6 or float(arr.max()) > 1.0 + 1e-6:
            raise ValueError("floating-point depth map must be finite and in 0..1")
        return np.ascontiguousarray(np.clip(np.rint(arr * 65535.0), 0, 65535), dtype=np.uint16)
    if np.issubdtype(arr.dtype, np.integer):
        if int(arr.min()) < 0 or int(arr.max()) > 65535:
            raise ValueError("integer depth map must be in 0..65535")
        return np.ascontiguousarray(arr, dtype=np.uint16)
    raise ValueError(f"depth map must be uint16 or float in 0..1, got {arr.dtype}")


class Layer:
    """One full-canvas straight-alpha RGBA layer and its metadata."""

    __slots__ = ("name", "id", "rgba", "group", "z", "completed", "_made", "ways", "_depth", "blend", "opacity", "visible",
                 "role", "side", "part", "source", "provenance", "extra")

    def __init__(self, name, rgba, *, id=None, group=(), z=0.0, completed=None, made=None, ways=None, depth=None,
                 blend="normal", opacity=1.0, visible=True, role="element", side=None, part=None,
                 source=None, provenance=None, extra=None):
        import numpy as np

        self.name = str(name)
        self.id = None if id is None else str(id)
        self.rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
        self.group = tuple(group or ())
        self.z = float(z)
        self._made = None
        self.made = made
        self.ways = [dict(w) for w in (ways or ())]
        self._depth = None
        self.depth = depth
        if completed is None and self._made is not None:
            self.completed = self._made > 0
        else:
            self.completed = None if completed is None else np.asarray(completed) > 0
        self.blend = blend
        self.opacity = float(opacity)
        self.visible = bool(visible)
        self.role = role
        self.side = side
        self.part = part
        self.source = dict(source or {})
        self.provenance = list(provenance or [])
        self.extra = dict(extra or {})

    @property
    def made(self):
        return self._made

    @made.setter
    def made(self, value):
        self._made = None if value is None else _made_mask(value)

    @property
    def depth(self):
        return self._depth

    @depth.setter
    def depth(self, value):
        self._depth = None if value is None else _depth_u16(value)

    @property
    def alpha(self):
        return self.rgba[:, :, 3]

    def bbox(self):
        """[x0, y0, x1, y1) of alpha > 0, or None for an empty layer."""
        import numpy as np

        ys = np.flatnonzero(self.alpha.any(axis=1))
        if not len(ys):
            return None
        xs = np.flatnonzero(self.alpha[ys[0]:ys[-1] + 1].any(axis=0))
        return [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1]

    def copy(self, **changes):
        import numpy as np

        fields = {("made" if k == "_made" else "depth" if k == "_depth" else k): getattr(self, k) for k in self.__slots__}
        fields["rgba"] = np.array(self.rgba, copy=True)
        fields["completed"] = None if self.completed is None else np.array(self.completed, copy=True)
        fields["made"] = None if self._made is None else np.array(self._made, copy=True)
        fields["ways"] = copy.deepcopy(self.ways)
        fields["depth"] = None if self._depth is None else np.array(self._depth, copy=True)
        fields["provenance"] = copy.deepcopy(self.provenance)
        fields["source"] = copy.deepcopy(self.source)
        fields["extra"] = copy.deepcopy(self.extra)
        fields.update(changes)
        name, rgba = fields.pop("name"), fields.pop("rgba")
        return Layer(name, rgba, **fields)


class LayerSet:
    """Canvas, ordered layers and the record of where they came from."""

    def __init__(self, width, height, *, profile="generic", space="srgb", background="transparent",
                 source=None, provenance=None, tree=None, depth=None):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}")
        self.width, self.height = int(width), int(height)
        if self.width < 1 or self.height < 1:
            raise ValueError("canvas must be at least 1x1")
        self.profile = profile
        self.space = space
        self.background = background
        self.source = dict(source or {})
        self.provenance = list(provenance or [])
        self.tree = None if tree is None else copy.deepcopy(tree)
        self._depth = None
        self.depth = depth
        self.folder: Path | None = None
        self.layers: list[Layer] = []

    @property
    def depth(self):
        return self._depth

    @depth.setter
    def depth(self, value):
        if value is None:
            self._depth = None
            return
        arr = _depth_u16(value)
        if arr.shape != (self.height, self.width):
            raise ValueError(f"canvas depth map must be {(self.height, self.width)}, got {arr.shape}")
        self._depth = arr

    def depth_float(self):
        """Return the carried canvas depth map as float32 in [0, 1], or None."""
        import numpy as np

        if self._depth is None:
            return None
        return (self._depth.astype(np.float32) / 65535.0)

    def reserve_id(self, lid):
        """Record an ID in `source['reserved_ids']` so it is never re-issued to another layer."""
        if not lid:
            return
        lid = str(lid)
        res = self.source.setdefault("reserved_ids", [])
        if lid not in res:
            res.append(lid)

    def next_id(self, prefix: str = "L") -> str:
        """Allocate the next unused stable layer ID without changing existing or previously reserved IDs."""
        used = {la.id for la in self.layers if la.id}
        used.update(str(v) for v in (self.source.get("reserved_ids") or ()) if v)
        if self.tree is not None:
            used.update(str(p["id"]) for p in (self.tree.get("parts") or ()) if isinstance(p, dict) and p.get("id"))
        n = 1
        while f"{prefix}{n}" in used:
            n += 1
        lid = f"{prefix}{n}"
        self.reserve_id(lid)
        return lid

    # -- building -------------------------------------------------------------------------------
    def add(self, name, rgba, **fields) -> Layer:
        """Append a layer. `z` defaults to one above the current top layer."""
        import numpy as np

        arr = np.asarray(rgba)
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = np.dstack([arr, np.full(arr.shape[:2], 255, np.uint8)])
        if arr.shape != (self.height, self.width, 4) or arr.dtype != np.uint8:
            raise ValueError(f"layer {name!r} must be uint8 {(self.height, self.width, 4)}, got {arr.dtype} {arr.shape}")
        if any(layer.name == name for layer in self.layers):
            raise ValueError(f"duplicate layer name {name!r}")
        if "z" not in fields:
            fields["z"] = (max(layer.z for layer in self.layers) + 1) if self.layers else 0.0
        if fields.get("part") is None and self.profile in ("character", "rig"):
            fields["part"] = schema_part(name)
        layer = Layer(name, arr, **fields)
        if layer.id:
            self.reserve_id(layer.id)
        self.layers.append(layer)
        return layer

    def get(self, name) -> Layer:
        for layer in self.layers:
            if layer.name == name:
                return layer
        raise KeyError(name)

    def select(self, names=None, *, group=None, match=None) -> list[Layer]:
        """Layers by exact names, by group folder anywhere in the path, or by shell pattern on the name."""
        out = []
        for layer in self.ordered():
            if names is not None and layer.name in names:
                out.append(layer)
            elif group is not None and group in layer.group:
                out.append(layer)
            elif match is not None and fnmatch.fnmatchcase(layer.name, match):
                out.append(layer)
        if names is not None:
            missing = sorted(set(names) - {layer.name for layer in out})
            if missing:
                raise KeyError(f"no layer named {missing}")
        return out

    def ordered(self) -> list[Layer]:
        """Back to front by (z, insertion index)."""
        return [layer for _, layer in sorted(enumerate(self.layers), key=lambda t: (t[1].z, t[0]))]

    def renumber(self):
        """Make z the integers 0..n-1 in the current order."""
        for i, layer in enumerate(self.ordered()):
            layer.z = float(i)

    def folders(self) -> dict[str, tuple]:
        """Folder path of each layer for PSD, ORA and parts: custom `group` stays, else one folder per run of the person
        or thing it belongs to (`layer_runs`)."""
        import layer_runs

        stack = self.ordered()
        names = [la.name for la in stack]
        rows = [p for p in (self.tree or {}).get("parts", ()) if p.get("name")]
        thing = layer_runs.things(rows)
        custom = {la.name: tuple(la.group) for la in stack
                  if la.group and (len(la.group) > 1 or la.group[0] != thing.get(la.name))}
        made = layer_runs.groups(names, thing, taken={p[0] for p in custom.values()})
        out = {la.name: custom[la.name] if la.name in custom else ((made[la.name],) if la.name in made else ())
               for la in stack}
        for piece, whole in self.pieces().items():        # paint of a body that lies apart in the stack, with its rest layer
            for la in stack:
                if whole in out and piece in (la.name, self.rest_patch_carrier(la)):
                    out[la.name] = out[whole]
        return out

    def pieces(self) -> dict[str, str]:
        """{layer: the layer it is a piece of}, as the shoulder paint that stays on the body when the arm in front of it turns."""
        names = self.names()
        return {p["name"]: p["piece_of"] for p in (self.tree or {}).get("parts", ()) if p.get("piece_of") in names and p.get("name") in names}

    def copy(self) -> "LayerSet":
        import numpy as np

        out = LayerSet(self.width, self.height, profile=self.profile, space=self.space,
                       background=self.background, source=copy.deepcopy(self.source),
                       provenance=copy.deepcopy(self.provenance),
                       tree=self.tree, depth=None if self._depth is None else np.array(self._depth, copy=True))
        out.folder = self.folder
        out.layers = [layer.copy() for layer in self.layers]
        return out

    # -- derived pixels -------------------------------------------------------------------------
    def rest_shadow(self, layer):
        """Whether this cast belongs only to the original resting pose."""
        if layer.role != "shadow":
            return False
        if layer.extra.get("rest_only") or layer.source.get("rest_only"):
            return True
        return any(row.get("name") == layer.name and (row.get("rest_only") or row.get("shadow_move") == "rest_only")
                   for row in (self.tree or {}).get("parts", ()))

    def moved_shadow(self, layer):
        """Whether this cast shows only while its caster moves."""
        if layer.role != "shadow":
            return False
        if layer.extra.get("moved_only") or layer.source.get("moved_only"):
            return True
        return any(row.get("name") == layer.name and row.get("moved_only")
                   for row in (self.tree or {}).get("parts", ()))

    @staticmethod
    def rest_patch_carrier(layer):
        return layer.extra.get("seen_of") if layer.extra.get("rest_only") else None

    def rest_patches(self) -> list:
        return [layer for layer in self.layers if self.rest_patch_carrier(layer)]

    def one_rest_layer(self) -> LayerSet:
        """The set as a painting program gets it: every resting correction together in one layer on top, `AT_REST`, that gives the picture
        back exactly while it is shown. It covers the visible blends too, as readers can blend in another space. Without corrections
        the set itself."""
        import numpy as np

        patches = self.rest_patches()
        if not patches and self.space == "srgb":
            return self
        gone, composite = {layer.name for layer in patches}, self.composite()
        out = LayerSet(self.width, self.height, profile=self.profile, source=self.source, background=self.background,
                       space=self.space, tree=None if self.tree is None else
                       {**self.tree, "parts": [row for row in self.tree["parts"] if row["name"] not in gone]})
        out.layers = [layer for layer in self.layers if layer.name not in gone]
        area = np.zeros((self.height, self.width), bool)
        for layer in out.ordered():
            if layer.visible and layer.opacity:         # what the topmost one there covers blends no more
                seen = layer.alpha > 0
                area[seen] = (layer.alpha[seen] < 255) | (layer.opacity < 1) | (layer.blend != "normal")
        area |= (out.composite() != composite).any(axis=2)
        area &= composite[..., 3] == 255
        if area.any():
            out.add(AT_REST, np.where(area[..., None], composite, 0).astype(np.uint8))
        return out

    def export_label(self, layer):
        if self.rest_shadow(layer) or self.rest_patch_carrier(layer):
            return f"{layer.name} (rest only)"
        if self.moved_shadow(layer):
            return f"{layer.name} (when moved)"
        return layer.name

    def composite(self):
        """(H, W, 4) uint8 composite of the visible layers (compose block, float64 W3C arithmetic)."""
        import numpy as np
        import compose

        if any(layer.extra.get("carry", {}).get("residual") is not None for layer in self.layers):
            from layer_move import Stack

            posed = Stack(self).stack({}, [0, 0, self.width, self.height])
            a = posed[..., 3:]
            np.divide(posed[..., :3], a, out=posed[..., :3], where=a > 0)
            return np.rint(np.clip(posed, 0, 1) * 255).astype(np.uint8)

        hidden = {layer.name for layer in self.layers if not layer.visible}
        visible = [layer for layer in self.ordered() if layer.visible and self.rest_patch_carrier(layer) not in hidden]
        if not visible:
            return np.zeros((self.height, self.width, 4), np.uint8)
        specs = []
        clip_runner = None
        if self.has_clips():
            from layer_move import Stack

            clip_runner = Stack(self)
        for i, layer in enumerate(visible):
            box = layer.bbox()
            if box is None:
                continue
            x0, y0, x1, y1 = box
            crop = layer.rgba[y0:y1, x0:x1]
            if clip_runner and clip_runner.rows[layer.name].get("clip_to") and layer.opacity > 0:
                crop = crop.copy()
                a = clip_runner.rest_alpha(layer.name) / layer.opacity
                crop[..., 3] = np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8)
            specs.append({"image": crop, "x": x0, "y": y0, "z": i,
                          "blend": layer.blend, "opacity": layer.opacity, "name": layer.name})
        if not specs:
            if self.background in (None, "transparent"):
                return np.zeros((self.height, self.width, 4), np.uint8)
            specs = [{"image": np.zeros((1, 1, 4), np.uint8), "x": 0, "y": 0, "z": 0,
                      "blend": "normal", "opacity": 1.0, "name": visible[0].name}]
        if self.background in (None, "transparent") and self.width * self.height >= 4_000_000:
            return self._composite_strips(specs)
        raster, _, _ = compose.compose_layers(specs, size=[self.width, self.height], background=self.background,
                                              space=self.space, exif="ignore")
        px = raster.px
        if px.dtype != np.uint8:
            px = np.rint(px.astype(np.float64) / 257.0).astype(np.uint8)
        if px.shape[2] == 3:
            px = np.dstack([px, np.full(px.shape[:2], 255, np.uint8)])
        return np.ascontiguousarray(px)

    def _composite_strips(self, specs):
        """Use the same W3C operations without full-canvas floating-point work arrays."""
        import numpy as np
        import compose

        result = np.zeros((self.height, self.width, 4), np.uint8)
        for top in range(0, self.height, 128):
            end = min(self.height, top + 128)
            premul = np.zeros((end - top, self.width, 4), np.float64)
            for spec in specs:
                image = spec["image"]
                x, y = spec["x"], spec["y"]
                y0, y1 = max(y, top), min(y + image.shape[0], end)
                if y0 >= y1 or spec["opacity"] <= 0:
                    continue
                src = image[y0-y:y1-y]
                dst = premul[y0-top:y1-top, x:x+image.shape[1]]
                if self.space == "srgb" and spec["blend"] == "normal" and spec["opacity"] == 1.0 and (src[..., 3] == 255).all():
                    dst[..., :3] = src[..., :3].astype(np.float64) / 255.0
                    dst[..., 3] = 1.0
                else:
                    cs, cp, a = compose._decode_layer_working(src, 255, space=self.space, alpha_mode="straight")
                    compose._blend_step_in_place(dst, cs, cp, a, float(spec["opacity"]), spec["blend"])
            result[top:end] = compose._encode_working_canvas(premul, 255, space=self.space, output_alpha="straight")
        return result

    def has_clips(self):
        return any(row.get("clip_to") for row in (self.tree or {}).get("parts", ()))

    def visible_masks(self) -> dict:
        """Each layer's visible share of the composite as float (H, W) in 0..1.

        alpha_i * opacity_i times the transmittance of every visible normal-blend layer above it.
        Multiply, add and screen layers tint what is under them and do not hide it.
        """
        import numpy as np

        out = {}
        trans = np.ones((self.height, self.width), np.float64)
        runner = None
        if self.has_clips():
            from layer_move import Stack

            runner = Stack(self)
        for layer in reversed(self.ordered()):
            vis = np.zeros((self.height, self.width), np.float64)
            if layer.visible and layer.opacity > 0.0:
                box = layer.bbox()
                if box is not None:
                    x0, y0, x1, y1 = box
                    a = (runner.rest_alpha(layer.name) if runner and runner.rows[layer.name].get("clip_to") else
                         layer.alpha[y0:y1, x0:x1].astype(np.float64) / 255.0 * layer.opacity)
                    vis[y0:y1, x0:x1] = a * trans[y0:y1, x0:x1]
                    if layer.blend == "normal":
                        trans[y0:y1, x0:x1] *= 1.0 - a
            out[layer.name] = vis
        return out

    def hidden_masks(self, threshold: float = 0.5) -> dict:
        """Bool (H, W) per layer: own alpha > 0 and covered at least `threshold` by layers above."""
        import numpy as np

        out = {}
        trans = np.ones((self.height, self.width), np.float64)
        limit = 1.0 - threshold
        runner = None
        if self.has_clips():
            from layer_move import Stack

            runner = Stack(self)
        for layer in reversed(self.ordered()):
            hid = np.zeros((self.height, self.width), bool)
            box = layer.bbox()
            if box is not None:
                x0, y0, x1, y1 = box
                sub_a = layer.alpha[y0:y1, x0:x1]
                hid[y0:y1, x0:x1] = (sub_a > 0) & (trans[y0:y1, x0:x1] <= limit)
                if layer.visible and layer.blend == "normal" and layer.opacity > 0.0:
                    a = sub_a.astype(np.float64) / 255.0 * layer.opacity
                    if runner and runner.rows[layer.name].get("clip_to"):
                        clip_a = runner.rest_alpha(layer.name)
                        hid[y0:y1, x0:x1] = (sub_a > 0) & (clip_a * trans[y0:y1, x0:x1] <= a * limit)
                        a = clip_a
                    trans[y0:y1, x0:x1] *= 1.0 - a
            out[layer.name] = hid
        return out

    # -- checks ---------------------------------------------------------------------------------
    def validate(self) -> list[str]:
        """Structural problems; an empty list means the set is well formed."""
        import numpy as np

        problems = []
        names = [layer.name for layer in self.layers]
        for name in sorted({n for n in names if names.count(n) > 1}):
            problems.append(f"duplicate name {name}")
        folders = {g for layer in self.layers for g in layer.group}
        for name in sorted(folders & set(names)):
            problems.append(f"folder and layer share the name {name}")
        zs = [layer.z for layer in self.layers]
        if len(set(zs)) != len(zs):
            problems.append("z values are not unique")
        hidden = self.hidden_masks()
        for layer in self.layers:
            tag = f"layer {layer.name}"
            if not valid_layer_name(layer.name):
                problems.append(f"{tag}: use a portable name of 1–63 characters starting with a letter or number")
            if layer.rgba.shape != (self.height, self.width, 4):
                problems.append(f"{tag}: raster is not full canvas")
                continue
            if layer.blend not in BLENDS:
                problems.append(f"{tag}: blend {layer.blend!r} not in {BLENDS}")
            if not 0.0 <= layer.opacity <= 1.0:
                problems.append(f"{tag}: opacity outside 0..1")
            if layer.role not in ROLES:
                problems.append(f"{tag}: role {layer.role!r} not in {ROLES}")
            if any(not valid_layer_name(g) for g in layer.group):
                problems.append(f"{tag}: bad group name in {list(layer.group)}")
            if layer.bbox() is None:
                problems.append(f"{tag}: empty")
            if layer.completed is not None:
                if layer.completed.shape != (self.height, self.width):
                    problems.append(f"{tag}: completed mask is not full canvas")
                else:
                    if np.any(layer.completed & (layer.alpha == 0)):
                        problems.append(f"{tag}: completed pixels outside the layer alpha")
                    if layer.visible and np.any(layer.completed & ~hidden[layer.name] & (layer.alpha > 0)):
                        stray = int((layer.completed & ~hidden[layer.name]).sum())
                        problems.append(f"{tag}: {stray} completed pixels are not hidden by layers above")
            if layer.made is not None:
                if layer.made.shape != (self.height, self.width) or layer.made.dtype not in (np.uint8, np.uint16):
                    problems.append(f"{tag}: made mask must be full-canvas uint8 or uint16")
                else:
                    made_mask = layer.made > 0
                    if layer.completed is not None and layer.completed.shape == (self.height, self.width):
                        if not np.array_equal(layer.completed, made_mask):
                            problems.append(f"{tag}: completed mask does not match made > 0")
                    if np.any(made_mask & (layer.alpha == 0)):
                        problems.append(f"{tag}: made pixels outside the layer alpha")
                    if layer.visible and np.any(made_mask & ~hidden[layer.name] & (layer.alpha > 0)):
                        stray = int((made_mask & ~hidden[layer.name]).sum())
                        problems.append(f"{tag}: {stray} made pixels are not hidden at rest")
                    max_way = int(layer.made.max())
                    if max_way > len(layer.ways):
                        problems.append(f"{tag}: made references way {max_way}, but ways has only {len(layer.ways)} entries")
            if layer.ways and not all(isinstance(w, dict) for w in layer.ways):
                problems.append(f"{tag}: every entry in ways must be a dict")
            if layer.depth is not None:
                if layer.depth.shape != (self.height, self.width) or layer.depth.dtype != np.uint16:
                    problems.append(f"{tag}: depth map must be full-canvas uint16")
        if self.tree is not None:
            import layer_tree

            problems.extend(layer_tree.problems(self.tree, self))
        problems.extend(self.id_problems())
        return problems

    def id_problems(self) -> list[str]:
        """Return duplicate or tree-disagreeing layer/group ID problems (empty means sound)."""
        problems: list[str] = []
        seen_ids: dict[str, str] = {}
        for layer in self.layers:
            if layer.id is not None:
                if layer.id in seen_ids:
                    problems.append(f"layer {layer.name}: duplicate id {layer.id!r} (also on {seen_ids[layer.id]!r})")
                else:
                    seen_ids[layer.id] = layer.name
        if self.tree is not None:
            import layer_tree

            tree_ids: dict[str, str] = {}
            tree_by_name = layer_tree.row_map(self.tree)
            for pname, prow in tree_by_name.items():
                pid = prow.get("id")
                if pid is not None:
                    if pid in tree_ids:
                        problems.append(f"tree part {pname}: duplicate id {pid!r} (also on {tree_ids[pid]!r})")
                    else:
                        tree_ids[pid] = pname
            for layer in self.layers:
                prow = tree_by_name.get(layer.name)
                if prow is not None and (layer.id is not None or prow.get("id") is not None):
                    if layer.id != prow.get("id"):
                        problems.append(
                            f"layer {layer.name}: id {layer.id!r} disagrees with tree row id {prow.get('id')!r}"
                        )
        return problems

    def lint(self, *, min_island: int = 16, profile=None) -> list[dict]:
        """Convention findings for export (the rig tools' shared import rules when profile is rig)."""
        import numpy as np
        from scipy import ndimage

        profile = profile or self.profile
        findings = []
        for layer in self.ordered():
            if profile == "rig" and layer.blend not in RIG_BLENDS:
                findings.append({"layer": layer.name, "rule": "blend", "detail": f"{layer.blend} is not Normal, Multiply or Additive; rig tools import it as Normal"})
            labels, count = ndimage.label(layer.alpha > 0, structure=np.ones((3, 3), bool))
            if count > 1:
                sizes = np.bincount(labels.ravel())[1:]
                small = int((sizes < min_island).sum())
                if small:
                    findings.append({"layer": layer.name, "rule": "islands",
                                     "detail": f"{small} speck(s) under {min_island} px"})
            edge = (layer.alpha == 0) & ndimage.binary_dilation(layer.alpha > 0, structure=np.ones((3, 3), bool))
            inked = np.any(layer.rgba[layer.alpha > 0, :3])  # an all-black layer has nothing to bleed
            if np.any(edge) and inked and not np.any(layer.rgba[edge, :3]):
                findings.append({"layer": layer.name, "rule": "bleed",
                                 "detail": "colour under transparent edge pixels is black; resampling will darken the edge"})
            if profile == "rig" and layer.role == "part" and schema_part(layer.name) is None:
                findings.append({"layer": layer.name, "rule": "schema", "detail": "part name is not in the rig schema"})
        return findings

    # -- files ----------------------------------------------------------------------------------
    def to_doc(self, files: dict | None = None) -> dict:
        files = files or {}
        layers = []
        for i, layer in enumerate(self.ordered()):
            comp = layer.completed if layer.completed is not None else (layer.made > 0 if layer.made is not None else None)
            row = {
                "name": layer.name, **({"id": layer.id} if layer.id else {}),
                "group": list(layer.group), "z": layer.z, "bbox": layer.bbox(),
                "blend": layer.blend, "opacity": layer.opacity, "visible": layer.visible, "role": layer.role,
                "side": layer.side, "part": layer.part, "source": layer.source, "provenance": layer.provenance,
                "completed_pixels": int(comp.sum()) if comp is not None else 0,
            }
            if layer.ways:
                row["ways"] = layer.ways
            if self.rest_shadow(layer):
                row["rest_only"] = True
            if self.moved_shadow(layer):
                row["moved_only"] = True
            row.update(files.get(layer.name, {}))
            if layer.extra:
                row["extra"] = layer.extra
            layers.append(row)
        return {"schema": SCHEMA, "canvas": {"width": self.width, "height": self.height, "space": self.space,
                                             "background": self.background},
                "profile": self.profile, "source": self.source, "provenance": self.provenance, "layers": layers}

    def save(self, dest, *, composite=True, masks=True) -> Path:
        """Write the PNG stack: layers/NNN_name.png, masks/, optional depth/ and tree.json, composite.png and layerset.json."""
        import numpy as np
        from PIL import Image

        dest = Path(dest)
        for layer in self.layers:
            entry_name(layer.name, "layer")
        bad_ids = self.id_problems()
        if bad_ids:
            raise ValueError(f"Refusing to save LayerSet with invalid IDs: {'; '.join(bad_ids)}")
        (dest / "layers").mkdir(parents=True, exist_ok=True)
        has_completion = any(layer.made is not None or layer.completed is not None for layer in self.layers)
        if masks or has_completion:
            (dest / "masks").mkdir(exist_ok=True)
        if any(layer.depth is not None for layer in self.layers):
            (dest / "depth").mkdir(exist_ok=True)
        files = {}
        vis = self.visible_masks() if masks else {}
        import layer_saves

        for i, layer in enumerate(self.ordered()):
            stem = f"{i:03d}_{layer.name}"
            rel = f"layers/{stem}.png"
            layer_saves.save_image(layer.rgba, dest / rel, mode="RGBA", optimize=False, compress_level=6)
            row = {"image": rel, "sha256": _digest(layer.rgba)}
            if masks:
                mrel = f"masks/{stem}.visible.png"
                layer_saves.save_image(np.rint(vis[layer.name] * 255).astype(np.uint8), dest / mrel, mode="L")
                row["mask"] = mrel
            comp = layer.completed if layer.completed is not None else (layer.made > 0 if layer.made is not None else None)
            if comp is not None or layer.made is not None:
                if comp is not None:
                    crel = f"masks/{stem}.completed.png"
                    layer_saves.save_image(comp.astype(np.uint8) * 255, dest / crel, mode="L")
                    row["completed"] = crel
                if layer.made is not None:
                    made_rel = f"masks/{stem}.made.png"
                    if layer.made.dtype == np.uint16:
                        layer_saves.save_image(layer.made, dest / made_rel)
                    else:
                        layer_saves.save_image(layer.made, dest / made_rel, mode="L")
                    row["made"] = made_rel
                    row["made_sha256"] = _digest(layer.made)
            if layer.depth is not None:
                drel = f"depth/{stem}.png"
                layer_saves.save_image(layer.depth, dest / drel)
                row["depth"] = drel
                row["depth_sha256"] = _digest(layer.depth)
            files[layer.name] = row
        doc = self.to_doc(files)
        import layer_fields

        for i, row in enumerate(doc["layers"]):
            if "extra" in row:
                row["extra"] = layer_fields.write(row["extra"], dest, f"{i:03d}_{row['name']}", folder="layers/fields")
        if self._depth is not None:
            drel = "depth.png"
            layer_saves.save_image(self._depth, dest / drel)
            doc["depth"] = drel
            doc["depth_sha256"] = _digest(self._depth)
        if self.tree is not None:
            import layer_tree

            tree_path = layer_tree.save(self.tree, dest)
            doc["tree"] = tree_path.name
            doc["tree_sha256"] = layer_tree.file_digest(tree_path)
        if composite:
            layer_saves.save_image(self.composite(), dest / "composite.png", mode="RGBA")
            doc["composite"] = "composite.png"
        # Copy any referenced behind_plates into dest and store paths relative to dest so the set moves/bundles cleanly.
        bp_in = self.source.get("behind_plates") if isinstance(self.source, dict) else None
        if isinstance(bp_in, dict) and bp_in:
            import shutil

            bp_out = {}
            dest_res = dest.resolve()
            src_folder = self.folder.resolve() if self.folder is not None else None
            for fg_nm, ref in bp_in.items():
                if not isinstance(ref, str) or not ref:
                    continue
                p_ref = Path(ref)
                if p_ref.is_absolute():
                    cand = p_ref
                elif (dest_res / p_ref).is_file():
                    cand = dest_res / p_ref
                elif src_folder is not None:
                    c2 = (src_folder / p_ref).resolve()
                    cand = c2 if c2.is_relative_to(src_folder) else None
                else:
                    cand = None
                rel = f"behind_plates/{fg_nm}.png" if p_ref.is_absolute() or PureWindowsPath(ref).anchor else ref
                if cand is not None and cand.is_file():
                    dst_p = (dest_res / rel).resolve()
                    if dst_p.is_relative_to(dest_res):
                        dst_p.parent.mkdir(parents=True, exist_ok=True)
                        if cand.resolve() != dst_p:
                            shutil.copy2(cand, dst_p)
                        bp_out[fg_nm] = rel
                else:
                    bp_out[fg_nm] = rel
            if bp_out:
                self.source["behind_plates"] = dict(bp_out)
                doc["source"] = dict(doc.get("source") or {}, behind_plates=bp_out)
        src_img = self.source.get("source_image") if isinstance(self.source, dict) else None
        if isinstance(src_img, str) and src_img:
            import hashlib
            import shutil

            dest_res = dest.resolve()
            dst_src = (dest_res / src_img).resolve()
            if dst_src.is_relative_to(dest_res) and not dst_src.is_file() and self.folder is not None:
                src_folder = self.folder.resolve()
                cand = (src_folder / src_img).resolve()
                if cand.is_relative_to(src_folder) and cand.is_file():
                    want_sha = self.source.get("source_image_sha256")
                    if want_sha and hashlib.sha256(cand.read_bytes()).hexdigest() != want_sha:
                        raise ValueError(f"Recorded source image {src_img!r} failed digest verification in {self.folder}.")
                    dst_src.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(cand, dst_src)
        self.folder = dest.resolve()
        return layer_saves.save_json(doc, dest / "layerset.json", indent=1, trailing_newline=True)

    def export_psd(self, path, **kw) -> Path:
        import psd

        return psd.write_layerset(self, path, **kw)

    def names(self) -> set:
        return {layer.name for layer in self.layers}

    def pivots(self) -> dict:
        """Pivot hint per layer: {name: {"x", "y", "source", "parent"}} in canvas pixels (top-left origin, y down).

        Rig parts pivot where they overlap their parent part (shoulder, elbow, neck); figures and scene elements
        at the bottom centre of their alpha (where they stand); everything else at its bbox centre.
        """
        import numpy as np
        from scipy import ndimage

        by_part = {}
        for layer in self.ordered():
            pid = schema_part(layer.name)
            if pid:
                by_part.setdefault(pid, []).append(layer)
        out = {}
        for layer in self.ordered():
            box = layer.bbox()
            if box is None:
                continue
            x0, y0, x1, y1 = box
            hint = {"x": round((x0 + x1) / 2, 1), "y": round((y0 + y1) / 2, 1), "source": "centre", "parent": None}
            pid = schema_part(layer.name)
            parent = RIG_PARENT.get(pid) if pid else None
            if parent and by_part.get(parent):
                candidates = by_part[parent]
                same = [c for c in candidates if c.side == layer.side] or candidates
                other = same[0]
                meet = (layer.alpha >= 128) & ndimage.binary_dilation(other.alpha >= 128, iterations=2)
                if meet.any():
                    ys, xs = np.nonzero(meet)
                    hint = {"x": round(float(xs.mean()), 1), "y": round(float(ys.mean()), 1), "source": "joint",
                            "parent": other.name}
            elif layer.role in ("figure", "element"):
                ys, xs = np.nonzero(layer.alpha >= 128)
                if len(xs):
                    base = xs[ys >= ys.max() - max(1, (y1 - y0) // 20)]
                    hint = {"x": round(float(base.mean()), 1), "y": float(y1), "source": "base", "parent": None}
            out[layer.name] = hint
        return out

    def export_parts(self, dest, *, pad: int = 2, pivots: dict | None = None) -> Path:
        """Write trimmed per-layer PNGs (parts/NNN_name.png, `pad` px of transparent margin) and parts.json with
        each part's canvas position, size, draw order, group, blend, opacity and pivot hint. Returns the JSON path.

        When `self.tree` or per-layer `made`/`depth` is present, parts.json also carries each part's tree role,
        `of`, `parent`, `moves_with` when supplied, `motion`, `side`, `depth`, `made_share` and `open` (plus `camera` and `picture` at top
        level). Without new fields the output stays identical to the legacy format.
        """
        import numpy as np
        from PIL import Image

        dest = Path(dest)
        for layer in self.layers:
            entry_name(layer.name, "layer")
        (dest / "parts").mkdir(parents=True, exist_ok=True)
        import layer_fields

        carried = layer_fields.inventory(self)
        carry_fields = bool(carried or self.source.get("carried_fields") or self.has_clips() or
                            any((r.get("motion") or {}).get("kind") == "scale_from"
                                for r in (self.tree or {}).get("parts", ())))
        rich = self.tree is not None or any(la.made is not None or la.depth is not None for la in self.layers)
        tree_rows = {}
        if self.tree is not None:
            import layer_tree

            tree_rows = layer_tree.row_map(self.tree)
        base_pivots = self.pivots()
        if tree_rows:
            for name, trow in tree_rows.items():
                j = trow.get("joint")
                if isinstance(j, dict) and isinstance(j.get("x"), (int, float)) and isinstance(j.get("y"), (int, float)):
                    base_pivots[name] = {"x": round(float(j["x"]), 1), "y": round(float(j["y"]), 1),
                                         "source": str(j.get("by") or "tree"), "parent": trow.get("parent")}
        pivots = {**base_pivots, **{k: v for k, v in (pivots or {}).items() if k in self.names()}}
        rows, without_pixels = [], []
        folders = self.folders()
        for i, layer in enumerate(self.ordered()):
            box = layer.bbox()
            sidecar = {}
            if carry_fields:
                sidecar = {"source": layer.source, "provenance": layer.provenance,
                           "extra": layer.extra, "ways": layer.ways, "made": layer.made,
                           "completed": layer.completed, "depth_map": layer.depth}
                sidecar = layer_fields.write({k: v for k, v in sidecar.items() if v is not None},
                                             dest, f"{i:03d}_{layer.name}")
            if box is None:
                if carry_fields:
                    without_pixels.append({"name": layer.name, "fields": sidecar})
                continue
            x0, y0 = max(0, box[0] - pad), max(0, box[1] - pad)
            x1, y1 = min(self.width, box[2] + pad), min(self.height, box[3] + pad)
            rel = f"parts/{i:03d}_{layer.name}.png"
            crop = layer.rgba[y0:y1, x0:x1]
            Image.fromarray(crop, "RGBA").save(dest / rel, compress_level=6)
            comp = layer.completed if layer.completed is not None else (layer.made > 0 if layer.made is not None else None)
            done = comp[y0:y1, x0:x1] if comp is not None else None
            trow = tree_rows.get(layer.name)
            entry = {"name": layer.name, **({"id": layer.id} if layer.id else {}),
                     "image": rel, "x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0,
                     "draw_order": i, "group": list(folders[layer.name]), "blend": layer.blend,
                     "opacity": layer.opacity, "visible": layer.visible,
                     "role": (trow.get("role") if trow and trow.get("role") else layer.role),
                     "part": layer.part, "pivot": pivots.get(layer.name),
                     "completed_pixels": int(done.sum()) if done is not None else 0,
                     "sha256": _digest(crop)}
            if self.rest_shadow(layer):
                entry["rest_only"] = True
                entry["note"] = "Switch this shadow off when its caster moves."
            if carrier := self.rest_patch_carrier(layer):
                entry.update(rest_only=True, seen_of=carrier,
                             note=f"Switch this resting correction off when {carrier} moves.")
            if self.moved_shadow(layer):
                entry["moved_only"] = True
                entry["note"] = "Switch this shadow on when its caster moves (and switch the rest-only shadow off)."
            if rich:
                opaque = int((layer.alpha > 0).sum())
                made_px = int(((layer.made > 0) & (layer.alpha > 0)).sum()) if layer.made is not None else 0
                depth_range = trow.get("depth") if trow else None
                if depth_range is None and layer.depth is not None and opaque > 0:
                    vals = layer.depth[layer.alpha > 0].astype(np.float64) / 65535.0
                    depth_range = [round(float(vals.min()), 4), round(float(vals.max()), 4)]
                entry.update({
                    "of": trow.get("of") if trow else None,
                    "parent": trow.get("parent") if trow else None,
                    "side": (trow.get("side") if trow and "side" in trow else layer.side),
                    "motion": trow.get("motion") if trow else None,
                    "depth": depth_range,
                    "made_share": round(made_px / opaque, 4) if opaque else 0.0,
                    "open": list(trow.get("open") or ()) if trow else [],
                })
                for extra_key in ("faces", "twins", "stratum", "stratum_of", "binding", "moves_with"):
                    if trow and trow.get(extra_key) is not None:
                        entry[extra_key] = trow[extra_key]
            if trow:
                for wkey in ("say", "word"):
                    if trow.get(wkey) is not None:
                        entry[wkey] = trow[wkey]
            if isinstance(layer.source, dict) and layer.source.get("unassigned_pieces") is not None:
                entry["unassigned_pieces"] = layer.source["unassigned_pieces"]
            if carry_fields:
                entry["fields"] = sidecar
            if trow and carry_fields:
                for key in layer_fields.TREE - entry.keys():
                    if trow.get(key) is not None:
                        entry[key] = trow[key]
            rows.append(entry)
        doc = {"schema": "artpipe.layerparts/1", "canvas": {"width": self.width, "height": self.height,
                                                           "origin": "top-left", "y": "down"},
               "profile": self.profile, "draw_order": "back to front", "parts": rows}
        if self.tree is not None:
            import layer_tree

            doc["tree"] = self.tree
            layer_tree.save(self.tree, dest)
            if self.tree.get("bend_groups"):
                doc["bend_groups"] = self.tree["bend_groups"]
            if self.tree.get("camera") is not None:
                doc["camera"] = self.tree["camera"]
            if self.tree.get("picture") is not None:
                doc["picture"] = self.tree["picture"]
        recipe = (self.source or {}).get("recipe") or ((self.tree or {}).get("recipe"))
        if recipe is not None:
            doc["recipe"] = recipe
        unassigned_list = (self.source or {}).get("unassigned")
        if unassigned_list is not None:
            doc["unassigned_pieces"] = unassigned_list
        if self._depth is not None:
            drel = "depth.png"
            Image.fromarray(self._depth).save(dest / drel)
            doc["depth"] = drel
            doc["depth_sha256"] = _digest(self._depth)
        if carry_fields:
            doc["fields"] = carried
            if without_pixels:
                doc["without_pixels"] = without_pixels
        path = dest / "parts.json"
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        return path

    def export_ora(self, dest, *, rest_layers=None) -> Path:
        """Write layers.ora, composite.png and layout.json with the compose block.

        Nested folders use `isolation="auto"` (OpenRaster pass-through, honoured by Krita). GIMP ignores that and
        always isolates folders. So a layer that darkens or lights stays in its folder only where the folder itself
        holds what lies under it, and moves out to the first folder that does otherwise: see `ora_folders`.
        """
        import xml.etree.ElementTree as ET
        import zipfile
        import compose

        composite = None
        if self.rest_patches() or any(layer.extra.get("carry", {}).get("residual") is not None for layer in self.layers):
            from transform import Raster

            composite = Raster(self.composite(), "RGBA")
        shown = self.one_rest_layer() if rest_layers is None else rest_layers
        folders = ora_folders(shown)
        specs = [{"image": layer.rgba, "name": self.export_label(layer), "x": 0, "y": 0, "z": i, "blend": layer.blend,
                  "opacity": layer.opacity, "visible": layer.visible,
                  **({"groups": folders[layer.name]} if folders[layer.name] else {})}
                 for i, layer in enumerate(shown.ordered())]
        _, ora, _ = compose.write_composition(Path(dest), specs, name=self.source.get("name", "layers"),
                                              size=[self.width, self.height], space=self.space,
                                              background=self.background, write_ora=True, exif="ignore",
                                              composite_override=composite)
        ora_path = Path(ora)
        tmp_path = ora_path.with_suffix(".ora.tmp")
        with zipfile.ZipFile(ora_path, "r") as zin, zipfile.ZipFile(tmp_path, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                if info.filename == "stack.xml":
                    root = ET.fromstring(data)
                    top = root.find("stack")
                    if top is not None:
                        for st in top.iter("stack"):
                            if st is not top:
                                st.set("isolation", "auto")
                    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
                compress = zipfile.ZIP_STORED if info.filename == "mimetype" else zipfile.ZIP_DEFLATED
                zout.writestr(info.filename, data, compress_type=compress)
        tmp_path.replace(ora_path)
        return ora_path


AT_REST = "At rest (hide when moving)"
ORA_STRAY = 0.02  # share of a blend layer's pixels that may lie beside what its folder holds


def ora_folders(layers: LayerSet) -> dict[str, list[str]]:
    """The folder of each layer in ORA. A blend layer goes no deeper than the folder that holds what it falls on."""
    import numpy as np

    out: dict[str, list[str]] = {}
    held: dict = {}  # open folders with what they cover so far
    paths = layers.folders()
    for layer in layers.ordered():
        path = paths[layer.name]
        depth = len(path)
        if layer.blend != "normal" and depth:
            px = layer.rgba[..., :3].astype(np.float32) / 255.0
            force = layer.alpha.astype(np.float32) / 255.0 * layer.opacity
            force *= 1.0 - px.min(axis=-1) if layer.blend == "multiply" else px.max(axis=-1)
            count = max(int((force > 8 / 255).sum()), 1)
            while depth and (path[:depth] not in held
                             or int(((force > 8 / 255) & (held[path[:depth]] < 0.5)).sum()) > ORA_STRAY * count):
                depth -= 1
        path = path[:depth]
        held = {k: v for k, v in held.items() if path[:len(k)] == k}  # the others end here
        for k in range(1, depth + 1):
            under = held.setdefault(path[:k], np.zeros((layers.height, layers.width), dtype=np.float32))
            if layer.blend == "normal" and layer.visible:
                under += (1.0 - under) * (layer.alpha.astype(np.float32) / 255.0 * layer.opacity)
        out[layer.name] = list(path)
    return out


def ora_baked(layers: LayerSet) -> list[dict]:
    """Report blend layers that left their folder in ORA so that GIMP shows them as Krita and the PSD do."""
    folders, own, notes = ora_folders(layers), layers.folders(), []
    for layer in layers.ordered():
        to = folders[layer.name]
        if to != list(own[layer.name]):
            notes.append({
                "format": "ora", "layer": layer.name, "rule": "isolation", "from_group": list(own[layer.name]), "to_group": to,
                "detail": (f"{layer.blend} layer moved out of folder {'/'.join(own[layer.name])!r} to "
                           f"{'/'.join(to) or 'the top'!r}, directly above what it falls on: GIMP blends only inside a folder"),
            })
    return notes


def _digest(arr) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _raster(folder, row, field):
    value = row.get(field)
    if isinstance(value, str) and value and not PureWindowsPath(value).anchor:
        target = (folder / value).resolve()
        if target.is_relative_to(folder):
            return target
    raise ValueError(f"layer {row['name']!r} {field} {value!r}: expected a relative path inside {folder}")


def _doc_file(folder, value, label):
    if isinstance(value, str) and value and not PureWindowsPath(value).anchor:
        target = (folder / value).resolve()
        if target.is_relative_to(folder):
            return target
    raise ValueError(f"{label} {value!r}: expected a relative path inside {folder}")


def load(path) -> LayerSet:
    """Read a layerset.json written by `LayerSet.save`, checking each raster, depth, made and tree against its digest."""
    import numpy as np
    from PIL import Image

    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not {SCHEMA}")
    canvas = doc["canvas"]
    folder = path.parent.resolve()
    tree = None
    if doc.get("tree") is not None:
        import layer_tree

        tree_ref = doc["tree"]
        if isinstance(tree_ref, dict):
            rel = tree_ref.get("file") or tree_ref.get("path")
            want_sha = tree_ref.get("sha256")
        else:
            rel = tree_ref
            want_sha = doc.get("tree_sha256")
        tree_path = _doc_file(folder, rel, "tree")
        if not tree_path.is_file():
            raise ValueError(f"tree file {rel!r} is missing")
        if want_sha and layer_tree.file_digest(tree_path) != want_sha:
            raise ValueError(f"tree file {rel!r} does not match its recorded digest")
        tree = layer_tree.load(tree_path)
    canvas_depth = None
    if doc.get("depth") is not None:
        dpath = _doc_file(folder, doc["depth"], "depth")
        with Image.open(dpath) as im:
            if im.mode not in ("I;16", "I;16B", "I"):
                raise ValueError(f"canvas depth map {doc['depth']!r} is not 16-bit (mode {im.mode})")
            canvas_depth = np.asarray(im, dtype=np.uint16)
        if doc.get("depth_sha256") and _digest(canvas_depth) != doc["depth_sha256"]:
            raise ValueError("canvas depth map does not match its recorded digest")
    out = LayerSet(canvas["width"], canvas["height"], profile=LEGACY_PROFILES.get(doc.get("profile"), doc.get("profile", "generic")),
                   space=canvas.get("space", "srgb"), background=canvas.get("background", "transparent"),
                   source=doc.get("source"), provenance=doc.get("provenance"), tree=tree, depth=canvas_depth)
    out.folder = folder
    import layer_fields

    for row in doc["layers"]:
        entry_name(row.get("name"), "layer")
        with Image.open(_raster(folder, row, "image")) as im:
            rgba = np.asarray(im.convert("RGBA"))
        if row.get("sha256") and _digest(rgba) != row["sha256"]:
            raise ValueError(f"layer {row['name']} does not match its recorded digest")
        completed = None
        if row.get("completed") is not None:
            with Image.open(_raster(folder, row, "completed")) as im:
                completed = np.asarray(im.convert("L")) > 127
        made = None
        if row.get("made") is not None:
            with Image.open(_raster(folder, row, "made")) as im:
                if im.mode in ("I;16", "I;16B", "I"):
                    made = np.asarray(im, dtype=np.uint16)
                else:
                    made = np.asarray(im.convert("L"), dtype=np.uint8)
            if row.get("made_sha256") and _digest(made) != row["made_sha256"]:
                raise ValueError(f"layer {row['name']} made mask does not match its recorded digest")
        depth = None
        if row.get("depth") is not None:
            with Image.open(_raster(folder, row, "depth")) as im:
                if im.mode not in ("I;16", "I;16B", "I"):
                    raise ValueError(f"layer {row['name']} depth map {row['depth']!r} is not 16-bit (mode {im.mode})")
                depth = np.asarray(im, dtype=np.uint16)
            if row.get("depth_sha256") and _digest(depth) != row["depth_sha256"]:
                raise ValueError(f"layer {row['name']} depth map does not match its recorded digest")
        extra = layer_fields.read(row.get("extra"), folder)
        if row.get("rest_only"):
            extra = {**(extra or {}), "rest_only": True}
        if row.get("moved_only"):
            extra = {**(extra or {}), "moved_only": True}
        out.add(row["name"], rgba, id=row.get("id"), group=row.get("group", ()), z=row["z"], completed=completed,
                made=made, ways=row.get("ways"), depth=depth,
                blend=row.get("blend", "normal"), opacity=row.get("opacity", 1.0), visible=row.get("visible", True),
                role=row.get("role", "element"), side=row.get("side"), part=row.get("part"),
                source=row.get("source"), provenance=row.get("provenance"), extra=extra)
    return out


def bleed_colour(rgba, radius: int = 2):
    """Copy the nearest opaque colour into transparent pixels within `radius` (alpha untouched).

    Resamplers that read straight-alpha neighbours then never pull in black at the edge.
    """
    import numpy as np
    from scipy import ndimage

    out = np.array(rgba, copy=True)
    known = out[:, :, 3] > 0
    ys = np.flatnonzero(known.any(axis=1))
    if not len(ys):
        return out
    if len(ys) == out.shape[0] and known.all():
        return out
    xs = np.flatnonzero(known[ys[0]:ys[-1] + 1].any(axis=0))
    h, w = out.shape[:2]
    y0, y1 = max(0, int(ys[0]) - radius), min(h, int(ys[-1]) + radius + 1)
    x0, x1 = max(0, int(xs[0]) - radius), min(w, int(xs[-1]) + radius + 1)
    sub_known = known[y0:y1, x0:x1]
    if sub_known.all():
        return out
    dist, (iy, ix) = ndimage.distance_transform_edt(~sub_known, return_indices=True)
    near = (~sub_known) & (dist <= radius)
    sub = out[y0:y1, x0:x1]
    sub[near, :3] = sub[iy[near], ix[near], :3]
    return out


def supplied_pivots(doc) -> tuple[dict, list]:
    """Pivots given by a caller: {name: {"x", "y"}}, or a document holding that map under "pivots" (keypoints).

    Returns (pivots, skipped names). Each kept entry has float x and y, `source` (default "supplied"), `parent`
    and `confidence` (0..1 or None); entries without finite x and y are skipped.
    """
    import math

    table = doc.get("pivots") if isinstance(doc, dict) and isinstance(doc.get("pivots"), dict) else doc
    out, skipped = {}, []
    for name, p in (table or {}).items() if isinstance(table, dict) else ():
        try:
            x, y = float(p["x"]), float(p["y"])
        except (TypeError, KeyError, ValueError):
            skipped.append(name)
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            skipped.append(name)
            continue
        conf = p.get("confidence")
        conf = float(conf) if isinstance(conf, (int, float)) and 0 <= conf <= 1 else None
        entry = {"x": round(x, 1), "y": round(y, 1), "source": str(p.get("source") or "supplied"),
                 "parent": p.get("parent"), "confidence": conf}
        if p.get("guess"):
            entry["guess"] = True
        out[name] = entry
    return out, skipped
