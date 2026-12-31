"""The free models the sample report shows: pinned in models.lock.json, fetched once, each one GLB of one form.

Form: metres, +Y up, facing +Z, standing on the ground at the origin. A node "Model" above the untouched scene brings
that about, so rigs, clips and materials stay as their makers left them."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import threading
import urllib.parse
import urllib.request

import numpy as np

LOCK = Path(__file__).resolve().parents[2] / "eval/artpipe/samples/models.lock.json"
HOSTS = {"dl.polyhaven.org", "raw.githubusercontent.com"}
LIMIT = 30 * 2 ** 20


def rows():
    return json.loads(LOCK.read_text(encoding="utf8"))["models"]


def folder(home):
    return Path(home) / "data/artpipe/sample-models"


def fitting(spec):
    """The rows a recipe's input allows: `of` one or more groups, `is` tags they all need, `not` tags none may have,
    `max_width` the most a model may be wide for its height."""
    def names(key):
        value = spec.get(key, [])
        return {value} if isinstance(value, str) else set(value)
    return [r for r in rows() if (not names("of") or r["group"] in names("of")) and names("is") <= set(r["tags"])
            and not names("not") & set(r["tags"]) and spec.get("min_triangles", 0) <= r["triangles"] <= spec.get("max_triangles", 10 ** 9)
            and max(r["size"][0], r["size"][2]) <= spec.get("max_width", 10 ** 9) * r["size"][1]]


def choose(spec, r, index, count, taken=(), used=None, kind=None):
    """The id for sample `index` of `count`, a different one for each: `r` is the same for all samples of a kind,
    shuffles the pool, and deals it out to them. None that is `taken` by another input of the sample.
    `used` is {id: kinds that older reports showed it with}: new models come first, those this `kind` had come last."""
    order = [row["id"] for row in rows()]
    r.shuffle(order)
    known = lambda i: (i in used) + (kind in used.get(i, ())) if used else 0
    order.sort(key=known)
    fits = {row["id"] for row in fitting(spec)}
    hands = [[i for i in order[at::count] if i in fits] for at in range(count)]
    few = [i for i in order if i in fits]
    if not few:
        raise ValueError(f"no model fits {spec}")
    if not all(hands) or sum(known(h[0]) for h in hands) > sum(map(known, few[:count])):  # few fit, or few new ones: deal out only those
        hands = [few[at::count] or few for at in range(count)]
    mine = [i for i in hands[index % count] if i not in taken]
    if not mine or known(mine[0]) == 2:  # nothing left, or this kind had it: any other that fits
        free = [i for i in few if i not in taken]
        rest = [i for i in free if known(i) < 2]
        mine = rest[-1 - index % len(rest):] if rest else mine or free or few
    return mine[0]


def download(url):
    if urllib.parse.urlsplit(url).hostname not in HOSTS:
        raise ValueError(f"not a source of the model pool: {url}")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "asset-fetch/1.0"}), timeout=60) as answer:
        data = answer.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError(f"too large: {url}")
    return data


def pack(files):
    """One GLB of a glTF file and the files it names. `files` is {path: bytes}, the glTF or GLB first."""
    name, data = next(iter(files.items()))
    if data[:4] == b"glTF":
        return data
    doc, blob = json.loads(data), bytearray()

    def add(content):
        blob.extend(bytes(-len(blob) % 4))
        blob.extend(content)
        return len(blob) - len(content)

    def named(uri):
        return files[(Path(name).parent / urllib.parse.unquote(uri)).as_posix()]
    starts = [add(named(b["uri"])) for b in doc["buffers"]]
    for view in doc["bufferViews"]:
        view["byteOffset"], view["buffer"] = view.get("byteOffset", 0) + starts[view["buffer"]], 0
    for image in doc.get("images", []):
        if "uri" in image:
            content = named(image.pop("uri"))
            image["mimeType"] = "image/png" if content[:4] == b"\x89PNG" else "image/jpeg"
            image["bufferView"] = len(doc["bufferViews"])
            doc["bufferViews"].append(dict(buffer=0, byteOffset=add(content), byteLength=len(content)))
    return write(doc, blob)


def write(doc, blob):
    blob = bytes(blob) + bytes(-len(blob) % 4)
    doc["buffers"] = [{"byteLength": len(blob)}]
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return b"".join([struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)), struct.pack("<I4s", len(text), b"JSON"), text,
                     struct.pack("<I4s", len(blob), b"BIN\0"), blob])


def read(data):
    """The document and the binary part of a GLB."""
    size = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20:20 + size]), data[28 + size:]


def values(doc, blob, index):
    """An accessor as an array of numbers, one row each."""
    row = doc["accessors"][index]
    view = doc["bufferViews"][row["bufferView"]]
    kind = np.dtype({5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[row["componentType"]])
    wide = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[row["type"]]
    start, step = view.get("byteOffset", 0) + row.get("byteOffset", 0), view.get("byteStride") or wide * kind.itemsize
    out = np.ndarray((row["count"], wide), kind, blob, start, (step, kind.itemsize)).astype(float)
    return out / np.iinfo(kind).max if row.get("normalized") else out


def matrix(node):
    if "matrix" in node:
        return np.reshape(node["matrix"], (4, 4)).T.astype(float)
    x, y, z, w = node.get("rotation", (0, 0, 0, 1))
    out = np.eye(4)
    out[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * node.get("scale", (1, 1, 1))
    out[:3, 3] = node.get("translation", (0, 0, 0))
    return out


def pose(doc, blob, clip, share):
    """Put the nodes where the clip has them at `share` (0..1) of its length."""
    tracks = [(c, clip["samplers"][c["sampler"]]) for c in clip["channels"] if c["target"]["path"] != "weights"]
    times = [values(doc, blob, s["input"])[:, 0] for _, s in tracks]
    at = share * max(t[-1] for t in times)
    for (channel, s), t in zip(tracks, times):
        keys = values(doc, blob, s["output"])
        i = int(np.clip(np.searchsorted(t, at) - 1, 0, max(len(t) - 2, 0)))
        j = min(i + 1, len(t) - 1)
        mix = float(np.clip((at - t[i]) / max(t[j] - t[i], 1e-9), 0, 1)) if s.get("interpolation") != "STEP" else 0
        end = keys[j]
        if channel["target"]["path"] == "rotation":
            end = end * (1 if keys[i] @ end >= 0 else -1)
        value = keys[i] * (1 - mix) + end * mix
        if channel["target"]["path"] == "rotation":
            value = value / np.linalg.norm(value)
        doc["nodes"][channel["target"]["node"]][channel["target"]["path"]] = value.tolist()


def surfaces(doc, blob):
    """(node, primitive, points, one 3 x 3 turn per point) for all that is shown, where it stands now, rigs included."""
    world, stack = {}, [(i, np.eye(4)) for i in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    while stack:
        i, above = stack.pop()
        world[i] = above @ matrix(doc["nodes"][i])
        stack += [(c, world[i]) for c in doc["nodes"][i].get("children", [])]
    for i, at in sorted(world.items()):
        node = doc["nodes"][i]
        for part in doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else ():
            p = values(doc, blob, part["attributes"]["POSITION"])
            turn = np.broadcast_to(at, (len(p), 4, 4))
            if "skin" in node:
                skin = doc["skins"][node["skin"]]
                rest = values(doc, blob, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
                bones = np.stack([world[j] for j in skin["joints"]]) @ rest
                share = values(doc, blob, part["attributes"]["WEIGHTS_0"])
                share = share / np.maximum(share.sum(1, keepdims=True), 1e-9)
                turn = np.einsum("nj,njab->nab", share, bones[values(doc, blob, part["attributes"]["JOINTS_0"]).astype(int)])
            yield node, part, np.einsum("nab,nb->na", turn, np.c_[p, np.ones(len(p))])[:, :3], turn[:, :3, :3]


def points(doc, blob):
    return np.concatenate([p for _, _, p, _ in surfaces(doc, blob)])


def still(data, clip=None, share=0., keep=None):
    """The model as one plain mesh in metres: no rig, no clips, its materials kept. `clip` and `share` choose the pose,
    `keep(node name, material name)` chooses the surfaces."""
    doc, blob = read(data)
    blob = bytearray(blob)
    if clip is not None:
        pose(doc, blob, next(a for a in doc["animations"] if a["name"] == clip), share)

    def add(numbers):
        numbers = numbers.astype("<f4")
        blob.extend(bytes(-len(blob) % 4))
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=numbers.nbytes))
        doc["accessors"].append(dict(bufferView=len(doc["bufferViews"]) - 1, componentType=5126, count=len(numbers), type="VEC3",
                                     min=numbers.min(0).tolist(), max=numbers.max(0).tolist()))
        blob.extend(numbers.tobytes())
        return len(doc["accessors"]) - 1
    parts = []
    for node, part, p, turn in list(surfaces(doc, blob)):
        if keep and not keep(node["name"], doc["materials"][part["material"]]["name"]):
            continue
        given = {k: v for k, v in part["attributes"].items() if k.startswith(("TEXCOORD", "COLOR"))}
        given["POSITION"] = add(p)
        if "NORMAL" in part["attributes"]:
            n = np.einsum("nab,nb->na", turn, values(doc, blob, part["attributes"]["NORMAL"]))
            given["NORMAL"] = add(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9))
        parts.append({**{k: v for k, v in part.items() if k not in ("targets", "extras")}, "attributes": given})
    doc.update(nodes=[dict(name="Body", mesh=0)], meshes=[dict(name="Body", primitives=parts)], scenes=[dict(nodes=[0])], scene=0)
    for name in ("skins", "animations"):
        doc.pop(name, None)
    return write(doc, blob)


def prune(doc):
    """Without the nodes that no scene shows: some programs would bring them back."""
    seen, stack = set(), [i for scene in doc["scenes"] for i in scene.get("nodes", [])] + [j for skin in doc.get("skins", []) for j in skin["joints"]]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            stack += doc["nodes"][i].get("children", [])
    new = {old: at for at, old in enumerate(sorted(seen))}
    doc["nodes"] = [doc["nodes"][i] for i in sorted(seen)]
    for holder, key in [(n, "children") for n in doc["nodes"]] + [(s, "nodes") for s in doc["scenes"]] + [(k, "joints") for k in doc.get("skins", [])]:
        if key in holder:
            holder[key] = [new[i] for i in holder[key]]
    for skin in doc.get("skins", []):
        skin.pop("skeleton", None)  # only a hint, the joints say enough
    for clip in doc.get("animations", []):
        clip["channels"] = [c for c in clip["channels"] if c["target"].get("node") in new]
        for channel in clip["channels"]:
            channel["target"]["node"] = new[channel["target"]["node"]]
    return doc


def form(data, row):
    """The model `height` metres tall, turned by `turn` degrees to face +Z, on the ground, without the nodes in `drop`."""
    doc, blob = read(data)
    drop = {i for i, n in enumerate(doc["nodes"]) if n.get("name") in row.get("drop", ())}
    for holder in [*doc["nodes"], *doc["scenes"]]:
        for key in ("children", "nodes"):
            if drop & set(holder.get(key, ())):
                holder[key] = [i for i in holder[key] if i not in drop]
                if not holder[key]:
                    del holder[key]
    if doc.get("extensions", {}).pop("KHR_materials_variants", None):  # the usual look only: not every block knows variants
        for part in (p for m in doc["meshes"] for p in m["primitives"]):
            part.get("extensions", {}).pop("KHR_materials_variants", None)
        doc["extensionsUsed"] = [e for e in doc["extensionsUsed"] if e != "KHR_materials_variants"]
    a = np.radians(row.get("turn", 0)) / 2
    top = dict(name="Model", rotation=[0, round(float(np.sin(a)), 7), 0, round(float(np.cos(a)), 7)])
    p = points(doc, blob) @ matrix(top)[:3, :3].T
    low, high = p.min(0), p.max(0)
    scale = row["height"] / (high - low)[1]
    middle = np.array([(low + high)[0] / 2, low[1], (low + high)[2] / 2])
    scene = doc["scenes"][doc.get("scene", 0)]
    top.update(scale=[round(float(scale), 7)] * 3, translation=[round(float(v), 5) for v in -middle * scale], children=scene["nodes"])
    doc["nodes"].append(top)
    scene["nodes"] = [len(doc["nodes"]) - 1]
    return write(prune(doc), blob)


def one(home, name):
    """The file of one model, downloaded, checked and brought into its form when it is missing."""
    path = folder(home) / f"{name}.glb"
    if not path.is_file():
        row = next(r for r in rows() if r["id"] == name)
        files = {}
        for part, url, size, sha in row["files"]:
            files[part] = download(url)
            if len(files[part]) != size or hashlib.sha256(files[part]).hexdigest() != sha:
                raise ValueError(f"{url} is not the file that was pinned")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.part")
        part.write_bytes(form(pack(files), row))
        part.replace(path)
    return path


def fetch(home):
    """All of them: {id: file}."""
    names = [r["id"] for r in rows()]
    with ThreadPoolExecutor(6) as pool:
        return dict(zip(names, pool.map(lambda n: one(home, n), names)))
