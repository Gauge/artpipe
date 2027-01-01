"""Texture maps of a GLB: read them per material, or put new ones in without touching mesh data.

read(path) and read_base_colors(path) give pictures by material index. replace(path, {index: {slot: picture}}, out)
writes a copy with those pictures. Slots are base_color, normal, orm and emissive.
"""
import io

import depth_map
import glbcheck
import spatial

SLOTS = ("base_color", "normal", "orm", "emissive")


def holder(material, slot, create=False):
    """The object and key that hold a slot's texture reference."""
    if slot in ("base_color", "orm"):
        pbr = material.setdefault("pbrMetallicRoughness", {}) if create else material.get("pbrMetallicRoughness", {})
        return pbr, "baseColorTexture" if slot == "base_color" else "metallicRoughnessTexture"
    return material, "normalTexture" if slot == "normal" else "emissiveTexture"


def image_index(doc, info):
    texture = doc["textures"][info["index"]]
    webp = texture.get("extensions", {}).get("EXT_texture_webp", {})
    source = webp.get("source", texture.get("source"))
    if source is None:
        raise ValueError("This texture has no PNG, JPEG or WebP image. Unpack KTX2 textures first")
    return source


def with_replacement_image(doc, info, source, textures_by_sampler):
    """Point a material slot at a shared replacement image with its own sampler."""
    textures = doc.setdefault("textures", [])
    sampler = textures[info["index"]].get("sampler") if "index" in info else None
    if sampler not in textures_by_sampler:
        textures_by_sampler[sampler] = len(textures)
        textures.append({"source": source, **({"sampler": sampler} if sampler is not None else {})})
    return {**info, "index": textures_by_sampler[sampler]}


def largest(doc):
    """Material index that covers the most triangles."""
    count = {}
    for mesh in doc.get("meshes", []):
        for prim in mesh["primitives"]:
            at = prim.get("indices", prim["attributes"].get("POSITION"))
            if "material" in prim and at is not None:
                count[prim["material"]] = count.get(prim["material"], 0) + doc["accessors"][at]["count"]
    if not count:
        raise ValueError("The model has no material")
    return max(count, key=lambda i: (count[i], -i))


def choose(doc, name):
    if name is None:
        return largest(doc)
    names = [m.get("name") for m in doc.get("materials", [])]
    if names.count(name) != 1:
        raise ValueError(f"No single material named {name!r}. Materials: {names}")
    return names.index(name)


def png(picture):
    from PIL import Image

    image = picture if isinstance(picture, Image.Image) else Image.open(picture)
    image = depth_map.eight_bit(image).convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue(), list(image.size)


def read(path, slots=SLOTS):
    """[{name, maps: {slot: PIL image}, unread: {slot: reason}}] in material order."""
    from PIL import Image

    doc, blob, _ = glbcheck._parse_glb_container(path)
    rows, pictures = [], {}
    for i, material in enumerate(doc.get("materials", [])):
        row = {"name": material.get("name", str(i)), "maps": {}, "unread": {}}
        for slot in slots:
            where, key = holder(material, slot)
            if key not in where:
                continue
            try:
                index = image_index(doc, where[key])
                if index not in pictures:
                    view = doc["bufferViews"][doc["images"][index]["bufferView"]]
                    start = view.get("byteOffset", 0)
                    image = Image.open(io.BytesIO(blob[start:start + view["byteLength"]]))
                    alpha = "A" in image.getbands() or "transparency" in image.info
                    pictures[index] = depth_map.eight_bit(image).convert("RGBA" if alpha else "RGB")
                row["maps"][slot] = pictures[index]
            except (ValueError, OSError) as error:
                row["unread"][slot] = str(error)
        rows.append(row)
    return rows


def read_base_colors(path):
    """{material index: PIL image} for every material that has a colour map."""
    return {i: row["maps"]["base_color"] for i, row in enumerate(read(path)) if "base_color" in row["maps"]}


def neutral(material, slot, size):
    """The flat picture that shows the same as a slot without a map."""
    from PIL import Image

    def srgb(value):
        value = min(1.0, max(0.0, value))
        return round(255 * (value * 12.92 if value <= .0031308 else 1.055 * value ** (1 / 2.4) - .055))

    pbr = material.get("pbrMetallicRoughness", {})
    if slot == "base_color":
        r, g, b, a = pbr.get("baseColorFactor", [1, 1, 1, 1])
        colour = (srgb(r), srgb(g), srgb(b)) + ((round(a * 255),) if a < 1 else ())
    elif slot == "normal":
        colour = (128, 128, 255)
    elif slot == "orm":
        colour = (255, round(255 * pbr.get("roughnessFactor", 1)), round(255 * pbr.get("metallicFactor", 1)))
    else:
        colour = tuple(srgb(v) for v in material.get("emissiveFactor", [0, 0, 0]))
    return Image.new("RGBA" if len(colour) == 4 else "RGB", tuple(size), colour)


def replace(path, changes, out):
    """Write path to out with changes, {material index: {slot: path or PIL image}}. Gives {index: {slot: size}}."""
    doc, blob, _ = glbcheck._parse_glb_container(path)
    buffer = spatial.GLBuffer()
    buffer.data = bytearray(blob or b"")
    buffer.views = doc.setdefault("bufferViews", [])
    sizes = {index: put(doc, buffer, index, new) for index, new in changes.items()}
    compact(doc, buffer)
    buffer.write(out, doc)
    _, errors, _ = glbcheck.inspect_kept(out, [path], allow_open=True)
    if errors:
        raise ValueError("; ".join(errors))
    return sizes


def put(doc, buffer, index, new):
    material, sizes = doc["materials"][index], {}
    prims = [p for m in doc.get("meshes", []) for p in m["primitives"] if p.get("material") == index]
    if not all("TEXCOORD_0" in p["attributes"] for p in prims):
        raise ValueError("The model has no UVs for this material. Run meshprep first")
    for slot, picture in new.items():
        data, size = png(picture)
        where, key = holder(material, slot, create=True)
        info = where.get(key, {})
        # A new texture entry keeps other materials that share the old image unchanged.
        sampler = doc["textures"][info["index"]].get("sampler") if info else None
        doc.setdefault("images", []).append({"bufferView": buffer.append(data), "mimeType": "image/png",
                                             "name": slot})
        doc.setdefault("textures", []).append({"source": len(doc["images"]) - 1,
                                               **({"sampler": sampler} if sampler is not None else {})})
        fresh = not info
        where[key] = {**info, "index": len(doc["textures"]) - 1}
        if slot == "orm":
            occlusion = material.get("occlusionTexture", {})
            material["occlusionTexture"] = {**occlusion, "index": where[key]["index"]}
            if fresh:
                where.update(metallicFactor=1.0, roughnessFactor=1.0)
        elif slot == "base_color" and fresh:
            where["baseColorFactor"] = [1.0, 1.0, 1.0, where.get("baseColorFactor", [1, 1, 1, 1])[3]]
        elif slot == "emissive" and fresh:
            material["emissiveFactor"] = [1.0, 1.0, 1.0]
        sizes[slot] = size
    return sizes


def compact(doc, buffer):
    """Empty the byte ranges of images nothing points to, so replaced maps do not add weight."""
    def references(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key.lower().endswith("texture") and isinstance(item, dict) and "index" in item:
                    yield item["index"]
                yield from references(item)
        elif isinstance(value, list):
            for item in value:
                yield from references(item)

    if any(name.startswith(("VRM", "KHR_texture_basisu")) for name in doc.get("extensionsUsed", [])):
        return  # these reference images in ways this does not follow
    materials = doc.get("materials", [])
    images = doc.get("images", [])
    texture_table = doc.get("textures", [])
    if not images and not texture_table:
        return
    textures = sorted(set(references(materials)))
    remap = {old: new for new, old in enumerate(textures)}
    kept = [texture_table[i] for i in textures]
    used = sorted({image_index({"textures": kept}, {"index": i}) for i in range(len(kept))})
    dead = {image["bufferView"] for i, image in enumerate(images) if i not in used and "bufferView" in image}
    alive = [i for i in range(len(buffer.views)) if i not in dead]
    move = {old: new for new, old in enumerate(alive)}

    def rename(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "bufferView":
                    value[key] = move[item]
                else:
                    rename(item)
        elif isinstance(value, list):
            for item in value:
                rename(item)

    def retarget(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key.lower().endswith("texture") and isinstance(item, dict) and "index" in item:
                    item["index"] = remap[item["index"]]
                retarget(item)
        elif isinstance(value, list):
            for item in value:
                retarget(item)

    retarget(materials)
    order = {old: new for new, old in enumerate(used)}
    for texture in kept:
        if "source" in texture:
            texture["source"] = order.get(texture["source"], 0)
        webp = texture.get("extensions", {}).get("EXT_texture_webp")
        if webp:
            webp["source"] = order[webp["source"]]
    for key, rows in (("textures", kept), ("images", [images[i] for i in used])):
        doc[key] = rows
        if not rows:
            del doc[key]  # glTF has no empty lists
    rename({k: v for k, v in doc.items() if k != "bufferViews"})
    data = bytearray()
    views = []
    for i in alive:
        view = dict(buffer.views[i])
        start = view.get("byteOffset", 0)
        data.extend(bytes(-len(data) % 4))
        piece = buffer.data[start:start + view["byteLength"]]
        view["byteOffset"] = len(data)
        data.extend(piece)
        views.append(view)
    buffer.data, buffer.views = data, views
