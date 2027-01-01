"""Fit fine normal directions where registered stereo could not resolve a depth.

    python fitviews_directions.py MODEL.glb SHEET --proof stereo.json --out FOLDER

The normal map is refined from two-light observations in the supplied stereo
region. The original geometry, its shading normals and other maps are kept.
"""
import argparse
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from capabilities.retexture import mesh, raster
import glb_maps
from spatial import GLBuffer
from workbench import fitviews, fitviews_detail as detail
from workbench.check_surface import Surface, picture, registered_details
from workbench.sheet_render import matched_renders, recipe_for, sun_for
from workbench.sight import from_glb

MIN_PIXELS = 60
MAX_SLOPE = .182


@dataclass(frozen=True)
class Proof:
    part: str
    pairs: tuple
    depth_limit: float
    lower: np.ndarray
    upper: np.ndarray
    evidence: str

    @classmethod
    def read(cls, path):
        data = json.loads(path.read_text())
        limit = float(data["depth_upper_mm"])
        lower = np.asarray(data["minimum_mm"], dtype=float)
        upper = np.asarray(data["maximum_mm"], dtype=float)
        names = data["camera_pairs"]
        if (data["method"] != "registered stereo" or data["verdict"] != "depth unresolved"
                or not np.isfinite(limit) or limit <= 0
                or lower.shape != (3,) or upper.shape != (3,)
                or not np.isfinite([lower, upper]).all() or np.any(upper <= lower)
                or not isinstance(names, list) or not all(isinstance(name, str) and name for name in names)
                or len(set(names)) < 2 or not isinstance(data["part"], str) or not data["part"]
                or not isinstance(data["evidence"], str) or not data["evidence"]):
            raise ValueError("need a documented stereo depth limit, two camera pairs and a bounded part")
        return cls(data["part"], tuple(names), limit, lower, upper, data["evidence"])

    def cameras(self, views):
        complete = {}
        for name in dict.fromkeys(view.pair for view in views if view.pair is not None):
            pair = tuple(sorted((view for view in views if view.pair == name), key=lambda view: view.low_side))
            if len(pair) == 2 and not pair[0].low_side and pair[1].low_side:
                a, b = pair
                if a.camera.told() == b.camera.told() and a.camera.size == b.camera.size:
                    complete[name] = pair
        if any(name not in complete for name in self.pairs):
            raise ValueError("the stereo witnesses must each have two lights at the registered camera")
        centre = (self.lower + self.upper)/2
        if not any(separated(complete[a][0], complete[b][0], centre) for a, b in combinations(self.pairs, 2)):
            raise ValueError("the stereo witnesses need distinct viewing directions")
        return complete

    def label(self, contributing):
        return {"description": f"fitted from light, depth below {self.depth_limit:g} mm",
                "depth_upper_mm": self.depth_limit, "measured_shape": False, "depth_evidence": self.evidence,
                "stereo_cameras": list(self.pairs), "light_pairs": list(contributing)}


def separated(a, b, point):
    def toward_camera(view):
        camera = view.camera
        if camera.distance is None:
            return camera.back
        return mesh.unit(camera.at+camera.back*camera.distance-point)

    return toward_camera(a) @ toward_camera(b) < np.cos(np.deg2rad(12.))


@dataclass
class Texels:
    row: np.ndarray
    col: np.ndarray
    point: np.ndarray
    basis: np.ndarray
    source: np.ndarray
    roughness: np.ndarray
    fresnel: np.ndarray

    def take(self, mask):
        return Texels(*(x[mask] for x in (self.row, self.col, self.point, self.basis,
                                         self.source, self.roughness, self.fresnel)))


def atlas(surface, region, index, proof, encoded, scale):
    """Build each sample's glTF normal frame on the original native atlas."""
    h, w = encoded.shape[:2]
    faces = np.flatnonzero(surface.material == index)
    face, bary, coverage = raster.fill(surface.uv[faces]*[w, h], (w, h))
    row, col = np.where((face >= 0) & (coverage == 1))
    ids, weight = faces[face[row, col]], bary[row, col]
    point = (surface.position[ids]*weight[..., None]).sum(1)
    bounded = ((point >= proof.lower) & (point <= proof.upper)).all(1)
    row, col, ids, weight, point = (x[bounded] for x in (row, col, ids, weight, point))
    geom = surface.position[ids]
    coords = surface.uv[ids]
    e1, e2 = geom[:, 1]-geom[:, 0], geom[:, 2]-geom[:, 0]
    uv1, uv2 = coords[:, 1]-coords[:, 0], coords[:, 2]-coords[:, 0]
    sign = np.sign(uv1[:, 0]*uv2[:, 1]-uv1[:, 1]*uv2[:, 0])
    normal = surface.mesh_normals(ids, weight)
    tangent = (e1*uv2[:, 1:2]-e2*uv1[:, 1:2])*sign[:, None]
    for owner, authored in region.tangents.items():
        on_part = surface.owner[ids] == owner
        first_face = np.flatnonzero(surface.owner == owner)[0]
        tri = surface.parts[owner].tris[ids[on_part]-first_face]
        interpolated = (authored[tri]*weight[on_part, :, None]).sum(1)
        tangent[on_part] = from_glb(interpolated[:, :3])/1000
        sign[on_part] = np.sign(interpolated[:, 3])
    valid = sign != 0
    tangent = mesh.unit(tangent-(tangent*normal).sum(1, keepdims=True)*normal)
    side = mesh.unit(np.cross(normal, tangent))*sign[:, None]
    basis = np.stack((tangent, side, normal), axis=1).astype(np.float32)
    source = encoded[row, col].astype(np.float32)/127.5-1.
    source[:, :2] *= scale
    source = mesh.unit(source)
    base, rm, *_ = surface.samples(ids, weight)
    coat, coat_roughness = fitviews.clearcoat(region.material)
    roughness = rm[:, 0]*(1-coat)+coat_roughness*coat
    fresnel = (mesh.to_linear(base)@detail.LUMA)*rm[:, 1]+.04*(1+.85*coat)*(1-rm[:, 1])
    return Texels(row, col, point, basis, source, roughness, fresnel).take(valid)


@dataclass
class Observation:
    view: np.ndarray
    sun: tuple
    baseline: np.ndarray
    goal: np.ndarray
    weight: np.ndarray
    visible: np.ndarray
    structure: np.ndarray
    around_reflection: np.ndarray

    def take(self, mask):
        return Observation(self.view[mask], self.sun, self.baseline[:, mask], self.goal[mask],
                           self.weight[mask], self.visible[mask], self.structure[mask], self.around_reflection[mask])


def luminance(rgba):
    return mesh.to_linear(rgba[..., :3].astype(np.float32)/255.)@detail.LUMA


def masked_mean(value, support, radius):
    total = detail.blur(np.where(support, value, 0), radius)
    return total/np.maximum(detail.blur(support.astype(np.float32), radius), .02)


def log_y(value):
    return np.log(np.maximum(value, .012))


def light_structure(a, b, common):
    """Require a fine edge in each exposure and a change under the other light."""
    first, second = (detail.band(log_y(x), .8, 12.) for x in (a, b))
    variation = np.sqrt(masked_mean((first-second)**2, common, 2.3))
    motif = np.sqrt(np.minimum(masked_mean(first**2, common, 2.3), masked_mean(second**2, common, 2.3)))
    return variation, common & (variation > .024) & (motif > .012)


def observe(surface, index, texels, sheet, pair, rendered, recipe):
    camera, a = picture(sheet, pair[0])
    _, b = picture(sheet, pair[1])
    if a.shape != b.shape or any(x.shape != a.shape for x in rendered):
        raise ValueError("reference and matched renders must use the paired camera's native size")
    face, _, depth = surface.rasterize(camera, camera.size)
    common = (face >= 0) & (surface.material[face] == index)
    for image in (a, b, *rendered):
        common &= image[..., 3] >= 252
    common = ndimage.binary_erosion(common, iterations=4)
    position, expected = camera.project(texels.point)
    x, y = np.floor(position).astype(np.int32).T
    h, w = common.shape
    in_frame = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = np.clip(x, 0, w-1), np.clip(y, 0, h-1)
    view = camera.back if camera.distance is None else mesh.unit(camera.at+camera.distance*camera.back-texels.point)
    view = np.broadcast_to(view, texels.point.shape).astype(np.float32)
    facing = (texels.basis[:, 2]*view).sum(1)
    slack = 1.7/(np.maximum(.22, facing)*camera.scale*(camera.distance or 1.))
    visible = in_frame & common[y, x] & (facing > .30) & (abs(depth[y, x]-expected) < slack)
    if visible.sum() < MIN_PIXELS:
        return None
    sundir = np.stack((camera.right, camera.up, camera.back), axis=1)
    lights = tuple((sundir@sun_for(recipe, row["lighting_role"])).astype(np.float32) for row in pair)
    observed = [luminance(image) for image in (a, b)]
    baseline = [luminance(image) for image in rendered]
    variation, structure = light_structure(*observed, common)
    light_change = log_y(observed[0])-log_y(observed[1])
    residual = light_change-(log_y(baseline[0])-log_y(baseline[1]))
    reflection = common & (masked_mean(variation, common, 3.) > .020) & (abs(light_change) > .26)
    around = ndimage.binary_dilation(reflection, iterations=8) & common
    # Fit the paired change in the feature while attenuating broader shading errors.
    goal = np.clip(residual-.50*masked_mean(residual, common, 18.),-2.5,2.5)

    def project(image):
        return raster.sample(image[..., None].astype(np.float32), *position.T)[:, 0]

    weight = np.where(visible, (.20+.80*np.minimum(1.,project(variation)/.17))*facing**2, 0.)
    return Observation(view, lights, np.stack([project(x) for x in baseline]), project(goal),
                       weight, visible, visible & (project(structure)>.55), visible & (project(around)>.40))


def direct(normal, view, light, halfway, alpha, fresnel, power):
    """Local GGX response, broadened by the recorded angular size of the light."""
    nv = np.maximum((normal*view).sum(1),.003)
    nl = np.maximum(normal@light,.001)
    nh = np.clip((normal*halfway).sum(1),0,1)

    def smith(cosine):
        return 2*cosine/(cosine+np.sqrt(alpha+(1-alpha)*cosine*cosine))

    d = alpha/(np.pi*((1-alpha)*(1-nh*nh)+alpha)**2)
    return (.25*power)*smith(nv)*smith(nl)*d*fresnel/np.maximum(nv,.055)


def response_loss(texels, observers, recipe):
    source = mesh.unit((texels.basis*texels.source[..., None]).sum(1))
    power = recipe["sun"]["strength_watts_per_square_metre"]*2.**recipe["exposure_stops"]
    radius = recipe["sun"]["angular_diameter_radians"]*.5
    alpha = np.clip(texels.roughness**2,.008,.70)**2+(radius*.46)**2
    prepared = []
    for camera in observers:
        reflected = []
        for light, baseline in zip(camera.sun, camera.baseline):
            halfway = mesh.unit(camera.view+light)
            direct_y = direct(source, camera.view, light, halfway, alpha, texels.fresnel, power)
            clean = (camera.weight>.06) & (direct_y>.12) & (baseline>.05) & (baseline<.94)
            scale = np.clip(np.quantile(baseline[clean]/direct_y[clean],.37),.20,1.3) if clean.sum()>=45 else .62
            reflected.append((light, halfway, scale, direct_y, baseline))
        prepared.append((camera, reflected))
    total = np.maximum(sum(camera.weight for camera in observers),.01)

    def loss(slope):
        normal = mesh.unit(source+(texels.basis[:, :2]*slope[..., None]).sum(1))
        cost = np.zeros(len(source), np.float32)
        for camera, reflected in prepared:
            terms = []
            for light, halfway, scale, old, base in reflected:
                change = direct(normal, camera.view, light, halfway, alpha, texels.fresnel, power)-old
                terms.append(log_y(np.minimum(base+scale*change,1.03))-log_y(base))
            error = terms[0]-terms[1]-camera.goal
            cost += camera.weight*(np.sqrt(error**2+.085**2)-.085)
        return cost/total+.95*(slope**2).sum(1)

    return loss


def solve(loss, count):
    """Search bounded tilts, retaining zero where it fits equally well."""
    xy = np.zeros((count,2), np.float32)
    before = best = loss(xy)

    def search(anchor, radii, spokes):
        nonlocal xy, best
        for radius in radii:
            for angle in np.arange(spokes)*2*np.pi/spokes:
                trial = anchor+np.float32([np.cos(angle)*radius,np.sin(angle)*radius])
                cost = loss(trial)
                use = (cost < best)&((trial**2).sum(1)<MAX_SLOPE**2)
                best = np.where(use,cost,best)
                xy = np.where(use[:, None],trial,xy)

    search(xy, (.018,.040,.075,.120,.175), 12)
    for radius in (.025,.012):
        search(xy, (radius,), 8)
    confidence = np.clip((before-best)/.070,0.,1.)
    return xy*np.sqrt(confidence)[:, None], before, best


def measured_choice(directions, costs):
    """Interpolate nearby successful tilts without cancelling opposite solutions."""
    selected = costs.argmin(axis=0)
    best = costs[selected, np.arange(len(selected))]
    close = np.linalg.norm(directions[:, None]-directions[selected], axis=2) < .085
    votes = np.exp(np.clip((best[None]-costs)/.020, -14, 0))*close
    estimate = (votes.T@directions)/votes.sum(0)[:, None]
    confidence = np.sqrt(np.clip((costs[0]-best)/.044, 0, 1))
    return estimate*confidence[:, None], costs[0], best


def measured_cost(proposed, target):
    """Compare both absolute exposures and their response to the changed lamp."""
    residual = proposed-target

    def robust(error):
        return np.sqrt(error**2+.055**2)-.055

    # Bright overshoot fills the gaps between adjacent highlights even when
    # their average response is close. Leave the observed bright cores free.
    bright = np.log(.65)
    false_glare = np.maximum(proposed-bright, 0.) * np.clip((bright-target)/.20, 0., 1.)
    return .55*robust(residual[0]-residual[1])+.45*robust(residual).mean(0)+.35*false_glare.mean(0)


def photo_target(reference, original, common):
    """Account for local pigment mismatch using the darker paired exposure."""
    drift = log_y(np.minimum(*reference))-log_y(np.minimum(*original))
    offset = np.clip(masked_mean(drift, common, 30.), -.14, .14)
    return [log_y(frame) - .75*offset for frame in reference]


def tilt_texture(encoded, field, scale, mask):
    raw = encoded[mask].astype(np.float32)/127.5-1.
    raw[:, :2] += field[mask]*raw[:, 2:3]/scale
    output = encoded.copy()
    output[mask] = np.uint8(np.rint(np.clip(mesh.unit(raw)*.5+.5, 0, 1)*255))
    return output


def calibrate(model, surface, index, doc, sheet, entries, matched, texels, observers,
              certified, selected, encoded, scale):
    """Use native Cycles crops to measure how small normal changes move a highlight."""
    spans = (.075, .145)
    angles = np.arange(8)*np.pi/4
    orientations = np.column_stack((np.cos(angles), np.sin(angles)))
    probes = np.concatenate([np.zeros((1, 2))] + [r*orientations for r in spans])
    mask = np.zeros(encoded.shape[:2], bool)
    mask[texels.row[certified], texels.col[certified]] = True
    feather = np.minimum(ndimage.distance_transform_edt(mask)/7., 1.).astype(np.float32)
    with tempfile.TemporaryDirectory(prefix=".direction-probes-", dir=model.parent) as tmp:
        folder = Path(tmp)
        crops, goals = [], []
        for first in range(0, len(entries), 2):
            pair = entries[first:first+2]
            name = pair[0]["name"]
            if name not in observers:
                continue
            observer = observers[name]
            visible = observer.visible & selected
            if visible.sum() < MIN_PIXELS:
                continue
            camera, _ = picture(sheet, pair[0])
            positions, _ = camera.project(texels.point[selected])
            inside = positions[observer.visible[selected]]
            left, top = np.maximum(np.floor(inside.min(0))-20, 0).astype(int)
            right, bottom = np.minimum(np.ceil(inside.max(0))+20, camera.size).astype(int)
            positions -= [left, top]
            physical = camera.told()
            physical["pixel"] = (camera.pixel-[left, top]).tolist()
            references, baseline = [], []
            for variant, entry in enumerate(pair):
                _, rgba = picture(sheet, entry)
                name_on_disk = f"reference-{len(crops)}.png"
                here = rgba[top:bottom, left:right]
                Image.fromarray(here).save(folder/name_on_disk)
                crops.append({**entry, **physical, "image": name_on_disk})
                references.append(here)
                baseline.append(matched[first+variant][top:bottom, left:right])
            common = np.logical_and.reduce([image[..., 3] >= 252 for image in references+baseline])
            reference = [luminance(image) for image in references]
            original = [luminance(image) for image in baseline]
            target = np.stack([raster.sample(frame[..., None], *positions.T)[:, 0]
                               for frame in photo_target(reference, original, common)])
            goals.append((positions, target, observer.weight[selected], original))

        if not goals:
            raise ValueError("the light pairs have insufficient shared coverage for render calibration")
        total = np.maximum(sum(weight for _, _, weight, _ in goals), .01)
        costs = []
        for k, tilt in enumerate(probes):
            frames = []
            if k:
                path = folder/"probe.glb"
                field = feather[..., None]*tilt
                write_directions(surface.model, index, tilt_texture(encoded, field, scale, mask), {}, path)
                for start in range(0, len(crops), 4):
                    images, missing = matched_renders(path, surface, doc, folder, crops[start:start+4], None, 1)
                    if missing:
                        raise ValueError(f"could not calibrate small normal changes with the given lights: {missing}")
                    frames.extend(luminance(images[i]) for i in range(len(images)))
            error = np.zeros(selected.sum(), np.float32)
            for i, (positions, target, weight, original) in enumerate(goals):
                first, second = frames[2*i:2*i+2] if k else original
                got = np.stack([raster.sample(log_y(value)[..., None], *positions.T)[:, 0] for value in (first, second)])
                error += weight*measured_cost(got, target)
            costs.append(error/total + .55*float(tilt@tilt))
            print(f"Calibrated direction {k+1}/{len(probes)}", file=sys.stderr, flush=True)
    return measured_choice(probes, np.asarray(costs))


def write_directions(model, index, normals, note, path):
    doc = deepcopy(model.doc)
    buffer = GLBuffer()
    buffer.data = bytearray(model.blob)
    buffer.views = doc["bufferViews"]
    glb_maps.put(doc, buffer, index, {"normal": Image.fromarray(normals)})
    material = doc["materials"][index]
    material.setdefault("extras", {})["artpipe_surface_directions"] = note
    glb_maps.compact(doc, buffer)
    buffer.write(path, doc)


def render_pairs(model, surface, sheet, doc, entries, cache):
    if cache is not None:
        if fitviews.file_digest(cache.parent/"model.glb") != fitviews.file_digest(model):
            raise ValueError("cached views must have been rendered from this exact model")
        ordered = json.loads((cache/"views.json").read_text())
        missing = [row["name"] for row in entries if row not in ordered]
        if missing:
            raise ValueError("cache lacks registered light images: "+", ".join(missing))
        rendered = {}
        for i,row in enumerate(entries):
            with Image.open(cache/f"{ordered.index(row):02d}.png") as image:
                rendered[i] = np.asarray(image.convert("RGBA"))
        return rendered
    rendered = {}
    for start in range(0, len(entries), 4):
        batch = entries[start:start+4]
        images, missing = matched_renders(model, surface, doc, sheet, batch, None, 1)
        if missing:
            messages = ", ".join(f"{batch[i]['name']}: {msg}" for i, msg in missing.items())
            raise ValueError(f"paired rendering failed: {messages}")
        rendered.update({start+i: pixels for i, pixels in images.items()})
    return rendered


def run(model, sheet, proof_path, out, *, cache=None, calibrate_highlights=False):
    proof = Proof.read(proof_path)
    all_views, _, _, _, _ = fitviews.read_sheet(sheet, all_views=True)
    cameras = proof.cameras(all_views)
    doc = json.loads((sheet/"sheet_views.json").read_text())
    recipe = recipe_for(doc)
    groups = [pair for pair in registered_details(doc) if pair[0]["name"] in cameras]
    entries = [row for pair in groups for row in pair]
    model_data = mesh.load(model)
    regions = [region for region in fitviews.get_regions(model_data) if region.name == proof.part]
    if len(regions) != 1:
        raise ValueError(f"cannot identify one independent material for {proof.part!r}")
    region = regions[0]
    index = model_data.parts[region.indices[0]].material
    if index is None or any(other.material == index and i not in region.indices for i,other in enumerate(model_data.parts)):
        raise ValueError("the stereo region needs a material dedicated to its named part")
    image = region.maps.get("normal")
    side = image.width if image is not None else 2048
    if image is not None and image.height != side:
        raise ValueError("the existing normal map must be square")
    encoded = (np.asarray(image.convert("RGB")).copy() if image is not None
               else np.full((side,side,3),[128,128,255],np.uint8))
    scale = float(region.material.get("normalTexture",{}).get("scale",1.))
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("need a positive scale for the normal map")
    surface = Surface(model)
    atlas_points = atlas(surface,region,index,proof,encoded,scale)
    if len(atlas_points.row)<MIN_PIXELS:
        raise ValueError("insufficient mapped surface within the documented stereo region")
    rendered = render_pairs(model,surface,sheet,doc,entries,cache)
    observers = {}
    for n,pair in enumerate(groups):
        result = observe(surface,index,atlas_points,sheet,pair,[rendered[2*n],rendered[2*n+1]],recipe)
        if result is not None:
            observers[pair[0]["name"]] = result

    certified = np.zeros(len(atlas_points.row), bool)
    centre = (proof.lower + proof.upper)/2
    for a,b in combinations(proof.pairs,2):
        if a in observers and b in observers and separated(cameras[a][0],cameras[b][0],centre):
            certified |= observers[a].visible & observers[b].visible
    evidence = np.zeros_like(certified)
    for observation in observers.values():
        evidence |= observation.structure
    if (certified & evidence).sum()<MIN_PIXELS:
        raise ValueError("need nearby fine detail under both lights and overlapping stereo visibility")
    if calibrate_highlights:
        # The gaps between true glints are part of the optical fit as well.
        evidence |= np.logical_or.reduce([o.around_reflection for o in observers.values()])
    edit = certified & evidence
    texels = atlas_points.take(edit)
    note = proof.label(name for name,o in observers.items() if np.any(o.visible&edit))
    if calibrate_highlights:
        slope, before, after = calibrate(model, surface, index, doc, sheet, entries, rendered, atlas_points,
                                         observers, certified, edit, encoded, scale)
        note["direction_fit"] = "calibrated from matched renders under the recorded light pairs"
    else:
        slope, before, after = solve(response_loss(texels,[o.take(edit) for o in observers.values()],recipe),len(texels.row))
    field = np.zeros((*encoded.shape[:2],2),np.float32)
    field[texels.row,texels.col] = slope
    support = np.zeros(encoded.shape[:2],bool)
    support[texels.row,texels.col] = True
    density = detail.blur(support.astype(np.float32),.8)
    field = detail.blur(field,.8)/np.maximum(density[..., None],.2)
    field -= .30*detail.blur(field,12.)
    support = ndimage.binary_closing(ndimage.binary_dilation(support,iterations=2))
    permitted = np.zeros_like(support)
    permitted[atlas_points.row[certified],atlas_points.col[certified]] = True
    support &= permitted
    field *= np.minimum(ndimage.distance_transform_edt(support)/2.75, 1.)[..., None]
    encoded = tilt_texture(encoded, field, scale, support)
    out.mkdir(parents=True,exist_ok=False)
    write_directions(model_data,index,encoded,note,out/"model.glb")
    report = {**note, "source":str(model), "proof":str(proof_path), "edited_texels":int(support.sum()),
              "uv_resolution_px":side, "available_light_pairs":list(cameras),
              "paired_light_evidence_texels":{name:int((o.structure&certified).sum()) for name,o in observers.items()},
              "local_light_fit_error_before":float(before.mean()), "local_light_fit_error_after":float(after.mean()),
              "comparison_scope":"The supplied light pairs informed the direction fit."}
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("sheet",type=Path)
    p.add_argument("--proof",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--matched-frames",type=Path,help="reuse a complete native difference render cache for this exact model")
    p.add_argument("--calibrate-highlights", action="store_true", help="measure directional response with native render probes")
    args = p.parse_args()
    cv2.setNumThreads(1)
    try:
        print(json.dumps(run(args.model,args.sheet,args.proof,args.out,cache=args.matched_frames,
                             calibrate_highlights=args.calibrate_highlights)))
    except (KeyError, OSError, ValueError) as error:
        p.exit(1, f"fitviews_directions: {error}\n")


if __name__ == "__main__":
    main()
