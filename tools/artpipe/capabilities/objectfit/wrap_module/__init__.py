"""Callable free-cloth and shoulder-layer fitting for the region-stack runner."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh

from capabilities.garmentextract.marks import load_mesh
from ..core import placed, placed_from_marks
from ..sits import sits
from .garment_shell import fit_wrap, opening_loops
from .skirt_transfer import trouser_donors
from .ruled_skirt import tuck_lower
from .rim_checks import supported_rim
from .loose_sections import gathered_opening
from .stiff_collar import ClosedYoke, collar_ceiling, drawn_yoke, fit_stiff_collar, inherited_skin_anchors
from .wrap_parts import Parts, check_shape
from .wrap_texture import paint_wrap_texture
from garment_cut import _boundary

FORMS = {"wrap", "shoulders", "stiff_collar", "stiff collar piece", "shoulder_band"}


@dataclass
class LayerFit:
    mesh: trimesh.Trimesh
    anchors: np.ndarray | None
    rim: np.ndarray
    openings: np.ndarray | None
    support: tuple | None
    report: dict
    skirt_sections: np.ndarray | None = None


def preserve_prefit(item, body=None):
    """Return reviewed native geometry without placing, fitting or repainting it."""
    name = item["name"]
    # An exported layer may have multiple material primitives in one GLB.
    mesh = load_mesh(Path(item["prefit"]))
    physical = mesh.copy()
    physical.merge_vertices(merge_tex=True,merge_norm=True,digits_vertex=7)
    if not physical.is_winding_consistent:
        raise ValueError(f"{name}: the fitted garment has inconsistent winding")
    opening = None
    if item.get("openings"):
        with np.load(item["openings"]) as dataset:
            opening = np.asarray(dataset[name])
    if item.get("kind")=="wrap" and opening is None:
        raise ValueError(f"{name}: opening coordinates are needed for the fitted wrap")
    trimmed = False
    if not physical.is_watertight:
        if item.get("coverage")!="lower" or opening is None:
            raise ValueError(f"{name}: only a reviewed waist-trimmed lower wrap may be open")
        boundary = _boundary(physical.faces)
        loops = opening_loops(boundary)
        if not loops or min(physical.vertices[np.unique(boundary),1])<np.quantile(physical.vertices[:,1],.67):
            raise ValueError(f"{name}: an open edge extends below the waist overlap")
        trimmed = True
    rim = np.unique(opening.reshape(-1,3),axis=0) if opening is not None else np.empty((0,3))
    report = {"source":"bound_wrap_object","artifact":str(item["prefit"]),"waist_trimmed":trimmed}
    anchors = None
    binding = Path(item["prefit"]).with_name("skin-anchors.npz")
    if binding.is_file():
        with np.load(binding, allow_pickle=False) as records:
            samples = records[name]
        if (samples.ndim != 2 or len(samples) != len(mesh.vertices)
                or samples.shape[1] < 6 or (samples.shape[1] != 6 and (samples.shape[1]-3) % 4)
                or not np.isfinite(samples).all()
                or not np.allclose(samples[:, :3], mesh.vertices, atol=1e-6, rtol=0)):
            raise ValueError(f"{name}: fitted skin anchors do not match the exported vertices")
        anchors = samples[:, 3:]
        report["bound_vertices"] = len(anchors)
        if body is not None:
            from ..inpaint import closest
            # Keep authored blend amounts when transferring from a prior rig.
            donors = anchors.reshape(-1, 3 if anchors.shape[1] == 3 else 4).copy()
            active = np.ones(len(donors),bool) if donors.shape[1] == 3 else donors[:,3] > 0
            points, index = np.unique(donors[active,:3], axis=0, return_inverse=True)
            _, projected, gaps = closest(body,points,.020)
            if not np.isfinite(gaps).all():
                raise ValueError(f"{name}: skin anchors exceed the 20 mm transfer range")
            donors[active,:3] = projected[index]
            anchors = donors.reshape(anchors.shape)
            report["anchor_transfer_max_mm"] = round(float(gaps.max(initial=0))*1000,3)
    return LayerFit(mesh,anchors,rim,opening,None,report)


def fit_layer(form, item, *, body, mark, camera, joints, skin, study=None,
              supports=(), destination=None, seat=None, lower_wrap=None):
    """Fit one item. Supports are earlier outer meshes and their skin anchors."""
    form = sits(form)
    if form not in FORMS:
        raise ValueError(f"Unsupported wrap form {form}")
    if item.get("prefit"):
        return preserve_prefit(item, body)
    name = item["name"]
    pictures = item.get("pictures",{})
    if item.get("neck_from_front"):
        mark = {**mark,"neck_masks":{"000":mark["masks"]["000"]}}
    if form != "wrap":
        if not supports:
            raise ValueError(f"{name}: the stiff shoulder shell needs a fitted support")
        support, lower_anchors = supports[-1]
        if item.get("shoulder_panels"):
            from PIL import Image
            from .band_surface import band_outline
            from .plate_panels import shoulder_plates
            from .plate_paint import PanelDrawing, paint_panels

            images,registered,profiles = {},{},{}
            profile_paths = item.get("shoulder_profile_paths")
            masks = mark["masks"]
            for angle,filename in pictures.items():
                path = Path(filename)
                with Image.open(path) as drawing:
                    image = drawing.convert("RGBA")
                registered[angle] = np.asarray(image)
                if angle in masks:
                    standard = path.parent.parent/f"object_{angle}.png"
                    native = path.parent/"_large"/f"{angle}.png"
                    if path.parent.name=="_large" and standard.is_file():
                        with Image.open(standard) as placement:
                            registered[angle] = np.asarray(placement.convert("RGBA"))
                    elif image.size != tuple(camera["image_size"]):
                        registered[angle] = PanelDrawing(image,masks[angle]).registered_rgb
                    if native.is_file():
                        with Image.open(native) as artwork:
                            image = artwork.convert("RGBA")
                images[angle] = image
                if profile_paths is not None and angle in {"090","270"}:
                    layer_folder = path.parent.parent if path.parent.name=="_large" else path.parent
                    profile = layer_folder/f"seen_{angle}.png"
                    if profile.is_file():
                        with Image.open(profile) as drawing:
                            profiles[angle] = np.asarray(drawing.convert("RGBA"))[:,:,3]>=128
            meshes,diagnostics = shoulder_plates(camera,masks,registered,
                                                [surface for surface,_ in supports],
                                                thickness=item.get("thickness_mm",5.)/1000,
                                                depth_masks={**masks,**profiles} if profiles else None,
                                                depth_paths=profile_paths,depth_body=body,
                                                strict_profile=bool(item.get("recess_underlay")),
                                                profile_first="plate" in item.get("trim",{}).values())
            mesh = meshes["Mantle"]
            donor,donor_anchors = supports[0]
            anchors = inherited_skin_anchors(mesh,donor,donor_anchors)
            diagnostics["outline"] = band_outline(mesh,donor,body,camera,masks)
            diagnostics["minimum_side_coverage_percent"] = min(
                100.-diagnostics["outline"][angle]["uncovered_drawing_percent"] for angle in ("090","270"))
            rim = mesh.vertices[np.unique(mesh.metadata["mantle_rim_edges"])]
            if {"000","180"}<=images.keys():
                mesh,diagnostics["paint"] = paint_panels(mesh,camera,masks,images)
                anchors = anchors[mesh.metadata["paint_source_vertices"]]
            return LayerFit(mesh,anchors,rim,None,None,
                            {"source":"drawn_shoulder_panels","shoulders":diagnostics,"stiff_fit":diagnostics})
        if form=="shoulder_band" or item.get("shoulder_band"):
            from .band_surface import mantle_band_surface, band_outline
            mesh,anchors,uv,diagnostics = mantle_band_surface(
                support,lower_anchors,joints["neck"],camera,mark["masks"])
            diagnostics["outline"] = band_outline(mesh,support,body,camera,mark["masks"])
            rim = mesh.vertices[np.unique(mesh.metadata["mantle_rim_edges"])]
            diagnostics["rim_check"] = supported_rim(rim,[support,body],camera,mark)
            if pictures:
                mesh,anchors,diagnostics["texture"] = paint_wrap_texture(
                    mesh,anchors,camera,pictures,destination,name,corner_uv=uv)
            return LayerFit(mesh,anchors,rim,None,None,
                            {"source":"drawn_shoulder_band","shoulders":diagnostics,"stiff_fit":diagnostics})
        raw = load_mesh(item["shape"])
        source, _ = (placed(raw,load_mesh(item["reference"])) if item.get("reference")
                     else placed_from_marks(raw,camera,mark))
        thickness = item.get("thickness_mm",5.5)/1000
        neckline = None
        if joints is not None and "neck" in joints:
            neckline = lambda points: collar_ceiling(points,camera,mark["masks"],joints["neck"])
        try:
            mesh, diagnostics = fit_stiff_collar(source,body,seat_surface=support,thickness=thickness,neckline=neckline)
        except ClosedYoke:
            source = drawn_yoke(support,camera,mark["masks"],joints)
            mesh, diagnostics = fit_stiff_collar(source,body,seat_surface=support,thickness=thickness,neckline=neckline)
            diagnostics["shape_source"] = "drawn_yoke"
        exterior = mesh.faces[mesh.metadata["mantle_outer"]]
        rim = mesh.vertices[np.unique(_boundary(exterior))]
        anchors = inherited_skin_anchors(mesh,support,lower_anchors)
        diagnostics["deformation_source"] = "tunic_triangles"
        diagnostics["clearance_pass"] = diagnostics["inner_gap_min_mm"]>=4.
        if pictures:
            mesh,anchors,diagnostics["texture"] = paint_wrap_texture(mesh,anchors,camera,pictures,destination,name)
        return LayerFit(mesh,anchors,rim,None,None,
                        {"source":"stiff_shoulder_shell","shoulders":diagnostics,"stiff_fit":diagnostics})
    raw = load_mesh(item["shape"]) if item.get("shape") else None
    matrix = None
    if raw is not None:
        raw,matrix = (placed(raw,load_mesh(item["reference"])) if item.get("reference")
                      else placed_from_marks(raw,camera,mark))
    colour = load_mesh(item["paint"]) if item.get("paint") else None
    if colour is not None and matrix is not None:
        colour.apply_transform(matrix)
    coverage = item.get("coverage")
    parts = None
    if coverage:
        if coverage == "lower":
            from PIL import Image

            cut_masks = dict(mark["masks"])
            # Completed cloth drawings locate openings in each view where they
            # are filed. A supplied silhouette label may continue below them.
            for angle, path in pictures.items():
                if angle in cut_masks:
                    with Image.open(path) as drawing:
                        alpha = np.asarray(drawing.convert("RGBA"))[:, :, 3] > 127
                    if alpha.shape == cut_masks[angle].shape:
                        cut_masks[angle] = alpha
            mark = {**mark, "masks": cut_masks}
        parts = Parts(skin,joints,camera,mark["masks"],coverage)
    if item.get("skirt") and "000" in pictures and (item.get("hem_from") == name or "000" not in mark.get("hem_masks",{})):
        from PIL import Image

        with Image.open(pictures["000"]) as drawing:
            front_hem = np.asarray(drawing.convert("RGBA"))[:,:,3]>127
        if front_hem.shape != tuple(camera["image_size"][::-1]):
            raise ValueError(f"{name}: the front hem drawing must match the calibrated camera")
        other = {} if item.get("hem_from") == name else mark.get("hem_masks",{})
        mark = {**mark,"hem_masks":{**other,"000":front_hem}}
    if item.get("loose") and coverage=="lower":
        near = mark.get("section_masks",{})
        if not {"000","090","270"}<=near.keys():
            raise ValueError(f"{name}: loose legs need registered dressed-sheet marks with each side's near leg isolated")
        if any(mask.shape != tuple(camera["image_size"][::-1]) for mask in near.values()):
            raise ValueError(f"{name}: leg section marks must match the calibrated camera")
    # On a registered, shaped upper garment the drawings paint the atlas.
    # Applying their relief to the raw fit as well would count it twice.
    registered = coverage == "upper" and raw is not None and item.get("material_masks")
    trousers = lower_wrap[0].vertices if coverage == "upper" and lower_wrap is not None else None
    if coverage == "upper" and item.get("material_masks"):
        seat = lower_wrap = None
    mesh,anchors,diagnostics = fit_wrap(body,raw,colour,camera,mark,item.get("cuffs",{}),
                                      joints,item.get("skirt"),study,{} if registered else pictures,coverage,parts,
                                      item.get("smooth_chest",False),seat=seat,loose=item.get("loose",False), trousers=trousers)
    if coverage == "lower" and item.get("loose"):
        # A merged crotch can cross a leg axis. Reject a pole stretched
        # across the entire section before it reaches the pose rasterizer.
        peak = float(mesh.edges_unique_length.max())
        if peak > max(.06, 20*np.median(mesh.edges_unique_length)):
            mesh, anchors, diagnostics = fit_wrap(
                body,raw,colour,camera,mark,item.get("cuffs",{}),joints,item.get("skirt"),
                study,pictures,coverage,parts,item.get("smooth_chest",False),seat=seat,
                loose=False,trousers=trousers)
            diagnostics["loose_fallback"] = dict(peak_edge_mm=round(1000*peak,2),
                                                 reason="Leg ring crosses the joint axis")
    if item.get("smooth_sections"):
        from .cloth_field import fit_sections
        if parts is None or destination is None or not {"000","090","180","270"} <= pictures.keys():
            raise ValueError(f"{name}: provide all four registered drawings, skin weights and a report folder before fitting sections.")
        diagnostics["section_outline"] = fit_sections(mesh,parts,camera,pictures,name,destination)
    opening = mesh.metadata.get("proof_openings")
    if lower_wrap is not None and "hem_y_m" in diagnostics and anchors.shape[1] == 12:
        lower_mesh, lower_anchors = lower_wrap
        if lower_anchors.shape[1] != 3:
            raise ValueError(f"{name}: skirt binding needs direct lower-layer skin anchors")
        from scipy.spatial import cKDTree

        opening_indices = cKDTree(mesh.vertices).query(opening)[1] if opening is not None else None
        transferred, diagnostics["trouser_binding"], audit = trouser_donors(
            np.c_[mesh.vertices,anchors],np.c_[lower_mesh.vertices,lower_anchors],lower_mesh.faces,
            joints["hips"][0])
        mesh.vertices = transferred[:,:3]
        anchors = transferred[:,3:]
        if opening_indices is not None:
            opening = mesh.vertices[opening_indices]
        if audit is not None and destination is not None:
            np.savez(destination/f"{name}-donor-audit.npz",**audit)
    rim = mesh.vertices[mesh.metadata["wrap_rim"]]
    active_rim = rim
    if "hem_y_m" in diagnostics:
        active_rim = rim[rim[:,1]>diagnostics["hem_y_m"]+.004]
    diagnostics["rim_check"] = supported_rim(active_rim,[body,*[surface for surface,_ in supports]],camera,mark)
    diagnostics["rim_check"]["free_hem_points_excluded"] = int(len(rim)-len(active_rim))
    if "neck_rim" in mesh.metadata:
        neck_mark = {**mark,"masks":mark.get("neck_masks",mark["masks"])}
        diagnostics["neck_rim_check"] = supported_rim(mesh.metadata["neck_rim"],[body],camera,neck_mark,limit=.010)
    checks = mesh.metadata.get("part_checks")
    if parts is not None and coverage=="upper" and checks is not None:
        anchors,remapped = parts.protect_trunk_anchors(mesh.vertices,anchors,checks[:,0].astype(int))
        diagnostics["trunk_anchors_remapped_from_arm"] = remapped
    count = len(mesh.metadata["proof_exterior"])
    outer_faces = mesh.faces[(mesh.faces<count).all(axis=1)]
    selected, remap = np.unique(outer_faces,return_inverse=True)
    support = trimesh.Trimesh(mesh.vertices[selected],remap.reshape(-1,3),process=False),anchors[selected]
    if checks is not None:
        diagnostics["shape_check"] = check_shape(
            mesh,checks,camera,mark,body,parts,leg_depth=diagnostics.get("leg_depth_check"))
    sections = mesh.metadata.get("skirt_sections")
    if pictures:
        mesh,anchors,diagnostics["texture"] = paint_wrap_texture(
            mesh,anchors,camera,pictures,destination,name,parts,checks,
            item.get("material_masks"),sheet_pictures=item.get("sheet_pictures"),profile_accent_lead=item.get("profile_accent_lead"),
            skirt_start=diagnostics["skirt_transition_mm"]/1000 if "skirt_transition_mm" in diagnostics else None,
            skirt_end=diagnostics.get("hem_y_m"),
            side_panels=item.get("side_panels"),occluding_hem=mark.get("visible_hem_marks") if coverage=="lower" else None,
            fade_height=mark.get("visible_hem_height_m") if coverage=="lower" else None)
    return LayerFit(mesh,anchors,rim,opening,support,
                    {"source":"skin_wrap" if raw is not None else "drawing_wrap","wrap":diagnostics,
                     "raw_registration":matrix.tolist() if matrix is not None else None},
                    sections)


def layer_mark(item, pieces, camera, joints):
    """Use registered companion outlines at fitted interfaces."""
    name = item["name"]
    mark = dict(pieces[name])
    for field,key in (("belt_from","belt_masks"),("hem_from","hem_masks")):
        if layer := item.get(field):
            if layer not in pieces:
                raise ValueError(f"{name}: {field} must name a registered mark")
            mark[key] = pieces[layer]["masks"]
    if section := item.get("section_from"):
        if section not in pieces:
            raise ValueError(f"{name}: section_from must name registered dressed-sheet marks")
        mark["section_masks"] = pieces[section]["masks"]
    if hem := item.get("visible_hem_from"):
        if hem not in pieces:
            raise ValueError(f"{name}: visible_hem_from must name the covering hem mark")
        from capabilities.garmentextract.marks import project

        mask = pieces[hem]["masks"].get("000")
        if mask is None or not mask.any():
            raise ValueError(f"{name}: visible_hem_from needs a front silhouette")
        view = camera["views"]["000"]
        hip = joints["hips"]
        screen,_ = project(np.stack((hip,hip+[0.,.01,0.])),camera,view)
        y = np.quantile(np.nonzero(mask)[0],.995)
        mark["visible_hem_height_m"] = float(hip[1]+.01*(y-screen[0,1])/(screen[1,1]-screen[0,1]))
        mark["visible_hem_marks"] = pieces[hem]["masks"]
        mark["section_occlusion"] = dict(mark["visible_hem_marks"])
    if item.get("loose") and (shaft := item.get("gather_to")):
        if shaft not in pieces:
            raise ValueError(f"{name}: gather_to must name a registered shaft layer")
        mark["gather_height_m"] = gathered_opening(camera,pieces[shaft],joints)
        occlusions = mark.setdefault("section_occlusion",{})
        for angle,mask in pieces[shaft]["masks"].items():
            occlusions[angle] = occlusions.get(angle,False)|mask
    return mark


def recess_loose_layer(mesh, section, hem):
    """Keep native topology, textures and skin anchors while recessing the loose layer."""
    result = mesh.copy()
    result.vertices = tuck_lower(mesh.vertices,section,hem)
    return result
