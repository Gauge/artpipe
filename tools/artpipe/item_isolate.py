"""Read registered ownership and the permitted drawing mask for a layer."""
import re

import cv2 as cv
import numpy as np

import item_band_outline
import item_crossings
import item_detail
import item_outline
import item_profile
import item_restore


MIN_VISIBLE = .15
HEAD_LABELS = {"face", "ear", "ears", "ear_l", "ear_r", "left_ear", "right_ear", "ear_left", "ear_right"}
SKIN = {"arm", "forearm", "hand", "finger", "skin", "neck", "face"}
PAIRED_SIDE = {"090": "left", "270": "right"}
REVERSE = {"000": "180", "180": "000", "090": "270", "270": "090"}


def mask(directory, name, shape):
    result = item_profile.mask_at(directory/f"{name}.png")
    if result is not None and result.shape != shape:
        raise ValueError(f"Misregistered {name} mark in {directory.name}")
    return result


def paths(folder, row, angle):
    original = item_profile.labels(folder, angle)
    previous = folder.parent/row["_before"]/"labels"/angle
    skin = set(row["_skin_layers"]) if "_skin_layers" in row else SKIN
    head = set(row["_head_layers"]) if "_head_layers" in row else HEAD_LABELS
    names = sorted({row["id"],*row.get("_near",()),*row.get("_layers",()),*skin,*head,
                    *row.get("take_off",{}).get("parts",{})})
    # Kept parts and alternate labels also supply local crossing evidence.
    yield from sorted(original.glob("*.png"))
    if previous != original:
        for name in names:
            file = previous/f"{name}.png"
            if file.is_file():
                yield file


def tagged_foreground(row, directory, shape, *, target=None, rgb=None, overrides=None):
    """Assemble nearer marks from the same figure state as the colour evidence."""
    own = {row["id"],*row.get("take_off",{}).get("parts",{})}
    prior = set(row.get("_near",()))
    near = prior | (set(row.get("_arm_layers",())) if row.get("_upper_panel") or row.get("_horizontal_band") else set())
    near -= set(row.get("over") or ())
    if row.get("form")!="close":
        skin = set(row["_skin_layers"]) if "_skin_layers" in row else SKIN
        near |= (set(row["_hand_layers"]) if "_hand_layers" in row else {"hand","forearm"}) if row.get("kind")=="hair" else skin
    foreground = np.zeros(shape,dtype=bool)
    lab = cv.cvtColor(rgb,cv.COLOR_BGR2Lab) if rgb is not None else None
    palette = row.get("_palette",{})
    own_colour = lab_colour(palette.get(row["id"]))
    for name in near-own:
        mark = overrides[name].copy() if overrides is not None and name in overrides else mask(directory,name,shape)
        if mark is None or not mark.any():
            continue
        if (target is not None and (row.get("form")=="band" or row.get("with")) and
                name in row.get("_bands",()) and (mark&target).sum()>.75*max(1,target.sum())):
            from item_review import belt_span
            span = belt_span(mark)
            if span is not None:
                mark &= span
        other_colour = lab_colour(palette.get(name))
        contested = mark&target if target is not None else None
        if lab is not None and own_colour is not None and other_colour is not None and contested is not None and contested.any():
            value = lab[contested].astype(float)
            weight = [.62,1.,1.]
            own_distance = np.linalg.norm((value-own_colour)*weight,axis=1)
            other_distance = np.linalg.norm((value-other_colour)*weight,axis=1)
            reference_wins = (own_distance<43.)&(own_distance+17.<other_distance)
            mark[contested] = ~reference_wins
        foreground |= mark
    return foreground


def lab_colour(colour):
    if not isinstance(colour,str) or not re.fullmatch(r"#[0-9a-fA-F]{6}",colour):
        return None
    value = [int(colour[i:i+2],16) for i in (5,3,1)]
    return cv.cvtColor(np.asarray([[value]],np.uint8),cv.COLOR_BGR2Lab)[0,0].astype(float)


def pigment_evidence(rgb, visible, row):
    """Refuse a plainly contradictory colour on a single-material hard part."""
    target = lab_colour(row.get("colour"))
    if row.get("kind")!="hard" or target is None:
        return None
    lab = cv.cvtColor(rgb,cv.COLOR_BGR2Lab).astype(float)
    chroma = target[1:]-128.
    if np.linalg.norm(chroma)<6.:
        compatible = (abs(lab[...,0]-target[0])<88.)&(np.linalg.norm(lab[...,1:]-target[1:],axis=2)<21.)
    else:
        component = (lab[...,1:]-128.)@chroma/np.linalg.norm(chroma)
        compatible = (component>max(3.,.25*np.linalg.norm(chroma)))&(abs(lab[...,0]-target[0])<104.)
    observed = visible&compatible
    if len(row.get("take_off",{}).get("parts",{}))>1 or row.get("_horizontal_band"):
        # A contrasting inset or edge can be real, but a view with none
        # of the main material is not evidence for a multi-material part.
        enough = observed.sum()>=.10*max(1,visible.sum())
        return visible if enough else np.zeros_like(visible)
    # Keep a narrow measured rim for ink, scratches or glints. Similar
    # colour elsewhere still cannot add pixels outside the ownership mark.
    keep = cv.dilate(observed.astype("uint8"),np.ones((5,5),np.uint8))>0
    # Do not punch holes in specular or engraved areas framed by the
    # item's own pigment. Only the incompatible exterior can be removed.
    _,groups = cv.connectedComponents((~keep).astype("uint8"))
    outer = np.unique(np.r_[groups[0],groups[-1],groups[:,0],groups[:,-1]])
    return keep|~np.isin(groups,outer)


def skin_colours(rgb, directory, shape):
    """Take local skin swatches from the marks in this registered state."""
    regions = []
    for name in ("face","neck","skin","hand"):
        region = mask(directory,name,shape)
        if region is not None and region.sum()>=16:
            regions.append(region)
    if not regions:
        return []
    lab = cv.cvtColor(rgb,cv.COLOR_BGR2Lab).astype(np.float32)*[100./255.,1.,1.]
    return [np.median(lab[region],axis=0).round(2).tolist() for region in regions]



def runs_on(lab, part, box, middle, taken):
    """The same unclaimed surface goes on outside the piece."""
    y,x = box[0].start,box[1].start
    h,w = part.shape
    reach = 4
    area = np.s_[max(0,y-reach):y+h+reach,max(0,x-reach):x+w+reach]
    grown = np.pad(part,((min(y,reach),reach),(min(x,reach),reach)))[:lab[area].shape[0],:lab[area].shape[1]]
    ring = (cv.dilate(grown.astype(np.uint8),np.ones((2*reach+1,)*2,np.uint8))>0)&~taken[area]
    edge = cv.dilate(grown.astype(np.uint8),np.ones((3,3),np.uint8)).sum()-grown.sum()
    same = ring&(np.linalg.norm(lab[area]-middle,axis=2)<=10.)
    return bool(same.sum()>=max(12,.10*reach*edge))


def unowned_pieces(sheet, figure, target, claimed):
    """Pieces beside this layer that no mark names and whose paint it also has elsewhere.

    A finder can lose one end of a strap. Paint and contact do not prove it, the piece can be
    skin or another garment: it is named for the caller to look at and never added. Widths go by the
    height of the figure, the paint by how far the layer's own paints lie apart."""
    free = figure&~claimed
    if not free.any() or not target.any():
        return np.zeros_like(target)
    one = item_profile.unit(figure)
    lab = cv.cvtColor(sheet,cv.COLOR_BGR2Lab).astype(np.float32)*[100./255.,1.,1.]
    core = cv.erode(target.astype(np.uint8),np.ones((3,3),np.uint8))>0
    paint = lab[core if core.any() else target]
    spread = max(1.,float(np.median(np.linalg.norm(paint-np.median(paint,axis=0),axis=1))))
    spread = max(spread,2.)     # whole levels of the picture
    alike = free&(np.linalg.norm(lab-np.median(paint,axis=0),axis=2)<3*spread)
    alike = cv.morphologyEx(alike.astype(np.uint8),cv.MORPH_OPEN,item_profile.square(5,one))
    count,groups = cv.connectedComponents(alike)
    beside = cv.dilate(target.astype(np.uint8),item_profile.square(9,one))>0
    deep = lambda mask: float(cv.distanceTransform(np.pad(mask.astype(np.uint8),1),cv.DIST_L2,5).max())
    found,wide = np.zeros_like(target),deep(target)
    for index in np.unique(groups[beside&(groups>0)]):
        piece = groups==index
        # The lost end of a thing is not wider than the thing.
        if deep(piece)<=wide+1:
            found |= piece
    return found


def declared_trim(rgb, visible, own, other, row, skin=()):
    """Recover an explicitly named inset in unclaimed, supported sheet pixels."""
    if row.get("binding","stiff" if row.get("kind")=="hard" else None)!="stiff" or not visible.any():
        return np.zeros_like(visible)
    inside = supported_gap(visible,~(other|own),False)
    if row.get("form") in {"limb","band"} or row.get("openings"):
        # Declared openings are geometry. A closed plate can still have
        # an inset if the colour has independent support in the image.
        _,voids = cv.connectedComponents((~visible).astype("uint8"))
        exterior = np.unique(np.r_[voids[0],voids[-1],voids[:,0],voids[:,-1]])
        inside &= np.isin(voids,exterior)
    count,regions,stats,_ = cv.connectedComponentsWithStats(inside.astype("uint8"))
    lab = cv.cvtColor(rgb,cv.COLOR_BGR2Lab).astype(np.float32)*[100./255.,1.,1.]
    result = np.zeros_like(visible)
    minimum = max(20,.015*own.sum())
    ground = [np.median(edge,axis=0) for edge in (lab[0],lab[-1],lab[:,0],lab[:,-1])]
    prohibited = np.asarray([*ground,*skin])
    for index in range(1,count):
        x,y,w,h,area = stats[index]
        if area<minimum:
            continue
        box = np.s_[y:y+h,x:x+w]
        part = regions[box]==index
        colour = lab[box][part]
        middle = np.median(colour,axis=0)
        if runs_on(lab,part,box,middle,own|other|inside):
            continue        # the ground between two bars, not an inset of theirs
        near = np.linalg.norm(colour-middle,axis=1)<=19.
        near &= np.min(np.linalg.norm(colour[:,None,:]-prohibited,axis=2),axis=1)>10.
        if near.mean()>=.78 and near.sum()>=minimum:
            result[box][part] = near
    return result


def separate_shared_band(target, row, directory, shape, nearer):
    """Keep the upper run when two band labels duplicate the same footprint."""
    if row.get("form")!="band" or not target.any():
        return target
    from item_review import belt_span

    basis = target&~nearer
    below = set(row.get("_bands",()))-set(row.get("_near",()))-{row["id"]}
    for name in sorted(below):
        other = mask(directory,name,shape)
        if other is None:
            continue
        visible_other = other&~nearer
        if (visible_other&basis).sum()<.80*max(basis.sum(),visible_other.sum(),1):
            continue
        upper = belt_span(basis)
        if upper is None:
            y,x = np.where(basis)
            if len(y)>20:
                # The upper run may curve enough to miss the breadth test.
                # Use its top edge on each column, with a width set by the
                # shallowest plausible belt cross section in the mark.
                depth = max(3,round(min(.29*np.ptp(y),.12*np.ptp(x))))
                edge = basis.argmax(0)
                upper = np.arange(len(target))[:,None] < edge[None,:]+depth
        if upper is not None:
            return target&(upper|~other)
    return target


def _colour_preference(lab, region, own_colour, other_colour):
    """Compare Lab palette fit on contested pixels using foreground weights."""
    if lab is None or own_colour is None or other_colour is None or not region.any():
        empty = np.zeros(int(region.sum()), dtype=bool)
        return empty, empty
    value = lab[region].astype(float)
    weight = np.array([.62, 1., 1.])
    own_d = np.linalg.norm((value - own_colour) * weight, axis=1)
    other_d = np.linalg.norm((value - other_colour) * weight, axis=1)
    own_wins = (own_d < 43.) & (own_d + 17. < other_d)
    other_wins = (other_d < 43.) & (other_d + 17. < own_d)
    return own_wins, other_wins


def _main_component(binary):
    """Return the largest 8-connected component of a boolean mask."""
    count, groups, stats, _ = cv.connectedComponentsWithStats(binary.astype(np.uint8))
    if count <= 1:
        return np.zeros_like(binary)
    if count == 2:
        return binary.copy()
    main = 1 + int(stats[1:, cv.CC_STAT_AREA].argmax())
    return groups == main


def _shared_components(binary, other):
    """Return union of components substantially overlapped by other, and whether main is among them."""
    count, groups, stats, _ = cv.connectedComponentsWithStats(binary.astype(np.uint8))
    if count <= 1:
        return np.zeros_like(binary), False
    main = 1 + int(stats[1:, cv.CC_STAT_AREA].argmax())
    shared = np.zeros_like(binary)
    has_main = False
    for group in range(1, count):
        region = groups == group
        if (region & other).sum() >= .45 * stats[group, cv.CC_STAT_AREA]:
            shared |= region
            if group == main:
                has_main = True
    return shared, has_main


def _outside_margin(mask_a, mask_b, radius=4):
    """Fraction of mask_a pixels lying more than radius px outside mask_b."""
    area = int(mask_a.sum())
    if not area:
        return 0.
    ys, xs = np.nonzero(mask_a | mask_b)
    y0, y1 = max(0, int(ys.min()) - radius), min(mask_a.shape[0], int(ys.max()) + radius + 1)
    x0, x1 = max(0, int(xs.min()) - radius), min(mask_a.shape[1], int(xs.max()) + radius + 1)
    sub_a = mask_a[y0:y1, x0:x1]
    sub_b = mask_b[y0:y1, x0:x1]
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    near_b = cv.dilate(sub_b.astype(np.uint8), kernel) > 0
    return float((sub_a & ~near_b).sum()) / area


def _is_duplicate_pair(mask_a, mask_b, lab, col_a, col_b):
    """Return True when two masks are indistinguishable duplicates or near-duplicates."""
    inter = mask_a & mask_b
    common = int(inter.sum())
    if not common:
        return False
    a_wins, b_wins = _colour_preference(lab, inter, col_a, col_b)
    if a_wins.mean() >= .5 or b_wins.mean() >= .5:
        return False
    area_a = int(mask_a.sum())
    area_b = int(mask_b.sum())
    iou = common / max(1, area_a + area_b - common)
    if iou >= .65 and _outside_margin(mask_a, mask_b) <= .08 and _outside_margin(mask_b, mask_a) <= .08:
        return True
    shared_a, main_a = _shared_components(mask_a, mask_b)
    shared_b, main_b = _shared_components(mask_b, mask_a)
    if not (main_a and main_b):
        return False
    shared_inter = int((shared_a & shared_b).sum())
    shared_union = int((shared_a | shared_b).sum())
    if not shared_union or shared_inter / shared_union < .65:
        return False
    return _outside_margin(shared_a, shared_b) <= .08 and _outside_margin(shared_b, shared_a) <= .08


def _drop_duplicate_rim(remaining, dup_cover):
    """Trim narrow boundary slivers left after yielding an outer duplicate footprint."""
    common = int(dup_cover.sum())
    if not common or not remaining.any():
        return remaining
    ys, xs = np.nonzero(remaining | dup_cover)
    pad = 7
    y0, y1 = max(0, int(ys.min()) - pad), min(remaining.shape[0], int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(remaining.shape[1], int(xs.max()) + pad + 1)
    sub_rem = remaining[y0:y1, x0:x1]
    sub_cov = dup_cover[y0:y1, x0:x1].astype(np.uint8)
    touching = cv.dilate(sub_cov, np.ones((3, 3), np.uint8)) > 0
    near_band = cv.dilate(sub_cov, cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))) > 0
    count, groups, stats, _ = cv.connectedComponentsWithStats(sub_rem.astype(np.uint8))
    cleaned = sub_rem.copy()
    for group in range(1, count):
        size = int(stats[group, cv.CC_STAT_AREA])
        if size >= 500 or size > .08 * common:
            continue
        region = groups == group
        if not (region & touching).any():
            continue
        if (region & ~near_band).any():
            continue
        cleaned[region] = False
    out = remaining.copy()
    out[y0:y1, x0:x1] = cleaned
    return out


def _resolve_peers(row, directory, shape, sheet, target, owned):
    """Resolve peer ownership and indistinguishable duplicates in one registered state."""
    id_ = row["id"]
    attached = set(row.get("_attached", ()))
    parent = row.get("with")
    bands = set(row.get("_bands", ()))
    over = set(row.get("over") or ())
    skip = SKIN | HEAD_LABELS | attached | ({parent} if parent else set())
    near_set = (set(row.get("_near", ())) - over) - owned - skip

    raw = {}
    if target.any():
        raw[id_] = target.copy()
    layer_list = list(dict.fromkeys(row.get("_layers", ())))
    if id_ not in layer_list:
        layer_list.append(id_)
    for name in layer_list:
        if name in owned or name in skip:
            continue
        layer = mask(directory, name, shape)
        if layer is not None and layer.any():
            raw[name] = layer
    for name in row.get("_near", ()):
        if name in near_set and name not in raw:
            layer = mask(directory, name, shape)
            if layer is not None and layer.any():
                raw[name] = layer

    near_ordered = [n for n in layer_list if n in raw and n in near_set and n != id_]
    near_ordered.extend(n for n in row.get("_near", ()) if n in raw and n in near_set and n != id_ and n not in near_ordered)
    id_pos = layer_list.index(id_) if id_ in layer_list else len(layer_list)
    rest_before = [n for n in layer_list if n in raw and n not in near_set and n != id_
                   and n not in over and layer_list.index(n) < id_pos]
    rest_after = [n for n in layer_list if n in raw and n not in near_set and n != id_ and n not in rest_before]
    ordered = near_ordered + rest_before + ([id_] if id_ in raw else []) + rest_after

    lab = cv.cvtColor(sheet, cv.COLOR_BGR2Lab) if sheet is not None else None
    palette = row.get("_palette", {})
    colours = {name: lab_colour(palette.get(name)) for name in ordered}

    dup_peers = {name: set() for name in ordered}
    outer_dups = {name: set() for name in ordered}
    for i, u in enumerate(ordered):
        for v in ordered[i + 1:]:
            if u in bands and v in bands:
                continue
            if _is_duplicate_pair(raw[u], raw[v], lab, colours.get(u), colours.get(v)):
                dup_peers[u].add(v)
                dup_peers[v].add(u)
                outer_dups[v].add(u)

    claimed = {name: raw[name].copy() for name in ordered}
    for idx, name in enumerate(ordered):
        mask_n = claimed[name]
        if not mask_n.any():
            continue
        earlier = ordered[:idx]
        outer_sources = [u for u in earlier if (u in outer_dups[name]) or (name != id_) or (u in near_set)]
        for u in outer_sources:
            u_mask = claimed[u]
            if not u_mask.any():
                continue
            contested = mask_n & u_mask
            if not contested.any():
                continue
            if u in outer_dups[name]:
                mask_n[contested] = False
            else:
                own_w, _ = _colour_preference(lab, contested, colours.get(name), colours.get(u))
                mask_n[contested] = own_w

        if outer_dups[name] and mask_n.any():
            dup_cover = np.zeros(shape, dtype=bool)
            for u in outer_dups[name]:
                dup_cover |= raw[name] & claimed[u]
            mask_n = _drop_duplicate_rim(mask_n, dup_cover)

        if name not in bands and mask_n.any():
            basis_main = _main_component(raw[name] if outer_dups[name] else mask_n)
            count, groups, stats, _ = cv.connectedComponentsWithStats(mask_n.astype(np.uint8))
            if count > 2 or (outer_dups[name] and count > 1):
                main_lbl = 1 + int(stats[1:, cv.CC_STAT_AREA].argmax())
                main_area = int(stats[main_lbl, cv.CC_STAT_AREA])
                for group in range(1, count):
                    region = groups == group
                    size = int(stats[group, cv.CC_STAT_AREA])
                    if not outer_dups[name] and group == main_lbl:
                        continue
                    if outer_dups[name] and (region & basis_main).sum() >= .45 * size:
                        continue
                    extent = min(int(stats[group, cv.CC_STAT_WIDTH]), int(stats[group, cv.CC_STAT_HEIGHT]))
                    if name != id_ and not outer_dups[name] and (size < max(16, .024 * main_area) or extent <= 2):
                        mask_n[region] = False
                        continue
                    distinct_foreign = np.zeros(shape, dtype=bool)
                    for peer in ordered:
                        if peer == name or peer in dup_peers[name]:
                            continue
                        p_mask = claimed[peer]
                        if not p_mask.any():
                            continue
                        if (basis_main & p_mask).sum() > .45 * max(1, int(basis_main.sum())):
                            continue
                        overlap = region & p_mask
                        if not overlap.any():
                            continue
                        own_w, _ = _colour_preference(lab, overlap, colours.get(name), colours.get(peer))
                        if own_w.mean() >= .5:
                            continue
                        distinct_foreign |= p_mask
                    if (region & distinct_foreign).sum() > .45 * size:
                        mask_n[region & distinct_foreign] = False

        claimed[name] = mask_n

    return claimed, dup_peers, outer_dups, near_set, lab, colours


def state_evidence(folder, row, angle, directory, sheet, *, use_cut=False):
    """Read ownership, occlusion, and colour from one registered figure state."""
    id_ = row["id"]
    shape = sheet.shape[:2]
    named = mask(directory,id_,shape)
    zero = np.zeros(shape,dtype=bool)
    if named is not None and named.any():
        target = named.copy()
    else:
        target = zero.copy()
    explicit = zero.copy()
    attached = set(row.get("_attached",()))
    parent = row.get("with")
    owned = {id_,*row.get("take_off",{}).get("parts",{})}-attached
    for name in sorted(owned-{id_}-SKIN):
        layer = mask(directory,name,shape)
        if layer is not None:
            explicit |= layer
            target |= layer
    exclusive = zero.copy()
    for name in sorted(attached):
        layer = mask(directory,name,shape)
        if layer is not None:
            exclusive |= layer
    target &= ~exclusive
    explicit &= ~exclusive
    if row.get("form")=="band" and target.any():
        for name in sorted(set(row.get("_near",()))&set(row.get("_bands",()))):
            upper = mask(directory,name,shape)
            if upper is None:
                continue
            common = (target&upper).sum()
            if common>=.89*max(upper.sum(),target.sum()):
                # The two marks name the same run. Its upper layer owns the
                # overlap, while subpixel outlines are not a second belt.
                exclusive |= upper
                target &= ~upper
                if int(target.sum())<=.02*common:
                    target[:] = False
                explicit &= target
    claimed,dup_peers,outer_dups,near_set,lab,colours = _resolve_peers(
        row,directory,shape,sheet,target,owned)
    id_dups = dup_peers.get(id_,set())
    id_outer_dups = outer_dups.get(id_,set())
    nearer = tagged_foreground(row,directory,shape,target=target,rgb=sheet,overrides=claimed)
    for name in sorted(id_outer_dups):
        if name in claimed:
            nearer |= claimed[name]
    target = separate_shared_band(target,row,directory,shape,nearer if angle in PAIRED_SIDE else zero)
    side = id_.rsplit("_",1)[-1]
    if side in PAIRED_SIDE.values() and angle in PAIRED_SIDE and side!=PAIRED_SIDE[angle]:
        near_name = id_.rsplit("_",1)[0]+"_"+PAIRED_SIDE[angle]
        opponent = mask(directory,near_name,shape)
        if opponent is not None:
            nearer |= opponent
    cut = mask(folder,"covered_"+angle,shape) if use_cut else None
    covered = nearer | (cut if cut is not None else zero)
    visible = target & ~covered
    if id_outer_dups and visible.any():
        dup_cover = zero.copy()
        for name in sorted(id_outer_dups):
            if name in claimed:
                dup_cover |= target & claimed[name]
        visible = _drop_duplicate_rim(visible,dup_cover)
    raw_main = _main_component(target)
    id_main = _main_component(visible) if visible.any() else raw_main
    foreign = zero.copy()
    prune_peers = {}
    skip_foreign = owned | attached | id_dups | ({parent} if parent else set())
    for name in sorted(set(row["_layers"])-skip_foreign):
        layer = claimed[name] if name in claimed else mask(directory,name,shape)
        if layer is None or not layer.any():
            continue
        foreign |= layer
        if (name not in near_set and id_main.any()
                and (id_main & layer).sum() > .45 * int(id_main.sum())):
            continue
        prune_peers[name] = layer
    skin = skin_colours(sheet,directory,shape)
    figure = mask(directory,"figure",shape)
    found = zero
    if figure is not None and row.get("form")!="hair":
        named_all = zero.copy()
        for path in directory.glob("*.png"):
            if path.stem not in ("figure","dummy"):
                named_all |= mask(directory,path.stem,shape)
        found = unowned_pieces(sheet,figure,target,named_all)
    inset = declared_trim(sheet,visible,target,foreign|nearer,row,skin)
    labelled = target
    target = target | inset
    visible |= inset
    explicit |= inset
    pigment = pigment_evidence(sheet,visible,row)
    if pigment is not None:
        visible &= pigment|~foreign
    if row.get("kind")=="cloth":
        primary = lab_colour(row.get("_palette",{}).get(id_))
        if primary is not None:
            colour = cv.cvtColor(sheet,cv.COLOR_BGR2Lab).astype(np.float32)
            weight = np.array([.60,1.,1.])
            own_error = np.linalg.norm((colour-primary)*weight,axis=2)
            for key in set(row["_layers"])-skip_foreign:
                other = lab_colour(row.get("_palette",{}).get(key))
                other_mark = claimed[key] if key in claimed else mask(directory,key,shape)
                if other is None or other_mark is None or not other_mark.any():
                    continue
                close = item_detail.distance(other_mark)<=5.
                other_error = np.linalg.norm((colour-other)*weight,axis=2)
                disputed = close & ~explicit & (other_error+9.<own_error) & (other_error<32.)
                visible &= ~disputed
    if item_profile.neck_band(row):
        neck = zero.copy()
        for name in ("face","neck","skin"):
            tag = mask(directory,name,shape)
            if tag is not None:
                neck |= tag
        visible = item_restore.neckline(sheet,visible,neck,collar=True)
    # What no other mark names has nobody else to go to, so it stays here
    # however small or thin it is. The figure's mark tells it from a stray of the finder.
    sole = labelled&~foreign&~nearer&~exclusive&(figure if figure is not None else zero)
    for path in directory.glob("*.png"):
        if path.stem not in owned and path.stem not in ("figure","dummy"):
            sole &= ~mask(directory,path.stem,shape)
    # A hairline is no piece of a garment: it is shade or a stray and stays with the rest.
    sole = cv.morphologyEx(sole.astype(np.uint8),cv.MORPH_OPEN,item_profile.square(3,item_profile.unit(figure) if figure is not None else 1.))>0
    # A pixel belonging to a different named part does not turn into this
    # object just because its colour agrees. Keep genuine separate members
    # when their marks agree, trimming only ambiguous detached regions.
    count,groups,stats,_ = cv.connectedComponentsWithStats(visible.astype("uint8"))
    band = row.get("form")=="band"
    if not band and (count>2 or (id_outer_dups and count>1)):
        main = 1+int(stats[1:,cv.CC_STAT_AREA].argmax())
        for group in range(1,count):
            region = groups==group
            size = stats[group,cv.CC_STAT_AREA]
            if not id_outer_dups and group == main:
                continue
            if id_outer_dups and (region & raw_main).sum() >= .45 * size:
                continue
            corroborated = (region&(named if named is not None else zero)).sum()
            extent = min(stats[group,cv.CC_STAT_WIDTH],stats[group,cv.CC_STAT_HEIGHT])
            own_part = (region&explicit).sum()>=.35*size
            loose = (size<max(16,.024*stats[main,cv.CC_STAT_AREA]) or extent<=2 or corroborated<.45*size)
            if not id_outer_dups and loose and not own_part:
                visible[region&~sole] = False
                continue
            if prune_peers:
                region_foreign = zero.copy()
                for peer,p_mask in prune_peers.items():
                    overlap = region & p_mask
                    if not overlap.any():
                        continue
                    own_w, _ = _colour_preference(lab, overlap, colours.get(id_), colours.get(peer))
                    if own_w.mean() >= .5:
                        continue
                    region_foreign |= p_mask
                if (region&region_foreign).sum()>.45*size:
                    visible[region&region_foreign] = False
    # Cut thin dangling label remnants when a more substantial piece
    # establishes the part. An owned accessory island keeps its own rim.
    rim_kernel = np.ones((3,3),np.uint8)
    core = cv.morphologyEx(visible.astype("uint8"),cv.MORPH_OPEN,rim_kernel)>0
    if core.sum()>=.62*max(1,visible.sum()):
        connected = cv.dilate(core.astype("uint8"),np.ones((5,5),np.uint8))>0
        visible &= connected|explicit|sole
    opening = zero.copy()
    for name in ("face","neck","skin"):
        part = mask(directory,name,shape)
        if part is not None:
            opening |= part
    if band:
        visible = item_band_outline.without_scraps(visible)
    head = zero.copy()
    if row.get("form")=="hair":
        for name in HEAD_LABELS:
            label = mask(directory,name,shape)
            if label is not None:
                head |= label
        cleaned = item_profile.hair_edge(sheet,visible&~head,preserve_crown=True)
        head |= visible&~cleaned
        visible = cleaned
    return {"rgb":sheet,"own":target,"labelled":labelled,"visible":visible,"explicit":explicit,
            "covered":covered,"opening":opening|exclusive|head,
            "head":head,"skin_colours":skin,"foreign":foreign|nearer|head,
            "found":found,"figure":figure,"unresolved_labels":sorted(id_dups)}


def labelled_view(folder, row, angle):
    original = item_profile.labels(folder,angle)
    previous = folder.parent/row["_before"]/"labels"/angle
    parts = {row["id"],*row.get("take_off",{}).get("parts",{})}
    if not any((directory/f"{name}.png").is_file()
               for directory in (original,previous) for name in parts):
        return {"reason":"missing ownership mark"}
    sheet = item_profile.sheet(folder,angle)
    if sheet is None:
        return {"reason":"missing registered sheet view"}
    first = row["_before"]=="_work/00-dressed"
    worn = state_evidence(folder,row,angle,original,sheet,use_cut=first)
    item = worn
    state = "dressed sheet"
    fallback = f"preceding image missing ({row['_before_missing']}), used {row['_before']}" if row.get("_before_missing") else None
    if not first:
        source = previous.parent.parent/f"without_{angle}.png"
        prior = cv.imread(str(source)) if source.is_file() else None
        if prior is None or prior.shape!=sheet.shape:
            fallback = "preceding image missing or misregistered"
        elif not any((previous/f"{name}.png").is_file() for name in parts):
            fallback = "preceding ownership mark missing"
        else:
            item = state_evidence(folder,row,angle,previous,prior,use_cut=True)
            state = row["_before"]
            # A claimed removal that left the image untouched can leave a
            # stale mark. In that case use the independently exposed sheet.
            after = folder/f"without_{angle}.png"
            removed = mask(folder,f"removed_{angle}",sheet.shape[:2])
            check = item["visible"]&worn["visible"]&removed if removed is not None else None
            if check is not None and check.any() and after.is_file():
                following = cv.imread(str(after))
                if (following is not None and following.shape==prior.shape and
                        np.array_equal(prior[check],following[check]) and
                        not np.array_equal(prior[check],sheet[check])):
                    item,state = worn,"dressed sheet"
                    fallback = "claimed removal did not change the preceding picture"
    # A hand that lay on it before still does, whatever was taken off since.
    limbs = np.zeros(sheet.shape[:2],bool)
    directory = original if item is worn else previous
    for path in directory.glob("*.png"):
        if path.stem.split("_")[0] in ("arm","forearm","hand","finger"):
            limbs |= mask(directory,path.stem,limbs.shape)
    # Keep independent evidence from the two states. The allocator
    # decides which colour source can carry fine detail for this view.
    visible = item["visible"]
    upper = np.zeros_like(visible)
    for name in row.get("_near",()):
        label = mask(original,name,visible.shape)
        if label is not None:
            upper |= label
    compact = {}
    for name in ("hand","hand_left","hand_right",*row.get("_near",())):
        if name in compact:
            continue
        label = mask(original,name,visible.shape)
        if label is not None and label.any():
            compact[name] = label
    rim_rivals = np.zeros_like(visible)
    if compact and row.get("kind")=="cloth":
        # Marks on the next peeled state can locate a narrow band remnant
        # missed by the dressed labels. They never provide paint.
        following = folder/"labels"/angle
        for name in (set(row["_layers"])-parts)-SKIN:
            label = mask(original,name,visible.shape)
            if label is not None:
                rim_rivals |= label
            if name in row.get("_bands",()):
                label = mask(following,name,visible.shape)
                if label is not None:
                    rim_rivals |= label
    return dict(item,limbs=limbs,source_state=state,source_fallback=fallback,
                sheet_rgb=sheet,sheet_visible=worn["visible"],sheet_state=worn,
                figure=mask(original,"figure",visible.shape),upper=upper,compact=compact,rim_rivals=rim_rivals,
                occluded=int((item["own"]&item["covered"]).sum()),
                foreign_removed=int((item["own"]&~item["covered"]&~visible).sum()))


def supported_gap(visible, covered, open_ends):
    """Continue material only between bordering pixels already on the piece."""
    support = np.zeros_like(visible)
    for axis in (0,1):
        scan = np.moveaxis(visible,axis,0)
        span = np.maximum.accumulate(scan,axis=0)&np.maximum.accumulate(scan[::-1],axis=0)[::-1]
        support |= np.moveaxis(span,0,axis)
    fill = support&covered&~visible
    if open_ends and visible.any():
        # The silhouette can completely surround an opening when the
        # camera sees the bore. A limb seen through it is still background.
        _,holes = cv.connectedComponents((~visible).astype("uint8"))
        exterior = np.unique(np.r_[holes[0],holes[-1],holes[:,0],holes[:,-1]])
        fill &= np.isin(holes,exterior)
        lo,hi = np.flatnonzero(visible.any(1))[[0,-1]]
        margin = max(1,round(.12*(hi-lo)))
        fill[:lo+margin] = False
        fill[hi-margin+1:] = False
    return fill


def covered_join(visible, foreground):
    """Join a split cloth surface only through a marked occluding piece."""
    count,group,stats,_ = cv.connectedComponentsWithStats(visible.astype("uint8"))
    if count<=2:
        return np.zeros_like(visible)
    area = stats[:,cv.CC_STAT_AREA]
    main = 1+np.argmax(area[1:])
    substantial = (area>=max(32,.035*area[main]))&(np.arange(count)!=0)
    rows = np.arange(len(visible))[:,None]
    columns = np.arange(visible.shape[1])[None,:]
    above = np.maximum.accumulate(np.where(visible,rows,-1),axis=0)
    below = np.minimum.accumulate(np.where(visible,rows,len(visible))[::-1],axis=0)[::-1]
    top = group[np.maximum(0,above),columns]
    bottom = group[np.minimum(len(visible)-1,below),columns]
    distance = below-above-1
    extent = np.ptp(np.flatnonzero(visible.any(1)))
    span = (above>=0)&(below<len(visible))&(top!=bottom)&substantial[top]&substantial[bottom]
    span &= ((top==main)|(bottom==main))&(distance<=.22*extent)
    scanned = np.vstack((np.zeros((1,visible.shape[1]),dtype=np.int32),
                         foreground.cumsum(0,dtype=np.int32)))
    claimed = scanned[below,columns]-scanned[above+1,columns]
    # Small segmentation gaps in the occluder can be supplied by its rim.
    return ~visible&span&foreground&(claimed>=.80*distance)



def anchored_gap(gap, visible):
    """Reject editable islands and long slivers with no supporting rim."""
    if not gap.any():
        return gap
    count,parts,stats,_ = cv.connectedComponentsWithStats(gap.astype("uint8"))
    edge = cv.dilate(visible.astype("uint8"),np.ones((3,3),np.uint8))>0
    contacts = np.bincount(parts[gap&edge],minlength=count)
    area = stats[:,cv.CC_STAT_AREA]
    required = np.maximum(1,np.ceil(.43*np.sqrt(area)))
    return gap&(contacts>=required)[parts]



def covered_waist(visible, foreground):
    """Complete a covered waist between its two observed side edges."""
    _,y,w,h = cv.boundingRect(visible.astype("uint8"))
    x = np.arange(visible.shape[1])
    left = np.maximum.accumulate(np.where(visible,x,-1),axis=1)
    right = np.minimum.accumulate(np.where(visible,x,len(x))[:,::-1],axis=1)[:,::-1]
    width = right-left-1
    bracketed = (left>=0)&(right<len(x))&(width<=.67*w)
    edge = np.zeros_like(visible)
    edge[y:y+round(.40*h)] = True
    scan = np.pad(foreground.cumsum(1,dtype=np.int32),((0,0),(1,0)))
    measured = np.take_along_axis(scan,right,axis=1)-np.take_along_axis(scan,left+1,axis=1)
    # An occluder mark can have a hole. When it occupies most of the
    # span, continue the same surface across that hole too.
    return ~visible&edge&bracketed&(measured>=.66*width)


def drawing_gap(item, row):
    """Find covered spans and interior defects without sealing true openings."""
    visible,covered = item["visible"],item["covered"]
    form = row.get("form")
    horizontal_band = form=="band"
    open_ends = horizontal_band or form in {"limb","close"} or row.get("lies")=="round"
    # Ownership disagreement can hide an area of the part. Keep that area
    # editable only where bordering pixels establish a continued surface.
    obscured = covered|(item["foreign"]&item["own"]&~visible)
    support = obscured if horizontal_band else obscured&item["own"]
    if horizontal_band:
        if item.get("source_state","dressed sheet")!="dressed sheet" and visible.any():
            _,_,w,h = cv.boundingRect(visible.astype("uint8"))
            distance = cv.distanceTransform((~visible).astype("uint8"),cv.DIST_L2,5)
            small_break = distance<=max(2.,min(12.,.04*max(w,h)))
            support |= small_break&(~item["foreign"]|item.get("threaded_support",False))
        allowed = support&~visible&np.logical_not(item.get("opening",False))
        course = item_band_outline.corridors(visible,allowed)
        _,_,width,height = cv.boundingRect(visible.astype(np.uint8))
        if width>1.9*height and (row.get("_horizontal_band") or row.get("lies")=="round"):
            course |= item_band_outline.bounded_runs(visible,allowed,round(.18*width))
            band_gap = item_detail.distance(visible)<=max(6.,min(17.,.08*width))
            course |= item_band_outline.continued_edges(
                visible,band_gap&np.logical_not(item.get("opening",False)),width)
        return anchored_gap(course,visible)
    gap = supported_gap(visible,support,open_ends)
    other_parts = set(row.get("take_off",{}).get("parts",{}))-{row["id"]}
    if row.get("kind")=="cloth" and form in {None,"object"} and not row.get("pair") and not other_parts:
        foreground = item["foreign"]|covered
        gap |= covered_join(visible,foreground&~np.asarray(item.get("opening",False)))
        if item_profile.legs(row):
            gap |= covered_waist(visible,foreground)
    if form in {None,"object"} and visible.any():
        _,_,w,h = cv.boundingRect(visible.astype("uint8"))
        nearness = cv.distanceTransform((~visible).astype("uint8"),cv.DIST_L2,5)
        close_to_rim = nearness<=max(4.,min(29.,.13*max(w,h)))
        span = covered&close_to_rim&np.logical_not(item.get("opening",False))
        gap |= supported_gap(visible,span,False)
    if form=="limb" and visible.any():
        # A nearer hand can take one wall out of a cuff's outline. The
        # claimed profile can still bound that mask on its missing side.
        missing = support&~visible
        _,groups = cv.connectedComponents(missing.astype("uint8"))
        rim = cv.dilate(visible.astype("uint8"),np.ones((5,5),np.uint8))>0
        join = np.isin(groups,np.unique(groups[rim&missing]))&missing
        _,void = cv.connectedComponents((~visible).astype("uint8"))
        outside = np.unique(np.r_[void[0],void[-1],void[:,0],void[:,-1]])
        join &= np.isin(void,outside)
        low,high = np.flatnonzero(visible.any(1))[[0,-1]]
        inset = max(1,round(.12*(high-low)))
        join[:low+inset] = False
        join[high-inset+1:] = False
        gap |= join
    if not open_ends and not row.get("openings") and not item_profile.neck_band(row):
        _,labels,stats,_ = cv.connectedComponentsWithStats((~visible).astype("uint8"))
        exterior = np.unique(np.r_[labels[0],labels[-1],labels[:,0],labels[:,-1]])
        # Small holes enclosed by the item are loss of surface. The outline
        # still keeps labelled skin and deliberately open spaces transparent.
        counts = stats[:,cv.CC_STAT_AREA]
        holes = ~visible&~np.isin(labels,exterior)&(counts[labels]>=5)
        gap |= holes&(~item["foreign"]|item["covered"])&np.logical_not(item.get("opening",False))
    excluded = np.asarray(item.get("opening",False)) | np.asarray(item.get("head",False))
    gap = anchored_gap(gap & ~excluded,visible)
    # Two seen ends with a nearer part between them: the piece runs on there.
    if "spans" not in item:
        return gap
    span = item["spans"] & ~visible & ~excluded
    count,groups = cv.connectedComponents(span.astype(np.uint8))
    deep = cv.distanceTransform(np.pad(span.astype(np.uint8),1),cv.DIST_L2,5)[1:-1,1:-1]
    wide = np.zeros(count)
    np.maximum.at(wide,groups.ravel(),deep.ravel())
    one = item_profile.unit(item["figure"]) if item.get("figure") is not None else 1.
    span &= wide[groups]>=max(1.5,2*one)        # a thinner one is the edge of a mark
    # Close the slit a mark leaves between the span and the seen piece.
    ring = item_profile.square(7,item_profile.unit(item["figure"]) if item.get("figure") is not None else 1.)
    joined = cv.morphologyEx((span|visible).astype(np.uint8),cv.MORPH_CLOSE,ring)>0
    slit = joined&~visible&~span&(cv.dilate(span.astype(np.uint8),ring)>0)
    slit &= ~excluded
    return gap | span | slit


def open_ends(item, one):
    """The first and the last row of a piece in one view, each None when something lies on that end."""
    shown = item["visible"]|item["sheet_visible"]
    if not shown.any():
        return None,None
    cover = item["covered"] if item.get("source_state","dressed sheet")!="dressed sheet" else item["sheet_state"]["covered"]
    cover = cv.dilate((cover&~shown).astype(np.uint8),item_profile.square(9,one))>0
    rows,columns = np.flatnonzero(shown.any(1)),np.flatnonzero(shown.any(0))
    # Column by column: a cuff that hangs free beside a tucked-in shirt is not its hem.
    first = shown[:,columns].argmax(0)
    last = len(shown)-1-shown[::-1,columns].argmax(0)
    return tuple(None if cover[at,columns].mean()>.25 else int(end) for at,end in ((first,rows[0]),(last,rows[-1])))


def far_side(depth, own, covers):
    """The parts of outer things that hang behind a piece, like the back of an open cape beside a sleeve.

    A cover lies in front somewhere, or it would be none. Another separate part of it that is clearly
    deeper than the piece beside it is its far side and covers nothing here."""
    behind = np.zeros_like(own)
    ring = np.ones((9,9),np.uint8)
    near_own = cv.dilate(own.astype(np.uint8),ring)>0
    for cover in covers:
        rest = cover&~own
        count,parts,stats,_ = cv.connectedComponentsWithStats(rest.astype(np.uint8))
        size = stats[:,cv.CC_STAT_AREA]
        deep = []
        for index in range(1,count):
            part = parts==index
            zone = near_own&(cv.dilate(part.astype(np.uint8),ring)>0)
            if zone.any() and item_crossings.nearer(depth,own,part,zone)<-item_crossings.CLEAR:
                deep.append(index)
        others = [i for i in range(1,count) if i not in deep and size[i]>=.1*size[1:].max()]
        if deep and others:
            behind |= np.isin(parts,deep)
    return behind


def goes_round(angle, measured):
    """The rows in which a piece may lie on the side of the figure that this view shows, by the side views.

    A sash can hang down in front and only its band go round. Where a side view shows the piece end and
    something else beside it uncovered, it does not reach the far side."""
    absent,present = None,None
    for side in ("090","270"):
        item = measured.get(side)
        if item is None or angle not in ("000","180"):
            continue
        shown = item["visible"]|item["sheet_visible"]
        cover = item["covered"]&~shown
        chart = item["sheet_state"].get("depth")
        if chart is not None:
            # A sleeve that hangs beside it hides it as well, whatever the list says.
            near = cv.dilate(shown.astype(np.uint8),item_profile.square(25,1.))>0
            level = cv.blur(np.where(shown,chart,0).astype(np.float32),(25,25))/np.maximum(cv.blur(shown.astype(np.float32),(25,25)),1e-3)
            cover = cover|(near&~shown&(chart>level+item_crossings.STEP))
        figure = item.get("figure")
        if figure is None or not shown.any():
            continue
        # The figure looks to the left in 090. Turn both so that the asked side is on the right.
        if (side=="090")!=(angle=="180"):
            shown,cover,figure = shown[:,::-1],cover[:,::-1],figure[:,::-1]
        at = np.arange(shown.shape[1])
        body = figure.any(1)
        last = np.where(figure,at,-1).max(1)
        first = np.where(figure,at,len(at)).min(1)
        half = at[None]>((first+last)/2)[:,None]
        end = np.where(shown,at,-1).max(1)
        one = item_profile.unit(figure)
        beside = (at[None]>end[:,None])&(at[None]<=end[:,None]+9*one)
        there = (shown&half).any(1)
        gone = body&~there&np.where(end>=0,~(cover&beside).any(1),~(cover&half).any(1))
        present = there if present is None else present|there
        absent = gone if absent is None else absent|gone
    if absent is None:
        return np.ones(len(measured[angle]["visible"]),bool)
    return ~absent|present


def unbroken(shape, left, seen):
    """What is left of an outline after rows were taken out: what holds on to seen cloth, else its largest rest.

    A stump beyond the gap has lost what it hung on."""
    _,pieces = cv.connectedComponents(shape.astype(np.uint8))
    count,parts,stats,_ = cv.connectedComponentsWithStats((left&shape|seen).astype(np.uint8))
    keep,best = {int(i) for i in np.unique(parts[seen])},{}
    held = {int(i) for i in np.unique(pieces[seen])}
    for index in range(1,count):
        y,x = np.unravel_index(np.argmax(parts==index),parts.shape)
        size = stats[index,cv.CC_STAT_AREA]
        if index not in keep and pieces[y,x] not in held and size>best.get(pieces[y,x],(0,0))[0]:
            best[pieces[y,x]] = size,index
    return np.isin(parts,list(keep|{index for _,index in best.values()}))&shape


def whole_places(row, measured):
    """The covered places of a piece in all its views: {angle: (mask, {source: pixels}, how sure)}.

    The second round knows what the first one found: what the front shows of a shoulder is there from behind too."""
    first = {angle:covered_place(row,angle,measured) for angle in measured}
    if not any(place[0].any() for place in first.values()):
        return first
    return {angle:covered_place(row,angle,measured,{a:place[0] for a,place in first.items()}) for angle in measured}


def covered_place(row, angle, measured, known=None):
    """Every pixel of a piece that lies under something in this view: (mask, {source: pixels}, how sure).

    The preceding state shows it without what lay on it. The opposite side of the figure has the
    same outline. Where neither knows it, the piece runs on in its own form. known: the places found before."""
    item = measured[angle]
    sheet = item["sheet_state"]
    seen = sheet["visible"]
    if row.get("form") in {"hair","beard"} or row.get("kind")=="hair":
        return np.zeros_like(seen),{},1.
    front = sheet["covered"] & ~sheet["opening"] & ~seen & ~sheet.get("behind",np.zeros_like(seen))
    one = item_profile.unit(item["figure"]) if item.get("figure") is not None else 1.
    found = {}
    shown = seen
    if item.get("source_state","dressed sheet")!="dressed sheet" and (item["visible"]&seen).sum()>=item_outline.SAME*seen.sum() and item["visible"].any():
        # What still lies on it there is asked again: the preceding state is seldom the last one.
        found["state"] = item["visible"]&front
        shown = seen|found["state"]
        left = item["covered"] & ~item["opening"]
        front = (left|item["limbs"] if "limbs" in item else left) & ~shown & front
    others = []
    other = measured.get(REVERSE[angle])
    if other is not None and not row.get("pair"):
        shape = other["visible"]|other["sheet_visible"]
        if known is not None:
            shape = shape|known[REVERSE[angle]]
        shape = shape[:,::-1]
        lay = (other["sheet_state"]["covered"] if other.get("source_state","dressed sheet")=="dressed sheet" else other["covered"])[:,::-1]&~shape
        placed = item_outline.register(shown,shape,lay) if shown.any() else (shape,lay)
        if placed is not None:
            rows = goes_round(angle,measured)[:,None]
            # Where the view shows something else in the open, the piece is not there.
            others.append(("opposite",unbroken(placed[0],placed[0]&rows&front,shown),placed[1]))
    mask,parts,sure = item_outline.expect(shown,front,others,item.get("limbs"),one,
                                          bool(row.get("pair")) or row.get("form")=="limb")
    # One garment has one length: where another view shows an end free, the form does not run past it.
    if "form" in parts:
        ends = [open_ends(d,one) for k,d in measured.items() if k!=angle]
        tops,lows = ([e[i] for e in ends if e[i] is not None] for i in (0,1))
        slack,rows = round(10*one),np.arange(len(seen))[:,None]
        past = np.zeros_like(seen)
        if tops:
            past |= rows<min(tops)-slack
        if lows:
            past |= rows>max(lows)+slack
        mask,parts = mask&~(parts["form"]&past),{**parts,"form":parts["form"]&~past}
        sure = item_outline.surety(parts)
    if "state" in found and found["state"].any():
        parts = {**found,**parts}
        mask = mask|found["state"]
        sure = item_outline.surety(parts)
    return mask,{name:int(part.sum()) for name,part in parts.items()},sure


def analyse(folder, row, angles):
    data = {angle:labelled_view(folder,row,angle) for angle in angles}
    measured = {k:d for k,d in data.items() if "own" in d}
    if not measured:
        return {},{},{}
    largest = max(int(d["visible"].sum()) for d in measured.values())
    if row.get("form")=="band":
        for item in measured.values():
            item["visible"] = item_band_outline.without_scraps(
                item["visible"],reference=largest,contested=item["foreign"])
            item["sheet_visible"] &= item["visible"]
        largest = max(int(d["visible"].sum()) for d in measured.values())
    # A fitted tube retains much of its area as the figure turns. A
    # narrow detached rim is not sufficient evidence for its side.
    area_floor = .65 if row.get("form")=="limb" else .35
    # A small thing is small in every view. Only a view that shows far less
    # of it than the others is no drawing of it.
    minimum = max(40,(3*largest+99)//100)
    frames,report = {},{}
    for k,item in data.items():
        if k not in measured:
            report[k] = {"status":"unseen","reason":item["reason"]}
            continue
        visible = int(item["visible"].sum())
        expected = max(int(item["own"].sum()),round(area_floor*largest))
        part = visible/max(1,expected)
        report[k] = {"status":"observed" if visible else "unseen",
                     "visible_pixels":visible,"estimated_pixels":expected,
                     "visible_fraction":round(part,4),"occluded_pixels":item["occluded"],
                     "foreign_removed_pixels":item["foreign_removed"],"source_state":item["source_state"],
                     "sheet_pixels":int(item["sheet_visible"].sum())}
        if item["sheet_state"]["found"].any():
            report[k]["unnamed_pieces"] = [[int(v) for v in box[:4]] for box in
                                           cv.connectedComponentsWithStats(item["sheet_state"]["found"].astype(np.uint8))[2][1:]]
        if item["source_fallback"]:
            report[k]["source_fallback"] = item["source_fallback"]
        unresolved = item.get("unresolved_labels") or []
        if unresolved:
            report[k]["unresolved_labels"] = unresolved
            report[k]["identity_status"] = "unresolved"
        if not visible:
            if not item["own"].any():
                report[k]["reason"] = "ownership mark is empty"
            elif unresolved:
                report[k]["reason"] = (
                    f"no owned pixels are exposed; indistinguishable mask with {', '.join(unresolved)} (identity unresolved)"
                )
            else:
                report[k]["reason"] = "no owned pixels are exposed"
            continue
        if unresolved:
            report[k]["identity_reason"] = (
                f"indistinguishable mask with {', '.join(unresolved)}; content kept under {row['id']} without separating labels"
            )
        evidence_only = visible<minimum
        if evidence_only:
            report[k].update(evidence_only=True,reason=f"{visible} pixels exposed, below the {minimum}-pixel drawing minimum")
        elif visible<500:
            report[k]["small"] = True
        if not evidence_only and part<MIN_VISIBLE:
            report[k]["reason"] = "Less than 15% is exposed. Kept the observed crop."
        item["hidden"] = drawing_gap(item,row) if part>=MIN_VISIBLE and not evidence_only else np.zeros_like(item["visible"])
        frame = np.dstack((item["rgb"],item["visible"].astype("uint8")*255))
        frame[~item["visible"],:3] = 0
        frames[k] = frame
        report[k]["hidden_pixels"] = int(item["hidden"].sum())
        if item["hidden"].any() and item.get("skin_colours"):
            report[k]["skin_colours"] = item["skin_colours"]
    return frames,report,measured
