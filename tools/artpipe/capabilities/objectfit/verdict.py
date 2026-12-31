"""Accumulate every diagnostic after assembly, lighting and material review."""


def judge(report, poses, stretched):
    issues = {}
    def fail(name, why):
        messages = issues.setdefault(name, [])
        if why not in messages:
            messages.append(why)

    for row in report.get("visibility",{}).get("faults",[]):
        detail = (f"{row['grey']} grey body pixels, limit 0" if "grey" in row else
                  f"lost {row['loss_percent']}% of accepted visible pixels")
        fail(row["piece"], f"{row['view']}: {detail}")
    waist = report.get("waist",{})
    if waist.get("passes") is False:
        fail(waist["belt"].split(".")[0],"The waist band exceeds 6 mm clearance or lacks a measured station.")
    for name,hem in report.get("hem_width",{}).items():
        if hem["status"]=="retry":
            fail(name, f"Standing hem width differs from the drawing by {hem['difference_percent']}%, limit 5%.")
    for name, artwork in report.get("front_artwork", {}).items():
        if artwork.get("status") == "retry":
            fail(name, f"Mirrored artwork matches better across views ({artwork['mirrored']:.3f} versus {artwork['direct']:.3f}).")
    objects = report["objects"]
    owner = {piece: name for name, row in objects.items() for piece in row.get("pieces", [])}
    disagreements = []
    from .drawing_agreement import outline_limit
    unmeasured = []
    profile_review = []
    for name, row in objects.items():
        if row.get("status") == "stop":
            fail(name, row.get("reason", "Fitting failed."))
        for piece, check in row.get("rigid_checks", {}).items():
            conflicts = check.get("drawings_disagree", [])
            disagreements.extend(dict(entry, place=f"{piece}, {entry['place']}") for entry in conflicts)
            miss = any(value > outline_limit(a, 12, conflicts)
                       for a, value in check.get("p95_mm", {}).items())
            if not check["passed"] and (not conflicts or not check.get("side_and_turn", True)
                                       or check.get("penetration_mm", 0) > 2 or miss):
                fail(name, f"{piece} missed the visible outline, side and turn, or penetration limit in rigid_checks.")
        if row.get("rigid_checks"):
            seen = {a for check in row["rigid_checks"].values() for a in check.get("p95_mm", {})}
            row["unjudged_views"] = sorted({f"{a:03}" for a in range(0,360,45)} - seen)
        for piece, check in row.get("shell_checks", {}).items():
            if not check["passes"]:
                fail(name, f"{piece} after welding has {check['nonmanifold_edges']} nonmanifold edges, "
                           f"consistent winding {check['winding_consistent']}.")
        for kind in ("wrap","shoulders"):
            layer = row.get(kind, {})
            for angle, check in layer.get("texture",{}).get("outlines",{}).items():
                if check.get("passes") is False:
                    fail(name, f"Paint fault at {angle}: cloth exceeds the drawing by over 4 px on "
                               f"{check['outside_rows']}/{check['rows']} rows, limit 3%.")
                edges = [row for side in check["jumps"].values() for row, _ in side]
                if edges:
                    fail(name, f"{angle}: outline jumps over 2 px on {len(set(edges))} rows, first at {min(edges)}.")
            if layer.get("rim_check", {}).get("passes") is False:
                fail(name, "A garment rim is unsupported or rises above its drawing.")
            if layer.get("shape_check", {}).get("passes") is False:
                fail(name, "The wrap missed its silhouette or depth limit.")
        for angle in row.get("coverage_faults", []):
            fail(name, f"{angle}: the fitted piece misses the visible drawing coverage.")
        for entry in (
            *row.get("rigid_registration", {}).get("drawings_disagree", []),
            *row.get("wrap", {}).get("drawings_disagree", []),
        ):
            disagreements.append(dict(entry, place=f"{name}, {entry['place']}"))
        for view, measured in row.get("wrap", {}).get("profile_depth", {}).items():
            if measured.get("pass") is False:
                profile_review.append({
                    "piece": name, "view": view, "place": measured["worst_location"],
                    "limit_mm": measured["limit_mm"],
                    "first_missing_row_px": measured["first_missing_row_px"],
                })
        registration = row.get("rigid_registration", {})
        if registration.get("status") == "not measured":
            unmeasured.append(name)
        elif registration.get("passes") is False:
            fail(name, "The rigid piece missed its visible drawing outline limit.")
        plate = row.get("shoulders", {})
        if plate.get("clearance_pass") is False:
            fail(name,"The shoulder lining falls below 4 mm clearance.")
        for angle, view in plate.get("outline", {}).items():
            if view.get("passes") is False:
                fail(name,f"The shoulder missed the outline at {angle}.")
        for lock, detail in row.get("long_hair", {}).items():
            if not isinstance(detail,dict):
                continue
            for label, entry in ((lock,detail),(lock+" braid root",detail.get("side_sheet") or {})):
                if entry.get("status") == "omitted":
                    fail(name,f"{label} omitted because {entry.get('reason','no guide was available')}.")
        for angle, view in row.get("paint_L", {}).items():
            if view.get("status") == "retry" and not view.get("lit_hair_check"):
                fail(name,f"Paint differs by more than six lightness units at {angle}.")
        for material, views in row.get("rendered_material_L", {}).items():
            for angle, view in views.items():
                if view.get("status") == "retry":
                    fail(name,f"{material} differs by more than six lightness units at {angle}.")
    for name, audit in report.get("paint_rebuild", {}).items():
        if audit["status"] == "discarded":
            fail(name, "Paint discarded. " + ". ".join(audit["reasons"]))
    for label in report.get("hair_colour_retry", []):
        fail(label.split("/")[0], f"{label} exceeds the lit hair colour or highlight limit.")
    for label in report.get("tone_retry", []):
        name = label.split("/")[0]
        fail(owner.get(name,name),f"{label} exceeds the rendered material tolerance.")
    for piece, failures in report.get("stack",{}).get("edge_stretch",{}).get("failures",{}).items():
        fail(owner.get(piece,piece),"Visible edges stretch beyond the pose limit in "+", ".join(sorted(failures))+".")
    # Hidden contacts are expected at seams and tucks. Keep the raw pose
    # counts for diagnosis and group visible limit failures by layer pair.
    visible = {}
    for pose, pairs in report.get("stack",{}).get("exposure",{}).get("poses",{}).items():
        for pair, views in pairs.items():
            low, high = pair.split(" / ", 1)
            for angle, view in views.items():
                if view.get("passes") is False:
                    key = (owner.get(low,low),owner.get(high,high))
                    visible.setdefault(key, set()).add(pose)
    for (low, high), labels in visible.items():
        fail(high,f"{low} visible through {high} above limit in {', '.join(sorted(labels))}.")
    if report.get("coverage_retry"):
        fail("stack","Skin or hand coverage failed at rest.")
    if stretched:
        report["stretch_poses"] = stretched
        fail("stack","A band stretches in the listed poses.")
    if report.get("missing_approved_poses"):
        fail("stack","Missing poses include "+", ".join(report["missing_approved_poses"])+".")
    if len(poses)<2:
        fail("stack","Only rest was tested. Supply the approved poses or an animated rig.")
    from itertools import combinations

    for name, zones in report.get("tone", {}).items():
        for zone, calibration in zones.items():
            levels = {angle: row["drawing_L"] for angle, row in calibration.get("views", {}).items()}
            for a, b in combinations(sorted(levels), 2):
                difference = abs(levels[a] - levels[b])
                if difference > 6:
                    disagreements.append(dict(views=[a, b], place=f"{name}, material {zone}",
                                             difference=round(difference, 2), unit="L*", limit=6.,
                                             what="The drawn material lightness differs between these views."))
    report["drawings_disagree"] = disagreements
    report["profile_depth_review"] = profile_review
    report["needs_review"] = bool(disagreements or profile_review or unmeasured)
    if report["needs_review"]:
        report["review_status"] = "needs review"
    report["failures"] = issues
    if issues:
        report["reason"] = " ".join(f"{name} — {' '.join(lines)}" for name,lines in issues.items())
    if report["status"]!="stop":
        report["status"] = "retry" if issues else "pass"
