# objectfit

Fit object-only shapes inside out, bind them to the accepted body, and check pose clearance.

Results vary from one input to the next. Look at each one before you use it.

Use seat_on for supports, upright for hanging fittings and recess_underlay for pressed panels. Reads the staged folders of a character: `2-layers/step.json` names the layers from the outside in, `5-rig/rig.glb` is the body, and each layer has its drawings in `2-layers/ID` and its shape in `6-objects/ID`. Shapes are +Y up and +Z front. Each shape is placed against the calibrated drawing masks. The fit stops when the object cannot be used. `dress_stack` prepares and fits a whole outfit.
A pose in `5-rig/poses.json` may give joints in XYZ Euler degrees and named shapes as weights from 0 to 1. The same run keeps all layers separate, copies normalized weights and checks the body and each lower layer. For embedded clips the check uses the start, middle and end. Fit reports pass, retry or stop. A rest-only check cannot pass the pose gate. Use required_poses to require the full set used to check the base.
On a sleeved cloth piece, the sleeve is turned toward the neutral arm joints before skinning. Cloth weights use nearby skin samples within 30 degrees of the cloth normal. The remaining weights are inpainted over welded cloth edges with the copied weights held fixed. Based on [Abdrashitov et al.](https://doi.org/10.1145/3610543.3626180). The dressed GLB hides body faces covered away from openings in every checked pose. A mirrored boot that was drawn straight can supply turn_degrees, right-handed about +Y on the source side; the mirrored side gets the opposite angle. Pose entries may use world_joints (XYZ degrees) and shift_m (XYZ metres) instead of local joints. Use {"clip":"study","frame":42} to check a named frame of the rig and its shape animation.
Use kind=wrap for fitted cloth grown from the rig skin. It needs registered drawing masks and a raw shape GLB with optional paint, or registered pictures alone. The offset is limited by opposing skin at rest and in the supplied study poses. Optional pictures also set the neutral colour reference. Cuffs can provide a line between two calibrated image points. Set skirt to front, back, both or none when a lower panel must bridge both legs. The wrap inherits skin weights and correcting shapes.
For a closed shirt or tunic use coverage=upper; for trousers use coverage=lower. The covered region follows the rig openings and no view can remove an occluded patch of cloth. Use silhouette marks from the layer where the garment is outermost. Registered RGBA object pictures paint a 2048-pixel UV atlas directly using the sheet cameras. The raw shape supplies depth. The eight-angle pose report counts exposed skin beyond the rim margin and cloth touching hand skin in pixels. Both counts must be zero at rest. A staged wrap can name coverage in its layer entry and supply mask_ANGLE.png and unknown_ANGLE.png beside the object pictures when the silhouette and colour views have different coverage.

Staged `form: close` uses approved skin marks to build a close-fitting layer. Hair reads its outlines and `sample.png`. A staged close-hair layer uses its bound object.glb when the joint names and inverse bind matrices match the staged rig. An automatic mismatch regenerates from the drawings and reports the reason. An explicit fitted=true mismatch stops. Set fitted=false to regenerate from the drawings. Other close layers use calibrated colours and may use registered straight glove drawings and a cuff line. `form: band` reads the seated `object.glb` and its `line.json`, which `dress_stack` builds.

Staged `form: hair` fits a single convex crown to the cap outlines with the front setting its height. The fit report records crown thickness and convexity of horizontal sections. The scalp pigment is baked onto the fitted copy of the skin atlas with an 8 mm hairline fade. The cap ends 5 mm inside the registered curve, with fine hairs across its edge. Lit hair colour is calibrated from non-ink samples in the registered drawings, with front observations weighted twice. Sparse, flat-colour drawings use a flat hair material. In high-key line drawings, the registered interior ink is projected onto the cap, plaits and curtain without silhouette ink. The report gives colour error and highlight percentile by view. Supply `outline_000.png`, `outline_090.png`, `outline_180.png` and `outline_270.png` for the cap, `cap.png` for its colour, and `line.json` for the combing and the locks. If `line.json` is absent, registered outlines can supply the cap and a compact topknot when its neck is visible in both an end and a side view. Each authored lock has `views`, with `[column, row, width]` stations on the calibrated figure canvas. Use the same root-to-tip stations in front or back and side views, with `null` where a station is hidden. Use `height_view` to give one view priority when lifting the initial rail. Use `style: braid` for alternating three-strand plaits, `style: ball` for a smooth knot, `style: coil` for wound hair, `style: loose` for a bundle laid on the front of the dressed figure, or `style: drape` for a closed side sheet laid from the scalp rim over the skin and fitted clothing. An unsupported side sheet is omitted with a reason. A plait can grow a supported side sheet from the hairline into its root. A `curtain` array names the measured locks that will be joined into one closed rear sheet with pointed ends. A wound coil can set `top_view` to the calibrated drawing that sets its crown height. Set hang_on_back on a long tied lock that should follow the dressed back. The preferred side controls its depth trace. The hanging tip uses the median of all visible measured end rows. Add views that show only the end under `tip_rows`, mapping calibrated view IDs to pixel rows. The report records all the contributing tip rows and their median. Hanging bundles use 63 staggered flat strands in three layers with colour from the lock swatch. A closed core backs the strands through the first four fifths of a tail that follows the back. The report measures the fitted centreline against each drawn trace. A hanging bundle with a back view checks the fitted and drawn widths at ten registered rows; `width_view` can select another measured rear or front view. Registered object pictures refine the width marks where the lock is separate from other hair. `combing: tie` flows to the first lock root. `combing: part` uses the named `part` views and can be used for a cap without locks. Supply `lock.png` when there are locks. The cap uses the head joint. Hanging parts also use the neck and upper-body joints. The 045 sheet can refine the hairline in addition to the cardinal marks.

A raw-shape wrap with anatomical coverage uses five rig-weight regions. It rejects depth hits on other parts, fits 55 mm rings and caps the allowance using the measured cross-sections in the visible drawings. Texture projection respects part boundaries. The shape check measures surplus and missed silhouette pixels separately in the four calibrated views, ignoring unknown marks. Each share must be at most 2%. The four oblique views report the 95th-percentile allowance and fraction of the local part limit.

Set stack=true for an anatomical dressing stack with a 25 mm opening margin. The first GLB scene is dressed. The second scene contains the full skinned pieces for undressing. The pose check counts retained visible intersections and rim intersections separately. The model camera takes precedence when present. The staged rig can provide poses.json or named check-clip times in rig.json. object_source names an approved GLB relative to its 6-objects layer folder. mirror_side and turn_degrees may be set on the layer when the source has no matching shape.json. A shell on the shoulders uses fit_kind=shoulders with over naming the supporting wrap. Once fitted and closed it needs no opening coordinates unless it trims a layer below it. A trim map names a lower garment and its hem, shaft or wrist opening, retaining 25 mm of overlap. Mirrored boots and bracers in a stack use closed donors, whole-section radial clearance and a dressed-only shaft tuck. An accessory GLB with a finished base texture keeps its authored UVs and material. Finished bound wraps keep their source texture. Drawing projection is for unpainted wraps and close layers. Painted rigid pieces use one RGB gain per registered material zone, estimated from unlit sRGB. All observed material views have equal weight. Drawing lightness differences above six L* are marked for review. The six L* check uses all registered pixels, with the dropped calibration share reported separately. A tone-only retry still delivers the fitted pieces and proofs. Set tone=true for a bound textile that needs the same correction or tone=false to retain its source values. Authored texture UVs and detail are retained. Set surface_mount=true on a small rigid fitting to fit its visible marks, seat its back on the outermost lower surface and align to the mean footprint normal. Use with to keep a band-mounted fitting bound to its lower band. Rigid registration uses the same weights and outline limit in each calibrated view. Every drawn view is checked. Missing drawings are listed without a fault. Fully covered directions may be listed in occluded_views. The fit continues when the visible drawings conflict and fit.json records the views, locations and measured distance in drawings_disagree. The result needs review. Bracers can cut the matching sleeve below their upper cuff and bind as rigid forearm pieces. Place optional material_NAME_ANGLE.png masks on the registered object drawing to score each material in the assembled render. A boot can also set body to shaft in its trim map to cut only the matching lower leg from the dressed skin. Close gloves may set hands=true for a complete wrist-bounded shell.

## Example brief

```json
{"goal": "objectfit", "inventory": "$inventory"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe objectfit --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `inventory` | `json` | Required | Staged 2-layers/step.json for the six-step runner. A grown_panel form uses the rig, calibrated marks, and an optional fitted underlayer instead of a generated shape. Use grown_panel.coverage sleeveless_trunk for front and rear marks or front_panel when the rear shows the underlayer. A hidden rear can use grown_panel.rear_occluders with a registered PNG for the nearer layers. Keep bands as separate marks. Set binding to soft or stiff (with bone), and thickness_mm on the layer. For a split front, set grown_panel.front_open to true and supply the mark showing both edges. Optional edge_ANGLE.png files must contain only the piece's visible edges. |
| `shapes` | list of `glb` | Optional | One generated GLB per object-only layer, in staged inventory order. Omit close, band and long-hair layers. |
| `body` | `str` | `null` | Donor skinned node name, required when the rig has several skinned meshes. |
| `clearance` | `num` · 1 to 12 | `3` | Rest clearance above the layer below, mm. |
| `thickness` | `num` · 1 to 12 | `5` | Thickness in mm for an accessory lining. |
| `terrace` | `num` · 0 to 1.5 | `1.5` | Maximum normal-filtered cloth adjustment in mm. |
| `front_coverage` | `num` · 0.4 to 0.98 | `0.72` | Minimum coverage of each visible mask. The existing option name is retained for older jobs. |
| `max_influences` | `int` · 1 to 8 | `4` | Maximum transferred joints per vertex. |
| `required_poses` | `list` | `[]` | Pose IDs that must have a check before the outfit passes. |
| `stack` | `bool` | `false` | Seat on anatomical supports, cut covered faces for all checked poses, and retain a full-pieces scene. |

## Outputs

Primary file `fitted.glb` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `fitted.glb` | `glb` | Yes |
| `review.png` | `image` | Yes |
| `fit.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL`, `numpy`, `scipy`, `trimesh`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Read fit.json before promoting fitted.glb. Inspect the review sheet and the actual proof poses at target size.

Use `./art describe objectfit --full` for integrity overrides.
