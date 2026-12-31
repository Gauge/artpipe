# machine_read

Measure machine parts and their visible joints in a front image, with editable readings and optional rule-built geometry.

Part detection and joint placement can fail. Check the proposed parts and connections against the source before you use it to assemble a model.

To list visible parts on any machine run ./art plan '{"goal":"machine_read","input":"input/front.png","layout":"discover"}' --save list1 --brief. Supply a transparent front, a plain background or a second input cutout. Discovery sends the front and four enlarged details to the configured vision model three times. At least two kinds and boxes must agree. SAM3 takes a name and box for each instance. Missing matches fall back to SAM 2.1 small. One enlarged crop checks unexplained pixels. The model checks large parts for seams. Image evidence determines splits and holes. Inspect numbered.png beside the front. Red marks unassigned areas, also listed in parts.json. Coverage below 97% fails the coverage check. Even high coverage cannot guarantee a correct split. The evidence folder holds the votes and intermediate masks.
For the circular inventory choose layout=inventory. Start with a flat front view. Inspect pivots.png alongside the original. The cyan circles are proposed gears and the other circles are possible fasteners. These are hypotheses. Occluded hubs, noncircular perspective, projections of holes and decorative circles cause misses and false hits. parts.json keeps the measured centre and radius alternatives, count, material estimate, and possible bolt circles. A count above observed means missing positions were inferred.
To correct the reading, rerun with edits such as {"p003":{"peak":1,"spokes":5},"p008":{"omit":true}}. For a missed part give a new ID with center [x,y], radius, kind and teeth for a gear. The segment brief in parts.json uses measured boxes. Set its input to the same picture, run it and supply its masks directory to replace disk extents with visible masks.
Give width_mm for a parallel-axis draft. machine.json, source-sized masks, front.png and local GLBs stay together. Correct the draft before accepting it. Pairs near contact share a module. Unconnected sets get assumed hidden transfer pairs. The depth, supports, front retainers and driveline are hypotheses. Check motion and collisions after every change. A sheet shows this same geometry from six directions. Hidden faces are inferred.
For a generated casting first run mesh on the isolated source, then meshfix. Use kind free with shape.source naming that local GLB, bounds as two opposite local corners in mm, optional outline and holes [x,y,r]. The casting is fitted and machined on local Z. Only import trusted project assets.
For a scaled reading, supply size_mm as the visible height. The result in reading.json contains fitted shapes, source masks, colours and suggested relations in pixels. The numbered front is queried three times. One support is fixed to the ground. Each other part needs a carrier. Compare the proposed drivers and pivots with the picture. Check motion.faults in parts.json for missing guides or ambiguous relations. Correct the reading before giving it to the machine capability. To try the assembly directly, set assemble=true. Unresolved motion or a failed camera stops automatic assembly. Use sheet=true with assemble for additional views.
For widths, supply proxy from a clay mesh run on the first picture. The image alone sets positions. Fit a single rigid perspective camera to large supports. Positions in the scaled reading are in the undistorted front frame. The original masks remain in source pixels. camera.json records the mapping, positions.json lists observed centre lines and exposed corners. The camera passes with median error up to 0.5% of object height and maximum up to 1.5%. Area overlap is diagnostic. Compare fitted.png with the front and check fits.json. The reported 95th percentile distance measures each candidate against its visible edges before grouping and joint alignment. Red marks insufficient evidence or a distance above the larger of 1.5 pixels and 3% of the part span. Review failed shapes even if the draft moves. A thin part, occlusion, fewer than five sections or a 95th percentile silhouette error over 2% of subject height lowers trust below 0.5. Use rules for these parts. The proxy is never exported into the assembly.
For repeated parts, check shape_from in fits.json against each instance. The clearest measurement sets the repeated shape. Chain runs retain their attachment points. On flat faces, attached pixels over 1% of the mask extend the outline and uncovered areas trim it. Measured transverse seams can add narrower connections. Check the component masks as well as the original segments. Closed dark edges in the upper face can produce top_openings. Their depth is unknown unless down is given. A highlight, shadow or engraving can resemble a cut. Inspect the cut outlines before assembly. The schema and assembly rules are in the companion machine capability.

## Example brief

```json
{"goal": "machine_read", "input": "$image"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe machine_read --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required | Front elevation on transparency or a flat ground. |
| `masks` | `directory` | Optional | For inventory, optional source-sized segment masks named by pivot ID. |
| `proxy` | `glb` | Optional | Optional single-view clay GLB used only for depth estimates on part masks. |
| `cutout` | `image` | Optional | Registered alpha cutout or grayscale foreground mask for discover. Same size as the front. |
| `layout` | `str` · `"discover"`, `"inventory"` | `"discover"` | Discover fits the visible parts of a machine. Inventory measures circular pivots and gear tooth counts only. |
| `size_mm` | `num` · at least 1 | `null` | Overall visible height in millimetres. Enables measured shapes and a draft of motion relations. |
| `assemble` | `bool` | `false` | Build machine.json from a linkage reading. Review the reading first. |
| `edits` | `object` | `{}` | Pivot IDs mapped to corrections. Pick a measured peak by zero-based index or omit a false hit. |
| `names` | `bool` | `false` | Ask the configured vision endpoint for nouns only. It cannot change measurements. |
| `width_mm` | `num` · at least 1 | `null` | Build a gear train at this frame diameter, or width across wheels without a frame. |
| `sheet` | `bool` | `false` | Include front, right, back, top, three-quarter and exploded diagram renders of the built solids. |

## Outputs

Primary file `parts.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `parts.json` | `json` | Yes |
| `subject.png` | `image` | No |
| `masks` | `directory` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `scipy`, `PIL`, `cv2` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 12288 | 32 | Unknown |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Compare numbered.png or pivots.png beside the front. Check holes, missing or repeated parts, coverage, inferred drives and assumed layers before motion.

Use `./art describe machine_read --full` for integrity overrides.
