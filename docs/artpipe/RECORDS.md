---
audience: caller
covers: [tools/artpipe/asset25d.py]
verified: eac92cad8
---
# The 2.5D record
Read when: reading or writing 25d.json

## Shared 2.5D record

Emit `25d.json` with `schema:"artpipe.25d.v1"` as a typed companion. Use the companion alongside the primary file and its sidecars.
Package paths are relative to the record, POSIX and contained. The run inventory supplies file hashes.
Inspect `./art asset --schema` and use `./art asset FILE` to check shape, finite numbers, ranges, references,
package files and PNG dimensions using only the standard library.

- `pages[]` holds `image,size:[w,h],alpha,maps`. Alpha is opaque, straight or premultiplied. An optional alpha map
  supplies separate coverage. Each map uses the image's exact registration and has `path` and `color_space` (`srgb` or `linear`).
  Distinguish lit color from albedo. Name depth, normal, height, AO, ORM, emissive, ID and other channels by role.
  Depth specifies encoding and which end is near. Normals specify view, world or tangent space and the Y sign.
- `frames[]` references a zero-based page and in-bounds top-left pixel `rect:[x,y,w,h]` excluding padding.
  Optional `source_size,offset,rotated` reconstruct trimmed or clockwise-packed frames. Store normalized `pivot:[x,y]`
  relative to the untrimmed top-left, with frame overrides. Unknown pivot or scale is null.
- `pixels_per_unit` is positive pixels per metre. Use glTF right-handed +Y up for world vectors. Optional `palette`
  lists sRGB `#rrggbb` entries. A still needs one page and frame, with empty directions and clips.
- `directions[]` gives unique IDs and unit vectors from object to camera. `clips[]` groups by unique (name, direction ID
  or null) and declares loop and ordered `keys` with frame index and positive integer `duration_ms`.
  Keys can carry events and root motion deltas [x,y,z,yaw] in metres and radians. Mirroring reflects pivot and normal X.
- Keep scene cameras, layer order, impostor spheres and engine resources in linked `attachments` by role. Store sockets in the top-level `sockets` object with one sample per frame.
  Diorama layers can be pages. Impostor cells are frames. Rigged or animated GLBs remain self-contained sources.
- `provenance` records kind, seed, code digest, input digests and the transitive model license chain.
  Snapshot each component's ID, SHA-256, source, license and commercial-use status including encoders, adapters and bases.
  Keep unknown rights explicit. Never infer clearance. Preserve upstream evidence across repacking and cache hits.
