# retexture

Paint a new texture on a GLB from a text, or repair one area of the texture it has. The shape stays as it is.

Work on a copy. Use no prompt for unlit `preview.png` or supply a prompt for colour. Select `box`, `part` or `mask` for a local repair. Put a box on solid material. If it straddles a gap or depth change, check `box_used` and `width_reached` and choose a smaller box, part or mask.

A new texture replaces metallic and roughness values and removes glow maps. The normal map, skin and clips remain. Unusable texture coordinates can trigger a new unwrap and split vertices. Use an exact material name for `inside_material`. In `retexture.json` check which views gave paint and whether the coordinates changed.

## Review

Look at preview.png at full size: joints between the sides, top and bottom, paint that slid over an edge, light or shadow painted into the texture. A view with used false in retexture.json gave no paint and its side is filled from the others: try another seed.

Run `./art describe retexture --full` for fields, defaults, outputs and requirements.

## Known issues

- On a person Klein often adds an extra arm or another pose. Use figure for that. Its sides are plainer, and joints between front and back colour can show on top of the arms and on the head.
- Without figure, a person with stretched arms gets a second hand painted on each hip.
- A repair across thin steep edges, such as the slats of a grille, leaves fine lines of the old colour there. The same can happen along the edge of a part, where it meets the next one.
- Visible paint can retain light and shadow from the generated views.
- Unseen surfaces get a plain colour. Patterns stop there. The inside test looks for recessed faces pointing back towards their own piece. Multiple hollows and deep folds can share a lining. The finish uses scalar factors even when the source has finish maps.
- Parts that share texture space, such as mirrored halves, get the same paint, and so does a mesh placed twice.
- Cut-out surfaces such as leaves on cards are painted as if they were solid.
- A box repair covers one of the six views. For a larger area run it once per view, or use part or mask.
- Stripes or painted bands asked for in words break between views or spill onto neighbouring parts. Place stripes by position with a mask or box repair instead.
