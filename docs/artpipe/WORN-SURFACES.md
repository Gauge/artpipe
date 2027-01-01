---
audience: caller
covers: [tools/artpipe/workbench/fitviews_surface.py, tools/artpipe/workbench/fitviews_unwrap.py]
verified: unverified
---
# Carry rust, worn paint and scratches from a sheet into the material

Read when: an object has rust, chipped paint, stains, prints or bare metal that its model must show.

Plan `finish3d` in `lights` mode with `model` and `views`. Give the path to `sheet_views.json` in `views`
and keep its registered images and light recipe with it. The starting GLB can have one plain colour per part.
Use doctor’s dependency instructions for the optional renderer. `./art describe finish3d --full` lists the job options.

The saved job reserves cameras automatically. For manual camera selection, the native `fitviews.py` tool takes the GLB
and the directory containing `sheet_views.json`. Use its `--hold-out` flag to name a view or close-up to reserve for measurement.
Name one or two that show the wear, and keep a view in the fit for every side of the object.

In the native tool, add `--earlier OLD.glb` to compare with another model. `earlier_model` in the report then holds both scores on the
same pixels, and `fit_is_worse_in` names every reserved picture and measure in which the new fit falls behind. The
comparison is fair only if neither model has used the reserved pictures, for its starting texture either. A model that
has seen them wins there without being better from other sides. `fitted_to_these_pictures` tells it when the earlier
model lies beside its own report.

What it does, part by part:

1. Gives a part a new texture layout if the present one is stretched, used twice or uses less than a fifth of its
   picture, and enlarges one that fills only a corner of it. Triangles that lie on each other in the layout get separate room, so a hidden
   surface never paints over a visible one. Shape, names and parts stay.
2. Renders the recorded light on the model in every camera, subtracts reflections from the picture and divides
   by the light. What remains is the colour of the surface itself.
3. Aligns the pictures on the surface to within a fraction of a pixel.
4. Finds the few distinct colours of the part. For each one it picks the roughness, and metal or not, that
   explains how it changes with light and camera. Shades of one hue decide on metal together and support each
   other on roughness. The input finish
   counts for the hue of the input colour, so give bare metal parts a metallic input.
5. Takes broad colour from all pictures and fine marks from the closest one, and makes up for the sharpness lost
   between picture and texture. A picture has little say where a highlight may fall, and pictures from one side share
   one vote. A close picture that contradicts the others lends no fine marks. Where only a slanted view shows a place,
   its strong marks are kept and a small change of tone moves towards the colour of the same material. What moves along
   with the camera is a reflection and is taken out of the colour. What stays in its place on the surface is a mark and
   is kept. At least three views from one height are needed to tell them apart. Parts that no picture shows keep their
   input material.

Read these fields in `report.json`:

| Field | Meaning |
|---|---|
| `mean_delta_e76` | Colour error in the reserved pictures. Lower is better |
| `fine_structure` → `registered_contrast` | Share of fine contrast that arrives in the right place. 100 is full |
| `colour_pattern` → `placed_colour` | Share of the colour variation that arrives in the right place. 100 is full |
| `materials` → part → `seen_percent` | Share of the part that the pictures show |
| `materials` → part → `finishes` | Each colour with its roughness and metalness, and whether light decided them |
| `finish_gate` | Why the delivered finish was chosen. A surface fit is refused if it loses colour marks or fine contrast, or raises the colour error of one reserved picture. Without a recorded light only the mean colour error decides |
| `delivered` | The finish in `model.glb` and its measures: `surface`, `materials` (one finish per material) or `input` |
| `other_proposals` | Measures of a finish that was tried and not delivered. `proposals/` holds its model and comparison picture |

After a refusal the tool also fits one finish per material. It delivers the surface fit if that beats this simpler fit,
else the simpler fit if it lowers the mean colour error, else the input. `held-out.png` shows the delivered fit. With the input
returned, `held_out` describes the refused fit, and its picture lies in `proposals/`.

Surfaces that no picture shows get the plain colour of their part. That includes a side which only a reserved
picture shows, such as the far inner wall of an open vessel, so reserve a picture whose sides others show too. If less than 5 % of a part is seen, its hidden
rest keeps the input finish.

Limits: marks sit wrong where the shape is wrong, so mend the shape first and run the same command again.
Fine marks are as sharp as the closest picture. A surface that is overexposed or under a highlight in every
picture gets the colour next to it. Polished metal that only one picture shows can keep a dark mirror image
of its surroundings. More views of that side remove it.

Glazed ceramic can pick up pink marks and look worse after fitting. Compare the result with the input and keep
the input if it looks better. Polished metal can show smears or bands and lose fine engraving. Inside hollow
objects, ragged dark edges can remain where few views show the surface.

With less than 10 GB free on the graphics card, pictures that are not in use wait in main memory. The result is
the same and takes a little longer. Expect 4 to 6 GB of the card, also when dozens of parts get a
4096 px colour map.
