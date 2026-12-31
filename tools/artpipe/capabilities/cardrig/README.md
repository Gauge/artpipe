# cardrig

Bind strokes or alpha cards to an armature and render registered action passes.

Choose a template or supply a skinned binary glTF from `rig` or `retarget`. Cards use Blender world metres, +Z up and facing −Y. Name a `bone`, then set card `center` and `size`. Use a zero-based `image` index, or a `stroke` with top-left normalized points, colour and width. On a static rig, `keys` contain bone, zero-based frame and three local rotation angles. An animated source can select `clip`.

The skinned output contains cards and their armature. Use `dirsprite` for more views and `dirsprite.json` to decode depth.

## Review

Check joints, alpha edges, card overlap, clip timing and tilted views.

Run `./art describe cardrig --full` for fields, defaults, outputs and requirements.
