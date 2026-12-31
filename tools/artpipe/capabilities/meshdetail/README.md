# meshdetail

Carve finer shape into a mesh from a picture of its front.

Give a clean mesh, such as the finished GLB of `mesh`, and the picture it was made from. Both must show the front the same way. Direct3D-V3 rebuilds the surface on a fine grid and follows the picture where it can. A grey clay version of the picture works best (`edit` with "unpainted light grey clay sculpture, same shape, pose and view"), because painted detail then becomes relief.
`resolution` 1024 is the one to use for a better shape. Its cost follows the surface of the object: 4 to 13 GB of graphics memory and 1 to 8 minutes on the card, most for a boxy object with many thin walls. The step counts this before it asks for the card and says so when the card is too small. `resolution` 512 needs about 5 GB and under a minute, but its result was softer than the plain mesh on all three test models. Use it to close a ragged mesh quickly, not for detail.
At `strength` 1 the picture decides everything: petals, eyes and folds come out crisp and the surface clean, but fine detail of the mesh that the picture does not show can get lost. Below 1 the step starts from the given mesh. 0.75 kept the board gaps and rivets of a wooden chest better, on the back too. On two animals it was worse: the flat triangles of the light mesh stayed visible and small shapes turned soft.
The result has no texture. Give it one with `retexture`, or bake it onto a light mesh with `meshprep`.

## Example brief

```json
{"goal": "meshdetail", "mesh": "$mesh", "picture": "$picture"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe meshdetail --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `mesh` | `glb` | Required | Static mesh, front facing the viewer as in the picture. |
| `picture` | `image` | Required | The same object from the front, lined up with the mesh. A grey clay picture gives the most detail. |
| `resolution` | `str` · `"1024"`, `"512"` | `"1024"` | Fineness of the grid. 1024 carves small shapes and takes minutes. 512 is quick and soft. |
| `strength` | `num` · 0.6 to 1 | `1` | How far the result may move from the given mesh. 1 redraws the whole surface from the picture. 0.75 keeps grooves of boxy things. |
| `faces` | `int` · 10000 to 2000000 | `200000` | Most triangles in the result. |

## Outputs

Primary file `detailed.glb` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `detailed.glb` | `glb` | Yes |
| `meshdetail.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL`, `trimesh`, `safetensors` |
| Commands | `gltfpack` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 13200 | 16000 | 2500 | 600 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

## Review

Turn the result next to the input mesh, the back too: are edges crisper, is anything missing that the mesh had, are there holes. It has no colours.

Use `./art describe meshdetail --full` for integrity overrides.

## Known issues

- Fine roughness of the input, such as reptile skin, gets smoother.
- Toes and shallow grooves can disappear at strength 1. For boxy things try 0.75.
- Below strength 1 the flat triangles of a light mesh stay visible on round shapes.
- A raw reconstruction with double walls gave a torn surface below full strength. Use the finished mesh, not `decoded.glb`.
- A pinhole can stay where parts touch. `meshfix` closes holes.
- Only the front picture guides the shape. The back is a guess in the same style.
