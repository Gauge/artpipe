# machine

Build a machine from the reading of its picture or from machine.json, move it through one closed cycle and check that nothing passes through anything.

Check the moving film as well as the still parts before you use it.

machine.glb holds every part as its own named node with its pivot on its axis, and one baked clip. report.json says good true or false; problems lists each fault in plain words with the two parts, the depth in mm, the frame and the place.
reading.json is the short way: outlines, circles and lines in pixels and a list of which part works with which. Rules add depth, hidden parts, room and joints, and write machine.json; each added part says why in assumed.
To write machine.json yourself, start from the example. Places are mm in the pictured state, x right, y away from the viewer, z up. A joint hangs a part on its parent (turn, slide, screw). links drive one joint from another (gear, ratio, follow for cams, ratchet). rods close loops and keep their length. locks hold a joint until another is far enough. repeat makes a circle of equal parts from one entry.
When parts overlap, move them apart or give the hole more room, then run again. Two wheels are turned by themselves until tooth meets gap; their centres must lie module times the sum of teeth halves apart, and the report names the error if not.
A picture with mm_per_px and origin_px, or with points and rounds for an angled view, is shown beside the machine, and with a mask its outline is compared.
look writes grey-NAME.png for each direction, to draw the missing side of a machine over it; report.json says under grey how many mm one pixel is and in which pixel 0, 0, 0 lies.
views.jpg, cycle.mp4, beside-NAME.jpg and outline-NAME.png lie in the same folder.

## Example brief

```json
{"goal": "machine", "input": "tools/artpipe/capabilities/machine/examples/crank_slider.json"}
```

## Options

See `./art describe machine --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `json` | Required | reading.json with what the picture shows in pixels, see reading.schema.json, or a finished machine.json, see schema.json, both in tools/artpipe/capabilities/machine. |
| `film` | `bool` | `null` | Film the cycle. This takes most of the time. Left out: yes, but no when look is given. |
| `views` | `bool` | `null` | Eight views around the machine. Left out: yes, but no when look is given. |
| `alone` | `bool` | `false` | Also show every part by itself. |
| `frames` | `int` · 48 to 480 | `null` | Steps of the cycle. Left out: seconds times fps, at least 48. |
| `look` | `str` | `null` | Plain grey pictures of the machine at rest, at the picture's scale. Set film to true to get the film as well. Names of sides or azimuth/elevation in degrees: right top 35/20. |
| `limit` | `num` · 0.01 to 5 | `0.2` | How deep two parts may lie in one another, mm. |

## Outputs

Primary file `machine.glb` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `machine.glb` | `glb` | Yes |
| `machine.json` | `json` | Yes |
| `report.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL`, `scipy`, `trimesh` |
| Commands | `ffmpeg` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 2048 | 60 | 420 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Look at beside-NAME.jpg at full size, then at the film. Read problems in report.json.

Use `./art describe machine --full` for integrity overrides.
