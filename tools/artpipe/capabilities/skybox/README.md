# skybox

Generate a 2:1 sky panorama without a visible join, and six cube faces, from a prompt.

The prompt passes through unchanged. Describe the 360° projection, horizon and subject. The general Klein model approximates scene geometry.
Flat strips with an abrupt transition into the picture are removed before projection. The remaining latitudes are stretched to the poles with the equator fixed. Cap sets the share of the height softened around each pole.
The model generates the two ends of the panorama without knowing that they meet behind the viewer. Wrap sets the share of the width on each side over which an even difference in colour, such as in the sky, is spread. Then redraw covers a band of 22% of the width over the join and has the same model paint what lies behind it, with the whole panorama in view, so that things meet. It generates up to three bands, stops at the first that does not show and otherwise keeps the best. The new part may reach a little past the band, by up to an eighth of the height, to run where both pictures agree. The rest stays as it is. A cable or branch that was cut near a pole may end in the open.
redraw=false leaves the picture alone: the colour is spread and the last few columns are blended, but a thing that stands only on one side still ends at the join. join_lines then rates the picture before the blend, which would hide that.
quality.json rates the join before and after: join_colour compares broad bands on both sides at each height, join_lines the things that cross. Both are relative to all other longitudes of the same picture. The join shows above 1.4 for colour or 1.25 for lines. If the result is above, a warning says so. Lines are the weaker measure: a single cut log in a busy forest can pass. redrawn_band is the worst place in and around the new band. Its cut is the share of the height that a straight upright edge runs through. Above 0.8 a warning says so. A cut through the sky alone stays below that. seam is only the jump between the outermost columns. It also reports removed rows and polar row deviation (0–1). A structural check rejects leftover strips. Optional limits gate seam, join and pole deviation. Cube faces use +Y up and −Z at center.
At 1024×512 on a 16 GB card a warm server took 5 s for the panorama and 7 s for each band. Peak device VRAM was 11608 MiB for the panorama and 13755 for a band, from 940 and 1635. The budget adds 680 MiB for sampling gaps and workload variation. redraw=false needs 12288 MiB and about 15 s.

## Example brief

```json
{"goal": "skybox", "prompt": "Full 360 degree equirectangular panorama of rolling grasslands and distant hills under scattered clouds, level horizon across the middle, continuous landscape.", "model": "klein", "steps": 12}
```

## Options

See `./art describe skybox --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `prompt` | `str` | Required |  |
| `model` | `str` | `"klein"` | A brief has to name it: ./art route skybox. |
| `width` | `int` · at least 128 | `1024` | Multiple of 32. |
| `steps` | `int` · at least 1 | `4` | A brief has to name it: ./art route skybox gives the range of liked pictures. |
| `redraw` | `bool` | `true` | Generate a band over the join behind the viewer anew, so that things meet there. false only matches the colour. |
| `wrap` | `num` · 0 to 0.5 | `0.5` |  |
| `cap` | `num` · 0 to 0.5 | `0.08` |  |
| `max_seam` | `num` · 0 to 1 | `null` |  |
| `max_join` | `num` · at least 0 | `null` | Reject the result if join_colour or join_lines is above this. The join shows above 1.4 for colour, 1.25 for lines. |
| `max_pole` | `num` · 0 to 1 | `null` |  |

## Outputs

Primary file `panorama.png` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `panorama.png` | `image` | Yes |
| `cube` | `directory` | Yes |
| `quality.json` | `json` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `seam` | <= `max_seam` |
| `join_colour` | <= `max_join` |
| `join_lines` | <= `max_join` |
| `pole` | <= `max_pole` |
| `pole_border_free` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL`, `scipy` |
| Nodes | `UNETLoader`, `CLIPLoader`, `VAELoader`, `CLIPTextEncode`, `ConditioningZeroOut`, `EmptyFlux2LatentImage`, `CFGGuider`, `Flux2Scheduler`, `KSamplerSelect`, `RandomNoise`, `SamplerCustomAdvanced`, `VAEDecode`, `SaveImage` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 14435 | 12000 | 8 | 35 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| nvidia | cuda | 16 | sm_120 | No |

Models klein

## Review

Turn the panorama half around and look at the join in the middle and at the band around it: sky colour, horizon, things that should meet. Then look at both polar faces for pinching.

Use `./art describe skybox --full` for integrity overrides.

## Known issues

- Low horizons can bow across side cube faces, and faint colour steps can appear near the rear join.
