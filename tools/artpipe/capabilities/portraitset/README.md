# portraitset

Batch expression edits, assembled expression sheets and a removable blink from one approved portrait.

Expression edits can distort the face shape, gaze, hairline, makeup or accessories; compare every take against the source across the whole set.

Supply the approved input and a list of expression prompts (plain text or {name, prompt, seed?}). Each edit starts from the original with the same seed unless a per-expression seed is given, writing <name>.png (or expression-00.png onward).
Start from a close-up. Where the face fills less than about a fifth of the picture height, the differences are hard to see, half-closed eyes come out closed or uneven, and the edge of the face can show. Things held in the hand or clothes named down to the boots make the generated portrait wider.
The face and the eyes are found by themselves (using face-points weights); set.json names the boxes under found. To set them yourself, use a source-sized grayscale face mask (white edits, gray blends) or face_box [x,y,width,height] in pixels.
For a blink supply its prompt (writing closed.png and blink.png), and eyes or eyes_box within the face if you want to set them. An eyes mask is widened to the whole lids with a soft edge, inside the face; eyes_box is used as given. The overlay affects opaque eye pixels only.
Set sheet=true to assemble base.png and all expressions into a labeled contact sheet sheet.png.
Pass base pointing to an earlier set.json to copy matching existing expression PNGs byte-identically and render only added or changed expressions.
Set consistency=true to score per-expression DINOv3 face similarity and Oklab palette match against base.png and flag expressions that drift.
An optional looklock v1 record pins the same single reference, model, style, palette and any fixed seed. Omit adapters.
set.json flags any raw RGB change outside the face. max_outside_mae gates the worst raw mean absolute error (0–255).
Delivered edits must preserve every protected pixel and source alpha. Recheck boxes you gave for each new portrait.

## Example brief

```json
{"goal": "portraitset", "input": "$portrait", "face": "$face", "eyes": "$eyes", "expressions": ["Give the subject a small smile.", "Raise both eyebrows."], "blink": "Close both eyes."}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe portraitset --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `image` | Required |  |
| `face` | `image` | Optional | Optional grayscale face mask. Give at most one of face or face_box. |
| `eyes` | `image` | Optional | Optional grayscale eyes mask. Requires blink; give at most one of eyes or eyes_box. |
| `look` | `look` | Optional |  |
| `base` | `json` | Optional |  |
| `expressions` | `list` | Required | Nonempty list of nonempty prompts or {name, prompt, seed?} objects (lowercase name up to 32 chars, not base, sheet, blink, closed or set). |
| `blink` | `str` | `null` | Optional blink prompt; writes closed.png and blink.png. |
| `face_box` | `list` | `null` | Optional integer [x,y,width,height] in pixels (width,height >= 1). Give at most one of face or face_box; without either, face-points finds the face. |
| `eyes_box` | `list` | `null` | Optional integer [x,y,width,height] in pixels for the blink, inside the face (requires blink; give at most one of eyes or eyes_box). Without either, face-points finds the eyes. |
| `steps` | `int` · 1 to 10000 | `4` |  |
| `model` | `str` | `"klein"` |  |
| `sheet` | `bool` | `false` |  |
| `consistency` | `bool` | `false` |  |
| `min_similarity` | `num` · -1 to 1 | `null` | Requires consistency=true. |
| `max_outside_mae` | `num` · 0 to 255 | `null` |  |

## Outputs

Primary file `set.json` via `comfy`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `set.json` | `json` | Yes |
| `base.png` | `image` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `protected` | Structural |
| `outside_mae` | <= `max_outside_mae` |
| `similarity` | >= `min_similarity` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `PIL` |
| Nodes | `UNETLoader`, `CLIPLoader`, `VAELoader`, `CLIPTextEncode`, `ConditioningZeroOut`, `EmptyFlux2LatentImage`, `CFGGuider`, `Flux2Scheduler`, `KSamplerSelect`, `RandomNoise`, `SamplerCustomAdvanced`, `VAEDecode`, `SaveImage`, `LoadImage`, `ImageScale`, `VAEEncode`, `ReferenceLatent` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| Unknown | Unknown | Unknown | Unknown |

Models klein

## Review

Check registration, gaze, expression, seams and identity across base.png, expressions and sheet.png. Toggle blink.png over base.png.

Use `./art describe portraitset --full` for integrity overrides.

## Known issues

- Expression edits can turn the nose or gaze and reshape facial hair or hairlines.
- Eye makeup or lid colour can fade or shift on blink edits.
