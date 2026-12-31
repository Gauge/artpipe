# lipsync

Time mouth shapes against spoken audio.

Install with `./art setup --tools lipsync` (Linux x86-64). Run `./art run workflows/artpipe/lipsync.json`. Supply 16-bit PCM WAV (at least 10 ms) or `@voice`. Optional English guidance takes either transcript text or non-overlapping sentence cues (start and end in seconds, text). Each sentence is recognized separately, gaps rest. Choose phonetic without text for other languages. Rhubarb JSON uses seconds and shapes A–H plus X for rest. Preview adds preview.png and preview.webm with mouth swaps and the source audio (needs ffmpeg and PIL).
Use speech_end in seconds to close on a known last word boundary (e.g. transcriptalign). A quiet tail estimate applies otherwise. Review metadata.speechEnd against the WAV, particularly with background noise.
For a talking picture supply face and preview=true (needs face-points weights plus cv2, scipy, torch, onnxruntime and safetensors). The face and the place, tilt and size of its mouth are found by themselves, on people, animals and creatures, photos and drawings, also when no mouth is drawn. The picture's own lips part; an open mouth is closed first. metadata.face in mouth.json gives mouth_box, outline (0–1 canvas fractions), found_by and mouth_by: points, words or beak for a mouth or beak that was seen, between nose and chin, below the nose, below the moustache or below the eyes for a face without a visible one, mouth_box for yours. The check mouth_in_face fails when the mouth lies outside the face. mouths.png shows the closed and two open mouths. On a laughing realistic face the area around the mouth may look painted (metadata.face.note says so): use a picture with a closed mouth. Animals and creatures need the segment block's SAM 3 and the graphics card, people do not.

## Example brief

```json
{"goal": "lipsync", "input": "$audio", "preview": true}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe lipsync --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `audio` | Required |  |
| `cues` | `cues` | Optional | Timed sentence transcript such as @voice/cues.json. Requires pocketSphinx; cannot be combined with transcript. |
| `face` | `image` | Optional | Picture of a person, animal or creature whose face speaks: photo, painting or drawing. The mouth is found by itself. Requires preview=true. |
| `recognizer` | `str` · `"pocketSphinx"`, `"phonetic"` | `"pocketSphinx"` | phonetic cannot be combined with transcript or cues. |
| `transcript` | `str` | `null` | English dialogue for pocketSphinx; cannot be combined with cues. |
| `speech_end` | `num` · at least 0 | `null` | Last speech time in WAV seconds, for example the end of the last aligned word. Overrides the energy estimate. All remaining time is rest (X). |
| `preview` | `bool` | `false` | Add preview.png and preview.webm with sound (needs ffmpeg and PIL). Required with face. |
| `mouth_box` | `list` | `null` | Optional mouth rectangle [left, top, width, height] in 0–1 canvas fractions (positive width/height within [0,1]). Requires face. Only to overrule the mouth that is found by itself. |
| `preview_max_edge` | `int` · 128 to 1536 | `null` | Longest side of the animated portrait. By itself 512, or larger, up to 1536, when the mouth would be narrower than 40 pixels. Smaller portraits retain their size. |
| `reject_mouth_obstruction` | `bool` | `false` | Reject a large card-like rectangle over the mouth or chin. Requires face. |
| `clear_drawn_mouth` | `bool` | `false` | Take the picture's own mouth out and draw a plain new one. An open mouth is always taken out. A closed one normally stays and parts. Requires face. |

## Outputs

Primary file `mouth.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `mouth.json` | `mouthcues` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `timeline` | Structural |
| `mouth_in_face` | Structural |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | Unknown | Unknown | Unknown |

## Review

Look at mouths.png: the mouth sits on the lips, follows the tilt of the head and leaves no trace of the old one. Scrub closures and pauses against the dialogue. Check noise for false motion.

Use `./art describe lipsync --full` for integrity overrides.

## Known issues

- Trailing noise or breaths after speech can trigger spurious mouth movement unless speech bounds are trimmed or supplied.
- Visual lip tracking struggles on mouths under 16 px, profile views or full beards.
