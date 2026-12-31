---
audience: caller
covers: [tools/artpipe/refbrief*.py]
verified: 4f35f1ff
---
# Character brief: format, checks and limits
Read when: reading or editing brief.json

## Checks and their limits

| Flag | Measure | Default | Notes |
|---|---|---|---|
| `colour_cast` | median a\*b\* of the lightest 10% near-neutral figure pixels | 5.0 | Flags warm or cool tint; corrected only when no colour-reading role uses the image |
| `soft` | detail lost in a 2x round trip over edge strength | 0.14 | Catches blur and heavy enlargement |
| `small` | region pixels against the role's minimum (`MIN_PX`, `--min-figure-px`) | per role | Proposes enlarging only when a style-suitable upscaler is known |
| `cut_off` | figure touches an image edge | any | |
| `hidden` | DWPose ankles or hands under 0.4, or `--ask` vision check for visible feet/hands | 0.4 | DWPose alone can miss floor-length covered feet; skipped on cut-off views |
| `low_pose` | the only figure in a view scores under the body threshold | 0.35 | Kept and flagged |
| `text` | detached glyph rows on sheets; `--ask` for text over the figure | | The pixel rule misses a watermark directly over the figure |
| proportions (`edge_ratio_difference`) | median over item edges of the relative difference of `(1-e)/e` against a target sheet | 0.08 | Used for later-stage proportion checks |
| split | `cut`, `aspect`, `height_spread`, `people` | | Flags equal-column splits, over-joined parts and unfiltered callouts |

## Brief format (`artpipe.character_brief/1`)

```json
{"schema": "artpipe.character_brief/1", "name": "", "title": "",
 "references": {"REF": {"file": "references/REF.png", "source": "", "sha256": "", "size": [w, h],
   "licence": "", "note": "", "ignore": [], "flags": [{"kind": "", "view": "", "severity": "info|warn|block", "detail": ""}],
   "views": {"VIEW": {"box": [x0, y0, x1, y1], "offset": [x, y], "file": "prepared/REF/VIEW.png",
                      "label": "front|back|side|three-quarter|unknown", "yaw": 0, "status": "proposed"}},
   "prepare": {"background": "transparent|[r,g,b]|null", "split": {"problems": []}}}},
 "roles": [{"id": "", "role": "", "ref": "", "view": null, "region": "figure", "items": [], "priority": 1,
            "ignore": [], "status": "proposed|approved|corrected|rejected", "note": "", "by": "agent"}],
 "answer_keys": [{"ref": "", "view": null, "use": ""}],
 "facts": [{"text": "", "source": "", "item": "", "colour": "#RRGGBB"}],
 "targets": {"ROLE_ID": {"role": "", "ref": "", "view": "", "priority": 1, "status": "proposed",
                         "values": {}, "files": {}}},
 "merged": {"palette": {"ITEM": {"hex": "", "lab": [], "from": "ROLE_ID"}}, "proportions": {}, "style_from": []},
 "conflicts": [{"topic": "colour:hair", "values": {}, "difference": 0, "limit": 0, "decision": "", "reason": "",
                "status": "proposed|open|approved|corrected"}],
 "gaps": [{"what": "", "why": "", "plan": "", "status": "open"}],
 "gap_plan": "", "approval": {"status": "pending|approved|changes", "reviewer": "", "at": "", "notes": ""}}
```

Target values by role: `colours`, `outfit`, `accessories` → `items` (found, box, share, swatches,
base); `hair` → swatches, base, length (fraction of height); `skin_tone` → swatches, base, lit;
`face` → face box and crop; `expression` → face box and crop (plus `description` with `--describe`);
`proportions` → landmark heights, `refpose` proportions and `item_rows` (item top and bottom as
fractions of height); `body_shape` → widths at shoulder, chest, waist, hip, thigh, knee, calf and
ankle without hair; `pose` → 133 DWPose points and a skeleton image; `art_style`, `render_look` →
style crops (face, hair, cloth, hand) and line statistics; `lighting` → lit side of the skin. Pixel
coordinates in `values` are in the view image (`views.VIEW.offset` maps them back to the reference).

Run `./art describe brief` for actions. Back to [REFERENCES.md](REFERENCES.md).
