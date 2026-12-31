---
audience: dev
covers: [tools/artpipe/refbrief*.py, tools/artpipe/refset*.py, tools/artpipe/refcheck.py, tools/artpipe/refpose.py, tools/artpipe/refrig.py, tools/artpipe/hand_*.py, tools/artpipe/looklock.py, tools/artpipe/mannequin.py, tools/artpipe/pose_lib.py, tools/artpipe/design_views.py, tools/artpipe/contacts.py, tools/artpipe/sheet.py, tools/artpipe/band_*.py, tools/artpipe/beard_*.py, tools/artpipe/bodysuit.py, tools/artpipe/character_files.py, tools/artpipe/crown.py, tools/artpipe/garment_*.py, tools/artpipe/item_*.py, tools/artpipe/keypoints.py, tools/artpipe/loose_cloth.py, tools/artpipe/neckline.py, tools/artpipe/pattern_guide.py, tools/artpipe/peel*.py, tools/artpipe/pose_check.py, tools/artpipe/sewn.py, tools/artpipe/six_*.py, tools/artpipe/stay_rim.py, tools/artpipe/stay_shift.py, tools/artpipe/tailor.py]
verified: 4f35f1ff4
---
# References and characters
Read when: changing reference intake, poses, turn consistency or character files.

- `refbrief*.py` handles intake, image preparation and grading. `refset*.py` handles reference sets. `looklock.py` checks pinned references, and `refcheck.py` assesses consistency.
- `pose_lib.py`, `refpose.py`, `pose_check.py` and `keypoints.py` handle pose and landmarks. `sheet.py` builds review sheets. `six_*.py` and `character_files.py` handle staged character work. See the [3D feature gate](../HELD-3D.md) before exposing a stage.
