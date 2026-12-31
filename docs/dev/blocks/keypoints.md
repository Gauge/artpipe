---
audience: dev
covers: [tools/artpipe/keypoints.py, tools/artpipe/capabilities/keypoints/, eval/artpipe/blocks/keypoints/, eval/artpipe/test_keypoints.py]
verified: f4ca6e35a
---
# Block: keypoints
Read when: changing named points, their confidence, layer pivots or the keypoints bench

`keypoints.py` returns named positions and confidence in image coordinates. The capability writes `keypoints.json` and a preview. Drawn animals and legs that cross or are hidden can be misread. Check the preview before exporting pivots.

Use `./art describe keypoints --full` for the options and outputs.

Use `tools/dev/art-dev bench keypoints --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.
