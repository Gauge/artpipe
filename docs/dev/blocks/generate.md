---
audience: dev
covers: [eval/artpipe/blocks/generate/, eval/artpipe/test_generate_block.py, tools/artpipe/visual.py, tools/artpipe/model_profiles.py, tools/artpipe/pixelize.py, tools/artpipe/choice.py]
verified: 4f35f1ff4
---
# Block: generate
Read when: changing the `image` step's engine choice, its recommended settings or its bench

Start at `visual.py` for generation and `choice.py` for model selection. A drawing from words requires a model choice. Use the route for the goal and read its eligible options before planning. The suite compares fixed wishes and seeds. Across different engines, check whether the requested objects, layout and style are present. Look at lettering separately.

Use `./art describe image --full` for the options and outputs.

Use `tools/dev/art-dev bench generate --list` to inspect the cases. See the [bench process](../process/BENCH.md) before running the suite.

Add a recipe to `suite.RECIPES` with its `class`, run it on the `tune` briefs, and choose with `report.py --compose` before any held-out run. Never loosen a limit to make an engine pass: report the sensitivity. <!-- policy -->
