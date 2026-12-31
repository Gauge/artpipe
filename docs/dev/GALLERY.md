---
audience: dev
covers: [tools/dev/gallery.py, tools/dev/feed.py, tools/dev/review_server.py, tools/dev/quality.py]
verified: 783f00803
---
# Review gallery
Read when: running the local gallery or checking its inputs.

Use `tools/dev/art-dev gallery --help` from the project root. `--serve` runs the local review app. It binds loopback by default. `--no-tags` skips background tagging and `--samples-only` opens the sample reports without indexing the full feed.

## Views

- **Latest** indexes recent runtime outputs. Open a tile for its run, prompt, files and review details. Filters narrow the feed and can be shared through the view URL.
- **Showcase** reads `output/showcase/<kind>/showcase.json`. Use the [showcase tools](../../tools/dev/showcase/README.md) to maintain the descriptors.
- **Sample reports** show staged examples, settings and review notes. Use the [sample report procedure](SAMPLES.md) to produce them.

`tools/dev/art-dev quality KIND` shows the evidence attached to a kind. `tools/dev/art-dev quality --source independent KIND` restricts the view to the independent ratings file. Preserve original outputs and record defect details on the item reviewed.
