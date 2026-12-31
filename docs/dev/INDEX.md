---
audience: dev
covers: [tools/dev/, eval/artpipe/]
verified: 5cb620e86
---
# Development index
Read when: looking for a developer command, contract or test.

## Check and review

- [Definition of done](DONE.md)
- [Documentation rules](process/DOCS.md)
- [Testing](process/TESTING.md)
- [Bench process](process/BENCH.md) and [bench harness](../../eval/artpipe/blocks/README.md)
- [Adding a block](process/NEW-BLOCK.md)
- [Work and review](process/WORKFLOW.md)
- [Local integration](process/MERGE.md)
- [Updating pinned tools](process/RELEASE-TOOLS.md)
- [Staged development](NVME-DEV.md)

## Evidence and evaluation

- [Validation corpus](CORPUS.md), [regressions](REGRESS.md) and [agent benchmark](AGENTEVAL.md)
- [Acceptance](ACCEPTANCE.md)
- [Gallery](GALLERY.md) and [showcase files](../../tools/dev/showcase/README.md)
- [Sample report](SAMPLES.md) and [sample recipes](SAMPLE_RECIPES.md)
- [Setup validation](SETUP-TEST.md)
- [Evaluation cases](../../eval/artpipe/acceptance/README.md), [quality benchmark](../../eval/artpipe/quality2d/README.md), [local fixes](../../eval/artpipe/localfix/README.md), [shipset (frozen known-answer set)](../../eval/artpipe/shipset/README.md), [rig test](../../eval/rigtest/README.md), [lit sprites](../../eval/artpipe/blocks/litsprite/README.md) and [part keys](../../eval/artpipe/blocks/partkeys/README.md)
- Capability guides under `tools/artpipe/capabilities/` are reached via `./art route KIND`. Generated briefs use `$name` slots bound to checkout-relative paths with `./art plan --inputs` ([Chaining](../artpipe/CHAINING.md)).

## Implementation contracts

- [CONFIG](design/CONFIG.md)
- [LAYERS-FORMAT](design/LAYERS-FORMAT.md)
- [TUNING](design/TUNING.md)
