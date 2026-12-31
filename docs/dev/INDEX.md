---
audience: dev
covers: [tools/dev/, eval/artpipe/]
verified: 33f852f9c
---
# Development index
Read when: looking for a developer command, contract or test.

## Check and review

- [Definition of done](DONE.md)
- [Documentation rules](process/DOCS.md)
- [Test process](process/TESTING.md) and [test runner options](TESTING.md)
- [Bench process](process/BENCH.md) and [bench harness](../../eval/artpipe/blocks/README.md)
- [Adding a block](process/NEW-BLOCK.md)
- [Work and review](process/WORKFLOW.md)
- [Local integration](process/MERGE.md)
- [Updating pinned tools](process/RELEASE-TOOLS.md)
- [Staged development](NVME-DEV.md)

## Evidence and evaluation

- [Validation corpus](CORPUS.md), [regressions](REGRESS.md) and [agent benchmark](AGENTEVAL.md)
- [Acceptance](ACCEPTANCE.md) and [scoring](ACCEPTANCE-SCORING.md)
- [Gallery](GALLERY.md) and [showcase files](../../tools/dev/showcase/README.md)
- [Sample report](SAMPLES.md), [sample recipes](SAMPLE_RECIPES.md) and [sample models](SAMPLE_MODELS.md)
- [Setup validation](SETUP-TEST.md)
- [Evaluation cases](../../eval/artpipe/acceptance/README.md), [quality benchmark](../../eval/artpipe/quality2d/README.md), [local fixes](../../eval/artpipe/localfix/README.md), [shipset](../../eval/artpipe/shipset/README.md), [rig test](../../eval/rigtest/README.md), [lit sprites](../../eval/artpipe/blocks/litsprite/README.md) and [part keys](../../eval/artpipe/blocks/partkeys/README.md)
- Capability guides under `tools/artpipe/capabilities/` are reached from the CLI. Use `./art route KIND` to find a capability's guide. Generated briefs use `$name` for file slots. Bind each to a checkout-relative path with `./art plan --inputs` as described in [Chaining](../artpipe/CHAINING.md).

## Implementation contracts

- [CALLER-GUIDANCE](design/CALLER-GUIDANCE.md)
- [CONFIG](design/CONFIG.md)
- [FASTDIAG](design/FASTDIAG.md)
- [JOBQUEUE](design/JOBQUEUE.md)
- [LAYERS-FIELDS](design/LAYERS-FIELDS.md)
- [LAYERS-FORMAT](design/LAYERS-FORMAT.md)
- [LAYERS-PAINT](design/LAYERS-PAINT.md)
- [LAYERS](design/LAYERS.md)
- [OPERATIONS](design/OPERATIONS.md)
- [REVIEW](design/REVIEW.md)
- [TUNING](design/TUNING.md)

## Measurements

- [MEMORY-NEEDS-AUDIO](research/MEMORY-NEEDS-AUDIO.md)
- [MEMORY-NEEDS](research/MEMORY-NEEDS.md)
- [offload-models](research/offload-models.md)
