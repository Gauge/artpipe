---
audience: dev
covers: [tools/artpipe/contract.py, tools/artpipe/registry.py, tools/artpipe/block_jobs.py, eval/artpipe/blocks/harness.py]
verified: 4f35f1ff4
---
# 2D block contracts
Read when: designing or modifying a 2D operation.

Status: implemented across built-in steps and capability plugins.

A block performs one operation and has an input contract, written outputs and a result that can be checked. A brief can expand into several blocks. The step contract belongs in the manifest or in `contract.py` for built-ins. A route explains how the block serves the caller's goal. See [Adding a block](../process/NEW-BLOCK.md) for registration and field rules.

## Implementation boundaries

- Keep image transforms, masks and composition separate from model requests. The [image block map](../map/image-blocks.md) names their entry points.
- Preserve input alignment and record how coordinate transforms change masks, landmarks and boxes. Describe outputs the caller can use in the next step.
- Keep model choice and options explicit. A drawing from words has no default model. Klein is the default for changing pictures. When available, choose FLUX.3 by name. Commercial use of its results requires revenue below $5 million per year.
- Keep staged judgments visible. Preservation checks can detect pixel changes outside the changed area, and a model-generated result still needs review for the requested change.

## Measurement

Build checks against written pixels and facts, including clean controls and deliberately broken cases. Deterministic blocks should match the fixture within the stated tolerance. For model blocks use varied inputs and seeds. See [Bench](../process/BENCH.md) for the scoring rules and the [block guides](../blocks/README.md) for fixtures and known limits.
