---
audience: dev
covers: [tools/artpipe/registry.py, tools/artpipe/contract.py, tools/artpipe/block_jobs.py, tools/artpipe/capabilities/]
verified: 389757eb7
---
# Adding a block
Read when: adding or changing a capability under `tools/artpipe/capabilities/` or a 2D operation contract

## Directory and manifest

Add `tools/artpipe/capabilities/<kind>/manifest.json`, `run.py`, optional `plan.py`, generated `README.md`, `doc-rules.json`, and a test under `eval/artpipe/`. Classify the kind in `tools/artpipe/areas.py` ([3D switch](../HELD-3D.md)). The registry discovers sorted manifests once per process; directory name must match lowercase `kind` and reject duplicate names, unsafe paths and invalid defaults. Resolve hooks by package convention, never from job strings.

- **Identity & job:** `version` (`1`), `kind`, `group`, `summary`, and `job` (`{"AREA": {"NAME": "<=16 words"}}` per `tools/artpipe/block_jobs.py`, `{"helps": "KIND"}`, or `{"tool": "delivery"|"check"}`).
- **Contract:** `inputs` (typed paths, required, multiplicity), `options` (type, required or default, bounds, enum, help; text prompts are options), `primary`, `outputs` (path -> type and `deliver`), `models`, `backend`, `needs`, `cacheable`, `resources` (`vram_mib`, `ram_mib`, `disk_mib`, `seconds`; `null` if unknown) and `checks`.
- **Docs & review:** `example`, `review`, `tests`, full `doc`, optional `short_guide: true` + `guide_doc` (compact README while `describe --full` keeps `doc`), optional `untested` / `limitations`, and README-only `results` / `issues`.

## Design and planning rules

- Keep deterministic image transforms, masks and composition separate from model requests ([image block map](../map/image-blocks.md)). Preserve input alignment, record coordinate transforms for masks/landmarks/boxes, and keep model choice explicit (no default model for generating from words; Klein defaults for edits; FLUX.3 is by name with commercial use limited to businesses under $5 million annual revenue).
- Keep defaults neutral (no tiers, style policy or silent prompt edits) and options round-trippable. Declare every read (including sibling files); undeclared reads disqualify caching.
- Use `plan.py` for `plan.NESTED`, `plan.CONDITIONS`, and `check_inputs(step, inputs)`.
- Multi-engine blocks list alternatives in `workflows/artpipe/ways/KIND.json` (default first) with `set` or `goal`, `good`, `weak`, and measured `quality`/`time`. A mode or field serving another aim gets a row `{"aim": "outpaint", "when": {"pad": true}}` pointing to that aim's file. Call `ways.stop(step, why, install)` before work or `ways.left_out(step, helper, effect, install)` for optional helpers; never silently switch engines.
- Python GPU blocks pass load-order weights to `gpu(..., warm_weights=paths)` or `render_lock(warm_weights=paths)` (`weight_cache.warm` runs before leasing); keep CUDA memory queries, transfers and inference inside the lease.
- Build checks against written pixels and facts (clean controls and planted defects); preservation checks complement, never replace, review for the requested change.

## Register and verify

Run `tools/dev/art-dev docs KIND --record-rules` and `tools/dev/art-dev docs KIND --write`, then `./art check` (verifies generated README byte-for-byte, `doc-rules.json`, hooks, model IDs, test paths and offline plans). Include new plugins in portable packages and `docwatch`. Keep stdout compact; send diagnostics to stderr.
