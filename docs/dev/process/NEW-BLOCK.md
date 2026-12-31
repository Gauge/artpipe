---
audience: dev
covers: [tools/artpipe/registry.py, tools/artpipe/capabilities/]
verified: 4f35f1ff4
---
# Adding a block
Read when: you add or change a folder under tools/artpipe/capabilities

## One capability per directory

Add `tools/artpipe/capabilities/<kind>/manifest.json`, `run.py`, optional `plan.py`, a generated `README.md`
and a test module under `eval/artpipe/`. A new kind needs no edit to a shared table, command, guide or test index.
Plugins are trusted project code. The registry reads sorted manifests once per process from this checkout only.
Reject unsupported versions, duplicate names (including legacy kinds and goal aliases), unsafe paths and invalid defaults.
The directory name must equal the lowercase kind. Resolve hooks by convention inside the package, never from job strings.

| Manifest field | Meaning |
| --- | --- |
| `version, kind, group, summary` | Integer 1, stable step name, list category and one sentence |
| `job` | What the block is for, one of `{"AREA": {"NAME": "up to 16 plain words"}}` for a main block, `{"helps": "KIND"}` for a helper behind one, or `{"tool": "delivery"}` or `{"tool": "check"}`. Areas are in `tools/artpipe/block_jobs.py`. One job has one main block. `./art check` reports a missing or invalid value |
| `inputs` | Named path fields with accepted media types, required flag and multiplicity. Text such as a prompt is an option |
| `options` | Named specs with type, required flag or default, optional enum, min, max and help. Null default means omitted |
| `primary, outputs` | Primary relative path and map of relative paths to type and delivery flag. Include addressable directories |
| `models` | Model registry IDs. Bind profile overrides to a compatible family and resolve every component before execution |
| `backend, needs, cacheable` | Adapter, packages, commands, ComfyUI node classes, solid mesh claim and explicit eligibility for reuse |
| `resources` | Estimated peak `vram_mib, ram_mib, disk_mib` and elapsed `seconds` for the example. Null means unknown |
| `checks` | Named measurements with comparison operator and threshold option, or a structural assertion |
| `example, review, tests, doc` | Generic brief with input slots, review hint, test paths and guide text for the generated page |
| `untested` | Optional line: what has not run for real yet. The guide and `describe` show it and `plan` warns with it |
| `limitations` | Optional line with observed failure modes or review coverage. The guide, `route` and `describe` show it. A built-in block sets it in `contract.describe` |
| `results, issues` | Optional lists of nonempty single lines for the generated README. Cite the showcase path and example ID for each quoted issue. Both `describe` views omit these fields. |

A block that offers engines or methods lists them in `workflows/artpipe/ways/KIND.json`, the fixed default first. Each row has
`set` (the fields that choose it) or `goal` (another kind with the same aim), `good`, `weak`, and `quality` and `time` only where measured.
Memory, licence, download and verdict are added from doctor, the registry and the installer. `plan`, `doctor` and a run with missing
files name these ways when the chosen one cannot run, the installed ones first. A mode or field that serves another aim gets a row
`{"aim": "outpaint", "when": {"pad": true}}` that points to that aim's file. In a block call `ways.stop(step, why, install)` before any work, or
`ways.left_out(step, helper, effect, install)` for a helper that only adds something. Never switch to another way.

Use neutral defaults. Keep thresholds explicit and optional, with no quality tiers, style policy or implicit prompt changes.
The same normalized options drive validation, execution, cache identity and docs. Keep explicit job fields round-trippable.
A stdlib planning hook can validate coupled options and refine outputs or dependencies for a particular step.
Use `plan.NESTED` for reusable field shapes and `plan.CONDITIONS` for short guidance on conditional options.
The registry checks supplied shapes before calling the normalized validator. An optional
`check_inputs(step, inputs)` hook checks explicit options, upstream declarations and available file facts.
Declare all reads, including indirect siblings like atlas pages. Reuse the same input enumeration for binding, type checks,
hashing and recovery. Undeclared reads make a step ineligible for caching.

- `list` groups every name. Bare `route` lists main blocks by job, then tools by name. Every kind is a goal, and `route` and `describe` on a helper name its `main_block`. Existing composite goals keep their own wiring in `steer`.
- `route KIND` shows a typed example job, CPU, GPU and server needs, addressable outputs, guide and review hint.

Python GPU blocks pass their load-order weight paths to `gpu(..., warm_weights=paths)` or `render_lock(warm_weights=paths)`. Both call `weight_cache.warm` before requesting the lease. Pass the files the model actually opens, or a flat safetensors folder or indexed shard directory. CUDA memory queries, transfers and model inference belong inside the lease.
- `describe KIND` retains plain `fields` and maps names to compact `types` with defaults. `--full` adds bounds, help and integrity switches.
- `plan` expands goals, validates slots and earlier outputs, then groups independent work. `doctor` probes resolved needs.
- `tools/dev/art-dev docs KIND --write` renders that plugin's README from its manifest. `check` compares it byte for byte, checks hooks,
  model IDs and test paths, and plans each example and existing recipe offline. Include plugins in portable ZIPs and docwatch.
Keep stdout compact and stable. Send diagnostics to stderr.
