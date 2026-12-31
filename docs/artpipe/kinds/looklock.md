---
audience: caller
covers: [tools/artpipe/looklock.py, tools/artpipe/steer.py, workflows/artpipe/looklock.json]
verified: 7752c897f
---
# looklock: keep one look
Read when: reusing references, style and seed across steps

1. Create a processor-only lock record with `./art make looklock '{"name":"subject","model":"klein","references":["input/portrait.png"],"style":"Keep the original lighting.","seed_policy":"fixed","seed":17}'`.
2. Pass the completed `look.json` path as `look` in a later `identity` brief (or `"look":"@subject"` in the same job).
3. See [the two-expression example](../../../workflows/artpipe/looklock.json) and `./art describe looklock` for all options. A look applies only to steps that name it.

Klein generation uses all `references` in order; edits use the first as `input` and the rest as extra references; `pose` and repairs take the first image with a compatible model. An edit using a look appends a preservation sentence reported in `added_words`; set `"added_words":false` on the `edit` step or `identity` brief to omit it (`./art describe edit`).

```json
{"goal":"identity","look":"LOOK.json","prompt":"Raise one eyebrow.","added_words":false}
```

`style` and optional hex `palette` guide the prompt (use `pixelize` for exact colour quantization); verify identity and colours visually. Optional `loras` (`[{"file":"approved.safetensors","weight":0.5}]` under `comfyui/models/loras`) apply in order and must match the target model. Steps may also pass a [`loratrain`](../../../tools/artpipe/capabilities/loratrain/README.md) output (`@train/lora.safetensors`) or an absolute path inside the project; the runner stages it under `comfyui/output/loras/artpipe/` by SHA-256 without restarting ComfyUI.

`seed_policy` defaults to `step` (step seed, job seed or 42); `fixed` uses the lock seed unless overridden (`look_overrides` records explicit differences). Plans pin `look_hash` when inputs exist; execution verifies image, LoRA and model hashes before rendering. Create a new lock for revised sources.
