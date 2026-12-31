---
audience: caller
covers: [tools/artpipe/looklock.py, tools/artpipe/steer.py, workflows/artpipe/looklock.json]
verified: 4f35f1ff4
---
# looklock: keep one look
Read when: reusing references, style and seed across steps

1. Create a named CPU record with `./art make looklock '{"name":"subject","model":"klein","references":["input/portrait.png"],"style":"Keep the original lighting.","seed_policy":"fixed","seed":17}'`.
2. In a later `identity` brief set `look` to the `look.json` path returned by the completed run. In the same job, set `"look":"@subject"` for a lock with ID `subject`.
3. See [the two-expression example](../../../workflows/artpipe/looklock.json) or `./art describe looklock` for options. A look applies only to steps that name it.

Klein generation uses all approved references in order. Edits use the first as input and the rest as extra references. An edit with a look adds a sentence to preserve head, body, clothes, colours and picture style. The plan reports it under `added_words`. Put `"added_words":false` on the consuming `edit` step or its `identity` brief. See `./art describe edit` for the step field. Pose and repairs take one image with a compatible model.

Once the lock exists, replace `LOOK.json` with its recorded path:

```json
{"goal":"identity","look":"LOOK.json","prompt":"Raise one eyebrow.","added_words":false}
```

Style text and optional `palette` colors such as `["#203040","#fafafa"]` guide the prompt. Check identity and color visually. For exact palette quantization use `pixelize`.
Optional `loras` apply in order, e.g. `[{"file":"approved.safetensors","weight":0.5}]` under `comfyui/models/loras`. Supply only adapters cleared for the chosen model. A step can also use a LoRA trained by [`loratrain`](../../../tools/artpipe/capabilities/loratrain/README.md): set `file` to its output (`@train/lora.safetensors`) or an absolute path. The runner copies it into `comfyui/output/loras/artpipe/` under its SHA-256, a folder ComfyUI reads without a restart.
The default `step` policy uses the step seed or job default (42). `fixed` supplies the lock seed unless a step or numbered variant specifies one. Explicit fields replace defaults and differences appear in `look_overrides`.
Saved plans pin the look hash when all inputs exist. Earlier outputs are hashed at execution. Reuse checks image and LoRA hashes and profile pins, then verifies selected model files before rendering. Create a new record for revised sources.
