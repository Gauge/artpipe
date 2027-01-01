---
audience: caller
covers: [tools/artpipe/visual_review.py, tools/artpipe/vision_detail.py, tools/artpipe/picture_gate.py, tools/artpipe/finishing.py, tools/artpipe/qacheck.py]
verified: 7752c897f
---
# Workflows: Picture review
Read when: choosing among drafts or requesting a vision model hint on a picture

## Choose yourself

Generate several takes and inspect them yourself, or let the user choose:

```json
{"goal": "illustration", "prompt": "A copper kettle on a slate worktop, morning light", "engine": "klein", "steps": 12, "sampler": "euler", "scheduler": "normal", "size": [1024,1024], "seed": 17, "variants": 4}
```

Artpipe never uses a vision model to pick images, reject outputs or trigger retries, and never calls or downloads one unless named. Measured checks (specks, rims, size, alpha, paste edges, pose joints) run without one. For image generation steps, use `variants` for multiple seeds; they accept `tries: 1` only (other steps define their own `tries`).

## Advisory vision review

A vision model hint is unproven: it can miss flaws (especially hands) or flag intentional style, texture or unusual subjects. If unavailable, the job keeps its measured checks and records `unseen` — inspect the image yourself or report it unseen.

Configure a [vision endpoint](../SETUP.md#configure) (image data is sent to it), then run `./art inspect IMAGE --vision --vision-mode MODE`, or set `vision_mode` in a still brief (`roles.vision` alone does not trigger review). `qacheck.json` keeps measured checks separate from `vision_review`. Modes:

- `accurate` (default): typed checklist with thinking enabled on the original image.
- `fast`: keeps findings of severity 2 or higher.
- `strict`: adds three quick passes to `accurate`; confirm findings before acting.
- `lenient`: requires two of three passes to agree.

Images fit within the model's pixel cap, adding a native crop when downscaling keeps under 90% linear scale. Set `thinking_control=none` on endpoints that cannot toggle thinking so the report records that limit.

## Short gate hint

`./art inspect IMAGE --vision-mode gate` (or `"vision_mode": "gate"` in a still brief) returns compact JSON (`accept`, `reason`, `flaws`, `rule`, `ok`, `model`, `seconds`, `hint`; unreadable answers return `ok: false`). Configure a gate model first:

```sh
./art config --set roles.gate=vlm        # OpenAI-compatible vision endpoint
./art config --set roles.gate=local      # local Qwen3-VL 4B
./art install --component qwen3-vl-4b-instruct      # local: ~10.4 GB CUDA memory
```

When `roles.gate` is set, still briefs with automatic finishing use this hint by default. If `pose` keeps a later take and has a prompt, `pose.json` can record the model's remarks on style and subject match. `gate_rule` defaults to `strict` (counts every remark); `text_hands` counts lettering, hands and subject-match remarks. `gate_looks` (default `1`) sets passes per image; one counted remark yields `accept: false`.
