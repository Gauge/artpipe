---
audience: caller
covers: [tools/artpipe/visual_review.py, tools/artpipe/vision_detail.py, tools/artpipe/picture_gate.py, tools/artpipe/finishing.py, tools/artpipe/qacheck.py]
verified: 4f35f1ff4
---
# Workflows: Picture review
Read when: you want to choose among drafts, or want a vision model's hint on a picture

## Choose yourself

Generate several drafts and choose one by looking at them, or let the person choose:

```json
{"goal": "illustration", "prompt": "A copper kettle on a slate worktop, morning light", "engine": "klein", "steps": 12, "sampler": "euler", "scheduler": "normal", "size": [1024,1024], "seed": 17, "variants": 4}
```

Artpipe never picks a picture with a vision model. No job asks one, waits for one or downloads one unless you name it.
Measured checks (specks, rims, size, alpha, paste edges, joints of a pose) run without one.

## A vision model is an unproven hint

A local vision model can miss faults or flag deliberate choices. Its answer is advisory. It never rejects a picture or triggers another generation. If the model cannot answer, the job retains its measured checks and reports that the picture was unseen.

## List flaws

Use `./art inspect IMAGE --vision --vision-mode MODE` with a configured [vision endpoint](../SETUP.md#configure). The endpoint receives image data for review.
Set `vision_mode` in a still brief to get such a hint on the delivered image. An endpoint named for `roles.vision` alone is not asked. `qacheck.json` holds the measured checks and, apart from them, `vision_review` with `done` and the hint. Plan and doctor show seconds and the number of local samples per review step.

Without an endpoint, or when it does not answer, the reply holds `unseen`: nobody has looked at the picture. Look yourself or say so in your report.

- `accurate` (default) uses the typed checklist with thinking on and the original image.
- `fast` keeps severity 2 and higher findings. Check plan for its estimated cost.
- `strict` adds three quick looks to the thinking look. Use it before shipping and confirm its findings.
- `lenient` requires two of three looks to agree. Use it when false flags are costly.

Vision sends native pixels up to the model’s cap. Above the cap it sends a fitted whole image
and adds a native crop when fitting retains less than 90% of the linear scale.
If the endpoint cannot toggle thinking, set its `thinking_control=none`
in configuration so the report shows that limitation.

## One short question

`./art inspect IMAGE --vision-mode gate` asks one short question and returns compact JSON:
`accept`, `reason`, `flaws` (every remark), `rule`, `ok`, `model`, `seconds` (GPU queue wait included) and `hint`.
An unreadable answer gives `ok: false`. `"vision_mode": "gate"` in a still brief asks it about the delivered image.

Name the model first. Without a name the command says how to set one:

```sh
./art config --set roles.gate=vlm        # an OpenAI-compatible endpoint, such as the model you run on yourself
./art config --set roles.gate=local      # Qwen3-VL 4B on this machine
./art install --component qwen3-vl-4b-instruct      # for local: about 10.4 GB of CUDA memory
```

With `roles.gate` set, still briefs also ask for the hint on their delivery, and `pose` on a figure it generated again.

`gate_rule` sets which remarks count: `strict` (the default) counts every remark, `text_hands` only those about lettering or hands.
`gate_looks` (default 1) sets the looks per picture. One counted remark is enough for `accept: false`.

The model often objects to style, texture and unusual creatures, also when the brief asks for them. It rarely sees hand flaws.

For a drawing step, use `variants` to request several seeds. Drawing steps accept `tries: 1` only. Other steps can use `tries` when their own contract defines it.
