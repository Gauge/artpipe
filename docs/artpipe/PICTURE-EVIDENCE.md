---
audience: caller
covers: [tools/artpipe/flow.py, tools/artpipe/steer.py, workflows/artpipe/tuning/]
verified: 4f35f1ff4
---
# What the picture model evidence covers
Read when: comparing model choices for a picture from words

`./art route image` shows the evidence associated with each choice. Use it with the brief’s style and must-haves, the licence, and the machine fit shown in the route.

- `hard_construction` concerns exact counts, joins and overlaps in assembled objects. It does not predict the quality of portraits, hands, or a model’s style.
- `liked` describes settings found in liked public pictures. It gives values to try. A survey does not show that the same values will work on your prompt.
- `tested` shows settings from local runs. Compare the stated style, task and limits to your own.

Krea 2 and Klein followed detailed requests more often than the tested SDXL community checkpoints. The SDXL checkpoints can suit a particular look while dropping required props or counts. Lettering can be wrong even on a visually strong draft. Read the rendered words back or add typography separately.

Check terms before commercial use. Krea 2 permits commercial use below $1 million in total revenue in the last twelve months, including affiliates. Its terms require content filtering or human review. WildCardX is non-commercial. See [Models](MODELS.md) for how to read terms for weights and outputs.
