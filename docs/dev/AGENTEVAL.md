---
audience: dev
covers: [eval/artpipe/agent_eval.py]
verified: 4f35f1ff4
---
# Artpipe agent benchmark
Read when: running or changing the agent benchmark.

Use `python eval/artpipe/agent_eval.py --help` from the checkout root for driver, task and output options. The runner prepares a checkout at a selected ref. It gives each agent a task, captures calls and validates the resulting manifest and outputs.

Use the mock driver to exercise runner plumbing. Live drivers require their own local CLI and credentials. When comparing runs, keep tasks and refs fixed and record the driver and model. Keep traces private.
