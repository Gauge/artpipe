# Acceptance tools

Use these tools to run end-to-end [user stories](stories/) or workflow trials (`chains_trial.py`) against a pinned Artpipe checkout. See the [developer acceptance guide](../../../docs/dev/ACCEPTANCE.md) for the setup and scoring process.

From the checkout root, run `python eval/artpipe/acceptance/chains_trial.py --help` for options. Supply a clean trial checkout, an output directory, the runtime home and an OpenAI-compatible router endpoint for the caller model.

Results and transcripts can contain private data and stay in the runtime home.

Use [measure.py](measure.py) to measure the output, and follow the [developer acceptance guide](../../../docs/dev/ACCEPTANCE.md#scoring-and-evidence). The reviewer checks pictures at full size. Run the offline acceptance tests as described in the [developer guide](../../../docs/dev/README.md#environment).
