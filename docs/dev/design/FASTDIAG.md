---
audience: dev
covers: [tools/artpipe/fastdiag*.py, tools/artpipe/inspect_checks.py, eval/artpipe/fastdiag/, eval/artpipe/test_fastdiag.py]
verified: 33f852f9c
---
# Fast diagnostics
Read when: changing image diagnostics or reviewing their reported measurements.

Status: implemented for image inspection.

The `./art inspect` diagnostic path passes the image, requested groups and available settings to `fastdiag.py`. Use `./art inspect --help` for options. `GROUPS` names the measurement groups. Group-specific code lives in `fastdiag_*.py`.

Measurements can describe image statistics, edge and alpha structure, tile seams, text and layout. Some groups depend on local models or other information. Preserve the reason for missing evidence. A measured anomaly is a clue for review rather than a diagnosis of the artwork's intent.

The diagnostic report distinguishes measured values and comparisons with ranges. Keep units and sample provenance when changing a range. Assess changes on fixed clean cases and planted defects in `eval/artpipe/fastdiag/`, and keep optional model-backed inspection separate from the basic diagnostic path.
