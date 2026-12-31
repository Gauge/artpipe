---
audience: dev
covers: [tools/dev/docs_tool.py, tools/artpipe/doc_rules.py, eval/artpipe/test_docs_tool.py]
verified: 389757eb7
---
# Documentation rules
Read when: writing, moving, reviewing or maintaining docs under `docs/` or capability guides.

Two trees, no mixing: `docs/dev/` for developers changing code, `docs/artpipe/` for calling agents using `./art`.

## Principles

1. **Read path first:** One entry per tree (`README.md`, <= 800 words; other docs <= 1500 words, excluding front matter and HTML comments). Every page is linked with a `Read when:` line.
2. **Accurate or absent:** Verify every statement against current code or live CLI output; mark unconfirmed lines `<!-- unverified -->`.
3. **Current behaviour only.** No history, dated logs, narratives or agent chatter. Keep a decision's one-line reason only if it prevents repeating a mistake. <!-- policy -->
   Omit contrasts with old behaviour, versions and task narratives. Lint warns on history phrases (`no longer`, `now`, `previously`, `used to`); add `<!-- history-ok -->` only when quoting a phrase. <!-- history-ok -->
4. **One topic, one place:** Link to live CLI help (`./art describe`, `route`, `config`, `--help`) instead of copying it.

## Front matter and trees

Start every doc with front matter (`audience: dev|caller` matching its tree, `covers: [...]` globs/paths, `verified: <commit>|unverified`), followed by `# Title` and `Read when: <one line>`.

- `docs/dev/`: `README.md`, `STATE.md`, `map/<subsystem>.md` (together covering every module in `tools/artpipe/` and `tools/dev/`), `blocks/`, `process/`, `design/` (with status line), `research/`.
- `docs/artpipe/`: `README.md`, `SETUP`, `RUNS`, `MODELS`, `BLOCKS`, `CHECKS`, `workflows/`, `kinds/`, `DECISIONS`, `LICENSES` (excluded from lint).
- Nothing in `docs/artpipe/` names owner machines, paths, hostnames, IP addresses, GPU products or named characters. <!-- policy -->
  Privacy lint checks owner paths, IP addresses (except `127.0.0.1`), hostnames and GPU products; named characters are checked on review.

## Capability guides and commands

Keep complete capability rules in `manifest.json` `doc`, use `short_guide: true` + `guide_doc` for the compact README, and track `doc` rules in `doc-rules.json`. When a rule changes or moves, keep its original ID and set `moves[ID]` with repository-relative `at` (`path#heading` or `manifest.json#field.path`) and quoted `text`. Append new IDs with `tools/dev/art-dev docs KIND --record-rules` and render with `tools/dev/art-dev docs KIND --write`.

- `tools/dev/art-dev docs --lint` (run by `./art check`; must finish in under 2 s in `eval/artpipe/test_docs_tool.py`): validates front matter, caps, links and heading anchors, archive/licence link rules, caller privacy, evidence-style table rows (skipped in `design/` and `research/`), bare test commands in code (use `"$PY"` from [developer guide](../README.md#environment)), repo paths in code/`covers`, `./art` commands and long flags against `tools/artpipe/main.py`, `doc-rules.json`, hard-rule sentences (`HARD_RULES` / `REQUIRED_SENTENCES` in `tools/dev/docs_tool.py`), and `<!-- policy -->` lines against merge-base with `main` (changes require `policy-change: owner-approved` in the commit message). Reports history phrases (`--history-report [PATH]`) and `blind_references` as warnings.
- `tools/dev/art-dev docs --coverage`: lists `tools/artpipe/` and `tools/dev/` modules missed by `docs/dev/map/` `covers`, and `./art` subcommands, goals or route kinds unmentioned in caller docs.
- `tools/dev/art-dev docs --stale`: lists docs whose `covers` changed since `verified`.

## Maintenance loop

Write from code first, verify claims independently and update `verified`, remove obsolete pages once links move, run `--stale` and `--coverage` after merges, and validate ramp-up on a fresh model reading only the entry path.
