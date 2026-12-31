---
audience: dev
covers: [tools/dev/docs_tool.py, eval/artpipe/test_docs_tool.py]
verified: 33f852f9c
---
# Documentation rules
Read when: you write, move, review or maintain any doc under `docs/`.

Two trees, no mixing. `docs/dev/` is for developers who change the code. `docs/artpipe/` is for production caller AIs that use `./art`. Success measure: a fresh small local model, given only its task and `docs/dev/README.md`, does real development work correctly.

## Principles
1. **Read path first.** Each tree has one entry file (`README.md`, at most 800 words). Every other doc is reached by a link with a read-when line; the lint checks that a link target exists, and whether a doc is linked is a review item.
2. **Accurate or absent.** Every statement is true for the current code. Evidence lives outside the repo, not in the doc. Mark an unconfirmed statement `<!-- unverified -->`. A wrong doc is worse than none.
3. **Current behaviour only.** No history, dated logs, narratives or agent chatter. Keep a decision's one-line reason only if it prevents repeating a mistake. <!-- policy -->
   Write what is true now and what the reader must do. Leave out contrasts with old behaviour, change history, version notes and the task that prompted the edit; a reader who never saw that task gets nothing from them. Renames and removals belong in git. The lint warns on phrases such as "no longer", "now", "previously" and "used to". <!-- history-ok -->
4. **One topic, one place.** Link instead of repeating. Where the CLI describes itself (`./art describe`, `route`, `config`, `--help`), point to the command.
5. **Size caps.** Other docs at most 1500 words. Split by topic when over. HTML comments and the front matter do not count.
6. **Machine-checkable.** `tools/dev/art-dev docs` checks every markdown file in both trees except the licence ledger and the reserved archive path.

## Front matter
Every doc starts with:
```
---
audience: dev | caller
covers: [tools/artpipe/vectorise.py, eval/artpipe/blocks/vectorise/]
verified: 33f852f9c
---
# Title
Read when: <one line>
```
`covers` lists globs or folders of the code the doc describes. `verified` is the commit the content was last checked against, or `unverified`. `audience` must match the tree. The lint also wants a `# Title` line and a line starting `Read when:` in the body.

## Trees
- `docs/dev/`: README.md (entry), STATE.md (current state only), `map/<subsystem>.md` (code maps; their `covers` together must reach every module in `tools/artpipe` and `tools/dev`, and `--coverage` lists what they miss), `blocks/<block>.md`, `process/` (TESTING, BENCH, MERGE, WORKFLOW, DOCS), `design/` (active designs, each with a status line), `research/` (measurements the code or a guide still cites).
- `docs/artpipe/`: README.md (entry), SETUP, RUNS, MODELS, BLOCKS, CHECKS, `workflows/<family>.md`, DECISIONS, LICENSES (ledger, excluded from lint).
- Nothing in `docs/artpipe/` names owner machines, paths, hostnames, IP addresses, GPU products or named characters. <!-- policy -->
  The privacy lint checks owner paths, IP addresses, hostnames and GPU products; `127.0.0.1` is not flagged, and named characters are a review item.

## Commands
- `tools/dev/art-dev docs --lint` reports, per doc: front matter, size caps, links and the headings they name, links into the archive or from a caller page to LICENSES.md, privacy patterns (caller docs only), evidence-style table rows, bare test commands in code, repo paths (`tools/`, `eval/`, `docs/`, `workflows/`) in code and `covers` that do not exist, `./art` or `art.py` commands and long flags the parser does not accept, and hard-rule sentences. `./art check` runs it. A test in `eval/artpipe/test_docs_tool.py` lints this repository and requires it to finish in under two seconds.
  - An evidence-style row is a line starting `|` that carries a date or a hash. The row check is skipped in `design/` and `research/`.
  - A bare test command is a python or python3 interpreter, with or without a version number, running unittest or pytest, or pytest on its own, written in a fenced block or an inline code span. The same words in prose are not flagged. Use the `"$PY"` form from the [developer guide](../README.md#environment).
  - A placeholder segment (`<kind>`, `NAME`), `**` or a git-ignored path stops the path check, and a path written relative to another folder is not matched.
  - For a CLI call, a placeholder or an upper-case first word is skipped. Each `./art` in the code is checked on its own, reading its words up to the next shell separator such as `&&`, `|` or `;`. The command tree comes from the parser `tools/artpipe/main.py` builds; the check is skipped when that file is absent, and the lint stops with an error when the parser cannot be read.
- History phrases (`no longer`, `not frozen`, `now`, `previously`, `used to`, `formerly`, `as of`, `was replaced`, `new:` and similar) in the prose of `AGENTS.md` and both trees are returned as `warnings` and never fail the lint. Code blocks, code spans and front matter are skipped; `<!-- history-ok -->` on a line silences it. `tools/dev/art-dev docs --history-report PATH` writes the hits grouped by page to PATH, read relative to the directory you run it from; without PATH (or with `-`) the markdown comes back in the JSON as `history_report.markdown`. A PATH that already exists and Git tracks, or that is under `docs/` or is `AGENTS.md`, is refused and nothing is written. <!-- history-ok -->
- Hard-rule sentences. A page that restates a hard rule (commit and push, clearing another job, accepted takes) must carry that rule's sentence word for word, and the pages listed in `REQUIRED_SENTENCES` in `tools/dev/docs_tool.py` must keep their own sentences (all three rules on the dev README, this page's privacy rule). Both sides of that comparison are whitespace-collapsed, so a line break inside a sentence does not stop a match. A `HARD_RULES` sentence that is no longer in `AGENTS.md` is reported against `tools/dev/docs_tool.py`, so rewording a rule fails lint until the list matches `AGENTS.md` again. <!-- history-ok -->
- Protected policy lines. A line of `AGENTS.md` or of either doc tree that ends with `<!-- policy -->` quotes an owner rule word for word, and the lint reports `policy_changed` when a line the merge-base with main carried is missing or differs in the page, naming the line it carried and the closest line the page has. Moving such a line inside its page is fine, and a commit whose message carries `policy-change: owner-approved` allows the change on the pages that commit touches. Without Git, when the root is not the top of a Git checkout, or without `main`, the check skips, and the lint JSON names the reason in `policy.skipped`; a branch off a `main` with no marked line has nothing to protect.
- Docs without front matter are counted as `unmigrated` and named in `unmigrated_files`, not failed, but the test-command, path, flag and hard-rule checks still apply to them; the front matter, cap, link, privacy and evidence-row checks do not.
- `tools/dev/art-dev docs --coverage`: modules under `tools/artpipe/` and `tools/dev/` (tests and `__pycache__` left out) that no `docs/dev/map/` doc's `covers` reaches, and `./art` subcommands, route goals and the kinds `./art route` lists that no caller doc mentions. When `./art` cannot answer, the names come from the `add_parser` calls in `tools/artpipe/main.py`.
- `tools/dev/art-dev docs --stale`: docs whose `covers` changed since `verified`, largest change first, each row naming the changed files. This is the maintenance queue. Docs whose `verified` is not a commit in this checkout are listed separately.

## Maintenance loop
1. Write: inventory the code, then write from code first, old docs second. A separate reader re-checks every claim against the code, then sets `verified` to the checked commit.
2. Remove an obsolete page once current guidance has a home. Update its links. Git retains the old text.
3. After each merge, run `--stale` and `--coverage`. Recheck the affected pages.
4. Ramp-up test: give a fresh small model a small real task and only the README. Record where the docs failed it, fix them, repeat.
