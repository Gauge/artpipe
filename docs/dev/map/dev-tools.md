---
audience: dev
covers: [tools/dev/]
verified: 5cb620e86
---
# Developer tools
Read when: changing developer commands, validation, the corpus, review or staged tools.

- `tools/dev/art-dev` enters `dev_main.py`. Use `tools/dev/art-dev --help` to list commands. `testrun.py` selects and runs tests. `docs_tool.py` checks documentation. See [Testing](../process/TESTING.md) and [Documentation rules](../process/DOCS.md).
- `corpus.py` and `corpus_*.py` assemble validation inputs. `regress.py` handles pinned comparisons. `samples.py` and `samples_*.py` build the sample report. `gallery.py` and `review_server.py` handle the review interface.
- `nvme-art`, `nvme-stage` and `nvme-sync` are described in [Staged development](../NVME-DEV.md).

`docs/artpipe/DECISIONS.md` keeps them outside the shipped `./art`. <!-- policy -->

Keep review credentials out of the service log.
The startup banner names that file and never prints the key, because the service journal keeps it. <!-- policy -->
