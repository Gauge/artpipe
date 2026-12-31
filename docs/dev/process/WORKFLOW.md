---
audience: dev
covers: [eval/artpipe/blocks/, tools/dev/nvme-sync, tools/dev/nvme-art]
verified: 389757eb7
---
# Build, validate, review and report
Read when: building or changing a feature, running validation or writing a task report.

## Building blocks

- Build one block at a time: implement, write a proving check, run over a corpus, and advance once edge cases, styles and variants are covered.
- A block counts as finished only after a reviewer has looked at its result on a subject it has never seen. <!-- policy -->
  Record limits and review coverage in the guide; name subject, reviewer and findings in the report.
- Follow [Adding a block](NEW-BLOCK.md) for block contracts and reliability rules unless measurement justifies a change.
- Default pass rules: AI blocks pass at least 70% on a single seed, 95% within 4 seeds, and no group below 75%. CPU blocks are exact, with every measured error within its stated limit. Checks catch at least 90% of planted defects and fail at most 10% of clean cases. <!-- policy -->
  `eval/artpipe/blocks/harness.py` reads these from each suite's `RULE`; exact suites fail on any flagged clean case.
- Test sets mix frozen generated and licensed collected images.
  Character tools get bug fixes only. <!-- policy -->
  Legacy CLI kinds stay thin aliases (`./art describe ALIAS` shows `alias_for`).
- Image generation from words has no default model (`tools/artpipe/choice.py`). `default_engine` (`tools/artpipe/model_profiles.py`) serves internal and edit/fill/repair kinds; promoted profiles add `TUNED_OVERLAY_FIELDS`. Change defaults only on measured wins; `eval/artpipe/blocks/edit/report.py --compose` excludes `NON_COMMERCIAL` engines.
- When replacing code, migrate callers and prove identical output or a measured gain first.

## Variables, bench and speed

List every variable affecting the block (inputs, options, engines, sizes, alpha, colour spaces, edge cases) in a coverage table. Case sets, `local_only`, the shipset (frozen known-answer set), `PARALLEL`, `retry`, `role`, `skip`, caching and `--fresh` live in [BENCH.md](BENCH.md).

- Unit tests stay tiny; the suite stays at or under 5 minutes. <!-- policy -->
  Block benches run separately.
- Hold the GPU lock for at most about 10 minutes at a time and do CPU work while you wait (`./art doctor` warns past 10 minutes). Share one GPU: queue at `--priority 1`. <!-- policy -->

## Checks and review

- Every check measures the final output (rendered pixels, skinned vertices, written files), not the option you set. Show each check failing on a known-bad case before you trust its pass. Never loosen a check or reuse images to pass a result. <!-- policy -->
- Automated runs rely on measured checks rather than manual image inspection. <!-- policy -->
  Use the reviewer model when no known answer exists ([vision review](../map/vision-review.md)).
- The reviewer policy, word for word from [DECISIONS.md](../../artpipe/DECISIONS.md): "Measure first; rank gate passes by their measured checks and review the best until the first accept (at most 3 per slot); never review a gate fail or repeat an identical request (the review log answers it)." <!-- policy -->
  `reviewrank` implements this up to `max_reviews`.
- Keep outputs separable (mesh parts, material IDs, layers, masks, clips) in standard formats (glTF/GLB, VRM 1.0, PNG, EXR, KTX2) with neutral defaults and no engine projects or in-engine tests.
- Original subjects only: no existing characters, franchises or named artists' styles. Flag non-commercial or research-only licences and ask before adopting them. <!-- policy -->
- Back quality claims with numbers on a fixed, varied test set against the current default.

## Reporting

Write reports to `output/blocks/<block>/REPORT.md` (other work: `output/<task>/REPORT.md`) with variable coverage, per-group pass rates, worst cases, runtime, decision, option list, commits, validation paths, deferred items and blocking gaps. For edit benches, `eval/artpipe/blocks/edit/report.py` (`--aligned` adds advisory aligned-review readings) formats tables.
