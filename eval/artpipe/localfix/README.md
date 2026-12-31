# Local element fix benchmark

Measures fixes that change one element of an image and leave the rest untouched.

1. `plant.py CASES.json CASEDIR` writes `before.png`, `mask.png` and `truth.png` per planted case
   (`shorten`, `recolor`, `erase`, `strand`, `paste`, `double`). Real defects carry only
   `before.png` and `mask.png`.
2. `bench.py jobs CASES.json CASEDIR METHODS.json JOBDIR` writes one Artpipe job per method with
   one step per case. A method can add `references`, per-case `extra` keys (null removes a key) and
   a chained `blend` step that repairs the `seam` output of a `transform` step.
3. `./art run JOBDIR/METHOD.json` for each method.
4. `bench.py score CASES.json CASEDIR RUNS.json OUT.json` scores the written results.
   `bench.py controls` scores three known-bad outputs per case (unchanged, flat grey patch,
   global shift). Every check must fail on at least one of them.
5. `sheets.py CASES.json CASEDIR SCORES.json OUTDIR` writes crops and one `./art sheet` layout per
   method.

Measures (`metrics.py`), all on the final written image:

- `outside_changed`: pixels that differ from `before.png` where the case mask is black.
- `seam`: mean gradient on the mask boundary band minus the reference's (truth, else before).
- `error_removed`: share of the planted error removed inside the mask (1 is back to truth).
- Per-case checks: `length` (lowest row of a colour selection), `palette` (mean colour over fixed
  element masks against truth or another view), `presence` (colour pixel count), `count`
  (stray colour pixels), `lines` (step across a straight seam over nearby steps, 1 is clean),
  `pair` (colour histogram match with the paired element), else far-from-truth pixels.
- `view_match`: colour histogram intersection with the same element in another view.
- `seconds`: ComfyUI graph seconds; `vram_mib`: device peak while the graph ran (shared GPU).

Case files, references and results stay out of git when they show non-original subjects.
