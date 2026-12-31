# Shippable known-answer set

These frozen cases give `./art tune` and the block benches shared inputs, answer keys and regime tags. They still require the tools and model files used by the selected test.

| Tier | What | Where | Why |
|---|---|---|---|
| Stored | Our generated source images (FLUX.2 klein 4B, Z-Image-Turbo, Apache-2.0; two Animagine XL 4.0, Open RAIL++-M) with pinned recipes, and their BiRefNet alpha | `store/` in Git | Renders are not bit-reproducible across GPUs, so the known answers must travel as files; WebP q85 (alpha lossless, few-colour images PNG) keeps them small |
| Fetched | Third-party CC0 / CC BY originals | `collected.json`: URL + SHA-256, fetched into `data/artpipe/shipset_fetch/` | Not ours: never committed; attribution travels in the manifest and `docs/artpipe/LICENSES.md` |
| Rebuilt | Procedural and CPU-derived sets (`synth`, `pixel`, `tiles`, `derived`, `lineart_keys`, `recolour_stress`, `corpus`, `cutout_edge`) | their builders, run against the shipset (frozen known-answer set) by `materialise` | Deterministic CPU code: shipping the code is smaller than shipping the files |

```sh
python eval/artpipe/shipset/shipset.py fetch [--dev]     # third-party originals by hash
python eval/artpipe/shipset/shipset.py materialise       # store + fetched -> data/artpipe/shipset/<set>/
tools/dev/art-dev bench recolour --ship                  # any block bench on the shippable set only
python eval/artpipe/shipset/shipset.py tune-cases        # reference cases in ./art tune's form
python eval/artpipe/shipset/shipset.py verify            # blob, pixel and manifest hashes
```

`manifest.json` is one `artpipe.block_cases/1` document: each case adds `set`, `rights` (class, basis, model
licence or attribution, conditions), `source` (recipe: engine, model files and hashes, seed, prompt, size, run
and step; or URL, hash, author, preparation), `known` (prompt, tag prompt, subject count, cutout alpha),
`regimes`, decoded-pixel `sha256` and `store` blobs. Rebuilding (`freeze`) needs the dev validation root and
the fill run: `inventory` classifies every dev case, `fill-job` and `fill-cutouts` make the gap-filling rows
from `fill_recipe.json`.

Rights are traced through provenance (`from`, `fg`, `bg`, `base`, `inputs`, `derived_from`): a derived or
composited case is dev-only when any input is, whatever its own licence line says. Trial characters, Civitai
images, non-commercial, share-alike and third-party copyrighted inputs never enter the set.
