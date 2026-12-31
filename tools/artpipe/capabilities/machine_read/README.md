# machine_read

Measure machine parts and their visible joints in a front image, with editable readings and optional rule-built geometry.

Part detection and joint placement can fail. Check the proposed parts and connections against the source before you use it to assemble a model.

Use the front of a generic mechanism on a plain background or with transparency. Discovery accepts a separate `cutout`. Set `roles.vision` before planning discovery. It sends image crops to that endpoint. Follow [endpoint consent](../../../../docs/artpipe/SETUP.md#configure).

```sh
./art plan '{"goal":"machine_read","input":"input/front.png","layout":"discover"}' --save parts-list --brief
```

Compare `numbered.png` with the source and inspect the unassigned areas in `parts.json`. Coverage below 97% fails its check. Coverage alone cannot validate part boundaries, holes or joints. Read the intermediate evidence if parts disagree.

Use `layout: "inventory"` for circular gears and fasteners. Check the proposed pivots in `pivots.png`. Use `edits` with part IDs to correct this inventory, or supply measured masks. `width_mm` sets scale for its draft. Inspect centres, counted versus inferred positions and any assumed transfer parts.

For discovery at physical scale, supply `size_mm` as visible height. Review `reading.json` and `motion.faults` before handing it to [machine](../machine/README.md). `assemble: true` needs that scale and refuses unresolved motion or a failing camera fit. An optional `proxy` helps fit widths and is excluded from the assembly. Inspect `fitted.png` and `fits.json` against the front, especially hidden depths, repeated parts and inferred holes. Keep the sources and masks together.

## Review

Compare numbered.png or pivots.png beside the front. Check holes, missing or repeated parts, coverage, inferred drives and assumed layers before motion.

Run `./art describe machine_read --full` for fields, defaults, outputs and requirements.
