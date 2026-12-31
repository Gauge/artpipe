# pairedanim

Synchronize two actors or a prop and align their contact points.

Read when: synchronizing timing and contact-point alignment between two untrimmed, single-sheet straight-alpha sprite clips on CPU.

## Usage

Supply `a` and `b` (`atlas.json` or `animmeta.json` with untrimmed equal cells per actor) and ordered zero-based `contacts` (`{a, b, points}`, where each point is a socket name or normalized top-left `[x, y]`; repeat an index to hold one actor).

```sh
./art plan '{"goal":"pairedanim","a":"input/actor-a/atlas.json","b":"input/actor-b/atlas.json","contacts":[{"a":2,"b":1,"points":[["hand","grip"]]}]}' --save paired-grip
./art doctor --job paired-grip
```

Or run `./art run workflows/artpipe/pairedanim.json`. Intervals stretch to the longer actor duration, averaging simultaneous contact offsets and rounding integer-pixel root translations (`+Y` down). Writes `pair.json`, `a.png`, `b.png` and `preview.png` (`b` over `a`), with optional `max_gap_px` and `max_overlap_px` gates.

## Review

Inspect grip spacing at contacts and unintended overlap in preview.png.

Run `./art describe pairedanim --full` for fields, defaults, outputs and requirements.
