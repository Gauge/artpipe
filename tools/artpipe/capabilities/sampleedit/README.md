# sampleedit

Split takes at onsets, trim noise, preserve attacks and tails, and export one-shots and ambience beds.

Splits 16-bit PCM WAV takes at detected onsets with hysteresis noise trimming and configurable attack/tail padding. Use mode oneshot, ambience, or both; outputs land under exports/ (oneshots/, beds/, or layers/ with ffmpeg when layers is set) with timing and wavcheck metrics in sampleedit.json.

## Example brief

```json
{"goal": "sampleedit", "input": "$audio", "mode": "both"}
```

Bind each `$name` slot with `./art plan BRIEF --inputs '{"name":"relative/path"}'`, using the slot name without `$` and a path relative to the checkout.

## Options

See `./art describe sampleedit --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `components` | list of `audio` | Optional | Additional one-shots to align to input, in layer order. Requires layers and mode=oneshot. |
| `input` | `audio` | Required | 16-bit PCM WAV take to split or trim. |
| `layers` | `list` | `null` | Settings per input then component (requires mode=oneshot, ffmpeg and at least one component). Optional attack_sample (int 0..2^32), offset_ms (-10000..10000), gain_db (-120..24), pitch_cents (-2400..2400), fade_in_ms/fade_out_ms (0..10000). |
| `mode` | `str` · `"oneshot"`, `"ambience"`, `"both"` | `"oneshot"` | Export split one-shots, a trimmed loopable ambience bed, or both. |
| `names` | `list` | `null` | Optional nonempty list of unique clip stems ([A-Za-z0-9][A-Za-z0-9_-]{0,62}) for exported one-shots; extra splits get numbered names. |
| `prefix` | `str` | `"clip"` | Base filename stem when names are omitted or shorter than split count. |
| `noise_floor_db` | `num` · -90 to -6 | `null` | Explicit activity threshold in dBFS; null estimates from quietest frames. |
| `threshold_margin_db` | `num` · 1 to 48 | `12.0` | dB above estimated noise floor to trigger an onset when noise_floor_db is null. |
| `onset_flux_ratio` | `num` · 1.1 to 20 | `2.5` | Energy jump ratio for splitting adjacent onsets inside continuous tails. |
| `min_gap_ms` | `num` · 5 to 5000 | `80.0` | Minimum quiet gap in milliseconds before closing a one-shot. |
| `min_clip_ms` | `num` · 10 to 60000 | `40.0` | Minimum exported one-shot duration in milliseconds. |
| `max_clips` | `int` · 1 to 128 | `32` | Maximum one-shots exported from one take. |
| `attack_pad_ms` | `num` · 0 to 250 | `10.0` | Pre-onset pad in milliseconds to preserve transient attacks. |
| `tail_pad_ms` | `num` · 0 to 2000 | `120.0` | Post-decay pad in milliseconds to preserve natural tails. |
| `fade_in_ms` | `num` · 0 to 200 | `2.0` | Click-free fade-in at clip start. |
| `fade_out_ms` | `num` · 0 to 1000 | `15.0` | Click-free fade-out at clip end. |
| `bed_name` | `str` | `"ambience"` | Filename stem for exported ambience bed. |
| `bed_seconds` | `num` · 0.2 to 180 | `null` | Target ambience bed duration in seconds; null keeps trimmed full length. |
| `bed_crossfade_ms` | `num` · 0 to 5000 | `250.0` | Equal-power tail-fold crossfade for seamless ambience loops. |
| `normalize` | `bool` | `false` | Normalize exported clips to peak_dbfs; false preserves source dynamics. |
| `peak_dbfs` | `num` · -24 to -0.5 | `-3.0` | Peak ceiling in dBFS when normalize is true. |
| `min_clips` | `int` · 1 to 128 | `null` | Optional acceptance check: minimum exported one-shot count (oneshot or both mode only). |
| `max_clipped` | `int` · 0 to 100000 | `null` | Optional acceptance check: maximum total clipped PCM samples. |

## Outputs

Primary file `sampleedit.json` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `sampleedit.json` | `sampleedit` | Yes |
| `exports` | `directory` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `exported_nonempty` | Structural |
| `clip_count` | >= `min_clips` |
| `total_clipped_samples` | <= `max_clipped` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 256 | 16 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Audition split attacks, tail cutoffs, noise trim and ambience loop seam at playback speed.

Use `./art describe sampleedit --full` for integrity overrides.
