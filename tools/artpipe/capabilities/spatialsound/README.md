# spatialsound

Render room responses, labelled speaker channels or first-order ambisonics.

Set room_size and optionally listener_pos and source_pos in metres inside the room. The axes are right, forward and up. Supply ir to use a recorded response. With no input take, spatial.wav auditions the response with a short impulse. Adjust wet mix and predelay_ms on a supplied take.

For spatial delivery, replace room inputs with aligned mono `stems` (PCM16 or PCM24). Their rate and frame count are retained. Set exactly one of the following options.

- `"channel_map":["FR","FL","FC"]` maps three stems to labelled speakers. The WAV interleaves them in speaker-mask order.
- `"directions":[[0,0],[90,20],[-90,0]]` assigns three directions. Supply world azimuth (clockwise from forward) and elevation (up), both degrees. Subtract `listener_yaw` to face a new direction. The four-channel WAV uses ACN order W Y Z X and SN3D normalization. Local X is forward, Y left, Z up.

A single attenuation enforces `peak_dbfs`. Check `spatial.json` for coefficients, channel labels, peaks and gain. Use `spatial.wav` for delivery and `downmix.wav` for audition in place of `ir.wav`. Stereo uses a horizontal cardioid pair for ambisonics. It cannot distinguish elevation. The speaker preview omits LFE. The mono ratio checks the stereo preview. Keep the JSON with the WAV and set the receiving decoder explicitly.

## Example brief

```json
{"goal": "spatialsound", "room_size": [6.0, 5.0, 3.0], "rt60": 0.6}
```

## Options

See `./art describe spatialsound --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `audio` | Optional | Dry 16-bit PCM WAV take or @step. Omit to render a room impulse audition preview. |
| `ir` | `audio` | Optional | Optional supplied mono or stereo room impulse response WAV. |
| `stems` | list of `audio` | Optional | Aligned mono WAVs. Supply with exactly one of channel_map or directions and no non-default room settings. |
| `room_size` | `list` | `[6.0, 5.0, 3.0]` | Generated shoebox room [width_x, depth_y, height_z] in 0.5..200 metres (+X right, +Y forward, +Z up). |
| `rt60` | `num` · 0.05 to 8.0 | `0.6` | Target reverberation decay time T60 in seconds for generated room responses. |
| `damping` | `num` · 0.0 to 0.95 | `0.4` | High-frequency damping factor for generated room tails. |
| `max_order` | `int` · 0 to 6 | `3` | Image-source early reflection order. |
| `source_pos` | `list` | `null` | Optional explicit source [x, y, z] in metres strictly inside (0, room_size). |
| `listener_pos` | `list` | `null` | Optional listener [x, y, z] in metres strictly inside (0, room_size). Defaults to room center at ear height. |
| `listener_yaw` | `num` · -360.0 to 360.0 | `0.0` | Listener facing yaw in degrees (0=+Y, +90=+X). |
| `wet` | `num` · 0.0 to 1.0 | `0.35` | Wet room-reverb mix fraction. |
| `predelay_ms` | `num` · 0.0 to 200.0 | `0.0` | Extra reverb pre-delay in milliseconds. |
| `peak_dbfs` | `num` · -24.0 to -0.5 | `-3.0` | Output normalization peak ceiling in dBFS. |
| `min_mono_ratio` | `num` · 0.0 to 1.0 | `null` | Fail if mono-to-stereo downmix energy ratio falls below this threshold. |
| `max_tail_db` | `num` · -120.0 to 0.0 | `null` | Fail if RMS of the final 50 ms exceeds this dBFS. |
| `channel_map` | `list` | `null` | 2..8 unique discrete labels (one per stem, in input order) from FL FR FC LFE BL BR SL SR. Requires stems and listener_yaw=0. |
| `directions` | `list` | `null` | One [azimuth (-360..360), elevation (-90..90)] in degrees per mono stem (requires stems). Azimuth increases to the right, elevation up. |

## Outputs

Primary file `spatial.wav` via `python`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `spatial.wav` | `audio` | Yes |
| `spatial.json` | `spatial_audio` | Yes |

## Checks

| Check | Requirement |
| --- | --- |
| `stereo_output` | Structural |
| `mono_ratio` | >= `min_mono_ratio` |
| `tail_dbfs` | <= `max_tail_db` |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy` |
| Commands | `ffmpeg` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 512 | 4 | 1 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check the room tail or verify stem positions in the labelled master. Audition the stereo and mono fold.

Use `./art describe spatialsound --full` for integrity overrides.

## Known issues

- Opposite-polarity side channels can lose level when folded to mono; check mono compatibility before delivery.
