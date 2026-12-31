# spatialsound

Render room responses, labelled speaker channels or first-order ambisonics.

Read when: adding generated or supplied room reverberation to a dry 16-bit PCM WAV, or packing aligned mono stems into labelled speaker channels or first-order ambisonics (`spatial.wav`, `spatial.json`).

## Room reverb mode

Set `room_size` (`[width_x, depth_y, height_z]` in metres: `+X` right, `+Y` forward, `+Z` up), `rt60`, `damping`, `wet`, `predelay_ms`, optional `source_pos`/`listener_pos`/`listener_yaw`, or supply an impulse response in `ir` (omit `input` to audition a short impulse):

```sh
./art plan '{"goal":"spatialsound","input":"$dry","room_size":[6,5,3],"rt60":0.6,"wet":0.35,"seed":17}' --inputs '{"dry":"input/dry.wav"}' --save room-sfx
```

## Spatial delivery mode

Replace room inputs with aligned mono `stems` (16- or 24-bit PCM; no non-default room settings) and exactly one of:

- `channel_map`: 2–8 unique speaker labels (`FL`, `FR`, `FC`, `LFE`, `BL`, `BR`, `SL`, `SR`; requires `listener_yaw: 0`), written in speaker-mask order.
- `directions`: `[azimuth, elevation]` in degrees per stem (azimuth clockwise from forward, elevation up; `listener_yaw` rotates), written as 4-channel ACN (`W Y Z X`) SN3D ambisonics.

A single attenuation enforces `peak_dbfs` (−3.0 default); optional `min_mono_ratio` and `max_tail_db` gate quality. Audition `downmix.wav` (omits LFE and ambisonic height) and keep `spatial.json` for decoder setup.

## Review

Check the room tail or verify stem positions in the labelled master. Audition the stereo and mono fold.

Run `./art describe spatialsound --full` for fields, defaults, outputs and requirements.

## Known issues

- Opposite-polarity side channels can lose level when folded to mono; check mono compatibility before delivery.
