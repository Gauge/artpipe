---
audience: caller
covers: [tools/artpipe/audiopack.py]
verified: 7752c897f
---
# audiopack: loudness and file formats
Read when: mastering a WAV and exporting as Ogg, Opus, FLAC, AAC or MP3

Fields and defaults: `./art describe audiopack`. Add `"audiopack":{}` to a `score`, `foley`, `ambienceloop`, `audioloop` or `dialogue` brief, or run directly:

```sh
./art make audiopack '{"input":"input/clip.wav","target_lufs":-20,"true_peak_dbtp":-2,"sample_rate":44100,"bits":24,"formats":["wav","ogg"]}'
```

## Mastering and loop metadata

- Defaults: −18 LUFS, −1.5 dBTP ceiling (peak ceiling takes priority), 48,000 Hz, 16-bit PCM, formats `wav`, `ogg` (Vorbis) and `opus`. Optional `class` sets loudness presets (`music` −16, `sfx` −18, `dialogue` −19 LUFS; explicit `target_lufs` wins). Without `reference`, FFmpeg runs two-pass `loudnorm` with latency-compensated limiting; clips under 400 ms use temporary silence padding and keep original duration.
- Choose any nonempty subset of `wav`, `ogg`, `opus`, `flac`, `aac` (M4A) and `mp3` supported by installed FFmpeg encoders (`sample_rate` 8,000–192,000 Hz; Opus uses a 48 kHz clock; `bits` is 16, 24 or `"float32"`, while FLAC stores integer audio). Include `wav` in `formats` to reference `@id/master.wav`.
- `loop_samples` (`[start, end]` exclusive in source frames) defaults to WAV `smpl`, then sibling `audio.json`, then looping `score.json` (`null` disables). WAV stores inclusive end; Vorbis and Opus write `LOOPSTART`/`LOOPLENGTH` at output rate. `time_reference` (`0 <= n < 2^63`, WAV required) sets Broadcast Wave Format (BWF) sample origin; otherwise source BWF rescales.
- Inspect `audiopack.json` for `qa`, decoded levels, `warnings`, and `master.timing` vs encoded `timing` (skip/discard padding and markers). Use [audioqa](audioqa.md) for independent readback.

## Labelled channels

```json
{"goal":"audiopack","input":"input/bed.wav","channel_map":["FR","FL","FC","LFE","BL","BR"]}
```

`channel_map` names channels in input order: 2–8 unique speaker labels (`FL`, `FR`, `FC`, `LFE`, `BL`, `BR`, `SL`, `SR`, reordered to WAV [speaker mask order](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ksmedia/ns-ksmedia-waveformatextensible)), or all four first-order ambisonics SN3D channels (`W`, `Y`, `Z`, `X`, written in ACN order with zero speaker mask); labels declare input convention and `audiopack` cannot infer orientation or normalization from the waveform. Channel mapping preserves PCM16/PCM24 samples, rate, loop and BWF timing, exports WAV only (`formats` omitted or `["wav"]`), and forbids mastering, rate, depth, `reference` and `class`. Audition `downmix.wav` (omits LFE and vertical ambisonic component) and keep `audiopack.json`. For mono stems or source placement use [spatialsound](../../../tools/artpipe/capabilities/spatialsound/README.md).
