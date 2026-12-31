---
audience: caller
covers: [tools/artpipe/audiopack.py]
verified: 4f35f1ff4
---
# audiopack: loudness and file formats
Read when: mastering a WAV and exporting it as Ogg, Opus, FLAC, AAC or MP3

- Run `./art make audiopack '{"input":"input/clip.wav","target_lufs":-20,"true_peak_dbtp":-2,"sample_rate":44100,"bits":24,"formats":["wav","ogg"]}'` or add `"audiopack":{}` to a `score`, `foley`, `ambienceloop`, `audioloop` or `dialogue` brief.
- For mastering, inputs and goals default to −18 LUFS, a −1.5 dBTP ceiling, 48000 Hz, 16-bit PCM and WAV, Vorbis and Opus. Without `reference`, FFmpeg uses two-pass `loudnorm`; in that path, gain correction uses a latency-compensated limiter when necessary and measures again after encoding. The peak ceiling takes priority if the target cannot be reached.
- Optional `class` selects a loudness preset only when explicitly supplied (`music` −16, `sfx` −18, `dialogue` −19 LUFS). An explicit `target_lufs` takes precedence.
- For mastering, choose a nonempty subset of `wav`, `ogg` (Vorbis), `opus`, `flac`, `aac` (M4A) and `mp3` supported by the installed FFmpeg encoders and their sample rates. The master and non-Opus exports use `sample_rate` (8000–192000 Hz). Opus uses a 48 kHz playback clock. Set `bits` to 16, 24 or `"float32"` for the WAV master; include `wav` in `formats` to use `@id/master.wav` downstream.
- Set `loop_samples` to `[start,end]` in source frames (end exclusive), omit to inherit WAV `smpl`, then sibling `audio.json`, then a matching looping `score.json` (full input), or use `null` to disable. WAV stores an inclusive end. Vorbis and Opus carry `LOOPSTART` and `LOOPLENGTH` at their output rates.
- `time_reference` requires WAV output and an integer `0 <= time_reference < 2**63`; it writes a nonnegative BWF sample origin in the output WAV clock. Without an override a source BWF origin is rescaled. Compressed exports carry loop tags where supported. FLAC stores integer audio even with a float master.
- Compare `master.timing` and each encoded file’s `timing` for decoded frames, frame delta, decoder skip and discard instructions, actual marker values and BWF origin. Playback software may ignore tags. Use [Audio QA](audioqa.md) for independent readback.
- Review `audiopack.json` for master `qa`, decoded codec levels and warnings. For mastering without `reference`, effects under 400 ms use temporary silence padding for mastering and retain their original duration.

## Labelled channels

Use `{"goal":"audiopack","input":"input/bed.wav","channel_map":["FR","FL","FC","LFE","BL","BR"]}` to describe the channels **in input order**. Choose 2–8 unique speaker labels from FL, FR, FC, LFE, BL, BR, SL, SR; the list length must match the input channel count. The interleaved WAV master uses [speaker mask order](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/ksmedia/ns-ksmedia-waveformatextensible).
For first-order ambisonics use all four component names, e.g. `"channel_map":["W","Y","Z","X"]` on `@field/spatial.wav`. Supply SN3D components. The output uses ACN order, a zero speaker mask and a descriptive WAV title. Labels declare the input convention. Audiopack cannot infer an external recording's orientation or normalization from the waveform.
Channel mapping preserves PCM16 or PCM24 samples, rate, loop and BWF timing. It exports WAV only; if `formats` is supplied, it must be `["wav"]`. Leave mastering, rate and depth options unset, and do not set `reference` or `class`. Compare `audiopack.json` with the supplied channels and audition `downmix.wav` for cancellation. Stereo omits LFE and the vertical ambisonic component. Keep the JSON and configure your decoder explicitly.
To assemble mono stems or encode source directions, use [spatialsound](../../../tools/artpipe/capabilities/spatialsound/README.md).
