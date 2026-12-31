# videoexport

Encode video or PNG sequences with optional WAV soundtrack and subtitles to MP4/WebM and verify A/V sync.

Read when: packaging a `frames.json` sequence, PNG folder or MP4/WebM clip with optional WAV audio and VTT/SRT subtitles into deliverable `video.mp4` (and optional `video.webm`) with audio-video sync verification (requires `ffmpeg` and `ffprobe`).

## Usage and alignment

Supply `input` plus optional `audio` (WAV) and `subtitles` (WebVTT or SubRip; TTML is rejected). Set `webm: true` to also emit VP9 + Opus `video.webm`:

```sh
./art plan '{"goal":"videoexport","input":"$frames","audio":"$mix","align":"pad_audio","webm":true,"seed":17}' --inputs '{"frames":"output/clip/frames.json","mix":"output/mix/mix.wav"}' --save deliver-video
```

- `align` reconciles mismatched picture and audio lengths: `pad_audio` (default, pads or trims audio to video), `trim` (cuts to shorter stream), `hold_frame` (holds final frame until audio ends), or `loop_audio` (tiles audio with a 10 ms seam fade).
- `audio_offset_ms` shifts audio relative to frame 0; `target_lufs` applies EBU R128 loudness normalization; `max_av_drift_ms` gates decoded duration drift.

## Verification and limits

`videoexport.json` records `ffprobe` codecs, dimensions, frame rate, loudness and drift (`av_drift_ms`). Even dimensions are required for YUV420p; transparent PNGs composite over solid black, and AAC/Opus packet framing can add ~25–45 ms container tail rounding.

## Review

Watch and listen to video.mp4 (and video.webm) from start to end; confirm audio hits, speech sync, loudness and subtitle timing.

Run `./art describe videoexport --full` for fields, defaults, outputs and requirements.
