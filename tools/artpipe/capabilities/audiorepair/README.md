# audiorepair

Repair clipped peaks, clicks, mains hum and broadband hiss at full 48 kHz bandwidth.

Read when: cleaning clipped peaks, clicks, mains hum, subsonic rumble and broadband hiss on a 16- or 24-bit PCM WAV at full source bandwidth (including 48 kHz).

## Usage and processing order

Runs on the processor (`ffmpeg` + NumPy/SciPy), preserving sample rate, channels and frame count:

```sh
./art plan '{"goal":"audiorepair","input":"$take","declip":true,"declick":true,"denoise_db":14,"hum_hz":60,"seed":17}' --inputs '{"take":"input/take.wav"}' --save repair-wav
```

Processing removes DC offset, then applies float32 `declip`, `declick`, noise reduction (`engine: "afftdn"` default for any sound, or `"deepfilternet3"` 48 kHz speech-only model capped by `denoise_db`), zero-phase `hum_hz` notching and `highpass_hz`, before attenuating peaks to `peak_dbfs` (−1.5 dBFS default; set `normalize: true` to lift quiet takes).

## Limits

When `hum_hz` is set, the fundamental is always notched while higher `hum_harmonics` skip strong program tones (>6 dB above fundamental and above −50 dBFS; listed in `hum_notches_skipped` in `audiorepair.json`). Heavy background music or crowd noise needs `isolate`; `denoise_db > 24` can add warble on quiet tails.

## Review

Compare input and repaired.wav on headphones for vanished clicks/hum/hiss, natural sibilance above 8 kHz, and restored peak transients without pumping.

Run `./art describe audiorepair --full` for fields, defaults, outputs and requirements.
