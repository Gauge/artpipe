# voicefx

Filter and layer a voice without moving its dialogue or mouth cues.

Read when: applying zero-phase filtering, saturation, ring modulation or delayed dry layers to a 16-bit PCM voice take while keeping dialogue and mouth timing locked.

## Usage

Run `./art run workflows/artpipe/voicefx.json` for a radio-band example, or plan with optional `mouth` (`lipsync`) and `cues` (`voice`) inputs to carry timing tracks unchanged:

```sh
./art plan '{"goal":"voicefx","input":"$take","highpass_hz":320,"lowpass_hz":3200,"drive":3,"seed":17}' --inputs '{"take":"output/voice/voice.wav"}' --save radio-voice
```

Zero-phase `highpass_hz` and `lowpass_hz` (`lowpass_hz > highpass_hz` when nonzero) run before `drive` saturation and `ring_hz` modulation (try `ring_hz: 65`, `wet: 0.6` for creature speech; `ring_hz` must stay below Nyquist), then blend with dry and optional `layers` (`gain`, `delay_ms`, `ring_hz`). Sample clock and length stay unchanged, `dry.wav` is byte-identical, delays stop at the end, and output attenuates only to prevent clipping.

## Review

Compare dry and processed words against closures. Check intelligibility, sibilance and tail cuts.

Run `./art describe voicefx --full` for fields, defaults, outputs and requirements.
