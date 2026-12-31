---
audience: dev
covers: [tools/artpipe/acestep.py, tools/artpipe/ace_edit.py, tools/artpipe/audioloop.py, tools/artpipe/audiopack.py, tools/artpipe/audioqa.py, tools/artpipe/audio_timing.py, tools/artpipe/music_grid.py, tools/artpipe/sfxvar.py, tools/artpipe/sound.py, tools/artpipe/spatial_audio.py, tools/artpipe/speech_fit.py, tools/artpipe/qvoice.py, tools/artpipe/uisound.py, tools/artpipe/sample_audio.py, tools/artpipe/wavcheck.py, tools/artpipe/subtitles.py, tools/artpipe/timed_text.py, tools/artpipe/health_media.py, tools/artpipe/music_ending.py, tools/artpipe/music_tempo.py, tools/artpipe/song_words.py]
verified: 5cb620e86
---
# Audio, speech and subtitles
Read when: changing sound, speech, subtitles or audio QA.

- `sound.py` handles built-in audio steps. `acestep.py` and `ace_edit.py` build music generation and edit requests. Capability manifests describe backend, inputs and delivered files for individual tools.
- `audioloop.py` finds loop boundaries and applies crossfades. `audio_timing.py` and `music_grid.py` handle timing. `audiopack.py` packages audio. `audioqa.py` and `wavcheck.py` measure written files.
- `qvoice.py` handles Qwen speech. `speech_fit.py`, `subtitles.py` and `timed_text.py` handle timing and text delivery.
- For speech memory declarations (`voice`, `dialoguebank`, `cast`, `isolate`, `transcriptalign`), compare engines on the same backend and input shape, sum resident memory across the process tree, specify worker versus whole-device VRAM, record clip length, channel count, engine and whether weight loading is included, and leave headroom for decoding, resampling, transcription and phonemization (see [Runs](runs.md) for general memory declarations).
