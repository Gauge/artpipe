---
audience: dev
covers: [tools/artpipe/acestep.py, tools/artpipe/ace_edit.py, tools/artpipe/audioloop.py, tools/artpipe/audiopack.py, tools/artpipe/audioqa.py, tools/artpipe/audio_timing.py, tools/artpipe/music_grid.py, tools/artpipe/sfxvar.py, tools/artpipe/sound.py, tools/artpipe/spatial_audio.py, tools/artpipe/speech_fit.py, tools/artpipe/qvoice.py, tools/artpipe/uisound.py, tools/artpipe/sample_audio.py, tools/artpipe/wavcheck.py, tools/artpipe/subtitles.py, tools/artpipe/timed_text.py, tools/artpipe/health_media.py, tools/artpipe/music_ending.py, tools/artpipe/music_tempo.py, tools/artpipe/song_words.py]
verified: 4f35f1ff4
---
# Audio, speech and subtitles
Read when: changing sound, speech, subtitles or audio QA.

- `sound.py` handles built-in audio steps. `acestep.py` and `ace_edit.py` build music generation and edit requests. Capability manifests describe backend, inputs and delivered files for individual tools.
- `audioloop.py` finds loop boundaries and applies crossfades. `audio_timing.py` and `music_grid.py` handle timing. `audiopack.py` packages audio. `audioqa.py` and `wavcheck.py` measure written files.
- `qvoice.py` handles Qwen speech. `speech_fit.py`, `subtitles.py` and `timed_text.py` handle timing and text delivery.
