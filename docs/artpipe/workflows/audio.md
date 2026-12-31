---
audience: caller
covers: [tools/artpipe/sound.py, tools/artpipe/acestep.py, tools/artpipe/wavcheck*.py, tools/artpipe/audioloop.py, tools/artpipe/audiopack.py, tools/artpipe/audioqa*.py, tools/artpipe/sfxvar.py, tools/artpipe/uisound.py, tools/artpipe/subtitles*.py]
verified: 4f35f1ff4
---
# Workflows: Audio
Read when: making music, effects, voice or subtitles

| You want | Steps |
|---|---|
| one sound effect | goal `foley` ([audio](../kinds/audio.md)); Apache-2.0 mono alternative: [sfx_moss](../../../tools/artpipe/capabilities/sfx_moss/README.md) |
| a background sound that loops | goal `ambienceloop`; pick the cleanest take: [soundpick](../../../tools/artpipe/capabilities/soundpick/README.md); CPU wind or room tone: [airnoise](../../../tools/artpipe/capabilities/airnoise/README.md); layered beds and scattered one-shots: [ambience](../../../tools/artpipe/capabilities/ambience/README.md) |
| a loop cut from an existing WAV | [audioloop](../kinds/audioloop.md) |
| split, trimmed or layered one-shots | [sampleedit](../../../tools/artpipe/capabilities/sampleedit/README.md), variations with [sfxvar](../kinds/sfxvar.md) |
| music from words | [music](../kinds/music.md) (one-shot, lyrics or instrumental) or goal `score` with `bpm` and `bars` (bar-grid loop) |
| music from notes or MIDI | [symbolic](../../../tools/artpipe/capabilities/symbolic/README.md); switching layers: [adaptive](../../../tools/artpipe/capabilities/adaptive/README.md); transcribe a stem to MIDI: [audio2midi](../../../tools/artpipe/capabilities/audio2midi/README.md) |
| a spoken line with subtitles | goal `dialogue` ([voice](../../../tools/artpipe/capabilities/voice/README.md), [engines, timing and pronunciation](../kinds/speech.md), [subtitles](../kinds/subtitles.md)) |
| the same speaker again, or many lines | [cast](../../../tools/artpipe/capabilities/cast/README.md), [dialoguebank](../../../tools/artpipe/capabilities/dialoguebank/README.md) |
| word timing, lip shapes or a filtered voice | [transcriptalign](../../../tools/artpipe/capabilities/transcriptalign/README.md), [lipsync](../../../tools/artpipe/capabilities/lipsync/README.md), [voicefx](../../../tools/artpipe/capabilities/voicefx/README.md) |
| a word replaced in a recording | [voicefill](../../../tools/artpipe/capabilities/voicefill/README.md) |
| a recording without clicks, hum or hiss | [audiorepair](../../../tools/artpipe/capabilities/audiorepair/README.md); dull or 16 kHz sound: [audioupscale](../../../tools/artpipe/capabilities/audioupscale/README.md) |
| voice or instruments out of a mix | [isolate](../../../tools/artpipe/capabilities/isolate/README.md) |
| interface clicks and chimes | [uisound](../kinds/uisound.md) |
| speech, effects and music together, or placed in a room | [mixpreview](../../../tools/artpipe/capabilities/mixpreview/README.md), [spatialsound](../../../tools/artpipe/capabilities/spatialsound/README.md), contacts in a clip: [videofoley](../../../tools/artpipe/capabilities/videofoley/README.md) |
| loudness, file formats and checks | [audiopack](../kinds/audiopack.md) (or `"audiopack":{}` in a brief), [wavcheck](../kinds/wavcheck.md), [audioqa](../kinds/audioqa.md) |

Every step's fields, defaults and outputs come from `./art describe KIND` and `./art route KIND`; they are not repeated here.

## Rules that hold for all of them
- Only clone a voice whose owner agreed.
- `voice` runs on the processor by default (`kokoro`). `audio` and `music` run on the graphics card through ComfyUI.
- `score`, `foley` and `ambienceloop` end with [wavcheck](../kinds/wavcheck.md), which stays in the run as a report. Listen as well: a check cannot hear whether a loop is musical.
