---
audience: caller
covers: [tools/artpipe/sound.py, tools/artpipe/acestep.py, tools/artpipe/wavcheck*.py, tools/artpipe/audioloop.py, tools/artpipe/audiopack.py, tools/artpipe/audioqa*.py, tools/artpipe/sfxvar.py, tools/artpipe/uisound.py, tools/artpipe/subtitles*.py]
verified: 7752c897f
---
# Workflows: Audio
Read when: generating, editing, checking or mastering music, sound effects, voice or subtitles

Run `./art describe KIND` and `./art route KIND` for fields, defaults and outputs.

## Choose a workflow

- **Sound effects:** `foley` ([audio](../kinds/audio.md)), Apache-2.0 mono [sfx_moss](../../../tools/artpipe/capabilities/sfx_moss/README.md), interface cues [uisound](../kinds/uisound.md), splitting/layering [sampleedit](../../../tools/artpipe/capabilities/sampleedit/README.md) and variations [sfxvar](../kinds/sfxvar.md).
- **Loops and beds:** `ambienceloop`, [audioloop](../kinds/audioloop.md), [soundpick](../../../tools/artpipe/capabilities/soundpick/README.md), processor wind/room tone [airnoise](../../../tools/artpipe/capabilities/airnoise/README.md), layered [ambience](../../../tools/artpipe/capabilities/ambience/README.md).
- **Music:** [music](../kinds/music.md) or bar-grid `score` (`bpm`, `bars`); MIDI/notes [symbolic](../../../tools/artpipe/capabilities/symbolic/README.md), interactive layers [adaptive](../../../tools/artpipe/capabilities/adaptive/README.md), stem transcription [audio2midi](../../../tools/artpipe/capabilities/audio2midi/README.md).
- **Voice and speech:** `dialogue` ([voice](../../../tools/artpipe/capabilities/voice/README.md), [speech](../kinds/speech.md), [subtitles](../kinds/subtitles.md)), cast/banks [cast](../../../tools/artpipe/capabilities/cast/README.md), [dialoguebank](../../../tools/artpipe/capabilities/dialoguebank/README.md), alignment/lips/filters/inpainting [transcriptalign](../../../tools/artpipe/capabilities/transcriptalign/README.md), [lipsync](../../../tools/artpipe/capabilities/lipsync/README.md), [voicefx](../../../tools/artpipe/capabilities/voicefx/README.md), [voicefill](../../../tools/artpipe/capabilities/voicefill/README.md).
- **Repair, mix and delivery:** [audiorepair](../../../tools/artpipe/capabilities/audiorepair/README.md), [audioupscale](../../../tools/artpipe/capabilities/audioupscale/README.md), [isolate](../../../tools/artpipe/capabilities/isolate/README.md), [mixpreview](../../../tools/artpipe/capabilities/mixpreview/README.md), [spatialsound](../../../tools/artpipe/capabilities/spatialsound/README.md), [videofoley](../../../tools/artpipe/capabilities/videofoley/README.md), [audiopack](../kinds/audiopack.md) (or `"audiopack":{}` in a brief), [wavcheck](../kinds/wavcheck.md), [audioqa](../kinds/audioqa.md).

## Shared rules

- Only clone a voice whose owner agreed.
- `voice` runs on the processor by default (`kokoro`). `audio` and `music` run on the graphics card through ComfyUI.
- `score`, `foley` and `ambienceloop` finish with a [wavcheck](../kinds/wavcheck.md) report kept in the run. Audition every take by ear; numeric checks cannot judge musicality.
