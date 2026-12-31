---
audience: caller
covers: [tools/artpipe/uisound.py]
verified: 4f35f1ff4
---
# uisound: interface sounds
Read when: making clicks and chimes for a game interface

Fields and defaults: `./art describe uisound`.

- **`uisound`**: synthesizes musically locked UI cues (`hover`, `click`, `confirm`, `cancel`, `error`, `toggle`, `notification`, and more) in pure NumPy using `hybrid`, `modal`, `fm`, `subtractive`, or `sfxr` styles locked to `key` and `scale`, with peak ceiling `<= -1 dBFS` and zero DC offset.

```sh
./art make uisound '{"style":"hybrid","key":"C5","scale":"major","seed":42}'
```
