# textmotion

Make a body motion clip from a sentence and put it on a rigged humanoid GLB.

Describe one person and one or two actions. Use several clips for longer motion. Install with `./art install textmotion`. Check terms with `./art licenses` and give the required Meta Llama 3 attribution in a product using this capability.

Supply `rig` to attach the motion. Feed `motion.bvh` to `retarget` to trim, loop, hold a foot, stay in place or remap joints.

## Review

Watch `preview.webp` at playback speed. Check the requested action, contact, foot slide and body intersections. `foot_slip_m_s` in `motion.json` measures standing-foot slide.

Run `./art describe textmotion --full` for fields, defaults, outputs and requirements.

## Known issues

- Strength is not always followed: "a high kick" came out at waist height.
- The text model is the small 4 bit version. Fine wording may get lost.
- Fingers, face and props are not animated. Hands follow as a whole.
- Nothing keeps the feet still. They can slide a little, more on figures with unusual leg lengths.
- Bulky figures can cut through themselves, because the clip was made for a person of normal build.
- One person only, on a flat floor. The clip knows nothing about walls, chairs or a second figure.
