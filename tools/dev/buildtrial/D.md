# Way D: mixed, on one skeleton
You decide for every part whether it is built exactly (way B) or generated from its own pictures (way C). What holds it together is one skeleton, which you make first.

## 1. The skeleton
Measure the pictures and write `work/skeleton.json` before any shape: for every part its box in millimetres (low and high corner), every axis, pivot and contact point, and which part is fixed to which. Both ways read their numbers from it. A part never moves the skeleton. If a measurement proves wrong, correct the skeleton and make again what depends on it.

## 2. Decide per part, and write down why in `NOTES.md`
| The part | Way |
|---|---|
| flat, turned, drilled, toothed, or it must fit another part | build it exactly |
| a repeated small thing | build it exactly, once |
| soft, grown, carved, or its shape cannot be said in sizes | generate it |
| both would do | build it exactly: it is quicker and stays changeable |
If a part is still more than 3 % off after three tries, change its way.

## 3. Bring both together
A generated part gets its size and place from its masks (`place.py`). Then compare its box with the skeleton. Put all parts into one file with `assemble`: it takes a GLB too (`a.part("part.glb", colour)`). Movement and `changed.glb` come from the same script. Measure the whole with `match.py`.

Both ways are described below. The words "do not generate" and "do not build" in them do not hold for you.
