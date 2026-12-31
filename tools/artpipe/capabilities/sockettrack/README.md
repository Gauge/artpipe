# sockettrack

Track marked attachment points in both directions with optical flow.

Read when: propagating marked attachment sockets across an untrimmed, equal-cell straight-alpha sprite sheet using bidirectional Lucas-Kanade optical flow on CPU.

## Usage

Supply `input` (`atlas.json` or `animmeta.json`) and `anchors` mapping each socket name to one or more `{frame, x, y, angle?}` marks (zero-based frames, normalized top-left `x`/`y` in `[0, 1)`, clockwise degrees; new marks must use empty slots). Set `fb_px` to hide points whose forward-backward round-trip exceeds that threshold, and optional `max_lost`.

```sh
./art plan '{"goal":"sockettrack","input":"input/atlas.json","anchors":{"hand":[{"frame":0,"x":0.5,"y":0.5}]},"fb_px":1}' --save track-sockets
./art doctor --job track-sockets
```

Or run `./art run workflows/artpipe/sockettrack.json`. Lost points stay hidden until the next key; repeating or symmetric textures can mislead flow. Writes `animmeta.json`, `sheet.png` and `tracking.json` (use `animmeta` to repack afterwards).

## Review

Check tracking.json failures and inspect motion near occlusions or repeated textures.

Run `./art describe sockettrack --full` for fields, defaults, outputs and requirements.
