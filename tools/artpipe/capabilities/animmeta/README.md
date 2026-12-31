# animmeta

Round-trip animation metadata across sheet edits and formats.

Read when: attaching or transferring frame tags, durations, events, sockets, hitboxes and root motion across sheet edits and formats on CPU.

## Usage

Supply `input` (`atlas.json`, `flipbook.json`, `dirsprite.json`, `animexport.json` or `animmeta.json`), optional `target` sheet to project metadata onto (with optional `frame_map` entries `{source?, flip_x?, offset?, scale?}`), and optional external `metadata`.

```sh
./art plan '{"goal":"animmeta","input":"input/atlas.json","frame_tags":[{"name":"cycle","from":0,"to":3,"direction":"forward","loop":true}],"events":[{"frame":1,"tag":"contact"}]}' --save clip-meta
./art doctor --job clip-meta
```

- Sockets and hitboxes normalize to untrimmed frame `[0..1]` coordinates (`coord_space`: `normalized` or `pixels`) and transform across rescale, offset and horizontal flip.
- Writes `animmeta.json`, `sheet.png`, `atlas.json`, `flipbook.json`, `animexport.json` and `25d.json` with structural round-trip checks.
- Pass `"indexed":{"transparent":0,"reserved":{"7":"#FFA020"}}` for shared-palette cels (`cels/*.png`, `cels/timeline.json`); keep the original sheet when translucent edges matter ([indexed cels](../../../../docs/artpipe/kinds/pixelize.md#indexed-cels)).

## Review

Verify tag spans, event timestamps, socket/hitbox alignment and root deltas after sheet edits.

Run `./art describe animmeta --full` for fields, defaults, outputs and requirements.
