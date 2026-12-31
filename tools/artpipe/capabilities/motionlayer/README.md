# motionlayer

Create and replace named joint, expression and spring clips, retime selected joints and export VRM Animation.

Work on a copy. A matching layer name replaces that entire clip. `attachments` changes shell weights across every clip. Pick vertices again after mesh reordering and check their count in `layers.json`. Retime only linear or step joint tracks. Recheck contacts and springs after a driver edit.

Use baked spring rotations with the driver, or the `spring.glb` and spring payload for VRM export. Applying both duplicates the motion. To export VRM Animation, use a +Z-facing VRM T-pose. Humanoid rotations, hips translation and the requested expression mappings transfer. Check playback and the loop seam.

## Review

Play each clip at 1× and orbit the character. Check feet, loose panels, rest pose, expression masks and release timing.

Run `./art describe motionlayer --full` for fields, defaults, outputs and requirements.
