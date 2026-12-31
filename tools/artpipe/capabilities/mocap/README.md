# mocap

Track one performer with MediaPipe Pose and animate a skinned humanoid GLB.

Supply MP4 or WebM of one upright person and a skinned humanoid rig. Frame the whole performer in a square crop. Provide `mapping` if the rig uses different joint names. Unseen legs keep their rest pose. Review `motionqa.json` and `preview.webp` for low-confidence spans, slipping feet and depth flips. Use `./art install mocap` for the pose model.

Use `contacts` with actual joint names and inclusive output frames. Hold each endpoint’s first position and orientation or provide a fixed world target in glTF metres. Leave room for `blend`. The solve can translate hips. Check before/after errors and playback before transferring the result.

## Review

Inspect missing frames, feet, depth ambiguity and limb flips at playback speed.

Run `./art describe mocap --full` for fields, defaults, outputs and requirements.

## Known issues

- Small, stylized or occluded footage produces jittery hands, sliding feet and stiff unanchored limbs.
- Contact repair and smoothing do not fix poorly bound chest or shoulder panels on the target rig; fix skinning or use motionlayer attachments.
