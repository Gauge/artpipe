---
audience: dev
covers: [tools/artpipe/layer_*.py, tools/artpipe/vision_findings.py, tools/artpipe/broker.py, tools/artpipe/capabilities/]
verified: 4f35f1ff4
---
# After Artpipe 1.0
Read when: choosing release follow-up work.

| ID | Rank | Work |
|---|---|---|
| B1 | 1 | Improve hidden paint on busy pictures and preserve fine contours, held objects and overlapping figures. |
| B2 | 2 | Preserve unmasked pixels during large edits. Test framed or mirrored joins and colour shifts on real images. |
| B3 | 3 | Test transparent layers and movable shadows, including backgrounds with several colours and shadows that touch neighbours. |
| B4 | 4 | Improve walk and run cycles from a still figure. Measure foot sliding and whether limbs stay distinct. |
| B5 | 5 | Build independent tests for vision review of extra limbs, missed objects and small fragments. |
| B6 | 6 | Improve object replacement in moving shots and measure video timing and memory estimates. |
| B7 | 7 | Evaluate 3D reconstruction, rigs and motion on unseen inputs, including thin surfaces, materials and unseen sides. |
| B8 | 8 | Cut weight reloads under contention and measure admission across several devices. |

## Scope

  Serialize GPU jobs. Keep ComfyUI pinned (`comfyui.lock.json`) and manage changes only via `./art comfy`. <!-- policy -->
- Engine exports (Godot, Unity, Unreal) and in-engine checks are off by default. [Project decisions](../artpipe/DECISIONS.md) place engine checks in the target project. Gameplay systems, cloud-only generators and store submission are out of scope. <!-- policy -->

## Closed

See the [1.0 release guide](../artpipe/RELEASE-1.0.md) for shipped work.

## Parked

See [Removed commands and migration](../artpipe/REMOVALS.md).
