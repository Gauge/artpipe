---
audience: dev
covers: [tools/artpipe/motions.py, tools/artpipe/interpolate.py, tools/artpipe/rife_worker.py, tools/artpipe/install_rife.py, tools/artpipe/video.py, tools/artpipe/animexport.py, tools/artpipe/animqa.py, tools/artpipe/animqa_metrics.py, tools/artpipe/anim_faults.py, tools/artpipe/vfx3d*.py, tools/artpipe/encoder_compat.py, tools/artpipe/film_colour.py, tools/artpipe/film_encode.py, tools/artpipe/film_subject.py, tools/artpipe/video_clip.py]
verified: 4f35f1ff4
---
# Motion, video and effects
Read when: changing video generation, frame interpolation, effects or animation delivery.

- `video.py` builds video generation requests. `video_clip.py` handles clips. `interpolate.py` and `rife_worker.py` handle frame interpolation. Follow each capability’s manifest for required tools and options.
- `animexport.py` writes animation delivery files. `animqa.py` and `animqa_metrics.py` measure clips. `motions.py` handles the motion library used by retargeting. `vfx3d*.py` handles Blender effects.
