"""Render each GLB with the same registered objective and close-up cameras."""
import json
import os

import bpy

import finishing
import render
from job_paths import WORK, job_path


def main():
    job = json.loads((WORK / "request.json").read_text())
    for label, path in job["models"].items():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(job_path(path)))
        scene, camera, lamp = render.setup(job)
        scene.render.threads_mode = "FIXED"
        scene.render.threads = int(os.environ.get("THREADS", 1))
        if label == "master" and job.get("recipe"):
            source = {name: scene.objects[alias] for name, alias in job["aliases"][path].items()}
            for material in finishing.dress(source, job["recipe"], world=True).values():
                material["show"]("normal")
        folder = WORK / label
        folder.mkdir(exist_ok=True)
        render.pictures(job, scene, camera, lamp, folder)


if __name__ == "__main__":
    main()
