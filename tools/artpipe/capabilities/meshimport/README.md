# meshimport

Turn an OBJ, FBX, STL, PLY, USD or glTF file into the self-contained GLB that every 3D step takes.

Use a source model and keep its referenced materials and images beside it. The output `model.glb` embeds its resources. See `import.json` for missing textures and what the conversion retained. OBJ defaults to Y up, STL and PLY to Z up. STL carries no scale unit. Use `up`, `scale` or `height` as needed and check actual size.

For static repair or preparation, use a copy without animation, skins or morphs. A validated import still needs a visual check before reuse.

## Review

Check size, up direction and materials in a four-view dirsprite.

Run `./art describe meshimport --full` for fields, defaults, outputs and requirements.
