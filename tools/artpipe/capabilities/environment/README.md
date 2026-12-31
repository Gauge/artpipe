# environment

Bake a physical sky, panorama or bracketed exposures into linear EXR lighting maps and a cubemap.

Omit both image inputs for a physical Blender sky. Supply a 2:1 panorama with `input` to resample it. For exposure fusion give `brackets` and one exposure value per image. Use same-size opaque, undistorted files with fixed white balance and aperture. Disable tone curves. Exposure value zero sets the relative linear scale.

```sh
./art plan '{"goal":"environment","brackets":["input/dark.png","input/mid.png","input/light.png"],"exposures":[-2,0,2],"heading":45}' --save lighting
```

For perspective brackets supply a complete stack per tripod direction and enough overlap to cover both poles. Read `lighting.json` and inspect `ghost.png` for disagreement and `clipped.png` for lost highlights or shadows. Parallax and motion can survive fusion.

Use linear `environment.exr` and `diffuse.exr` for lighting. Cube orientation is +Y up with −Z at panorama centre. Keep the original panorama for display when matching lighting to artwork. A clipped colour image cannot recover high dynamic range. Use `references.json` for brightness direction and sampled haze colours. Check `ktx2` requirements before requesting a float cube.

## Review

Check horizon, sun energy and face orientation. Compare the diffuse response to the source.

Run `./art describe environment --full` for fields, defaults, outputs and requirements.

## Known issues

- Extreme sun cores and bright highlights can still clip even across bracketed exposures.
- Low horizons can bow slightly on side views and poles can pinch after resampling.
