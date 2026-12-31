# environment

Bake a physical sky, panorama or bracketed exposures into linear EXR lighting maps and a cubemap.

Omit input and brackets for a Blender physical sky with sun elevation and rotation in degrees. Below the horizon it has a plain ground, lit by that sky. Supply a 2:1 EXR, Radiance HDR or sRGB raster to resample instead.
EXRs are linear Rec.709. Diffuse lighting stores cosine-weighted irradiance divided by π. Preview uses Reinhard compression.
Cube order is +X, −X, +Y, −Y, +Z, −Z with +Y up and −Z at panorama center. Set ktx2 for a float cube using KTX Tools.

For brackets use `{"goal":"environment","brackets":["input/dark.png","input/mid.png","input/light.png"],"exposures":[-2,0,2],"heading":45}`.
Use same-size, undistorted opaque 8/16-bit sRGB frames with fixed white balance and aperture. EV 0 sets the relative linear scale. Disable tone curves.
Omit directions for registered 2:1 panoramas. For perspective shots repeat the EV sequence at each tripod orientation. Provide enough overlap to cover the sphere including the poles.
In degrees, yaw goes right from −Z, pitch up from the horizon, roll clockwise looking through the camera. Use a centred pinhole with square pixels.
Each stack aligns translations up to 48 whole pixels (or 1/6 of the shorter edge) against the middle EV, lower middle for even counts. Keep this shot aligned to the supplied angles. Orientation errors, parallax and rotation between exposures can leave seams.
lighting.json records shifts, match scores (null for ambiguous flat shots), orientation and pixel counts. Check the 2:1 masks before use.
ghost.png marks inconsistent exposures or overlaps. Motion can survive selection of one exposure. In clipped.png, red means a channel lacks highlight detail, blue means lost shadows. An unclipped overlap takes priority.

For matched art and lighting, use `{"goal":"environment","input":"input/panorama.png","width":1024}` with a skybox of the same width. Keep the original sky for display. The PNG cannot recover clipped HDR intensity. Compare `references.json` sky and diffuse RGB at each cube axis. The brightest luminance sample gives a pixel (top-left origin) and a direction toward it, which may be a cloud, reflection or clipped patch.
references.json bands lists the solid-angle mean linear sky RGB for elevations −90..−10, −10..0, 0..10, 10..30 and 30..90 degrees. Use 0..10 as a measured haze or fog color and the peak direction as a key light candidate. Density and distance stay project choices.

## Example brief

```json
{"goal": "environment", "elevation": 12, "rotation": 70}
```

## Options

See `./art describe environment --full` for the full contract.

| Field | Accepts | Default or requirement | Notes |
| --- | --- | --- | --- |
| `input` | `hdr` or `image` | Optional |  |
| `brackets` | list of `image` | Optional | Opaque sRGB frames grouped by direction, in exposure order. |
| `width` | `int` · at least 16 | `512` | 2:1 output width, divisible by four. Faces use width/4. |
| `elevation` | `num` · -90 to 90 | `30` |  |
| `rotation` | `num` | `0` |  |
| `samples` | `int` · at least 1 | `8` |  |
| `ground` | `num` · 0 to 1 | `0.3` | How much light the plain ground below the horizon sends back. 0 leaves it black. |
| `strength` | `num` · at least 0 | `1` |  |
| `filter_width` | `int` · at least 4 | `32` |  |
| `ktx2` | `bool` | `false` |  |
| `exposures` | `list` | `null` | Distinct relative EVs repeated for each stack. +1 doubles the exposure. |
| `directions` | `list` | `null` | One [yaw, pitch, roll, horizontal FOV] in degrees per perspective stack. Omit for a single 2:1 stack. |
| `heading` | `num` | `null` | Compass bearing of panorama center in degrees clockwise from north, recorded without rotating the image. |

## Outputs

Primary file `environment.exr` via `blender`.

| File | Type | Bundle eligible |
| --- | --- | --- |
| `environment.exr` | `hdr` | Yes |
| `diffuse.exr` | `hdr` | Yes |
| `cube` | `directory` | Yes |
| `preview.png` | `image` | Yes |
| `lighting.json` | `json` | Yes |
| `references.json` | `json` | Yes |

## Requirements

| Requirement | Value |
| --- | --- |
| Packages | `numpy`, `PIL` |

## Resource estimates

| VRAM (MiB) | RAM (MiB) | Disk (MiB) | Seconds |
| --- | --- | --- | --- |
| 0 | 1024 | 16 | 5 |

Measured on the following device classes.

| Vendor | Type | VRAM (GiB) | Architecture | Shared memory |
| --- | --- | --- | --- | --- |
| amd | cpu | Unknown | x86_64 | Yes |

## Review

Check horizon, sun energy and face orientation. Compare the diffuse response to the source.

Use `./art describe environment --full` for integrity overrides.

## Known issues

- Extreme sun cores and bright highlights can still clip even across bracketed exposures.
- Low horizons can bow slightly on side views and poles can pinch after resampling.
