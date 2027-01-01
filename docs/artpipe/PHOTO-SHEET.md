---
audience: caller
covers: [tools/artpipe/workbench/photosheet.py, tools/artpipe/workbench/photostart.py, tools/artpipe/workbench/together.py]
verified: unverified
---
# Turn ordinary photos into a reference sheet

Read when: you have several photos of one object and need straight views of its sides.

Ordinary photos produce a rough draft. Artpipe fits camera angles to a generated rough shape and uses those fitted cameras to make the straight views. Camera pose, depth and relative dimensions can be wrong even when an outline lines up.

Use uncropped photos from one camera at one zoom. The object may turn between photos. Keep its shape the same. EXIF rotation is applied before camera coordinates are read. Match cutouts to the upright photo canvas and include transparency.

```sh
./art route photosheet
./art describe photosheet
./art plan '{"goal":"photosheet","photos":["$front","$side"],"longest":63,"seed":17}' --inputs '{"front":"input/front.jpg","side":"input/side.jpg"}' --save sheet --receipt
```

Replace the example paths and measurement with your own. Follow `next` in the receipt and use its job name for the [ready check and run](RUNS.md#plan-and-run).

`longest` gives the greatest length in mm. Alternatively, use a measured length between two pixels such as `"known":"front:410,220:640,231:12"`. Without either, the rough shape uses a longest dimension of 100. `fill` defaults to 0 and leaves unseen places open. A positive value sets the number of picture-model tries per unseen region. `px` controls view size and the amount of source detail used. When a photo is substantially finer than the requested views, the sheet processes its subject at 1.3 times their scale and exports the prepared photo on its original upright canvas. `threads` defaults to 1.

## Review the automatic camera fit

Check the per-photo `provisional` flags in `start/start.json` and the outlines in `start/start.png`. If the run stops on a provisional view, these files are still available under the run's `data/start/` directory. A camera that passes the automatic fit has passed the rough-shape checks. A symmetric object can also fit a half-turn. Check distinctive details across photos before relying on an angle.

The separate `photo_register.py` diagnostic compares independent camera estimates using aligned cutouts. A fixed-body camera fit stays provisional until independently checked.

## Use calibrated cameras

Set `"spec":"sheet-job.json"` in place of `photos` to use an existing rough GLB and calibrated views. A simple spec is `{"shape":"rough.glb","views":"views.json"}`. Paths are relative to their JSON files. View rows name the photo and its camera. A calibrated crop can include `crop` in the original upright coordinates and `resize` for the resulting image. A calibrated single view can produce a partial sheet. Correct or omit provisional cameras before submitting the spec. When marking matching details with `together.py`, use three noncollinear known locations to establish the orientation.

## Review the outputs

- `sheet.png` shows the straight views. The green and yellow areas in each `NAME.from.png` use colour supplied by photos, blue is generated, and red is open.
- The outlines in `sheet_views.json` come from the rough model. Compare `cameras.json` and the prepared photos with the draft. Check relative dimensions, thin parts and surfaces hidden in the supplied views before building on that geometry.
- `check.png` and `report.json` compare the sheet back in the original cameras. The `sheet` score can use the photographed view itself. The `others` score uses colour from other photos on the same shape and cameras, and is absent when too little shared evidence exists. Generated pixels contribute to neither score.
- A single observation keeps its photographed colour. Common shadows and colour casts can stay in the result. Inspect unseen surfaces and interiors before relying on them.
