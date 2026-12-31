---
audience: caller
covers: [comfyui_nodes/, tools/artpipe/comfy_apps.py]
verified: 4f35f1ff4
---
# Simple screens in ComfyUI
Read when: you want to make pictures in ComfyUI

## Open one

Both a checkout and the [tools-only ZIP](PORTABLE.md) include the ComfyUI screen pack.

1. Run `./art setup --guided` on Linux or `.\art setup --guided` in PowerShell and accept the offer to start ComfyUI.
2. Open one of the links it shows:
   - [Generate pictures](http://127.0.0.1:8188/?template=Generate-pictures&source=Artpipe&mode=linear)
   - [Change a picture](http://127.0.0.1:8188/?template=Change-a-picture&source=Artpipe&mode=linear)
   - [Cut out](http://127.0.0.1:8188/?template=Cut-out&source=Artpipe&mode=linear)
3. Fill in the fields on the right and press **Run**. ComfyUI offers a tour the first time. You can skip it.

Inside ComfyUI, the same screens are under **Templates**, then **Artpipe** near the bottom of the list.

Hold the pointer over a field to read about it.
Without an NVIDIA card, **Cut out** works for what stands in front. The other screens and cutting out by name need the card.

## Generate pictures

Say in plain sentences what the picture shows, then choose a kind, a shape and how many drafts. Set **Behind it** to **Nothing (transparent)** to make the screen cut out the subject. Check its outline before using it.
**Anime**, **Flat illustration**, **Line art** and **3D look** use Klein (`./art install image`, installed by the first-picture walkthrough); **Photo** and **Painting** need Z-Image (`./art install --component zimage`), and the screen gives that command if it is missing.

Every picture has a number. **Reuse Parameters** above a result brings its words and number back. Keep the other fields and model the same to repeat a take.
The crossed arrows choose a new number after each run.

## Change a picture

Drop a picture and say one change: `take away the lamp`, `make the jacket green`, `put a cat on the chair`.
**How many to choose from** sets the number of pictures in each batch. **Number of runs** repeats the whole batch.

Look at the comparison sheet after the pictures. It outlines visible differences in each result. Small or faint differences may fall outside the lines. If a second thing changed, say what stays in the wish or try new picture numbers.

Move only **How strong** and press **Run** to soften the same pictures. Use it for light and colour. A new thing becomes partly see-through.

## Cut out

Drop a picture. Leave the second field empty to cut out what stands in front, or name a thing: `the red kettle`.
Name several with commas. Up to eight things that fit a name are taken. A name that was not found is said beside the result, but it can also bring a look-alike: `a cat` may cut out a dog.

You get the cutout with nothing behind it, and the same on magenta and on dark. Check those two for holes and left-over edges.

## When something goes wrong

Read the message for a command to install missing files or a path to the full error. Run the command in the Artpipe folder, then press **Run** again.
Large pictures can exceed the available memory. Make them smaller if the screen reports a size or memory error.

## Good to know

- These screens use local models. They save new files and keep the source picture.
- Finished pictures lie in ComfyUI's output folder under `artpipe/`, and all it takes to make them again in Artpipe's `output/artpipe/`, under the same name. Deleting that run leaves the finished pictures where they are.
- An agent with `./art` can do more: take a picture apart into layers, make it larger.
- `ARTPIPE_COMFY_APPS=0 ./art comfy start` leaves these screens out.
