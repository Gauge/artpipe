---
audience: caller
covers: [comfyui_nodes/, tools/artpipe/comfy_workflows.py, tools/dev/comfy_templates.py]
verified: 7752c897f
---
# Artpipe workflows in ComfyUI
Read when: generating or editing on the ComfyUI canvas

Open a template link from interactive [setup](SETUP.md) or the `templates` field of `./art comfy start`. In the browser, choose **Templates**, then **Artpipe**. A server that was already running when Artpipe was installed or updated lacks the new templates and the model of **Cut out by name**. When it is idle, run `./art comfy stop`, then `./art comfy start`. The [tools-only archive](PORTABLE.md) includes these graphs.

Model loaders, prompts, sizes, seeds, batch size and sampling controls are visible on the canvas. Add compatible low-rank adaptation weights with **Load LoRA** between the loader and the nodes that take its model and text encoder. Use **Save As** for your own graph.

| Template | Start with |
|---|---|
| Generate with Klein, Z-Image or Stable Diffusion XL | Inspect the draft at full size. Select **Save larger pass** and press **Ctrl+B** to enable the second pass. For a Klein or Z-Image detail pass, set **Crop left**, **Crop top** and a detail prompt, then enable **Save detail** the same way. |
| Change the whole picture | Choose your file in **Load Image**, write one visible change and set **megapixels** for output area (1 is about 1024 by 1024 pixels). The graph keeps image proportions. |
| Change a painted area | Start with an opaque image. Open the mask editor from **Load Image**, mark the change, save the mask and add a prompt. For a 16-bit picture, select the unpainted file in **original** and the mask editor's saved PNG in **image** to keep the original pixels outside the mask. |
| Cut out what stands in front | Load an image. BiRefNet can remove the background on the processor. |
| Cut out by name | Enter a short part name for Segment Anything 3. Check the magenta and dark previews, then use the transparent image. Both cutouts keep areas that are already transparent. |
| Make larger and finer | Set **scale_by**, for example 2 for twice the width and height, and name the materials to preserve. Use **blend_factor** to balance generated texture with the plain enlargement. Compare with the source at full size. |

Use **Choose file** to replace the provided image. The note on each graph gives the install command, target folder and source for each required model. Run its install command in the checkout and reload the page. If the models are still missing from the menu, restart your server when it is idle. Never stop or restart it while another job uses it.

The image-input templates use the bundled Artpipe nodes to read small grayscale images and preserve 16-bit PNG samples. For a standalone ComfyUI, load the Artpipe node pack alongside the templates.

When either edit template reports a zero short edge, increase **megapixels** or pad the short edge of the input image before editing.

**Save Image** writes to `artpipe/` inside the ComfyUI output folder. Keep those files and the Artpipe run folders if your job uses the command-line tool. Use `ARTPIPE_COMFY_TEMPLATES=0 ./art comfy start` to omit the templates.
