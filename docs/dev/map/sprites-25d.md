---
audience: dev
covers: [tools/artpipe/sprites.py, tools/artpipe/pixelize.py, tools/artpipe/atlaspack.py, tools/artpipe/autotile.py, tools/artpipe/autotile_edges.py, tools/artpipe/flipbook.py, tools/artpipe/normalmap.py, tools/artpipe/asset25d.py, tools/artpipe/shadowproxy.py, tools/artpipe/tile3d.py, tools/artpipe/vid2sheet.py, tools/artpipe/webformats.py, tools/artpipe/dirsprite*.py, tools/artpipe/litsprite*.py, tools/artpipe/impostor*.py, tools/artpipe/diorama*.py, tools/artpipe/voxstack*.py, tools/artpipe/depth_map.py, tools/artpipe/flatlit.py, tools/artpipe/ground_shade.py, tools/artpipe/photo_rim.py, tools/artpipe/tile_period.py, tools/artpipe/tile_redraw.py, tools/artpipe/turn3d*.py]
verified: 5cb620e86
---
# Sprites and 2.5D assets
Read when: changing sprites, atlases, tiles, lighting maps or 2.5D export.

- `sprites.py` dispatches built-in sprite steps. `atlaspack.py` packs images and `webformats.py` exports web formats. `pixelize.py` reduces images to a pixel grid. `autotile.py` and `autotile_edges.py` build tiles.
- `normalmap.py`, `shadowproxy.py` and `litsprite*.py` handle lighting for sprites. `dirsprite*.py` builds directional sprites. `vid2sheet.py` packs video frames.
- `diorama*.py`, `impostor*.py`, `voxstack*.py` and `asset25d.py` handle 2.5D scenes and packages.
