"""Encode KTX2 (Basis Universal ETC1S/UASTC) using pinned KTX-Software."""

from pathlib import Path

import webformats


def run(step, dest, resolve, render):
    del render
    src = Path(resolve(step["input"]))
    if "pack" in step:
        from PIL import Image
        from surface_fields import packed
        images = {}
        for i, path in enumerate([step["input"], *step.get("sources", [])]):
            with Image.open(resolve(path)) as image:
                images[f"src{i}"] = image.copy()
        src = Path(dest) / "packed.png"
        packed(step["pack"], images).save(src)
    target = Path(dest) / "texture.ktx2"
    info = webformats.encode_ktx2(
        src,
        target,
        codec=step.get("codec", "etc1s"),
        color_space=step.get("color_space", "srgb"),
        mipmaps=step.get("mipmaps", False),
        zstd=step.get("zstd", 9),
        clevel=step.get("clevel", 1),
        qlevel=step.get("qlevel", 128),
        uastc_quality=step.get("uastc_quality", 1),
        uastc_rdo=step.get("uastc_rdo", False),
        uastc_rdo_l=step.get("uastc_rdo_l", 1.0),
        normal_mode=step.get("normal_mode", False),
        premultiply_alpha=step.get("premultiply_alpha", False),
        validate=True,
        verify_mips=step.get('verify_mips', False),
    )
    if "pack" in step:
        info["pack"] = step["pack"]
    webformats.write_json(Path(dest) / "ktx2.json", info)
    return target


def measure(step, path):
    del step
    header = webformats.inspect_ktx2_header(Path(path))
    return {"ktx_valid": header["width"] > 0 and header["height"] > 0 and header["levels"] >= 1}
