"""Compress a GLB with gltfpack and verify with glbcheck."""

from pathlib import Path

import webformats


def run(step, dest, resolve, render):
    del render
    src = Path(resolve(step["input"]))
    dest_dir = Path(dest)
    target = dest_dir / "packed.glb"
    if step.get("exchange"):
        import model_exchange
        model_exchange.exchange(step, dest_dir, src)
    summary, report = webformats.encode_glbpack(
        src,
        target,
        compression=step.get("compression", "meshopt"),
        level=step.get("level", "high"),
        quantize=step.get("quantize", True),
        pos_bits=step.get("pos_bits", 14),
        tex_bits=step.get("tex_bits", 12),
        nrm_bits=step.get("nrm_bits", 8),
        col_bits=step.get("col_bits", 8),
        simplify_ratio=step.get("simplify_ratio"),
        simplify_error=step.get("simplify_error", 0.01),
        keep_nodes=step.get("keep_nodes", False),
        keep_materials=step.get("keep_materials", False),
        keep_extras=step.get("keep_extras", False),
        allow_open=step.get("allow_open", False),
        max_triangles=step.get("max_triangles"),
    )
    webformats.write_json(dest_dir / "glbcheck.json", report)
    webformats.write_json(dest_dir / "glbpack.json", summary)
    return target


def measure(step, path):
    import json

    import glbcheck

    summary = Path(path).parent / "glbpack.json"
    kept = summary.is_file() and json.loads(summary.read_text(encoding="utf8")).get("flaws_from_source", False)
    report, errors = glbcheck._inspect(Path(path), max_triangles=step.get("max_triangles"),
                                      allow_open=step.get("allow_open", False), check_quality=not kept)
    return {"glbcheck_ok": not errors and report["geometry"]["triangles"] > 0}
