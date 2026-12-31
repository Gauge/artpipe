"""One immutable GLB per piece. Carry sibling records without copying their meshes."""
import hashlib
import json

from .plan import check_grid, positive


def settings(step, resolve, report):
    prior = {}
    if "kit" in step:
        data = json.loads(resolve(step["kit"]).read_text(encoding="utf-8-sig"))
        if (not isinstance(data, dict) or data.get("schema") != "artpipe.module.v1"
                or not isinstance(data.get("pieces"), dict) or data.get("pivot") != [0, 0, 0]
                or data.get("units") != "m" or data.get("up") != "+Y"
                or not positive(data.get("grid")) or not positive(data.get("texels_per_meter"))):
            raise ValueError("kit needs a previous module.json or plant.json with its snap settings")
        prior = data
    size = report.get("size")
    grid = step.get("grid", prior.get("grid"))
    if grid is None:
        # Millimetres or finer for legacy fractional dimensions.
        grid = .001
        while size and any(0 < v < grid or abs(v/grid-round(v/grid)) > 1e-7 for v in size):
            grid /= 10
    if size:
        check_grid(size, grid)
    density = step.get("texels_per_meter", prior.get("texels_per_meter", 512))
    if "uv_scale" in step:
        density = 512 / step["uv_scale"]
    if prior and (prior["grid"] != grid or prior["texels_per_meter"] != density):
        raise ValueError("Kit grid and texels_per_meter must match the previous module")
    part = step.get("part", "plant")
    piece = step.get("piece", part)
    if piece in prior.get("pieces", {}) and "piece" not in step:
        raise ValueError("Name a new piece or explicitly repeat the name to replace it")
    report.update(schema="artpipe.module.v1", grid=grid, pivot=[0, 0, 0], texels_per_meter=density,
                  piece=piece, pieces=prior.get("pieces", {}), part=part, seed=step["seed"])


def record(path, report):
    item = {k: report[k] for k in ("part", "seed", "pivot", "size", "anchors", "material_ids")}
    item["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    item["ref"] = f"@{path.parent.parent.name}:{path.parent.name}/{path.name}"
    report["pieces"][report["piece"]] = item
    path.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
