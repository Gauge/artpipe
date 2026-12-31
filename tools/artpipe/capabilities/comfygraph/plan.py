"""Plan-time checks for supplied ComfyUI graphs. No server, network or weights are touched."""
from pathlib import Path

import supplied_graph as sg

TYPES = {".png": "image", ".webp": "image", ".jpg": "image", ".flac": "audio", ".mp3": "audio",
         ".opus": "audio", ".wav": "audio", ".glb": "glb", ".webm": "video", ".mp4": "video"}


def graph_source(step):
    if "named_graph" in step:
        from user_extensions import step_graph
        return step_graph(step)
    return None


def _graph(step, *, max_bytes=None):
    if ext := graph_source(step):
        return ext.graph
    value = step["graph"]
    if not isinstance(value, str) or value.startswith(("@", "$")):
        return None
    from paths import Store, code_root, runtime_home
    return sg.load(Store(code_root, runtime_home).local(value), max_bytes=max_bytes)


def validate(step):
    if ("graph" in step) == ("named_graph" in step):
        raise ValueError("supply one graph path or a named graph pin")
    if not isinstance(step.get("save"), dict) or not step["save"]:
        raise ValueError("save maps at least one output file to a node id")
    if step.get("set") is not None and not isinstance(step["set"], dict):
        raise ValueError("set must map NODE.INPUT to values")
    graph = _graph(step)
    if graph is not None:
        sg.validate_bindings(graph, step)
        import model_registry
        weights(step, model_registry.load_locks())  # refuse unpinned weights at plan time


def outputs(step):
    return {leaf: {"type": TYPES.get(Path(leaf).suffix.lower(), "file"), "deliver": True}
            for leaf in step["save"]}


def weights(step, locks):
    """Pinned rows for every weight file in the graph, verified by hash before the run."""
    graph = _graph(step)
    if graph is None:
        return []
    ext = graph_source(step)
    checked_graph = sg.bind(graph, step, Path) if ext else graph
    rows, problems = sg.pinned(sg.models(checked_graph), locks)
    if problems:
        from paths import runtime_home
        raise ValueError("; ".join(f"{p['file']} ({p['cause'].replace('_', ' ')}): "
                                   f"{sg.model_request(p, runtime_home)}" for p in problems))
    if ext:
        from user_extensions import verify_graph_models
        verify_graph_models(ext, locks, checked_graph)
    return rows


def licence(step):
    graph = _graph(step)
    if graph is None:
        return None
    import model_registry

    models = model_registry.Registry()
    rows = weights(step, models.rows)
    if not rows:
        return None
    direct, chain = models.chain(rows)
    facts = model_registry._facts(direct, chain)
    notes = []
    for comp in chain:
        _, entry = models.reviewed.get(comp.get("sha256"), (None, {}))
        copy = (entry.get("copies") or {}).get(comp.get("path"))
        tid = copy["terms"] if isinstance(copy, dict) else entry.get("terms")
        term = models.terms.get(tid, {})
        if facts["commercial_use"] != "yes":
            detail = " ".join(str(term.get(k, "")).strip() for k in ("threshold", "region", "notes") if term.get(k)).strip()
            if detail and detail not in notes:
                notes.append(detail)
    if facts["commercial_use"] != "yes":
        prefix = "Non-commercial weights: " if facts["commercial_use"] == "no" else ""
        facts["notice"] = (prefix + " ".join(notes)).strip() or "Weights have commercial restrictions."
    return {"graph": facts}


def needs(step):
    if "named_graph" in step:
        return {"nodes": graph_source(step).manifest["nodes"]}
    return {}


def input_types(step, field, role):
    if role == "files" and (ext := graph_source(step)):
        for rule in ext.manifest["inputs"].values():
            if step["set"].get(f"{rule['node']}.{rule['field']}") == {"file": field}:
                return {rule["type"]}


def preflight(step):
    """Bound graph for ./art comfy preflight. Files keep their names; staging happens at run time."""
    graph = _graph(step)
    if graph is None:
        return None
    return sg.bind(graph, step, lambda value: Path(str(value)))


def accept_file(role, path):
    if role == "graph":
        sg.load(path)
        return True
    return path.suffix.lower() in sg.RASTER | sg.AUDIO | {".glb"}
