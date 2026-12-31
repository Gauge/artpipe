"""Run a supplied ComfyUI API graph through the broker and record its provenance."""
import json
from pathlib import Path
from urllib.parse import quote

import comfy_policy
import comfy_server
import supplied_graph as sg
from capabilities.comfygraph.plan import graph_source
from paths import runtime_home, runtime_path


def _lock():
    path = runtime_home / "comfyui.lock.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def check(graph, lock, catalog):
    """Return (packs, problems) for the live server. Each problem carries the request to make."""
    problems = []
    registry = None
    for key, node in graph.items():
        if node["class_type"] not in catalog:
            registry = registry or comfy_policy.catalog(runtime_home / "comfyui")
            problems.append({"node": key, "class_type": node["class_type"], "cause": "missing_node",
                             "request": sg.node_request(node["class_type"], registry)})
    classes = {n["class_type"] for n in graph.values()} & catalog.keys()
    def classify(pack):
        path = runtime_home / "comfyui" / ("custom_nodes/" + pack if pack else "")
        return comfy_policy.classify_license(path) if path.is_dir() else None

    packs, unknown = sg.node_packs(classes, catalog, lock.get("licenses", {}), classify)
    return packs, problems + unknown


def _catalog(graph):
    catalog = {}
    for cls in dict.fromkeys(n["class_type"] for n in graph.values()):
        try:
            catalog.update(comfy_server.api("/object_info/" + quote(cls, safe="")))
        except comfy_server.RouteNotFound:
            continue
    return catalog


def _fail(problems):
    lines = [f"{p.get('class_type') or p.get('file')}: {p['cause'].replace('_', ' ')}. {p['request']}" for p in problems]
    raise ValueError("comfygraph preflight failed: " + " | ".join(lines))


def run(step, dest, resolve, render):
    ext = graph_source(step)
    source = ext.path if ext else resolve(step["graph"])
    graph = ext.graph if ext else sg.load(source)
    sg.validate_bindings(graph, step)
    bound = sg.bind(graph, step, resolve)
    lock = _lock()
    refs = sg.models(bound)
    import model_registry
    rows, problems = sg.pinned(refs, model_registry.load_locks())
    for problem in problems:
        problem["request"] = sg.model_request(problem, runtime_home)
    problems.extend(sg.missing_install(rows, runtime_path))
    catalog = _catalog(bound)
    packs, node_problems = check(bound, lock, catalog)
    problems = node_problems + problems
    if problems:
        _fail(problems)
    models_used = [{"path": r["path"], "sha256": r["sha256"], "bytes": r.get("bytes"),
                    "license": r.get("license", "unknown")} for r in rows]
    unknown = [m["path"] for m in models_used if m["license"] in ("", "unknown", None)]
    if unknown:
        _fail([{"file": p, "cause": "unknown_model_license",
                "request": "Record the licence in its lock row and LICENSES.md"} for p in unknown])
    first = render(bound)
    produced = {leaf: (dest / leaf) for leaf in step["save"]}
    missing = [leaf for leaf, path in produced.items() if not path.is_file()]
    if missing:
        raise ValueError(f"Missing saved outputs {missing}")
    nodes = lock.get("custom_nodes", {})
    record = {
        "graph": {"source": source.name, "sha256": sg.digest(graph), "bound_sha256": sg.digest(bound),
                  "nodes": len(bound)},
        "comfyui": dict(lock.get("comfyui", {}), license=(packs.get("comfyui", {}).get("license") or {}).get("spdx")),
        "custom_nodes": {pack: {**nodes.get(pack, {}), "license": (info["license"] or {}).get("spdx"),
                                "classes": info["classes"]}
                         for pack, info in packs.items() if pack != "comfyui"},
        "models": models_used,
        "seeds": sg.seeds(bound),
        "set": step.get("set") or {},
        "outputs": {leaf: {"node": str(node), "file": leaf} for leaf, node in step["save"].items()},
        "first_output": Path(first).name,
    }
    if ext:
        record["extension"] = ext.record()
    path = dest / "graph.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path
