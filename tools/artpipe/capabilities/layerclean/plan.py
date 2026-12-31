import json

import layer_steps


def layerset_info(step):
    """(layer_count, megapixels) from the input layerset.json when it exists on disk, else (None, None)."""
    ref = step.get("layerset")
    if not isinstance(ref, str) or not ref or ref.startswith("$"):
        return None, None
    import artifacts
    from paths import Store, code_root, runtime_home

    store = Store(code_root, runtime_home)
    try:
        if ext := artifacts.external(ref):
            run_id, step_id = ext
            tail = ref.partition("/")[2]
            leaf = "layerset.json" if tail in ("", "primary", "layerset") else tail
            path = store.local(f"output/artpipe/{run_id}/{step_id}/{leaf}")
        elif ref.startswith("@"):
            return None, None
        else:
            path = store.local(ref)
    except ValueError:
        return None, None
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None, None
    except ValueError as exc:
        raise ValueError(f"unreadable layerset {path.name}: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(layers := doc.get("layers"), list):
        raise ValueError(f"unreadable layerset {path.name}: expected a layers list")
    canvas = doc.get("canvas") if isinstance(doc.get("canvas"), dict) else {}
    w, h = canvas.get("width"), canvas.get("height")
    mp = (float(w) * float(h) / 1_000_000.0) if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0 else 1.0
    return len(layers), max(0.25, mp)


def seconds(step):
    """(low, high) wall seconds on one processor thread, scaling linearly with layer count and canvas area.

    Measured after O(N) unmix/composite: 5/20/80 layers at 512x512 took 0.7/0.8/1.6 s (clean+save);
    70 layers at 1024x1024 took 19.5 s (2.0 s load, 2.3 s clean, 15.2 s PNG save). When the layerset is
    not on disk yet, return a range covering small to ~80-layer sets.
    """
    count, mp = layerset_info(step)
    if count is None:
        return 1.0, 45.0
    low = round(0.5 + 0.08 * count * mp, 2)
    high = round(2.0 + 0.45 * count * mp, 2)
    return low, high


def licence(step):
    return layer_steps.licences(step)


def outputs(step):
    return layer_steps.set_extras()


def route():
    return {"required": ['layerset', 'input']}
