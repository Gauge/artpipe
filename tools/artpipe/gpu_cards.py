"""Physical CUDA identities. cuda:N always refers to nvidia-smi index N."""
import os
from pathlib import Path
import re
import sys


def index(selector):
    match = re.fullmatch(r"(?:cuda:)?([0-9]+)", selector.lower() if isinstance(selector, str) else "")
    return int(match[1]) if match else None


BOUND_UUID_ENV = "ARTPIPE_INTERNAL_BOUND_UUID"


def folder(home, device=None):
    import setup_settings
    selector = setup_settings.configured_gpu_device(home=home) if device is None else device
    number = index(selector)
    base = Path(home) / "data/artpipe"
    return base / f"cuda-{number}" if number else base


def bind(*, launching=False):
    """Before Torch initializes, expose just the selected UUID to it and its children."""
    import probe
    import setup_settings
    cards = probe.nvidia()
    selector = setup_settings.configured_gpu_device()
    number = index(selector)
    if len(cards) < 2:
        if launching and number and not any(c["id"] == f"cuda:{number}" for c in cards):
            raise ValueError(f"Cannot verify {selector} with nvidia-smi. Check ./art host")
        return
    if selector in (None, "cpu"):
        if launching and selector is None:
            raise ValueError("Multiple GPUs detected. Choose gpu_device=cuda:N from ./art host")
        return
    card = next((c for c in cards if c["id"] == f"cuda:{number}"), None)
    if not card:
        raise ValueError(f"Select an available cuda:N from ./art host instead of gpu_device={selector}")
    uuid = card["uuid"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return      # the caller hid the cards on purpose
    if visible is not None and uuid not in (item.strip() for item in visible.split(",")):
        raise ValueError(f"CUDA_VISIBLE_DEVICES must include {uuid} for {card['id']} or be unset")
    # Record when bind() itself narrowed an unset CUDA_VISIBLE_DEVICES so small_card_env() can still
    # place finder/matte workers on an explicit small_gpu_device without widening caller restrictions.
    if visible is None or visible == os.environ.get(BOUND_UUID_ENV):
        os.environ[BOUND_UUID_ENV] = uuid
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, ARTPIPE_GPU_DEVICE=card["id"],
                      ARTPIPE_CARD_UUID=uuid)


def small_card_device(home=None):
    """Explicit `cuda:N` for finder and matte workers when configured and different from the active card, else None."""
    import setup_settings
    selector = setup_settings.configured_small_gpu_device(home=home)
    number = index(selector)
    if number is None:
        return None
    card = f"cuda:{number}"
    return card if card != current(home=home) else None


def small_card_env(env, *, device="auto", home=None):
    """Adjust worker `env` to the explicitly configured `small_gpu_device`, or leave it unchanged when unset."""
    if env.get("ARTPIPE_BROKER_HELD") == "1":
        return env
    req = device.strip().lower() if isinstance(device, str) and device.strip() else "auto"
    if req not in ("auto", "cuda"):
        return env
    import setup_settings
    selector = setup_settings.configured_small_gpu_device(home=home)
    if not selector:
        return env
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1"):
        return env      # the caller hid the cards on purpose
    if selector.lower() == "cpu":
        out = dict(env)
        out.update(CUDA_VISIBLE_DEVICES="", ARTPIPE_GPU_DEVICE="cpu")
        for key in ("ARTPIPE_CARD_UUID", BOUND_UUID_ENV):
            out.pop(key, None)
        return out
    number = index(selector)
    import probe
    cards = probe.nvidia()
    card = next((c for c in cards if c["id"] == f"cuda:{number}"), None) if number is not None else None
    if not card:
        raise ValueError(f"Select an available cuda:N from ./art host instead of small_gpu_device={selector}")
    uuid = card["uuid"]
    bound = env.get(BOUND_UUID_ENV)
    if visible is not None and visible != bound:
        tokens = {item.strip() for item in visible.split(",") if item.strip()}
        if uuid not in tokens and card["id"] not in tokens and str(number) not in tokens:
            return env      # the caller restricted CUDA_VISIBLE_DEVICES to exclude this card
    if (env.get("ARTPIPE_GPU_DEVICE") == card["id"] and env.get("ARTPIPE_CARD_UUID") == uuid
            and env.get("CUDA_VISIBLE_DEVICES") == uuid):
        return env
    out = dict(env)
    # Drop the drawing card's ComfyUI address so any idle-server unload inside the small-card worker
    # resolves to the small card's own loopback ComfyUI port instead of the drawing card's.
    if out.get("ARTPIPE_GPU_DEVICE") != card["id"]:
        out.pop("ARTPIPE_COMFY_URL", None)
        out.pop("COMFY_PORT", None)
    out.update(CUDA_VISIBLE_DEVICES=uuid, ARTPIPE_GPU_DEVICE=card["id"],
               ARTPIPE_CARD_UUID=uuid, **{BOUND_UUID_ENV: uuid})
    return out


def current(home=None):
    """Active `cuda:N` selector when running on CUDA, or None."""
    import setup_settings
    sel = os.environ.get("ARTPIPE_GPU_DEVICE") or setup_settings.configured_gpu_device(home=home)
    number = index(sel)
    return f"cuda:{number}" if number is not None else None


def follow(cards, what, *, stored=False):
    """Ask on the card where `what` lies. The server address is fixed at import, so another card needs a fresh start."""
    import probe
    import setup_settings
    numbers = {index(card) for card in cards} - {None}
    if numbers <= {index(setup_settings.configured_gpu_device()) or 0}:
        return
    if len(numbers) > 1:
        raise ValueError(f"{what} lie on different cards ({', '.join(f'cuda:{n}' for n in sorted(numbers))}). "
                         "Ask for one card at a time")
    card = f"cuda:{numbers.pop()}"
    if not stored:
        known = [row["id"] for row in probe.nvidia()]
        if len(known) < 2 or card not in known:
            return
    if os.environ.get("ARTPIPE_GPU_DEVICE"):
        raise ValueError(f"{what} lies on {card}. Repeat the command with ARTPIPE_GPU_DEVICE={card}")
    os.environ["ARTPIPE_GPU_DEVICE"] = card
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])


def _lookup(home, name, query, key):
    """[(card, row)] for every card whose own database answers the query."""
    import contextlib
    import sqlite3
    base = Path(home) / "data/artpipe"
    found = []
    candidates = (base / name, *sorted(base.glob("cuda-[0-9]*/" + name)))
    if name == "broker.sqlite3":
        candidates += (base / "cpu" / name,)
    for path in candidates:
        try:
            with contextlib.closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
                if row := db.execute(query, (key,)).fetchone():
                    folder = path.parent.name
                    found.append(("cpu" if folder == "cpu" else "cuda:" + (folder[5:] if path.parent != base else "0"), row))
        except sqlite3.Error:
            continue
    return found


def ticket(home, key):
    """The card whose queue knows this ticket."""
    return next((card for card, _ in _lookup(home, "broker.sqlite3", "SELECT 1 FROM jobs WHERE id=?", key)), None)


def follow_saved(checkout, key, action):
    """Saved jobs count from 1 on every card, so a number alone may mean two jobs."""
    import probe
    if os.environ.get("ARTPIPE_GPU_DEVICE"):
        return      # the caller named the card
    found = _lookup(checkout, "catalog.sqlite3", "SELECT job,state FROM queue_jobs WHERE id=?", key)
    if len(found) > 1:
        known = [row["id"] for row in probe.nvidia()]
        found = [(card, row) for card, row in found if card in known] if len(known) > 1 else []
    if len(found) > 1:
        rows = "\n".join(f"{card}: {job} ({state}): ARTPIPE_GPU_DEVICE={card} ./art queue {action} {key}"
                         for card, (job, state) in found)
        raise ValueError(f"Saved job {key} exists on several cards. Name the card:\n{rows}")
    follow([card for card, _ in found], f"Saved job {key}")


def label():
    """The card to show beside a saved job's number, nothing when there is only one."""
    return {"card": os.environ["ARTPIPE_GPU_DEVICE"]} if os.environ.get("ARTPIPE_CARD_UUID") else {}


def flags():
    uuid = os.environ.get("ARTPIPE_CARD_UUID")
    return ["--cuda-device", uuid] if uuid else []


def check_server(stats):
    """ComfyUI reports every visible device, but executes on its first one."""
    uuid = os.environ.get("ARTPIPE_CARD_UUID")
    if not uuid:
        return
    argv = stats.get("system", {}).get("argv", [])
    devices = stats.get("devices") or []
    if "--cuda-device" in argv:
        if argv[argv.index("--cuda-device") + 1:][:1] == [uuid] and len(devices) == 1:
            return
    elif devices:
        # Legacy servers did not record UUIDs. Only a unique model name is evidence.
        import probe
        matches = [card["uuid"] for card in probe.nvidia() if card["name"] in devices[0]["name"]]
        if matches == [uuid]:
            return
    raise ValueError(f"ComfyUI does not identify its active card as {os.environ['ARTPIPE_GPU_DEVICE']} "
                     f"({uuid}). Check ARTPIPE_COMFY_URL or start a separate server on a free port.")
