"""Extract prompt-specific evidence without dumping graphs, inputs or tracebacks."""

import re
import time
from urllib.parse import urlsplit

import comfy_server as server
from runs import Run

OPTIONS = {
    "cuda_oom": ["Reduce batch_size or resolution", "Check free VRAM with ./art host", "Use an offload profile"],
    "missing_node": ["Check the node import log", "Install the supplying pack with ./art comfy node add"],
    "missing_model": ["Run ./art doctor --job JOB and the fix_cmd it names",
                      "Check the loader filename with ./art models NAME --local"],
    "dtype_mismatch": ["Check loader precision and device support", "Try a compatible weight dtype"],
    "shape_mismatch": ["Check model, encoder and VAE compatibility", "Check input and mask dimensions"],
    "nan_or_black": ["Inspect the output", "Check model and VAE precision or try higher precision"],
    "timeout": ["Check this prompt in /queue and /history before retrying"],
    "server_down": ["Check ./art comfy health and the startup log", "Start ComfyUI with ./art comfy start"],
    "invalid_enum": ["Check the live choices in /object_info for this input"],
    "type_mismatch": ["Check link types and input values in /object_info"],
    "interrupted": ["Check prompt history before resubmitting"],
}
PATTERNS = (
    ("cuda_oom", r"outofmemoryerror|cuda.*(?:out of memory|alloc)|allocation on device|cublas_status_alloc_failed|\boom\b"),
    ("missing_node", r"missing_node_type|class_type|custom node.*missing|node .*?(?:not found|does not exist)|unknown node|missing node"),
    ("missing_model", r"missing model|model.*(?:not found|missing|does not exist)|(?:ckpt|unet|vae|clip|lora|model|control_net|bg_removal)_name.*not in|(?:safetensors|\.gguf|\.ckpt).*not in|no such file.*(?:safetensors|\.gguf|\.ckpt)|model directory found|\.(?:safetensors|onnx|gguf|ckpt)\b[^.]*not found"),
    ("dtype_mismatch", r"dtype|scalar type|input type.*(?:weight|bias) type|expected (?:half|float|bfloat16)"),
    ("shape_mismatch", r"shape|size mismatch|dimension|sizes of tensors|expected .*channels"),
    ("nan_or_black", r"\bnans?\b|non-finite|black (?:image|output)|(?:image|output) is black|invalid value encountered"),
    ("timeout", r"timeout|timed out|shared queue not cancelled"),
    ("server_down", r"connection (?:refused|reset)|remote end closed|server down|comfyui (?:offline|refused the connection|process exited)"),
    ("invalid_enum", r"value_not_in_list|value not in list"),
    ("type_mismatch", r"invalid_input_type|return_type_mismatch|type mismatch"),
    ("interrupted", r"interrupted"),
)


def diagnose(message, *, kind="", node_id=None, class_type=None, details="", cause=None):
    text = " ".join((kind, message, details))
    cause = cause or next((c for c, pattern in PATTERNS if re.search(pattern, text, re.I)), "unknown")
    result = dict(cause=cause, node_id=node_id, class_type=class_type, message=message,
                  options=OPTIONS.get(cause, ["Inspect error.log and the saved API graph"]))
    if kind:
        result["type"] = kind
    if details:
        result["details"] = details[:500]
    return result


def rejection(payload):
    """HTTP 400 usually has no prompt ID. Keep node details at submission time."""
    for key, row in payload.get("node_errors", {}).items():
        if row.get("errors"):
            item = row["errors"][0]
            return diagnose(item.get("message", ""), node_id=key, class_type=row.get("class_type"),
                            kind=item.get("type", ""), details=item.get("details", ""))
    error = payload.get("error", {})
    if isinstance(error, str):
        return diagnose(error)
    extra = error.get("extra_info", {})
    return diagnose(error.get("message", "Prompt rejected"), kind=error.get("type", ""),
                    node_id=extra.get("node_id"), class_type=extra.get("class_type"),
                    details=error.get("details", ""))


def history_error(history):
    status = history.get("status", {})
    for event, data in reversed(status.get("messages", [])):
        if event in ("execution_error", "execution_interrupted"):
            return diagnose(data.get("exception_message", event), kind=data.get("exception_type", event),
                            node_id=data.get("node_id"), class_type=data.get("node_type"))
    if history.get("node_errors") or history.get("error"):
        return rejection(history)


def interrupted(history):
    """Whether this prompt was stopped while it ran: by our cancel, or by anyone who pressed stop in ComfyUI."""
    ends = [event for event, _ in history.get("status", {}).get("messages", []) if event in ("execution_error", "execution_interrupted")]
    return ends[-1:] == ["execution_interrupted"]


def last_graph(record):
    row = record.current or (record.state["steps"] or [{}])[-1]
    return row, (row.get("graphs") or [{}])[-1]


def status_probe(record, budget):
    """(evidence, facts for the caller) of the last graph. A prompt ID goes only to the server that drew it. Without an
    answer the saved evidence stands. `server_notice` without `server` means that asking again cannot help."""
    _, graph = last_graph(record)
    if graph.get("endpoint") == "sandbox" or not (graph.get("prompt_id") or graph.get("sandbox_prompt_id")):
        return triage(record.root, record), {}
    config = record.state.get("config") or {}
    name = (config.get("roles") or {}).get("generate")
    drew = ((config.get("endpoints") or {}).get(name) or {}).get("url")
    host = f"{server.COMFY['host']}:{server.COMFY['port']}"
    if drew and drew.rstrip("/") != server.URL.rstrip("/"):
        facts = {"server_notice": f"This run was drawn on {_host(drew)}. The server set now is {host} and was not asked. "
                                  "Showing the saved state."}
    elif not server.COMFY["terms_ok"]:
        facts = {"server_notice": f"The terms of {host} are not recorded, so it was not asked. Showing the saved state."}
    elif time.monotonic() >= budget.deadline:
        facts = {"server": host, "server_notice": f"No time left to ask {host}. Showing the saved state."}
    else:
        try:
            return budget.call(triage, record.root, record, need_reply=True), {"server": host}
        except server.OFFLINE:
            facts = {"server": host, "server_notice": f"No reply from {host}. Showing the saved state."}
    return triage(record.root, record, ask=False), facts


def _host(url):
    """Host and port of a saved address, without anything else it may carry."""
    try:
        parts = urlsplit(url)
        return f"{parts.hostname}:{parts.port or (443 if parts.scheme == 'https' else 80)}"
    except ValueError:
        return "another server"


def triage(root, target, *, ask=True, need_reply=False):
    record = target if isinstance(target, Run) else None
    if record is None and ("/" in target or (root / "output/artpipe" / target).is_dir()):
        record = Run(root, target)
    saved = None
    sandbox = False
    if record:
        row, graph = last_graph(record)
        sandbox = graph.get("endpoint") == "sandbox"
        key = graph.get("prompt_id") or graph.get("sandbox_prompt_id")
        saved = graph.get("diagnosis")
        if not saved and row.get("errors"):
            item = row["errors"][0]
            saved = diagnose(item["message"], node_id=item.get("node_id"), class_type=item.get("class_type"),
                             cause=item["cause"])
        if not saved and record.state.get("error"):
            saved = diagnose(record.state["error"])
        if not saved and "black image" in row.get("result", {}).get("warnings", []):
            saved = diagnose("black image")
    else:
        key = target
    result = {"ok": True, "prompt_id": key}
    if sandbox:
        status = "success" if graph.get("sandbox_completed") else "error" if saved else "unknown"
        return {**result, **(saved or {"cause": None}), "prompt_status": status, "log_tail": []}
    evidence = None
    if key and ask:
        if not re.fullmatch(r"[\w-]+", key):
            raise ValueError("Expected a run, manifest or prompt ID")
        try:
            state, history = server.prompt_state(key)
            result["prompt_status"] = state
            if history:
                evidence = history_error(history)
            elif state == "unknown" and not saved:
                result["ok"] = False
                evidence = diagnose("No history for this prompt. Check /queue or the saved manifest.")
        except server.OFFLINE as exc:
            if need_reply and not server.stopped(exc):   # a stopped local server is an answer: it lost the prompt
                raise
            if server.stopped(exc):
                result["prompt_status"] = "unknown"
            if saved:
                result["history_error"] = str(exc)
            else:
                result["ok"] = False
                evidence = diagnose(str(exc), cause="timeout" if isinstance(exc, TimeoutError) else "server_down")
    # The server log explains a ComfyUI prompt; a direct worker's failure is in the run's error.log.
    return {**result, **(evidence or saved or {"cause": None}), "log_tail": server.tail() if key else []}
