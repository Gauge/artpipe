"""Artpipe's simple screens. The nodes hold the fields and their texts; the work is in tools/artpipe/comfy_apps.py.

Artpipe loads this folder from its own checkout when it starts ComfyUI, so it always fits the tool. Its modules share names with ComfyUI's,
so the nodes start `art.py` instead of importing it. Nothing here opens a connection; `art.py` talks only to this ComfyUI."""
import contextlib
import functools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

import folder_paths
from nodes import SaveImage

ROOT = Path(__file__).resolve().parents[2]
CHOICES = json.loads(Path(__file__).with_name("choices.json").read_text(encoding="utf-8"))
SESSION = uuid.uuid4().hex


class NotYet(Exception):
    """A plain sentence for the person at the page."""


def art(half, request):
    """Start one half of the work and wait for it. It gets no card, so it can never wait for one that this very prompt holds."""
    from comfy.cli_args import args
    from comfy.model_management import throw_exception_if_processing_interrupted

    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", ARTPIPE_PYTHON=sys.executable, ARTPIPE_PAGE_ADDRESS=f"http://127.0.0.1:{args.port}")
    alone = {"start_new_session": True} if os.name == "posix" else {}
    try:
        child = subprocess.Popen([sys.executable, "-B", str(ROOT / "art.py"), "comfy", "app", half], cwd=ROOT, env=env, text=True,
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **alone)
    except OSError as exc:
        raise NotYet(failed(half, repr(exc))) from exc
    sent = json.dumps({**request, "output": folder_paths.get_output_directory(), "temporary": folder_paths.get_temp_directory()})
    try:
        while True:
            try:
                out, err = child.communicate(sent, timeout=.5)
                break
            except subprocess.TimeoutExpired:
                sent = None
                throw_exception_if_processing_interrupted()
    except BaseException:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM) if alone else child.terminate()
        child.wait()
        raise
    try:
        answer = json.loads(out.strip().splitlines()[-1])
    except (AttributeError, IndexError, ValueError):
        answer = None
    if fits(half, answer):
        return answer
    if isinstance(answer, dict) and answer.get("code") == "page" and isinstance(answer.get("error"), str) and answer["error"]:
        if answer.get("details"):       # that sentence was written for the person at the page; no other error is
            note_down(half, str(answer["details"]))
        raise NotYet(answer["error"])
    raise NotYet(failed(half, f"{out}\nexit {child.returncode}\n{err}"))


def fits(half, answer):
    """Whether this is the finished answer of that half, with everything ComfyUI is about to use."""
    if not isinstance(answer, dict) or answer.get("ok") is not True:
        return False
    if half == "page":
        graph = answer.get("graph")
        return (isinstance(graph, dict) and isinstance(answer.get("last"), str) and answer["last"] in graph
                and all(isinstance(node, dict) and isinstance(node.get("class_type"), str) and node["class_type"] and isinstance(node.get("inputs"), dict)
                        for node in graph.values()))
    files = answer.get("files")
    return (isinstance(files, list) and isinstance(answer.get("note") or "", str)
            and all(isinstance(row, dict) and all(isinstance(row.get(key), str) for key in ("filename", "subfolder", "type")) for row in files))


def failed(half, details):
    return "Artpipe could not do this. Press Run again. If that does not help, " + (
        f"{path} says what went wrong." if (path := note_down(half, details)) else "start ComfyUI again with ./art comfy start.")


def note_down(half, details):
    """The full text for whoever helps, in a log of our own beside ComfyUI's settings. None when it cannot be written."""
    path = Path(folder_paths.get_user_directory(), "artpipe-screens.log")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w" if path.is_file() and path.stat().st_size > 2**20 else "a", encoding="utf-8") as log:
            log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {half}\n{details.strip()}\n\n")
    except OSError:
        return None
    return path


def _page(node, **fields):
    answer = art("page", {**fields, "prefix": f"{node}.artpipe."})
    return {"result": ([answer["last"], 0],), "expand": answer["graph"]}


def said(work):
    """The simple screen shows no message of a failed node, only that it failed. So a plain sentence goes on to the result instead."""
    @functools.wraps(work)
    def go(*args, **kwargs):
        try:
            return work(*args, **kwargs)
        except NotYet as exc:
            return (exc,)
    return go


class Generate:
    DESCRIPTION = "Generates several pictures from your words. Pick the one you like."
    CATEGORY = "Artpipe"
    FUNCTION = "go"
    RETURN_TYPES = ("ARTPIPE_PAGE",)
    RETURN_NAMES = ("pictures",)

    @classmethod
    def IS_CHANGED(cls, **fields):
        return float("nan")     # Run always runs: a file that was missing may be there now

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "words": ("STRING", {"multiline": True, "default": "", "placeholder": "A lighthouse on a cliff at sunset, small boats below",
                                 "tooltip": "Say in plain sentences what the picture shows."}),
            "kind": (list(CHOICES["kinds"]), {"tooltip": "How the picture should look."}),
            "shape": (list(CHOICES["shapes"]), {"tooltip": "Square, tall like a poster, or wide like a screen."}),
            "behind": (list(CHOICES["behind"]), {"tooltip": "What is behind the subject: what your words say, or nothing, for a game or a collage."}),
            "how_many": ("INT", {"default": 4, "min": 1, "max": CHOICES["most"], "tooltip": "How many different pictures you get to choose from."}),
            "number": ("INT", {"default": 1, "min": 0, "max": 2**32 - 1 - CHOICES["most"], "control_after_generate": True,
                               "tooltip": "The same words with the same number give the same pictures again."}),
        }, "hidden": {"node": "UNIQUE_ID"}}

    @said
    def go(self, node, **fields):
        return _page(node, app="generate", **fields)


def picture_file(picture, node, prompt):
    """The file as it is, not a copy of its pixels."""
    source = prompt.get(str(prompt[node]["inputs"]["picture"][0]), {})
    if source.get("class_type") == "LoadImage":
        return str(folder_paths.get_annotated_filepath(source["inputs"]["image"]))
    files = SaveImage().save_images(picture[:1], "artpipe/given/picture")["ui"]["images"]
    return str(Path(folder_paths.get_output_directory(), files[0]["subfolder"], files[0]["filename"]))


class Change:
    DESCRIPTION = "Changes one thing in a picture and keeps the rest. Pick the one you like."
    CATEGORY = "Artpipe"
    FUNCTION = "go"
    RETURN_TYPES = ("ARTPIPE_PAGE",)
    RETURN_NAMES = ("pictures",)

    @classmethod
    def IS_CHANGED(cls, **fields):
        return float("nan")     # Run always runs: a file that was missing may be there now

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "picture": ("IMAGE", {"tooltip": "The picture to change. Your file stays as it is."}),
            "words": ("STRING", {"multiline": True, "default": "", "placeholder": "Put a cat on the chair",
                                 "tooltip": "Say one change in a plain sentence and name anything nearby that should stay as it is."}),
            "how_many": ("INT", {"default": 4, "min": 1, "max": CHOICES["most"], "tooltip": "Each run makes this many pictures to choose from."}),
            "number": ("INT", {"default": 1, "min": 0, "max": 2**32 - 1 - CHOICES["most"], "control_after_generate": True,
                               "tooltip": "With the same wish, reuse this number for the same pictures or change it to try others."}),
        }, "optional": {
            "strength": ("INT", {"default": 100, "min": 10, "max": 100, "step": 1, "display": "slider",
                                 "tooltip": "Move only this slider and press Run to keep the same pictures. It works well for light and colour, and makes new things partly see-through."}),
        }, "hidden": {"node": "UNIQUE_ID", "prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    @said
    def go(self, picture, node, prompt, extra_pnginfo=None, **fields):
        from server import PromptServer

        workflow = (extra_pnginfo or {}).get("workflow") or {}
        saved = next((row for row in workflow.get("nodes", []) if str(row.get("id")) == str(node)), {})
        # ComfyUI serializes the number's after-run control immediately after the number widget.
        values = saved.get("widgets_values", [])
        automatic = isinstance(values, list) and len(values) > 3 and values[3] in ("randomize", "increment", "decrement")
        client = PromptServer.instance.client_id or ""
        return _page(node, app="change", picture=picture_file(picture, node, prompt),
                     change_session=f"{SESSION}/{client}/{workflow.get('id', '')}", automatic_number=automatic, **fields)


class CutOut:
    DESCRIPTION = "Cuts something out of a picture and leaves the rest transparent."
    CATEGORY = "Artpipe"
    FUNCTION = "go"
    RETURN_TYPES = ("ARTPIPE_PAGE",)
    RETURN_NAMES = ("cutout",)

    @classmethod
    def IS_CHANGED(cls, **fields):
        return float("nan")     # Run always runs: a file that was missing may be there now

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "picture": ("IMAGE", {"tooltip": "The picture to cut from. It is not changed."}),
            "what": ("STRING", {"multiline": True, "default": "", "placeholder": "the red chair",
                                "tooltip": "Name what to cut out, with commas between several things, or leave this empty to cut out what stands in front."}),
        }, "hidden": {"node": "UNIQUE_ID", "prompt": "PROMPT"}}

    @said
    def go(self, picture, what, node, prompt):
        from comfy import memory_management, model_management

        cpu = model_management.cpu_mode()
        if what.strip(" ,\n") and (cpu or not memory_management.aimdo_enabled):
            raise NotYet("Finding a thing by its name does not work on this computer. "
                         "Leave that field empty to cut out what stands in front.")
        return _page(node, app="cutout", picture=picture_file(picture, node, prompt), what=what, cpu=cpu)


class SavePicture(SaveImage):
    """ComfyUI's own way to save, with the graph of this one picture as the recipe in the file."""
    CATEGORY = "Artpipe/inside"
    OUTPUT_NODE = False
    FUNCTION = "go"
    RETURN_TYPES = ("STRING",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "filename_prefix": ("STRING",), "recipe": ("STRING",)}}

    def go(self, images, filename_prefix, recipe):
        return (self.save_images(images, filename_prefix, prompt=json.loads(recipe))["ui"]["images"][0]["filename"],)


class PageDone:
    CATEGORY = "Artpipe/inside"
    FUNCTION = "go"
    RETURN_TYPES = ("ARTPIPE_PAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"page": ("STRING",)}}

    def go(self, page, **files):
        return (page,)


class Result:
    DESCRIPTION = "Keeps the result in Artpipe's folder and shows it."
    CATEGORY = "Artpipe"
    FUNCTION = "go"
    OUTPUT_NODE = True
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"from_artpipe": ("ARTPIPE_PAGE", {"tooltip": "What Generate, Change or Cut out made."})}}

    def go(self, from_artpipe):
        from comfy_execution.utils import get_executing_context

        context = get_executing_context()
        try:
            if isinstance(from_artpipe, NotYet):
                raise from_artpipe
            answer = art("keep", {"page": from_artpipe, "prompt": context.prompt_id if context else None})
        except NotYet as exc:
            return {"ui": {"text": [str(exc)]}}
        note = {"text": [answer["note"]]} if answer.get("note") else {}
        images = {"images": answer["files"]}
        return {"ui": {**images, **note}}


NODE_CLASS_MAPPINGS = {"ArtpipeGenerate": Generate, "ArtpipeCutOut": CutOut, "ArtpipeChange": Change, "ArtpipeResult": Result,
                       "ArtpipeSavePicture": SavePicture, "ArtpipePageDone": PageDone}
NODE_DISPLAY_NAME_MAPPINGS = {"ArtpipeGenerate": "Generate", "ArtpipeCutOut": "Cut out", "ArtpipeChange": "Change", "ArtpipeResult": "Result",
                              "ArtpipeSavePicture": "Save one picture", "ArtpipePageDone": "Pictures done"}
