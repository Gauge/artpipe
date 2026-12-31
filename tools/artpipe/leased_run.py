"""Run a block benchmark at bench priority. Each case takes its own GPU ticket."""


def run(art_main, doc: dict, *, priority: int = 1):
    import broker_runner
    import edit_recipe
    with broker_runner.group(), edit_recipe.joined():
        try:
            return art_main.run(doc, priority=priority)
        except ConnectionRefusedError as exc:
            raise RuntimeError("ComfyUI is not running (connection refused): start the shared server with "
                               "./art comfy start, then run the bench again") from exc
