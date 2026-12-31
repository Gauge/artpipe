"""A model with settings for tests that need some picture from words, since a brief without one makes no job."""
SETTINGS = {"steps": 12, "sampler": "euler", "scheduler": "simple", "size": [1024, 1024]}
KLEIN = {"engine": "klein", **SETTINGS}
SAMPLING = {k: v for k, v in KLEIN.items() if k != "size"}      # for a workflow, whose picture has a size
SDXL = {"engine": "sdxl", "steps": 28, "cfg": 5, "sampler": "dpmpp_2m", "scheduler": "karras", "size": [1024, 1024]}
WIDE = {**KLEIN, "size": [1280, 720]}


def made_by(engine="sdxl", **recipe):
    """Context: every picture a repair works on was made by this model."""
    from unittest import mock

    import own_model
    return mock.patch.object(own_model.Finder, "__call__", lambda self, source: ({"engine": engine, **recipe}, None))
