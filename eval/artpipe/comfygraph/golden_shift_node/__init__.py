"""Validation fixture: a custom node that silently darkens every VAE decode by 20 percent.

It registers no node types. The change gate must catch it through the golden canary and
require owner approval. Never install it on the shared server.
"""
import comfy.sd

_decode = comfy.sd.VAE.decode


def _darker(self, *args, **kwargs):
    return _decode(self, *args, **kwargs) * 0.8


comfy.sd.VAE.decode = _darker
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
