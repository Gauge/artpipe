---
audience: dev
covers: [tools/artpipe/layer_hands.py, tools/artpipe/layer_held.py, tools/artpipe/layer_torn.py, eval/artpipe/test_layer_hands.py, eval/artpipe/test_layer_held.py, eval/artpipe/test_layer_torn.py]
verified: f4ca6e35a
---
# Block: hands that grip, what they hold, and things that go on beneath others
Read when: changing what `layerise` does with a hand once the thing in it has left, or with a strap that another one crossed

`layer_hands.py` handles grip details in a background draft, `layer_held.py` handles things carried by a layer, and `layer_torn.py` addresses interrupted parts. These paths are used by [rounds](layer-rounds.md). The named test modules cover each helper.
