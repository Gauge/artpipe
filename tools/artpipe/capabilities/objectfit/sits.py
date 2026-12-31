"""How a thing sits on the figure. The steps ask for these words and never for the name of a garment.

foot: closed round a foot and as much of the leg as it reaches. hand: closed round a hand. forearm: round a forearm, the hand comes out.
shoulders: a shell that lies on the shoulders and on another layer. ring: closed round the trunk, stiff.
In a trim map `wrist` and `shaft` say at which end the lower layer runs into the upper one: at the hand, or at the leg."""
from capabilities.wardrobe import old_lists


def sits(kind):
    return old_lists.KINDS.get(kind, kind)


def trims(rules):
    """The trim map of a layer, {lower layer: end}, in the words above."""
    return {name: sits(end) for name, end in rules.items()} if isinstance(rules, dict) else rules
