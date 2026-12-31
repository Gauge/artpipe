"""Fresh scenes with measured caster and receiver ownership."""

from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import layer_own
import layer_shadow
import layer_shadow_plate
import layer_tree
import layerset
from layer_check import move_preview
from layer_cleanup import rest_error
from layer_mirror import fit
from layer_shadow_casters import assign
from capabilities.layershadow import plan as shadow_plan, run as shadow_run


def mirrored_scene():
    y, x = np.mgrid[:156, :160]
    foot = 82
    silhouette = ((y >= 19) & (y < 63) & (abs(x - 71 - (y - 40) * .13) < 13 - (y - 19) * .1))
    silhouette |= (y >= 63) & (y < foot) & (abs(x - 73) < 21)
    silhouette |= (y > 33) & (y < 51) & (x >= 70) & (x < 98)
    target = np.zeros_like(silhouette)
    target[foot:] = silhouette[2 * foot - y.shape[0]:foot][::-1]
    wall = np.stack([160 + y * .12, 168 + y * .1, 173 + y * .08], axis=-1)
    floor = np.stack([41 + 18 * np.sin(y * .095), 72 + 16 * np.sin(y * .095), 106 + 14 * np.sin(y * .095)], axis=-1)
    clean = np.dstack([np.where((y < foot)[..., None], wall, floor).round().astype(np.uint8), np.full(y.shape, 255, np.uint8)])
    paint = np.stack([184 + x % 17 * 2, 102 + y % 13 * 4, 52 + x % 12 * 6], axis=-1)
    clean[silhouette, :3] = paint[silhouette]
    drawn = clean.copy()
    reflected_colour = np.zeros_like(paint)
    reflected_colour[foot:] = paint[2 * foot - y.shape[0]:foot][::-1]
    drawn[target, :3] = np.rint(clean[target, :3] * .54 + reflected_colour[target] * .46)
    return drawn, clean, silhouette, target, foot


def shadow_scene():
    y, x = np.mgrid[:126, :172]
    positions = [(36, 48), (40, 71)]
    things, casts = [], []
    for i, (left, foot) in enumerate(positions):
        shape = (abs(x - left) <= 5) & (y >= foot - (27 + 2 * i)) & (y <= foot)
        elongation = x - left
        wave = (y - foot - .20 * elongation)
        cast = (elongation >= 4) & (elongation <= 92) & (abs(wave) < np.minimum(15, 6 + elongation * .14))
        cast &= (x < 74) | (x > 79)
        things.append((f"lantern_{i + 1}", shape, [left, foot]))
        casts.append(cast)
    no_caster = (x > 120) & (x < 134) & (y > 10) & (y < 21)
    return things, casts, no_caster


def test_mirror_detaches_a_merged_caster_and_keeps_exact_colour():
    drawn, clean, actor, expected, foot = mirrored_scene()
    rows = [{"name": "figurine", "role": "object", "mask": actor | expected}]
    found, plate, _ = layer_shadow_plate.reflections(drawn, clean, rows)
    assert len(found) == 1
    assert abs(found[0]["mirror_line"] - foot) <= 2
    mask = found[0]["mask"] > 0
    assert (mask & expected).sum() / expected.sum() > .98
    assert np.array_equal(plate[~expected], drawn[~expected])
    assert np.max(np.abs(plate[expected, :3].astype(int) - clean[expected, :3])) <= 1

    stack = layerset.LayerSet(drawn.shape[1], drawn.shape[0])
    receiver = drawn.copy()
    receiver[actor | expected] = 0
    combined = drawn.copy()
    combined[~(actor | expected)] = 0
    stack.add("table", receiver, role="background")
    stack.add("figurine", combined, role="element")
    facts, missing = layer_shadow_plate.split_normal(stack, drawn, plate, found)
    assert not missing and facts[0]["reassigned_pixels"] >= .95 * expected.sum()
    layer_shadow.attach_tree(stack, facts, role="reflection")
    assert rest_error(stack, drawn)["ok"]
    assert np.count_nonzero(stack.get("figurine").alpha[expected]) <= .05 * expected.sum()
    assert layer_tree.row_map(stack.tree)[facts[0]["name"]]["on"] == "table"
    new_tree, _, _ = layer_tree.apply(stack.tree, [], [{"drop": "figurine"}])
    assert list(layer_tree.row_map(new_tree)) == ["table"]


def test_well_shaped_caster_with_no_mirror_is_not_split():
    _, clean, actor, _, _ = mirrored_scene()
    assert fit(clean, actor) is None


def test_mirror_contact_stays_fixed_under_foreshortening():
    drawn, clean, actor, original, foot = mirrored_scene()
    scale = .65
    height = round((drawn.shape[0] - foot) * scale)
    mapped = foot + np.floor(np.arange(height) / scale).astype(int)
    shortened = clean.copy()
    shortened[foot:foot + height] = drawn[mapped]
    expected = np.zeros_like(actor)
    expected[foot:foot + height] = original[mapped]
    found = fit(shortened, actor | expected)
    assert found is not None and abs(found["line"] - foot) <= 2
    assert abs(found["scale"] - scale) <= .12
    assert (found["support"] & expected).sum() / (found["support"] | expected).sum() > .9


def test_removal_edit_restores_the_outline_beyond_the_mirror_hint():
    source, edit, actor, solid_mirror, foot = mirrored_scene()
    blurred = ndimage.gaussian_filter(solid_mirror.astype(float), 2.2)
    blurred[:foot] = 0
    rim = (blurred > .06) & ~solid_mirror
    source[rim, :3] = np.rint(edit[rim, :3] + 65 * blurred[rim, None]).astype(np.uint8)
    # This unrelated edit is outside the mirrored area and must not get a layer.
    unrelated = np.s_[foot + 10:foot + 20, 120:137]
    edit[unrelated][:, :, :3] += 45
    rows = [{"name": "figurine", "role": "object", "mask": actor, "contact": [73, foot]}]
    found, plate, _ = layer_shadow_plate.reflections(source, edit, rows, proposal=solid_mirror)
    assert len(found) == 1
    assert np.max(np.abs(plate[rim, :3].astype(int) - edit[rim, :3])) <= 2
    np.testing.assert_array_equal(plate[unrelated], source[unrelated])


def test_standalone_reflection_uses_one_plate_for_the_mirror_and_hidden_receiver():
    drawn, edited, actor, reflection, _ = mirrored_scene()
    y = np.where(actor)[0]
    edited[actor] = edited[y, 0]
    plate, subject = drawn.copy(), drawn.copy()
    plate[actor | reflection] = 0
    subject[~(actor | reflection)] = 0
    stack = layerset.LayerSet(drawn.shape[1], drawn.shape[0])
    stack.add("table", plate, role="background")
    stack.add("figurine", subject, role="element")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        Image.fromarray(drawn).save(root / "source.png")
        Image.fromarray(edited).save(root / "plate.png")
        stack.save(root / "input")
        step = {"input": "source.png", "layerset": "input/layerset.json", "effect": "reflection",
                "clean_plate": "plate.png", "removed_caster": "figurine",
                "clean_plate_origin": {"engine": "klein", "seed": 10}}
        shadow_plan.validate(step)
        result = layerset.load(shadow_run.run(step, root / "result", lambda path: root / path, None))
        assert rest_error(result, drawn)["ok"]
        assert not result.validate()
        assert np.count_nonzero(result.get("figurine").alpha[reflection]) <= .05 * reflection.sum()
        assert any(r.get("of") == "figurine" and r.get("on") == "table" for r in result.tree["parts"])
        table = result.get("table")
        np.testing.assert_array_equal(table.rgba[actor], edited[actor])
        np.testing.assert_array_equal(table.completed, actor)
        assert table.ways == [{"engine": "klein", "seed": 10, "way": "caster_reflection_removal", "plate": "plate.png"}]
        report = json.loads((root / "result/shadows.json").read_text())
        offer = report["evidence"]["hidden_offers"][0]
        assert offer["pixels"] == actor.sum() == offer["applied_pixels"]
        assert (root / "result" / offer["image"]).is_file()


def test_hidden_offer_recovers_a_missed_caster_rim_without_changing_rest():
    source = np.full((24, 34, 4), 255, np.uint8)
    source[..., :3] = [100, 127, 147]
    source[7:15, 11:22, :3] = [151, 63, 54]
    actor = np.zeros(source.shape[:2], bool)
    actor[7:15, 12:22] = True
    edge = np.zeros_like(actor)
    edge[7:15, 11] = True
    stack = layerset.LayerSet(34, 24)
    receiver, subject = source.copy(), source.copy()
    receiver[actor] = 0
    subject[~actor] = 0
    stack.add("floor", receiver, role="background")
    stack.add("pot", subject, role="element")
    offer = np.zeros_like(source)
    offer[actor | edge] = [100, 127, 147, 255]
    rows = [{"name": "mirror", "caster": "pot", "hidden_offer": offer, "caster_edge": edge}]
    facts = [{"support_name": "mirror", "receiver": "floor"}]
    with TemporaryDirectory() as dest:
        handed = layer_shadow_plate.handoff_hidden(stack, rows, facts, Path(dest), {"way": "caster_reflection_removal"})
    assert handed[0]["caster_edge_pixels"] == edge.sum()
    assert rest_error(stack, source)["ok"]
    assert not stack.validate(), stack.validate()
    assert (stack.get("pot").alpha[edge] > 0).all()
    np.testing.assert_array_equal(stack.get("floor").rgba[actor | edge], offer[actor | edge])
    np.testing.assert_array_equal(stack.get("floor").completed, actor)


def test_whole_caster_edit_offers_hidden_paint_without_claiming_unrelated_texture():
    _, original, actor, _, _ = mirrored_scene()
    edited = original.copy()
    edited[actor] = edited[np.where(actor)[0], 0]
    edited[101:135, 65:86, :3] += 35
    rows = [{"name": "figurine", "role": "object", "mask": actor}]
    found, plate, offers = layer_shadow_plate.reflections(original, edited, rows, removed_caster="figurine")
    assert not found
    np.testing.assert_array_equal(plate, original)
    assert len(offers) == 1 and offers[0]["name"] is None
    np.testing.assert_array_equal(offers[0]["hidden_offer"][actor], edited[actor])


def test_unpainted_receiver_stays_open_when_the_observed_mirror_moves():
    drawn, _, actor, reflection, _ = mirrored_scene()
    plate, subject = drawn.copy(), drawn.copy()
    plate[actor | reflection] = 0
    subject[~(actor | reflection)] = 0
    stack = layerset.LayerSet(drawn.shape[1], drawn.shape[0])
    stack.add("table", plate, role="background")
    stack.add("figurine", subject, role="element")
    rows = [{"name": "mirror", "role": "reflection", "caster": "figurine", "mask": reflection,
             "from_caster": reflection, "receiver_open": reflection}]
    facts, missing = layer_shadow_plate.split_normal(stack, drawn, drawn, rows)
    assert not missing and facts[0]["open_pixels"] == reflection.sum()
    assert rest_error(stack, drawn)["ok"]
    assert not stack.get("table").alpha[reflection].any()
    assert not stack.get("figurine").alpha[reflection].any()


def test_layerfind_returns_reflected_pixels_to_the_receiving_surface():
    source, _, actor, mirror, _ = mirrored_scene()
    mixed = actor | mirror
    depth = np.where(actor, .28, np.indices(actor.shape)[0] / 180).astype(np.float32)
    inputs = [{"name": "table", "word": "table", "role": "scene", "source": "caller", "score": .9, "mask": (~mixed).astype(float)},
              {"name": "figurine", "word": "figurine", "role": "object", "source": "caller", "score": .99, "mask": mixed.astype(float)},
              {"word": "reflection", "role": "reflection", "source": "caller", "score": .99, "mask": mixed.astype(float)}]
    rows, _, _ = layer_own.settle(source[..., :3], inputs, depth)
    reflection = next(r for r in rows if r["role"] == "reflection")
    caster = next(r for r in rows if r["name"] == reflection["of"])
    solids = [r["mask"] for r in rows if r["role"] != "reflection"]
    assert np.all(np.sum(solids, axis=0) == 1)
    assert (reflection["mask"] & mirror).sum() > .9 * mirror.sum()
    assert (caster["mask"] & mirror).sum() < .1 * mirror.sum()


def test_receiver_split_preserves_logical_cast_and_dropping_caster():
    things, casts, orphan = shadow_scene()
    support = np.logical_or.reduce([*casts, orphan])
    pieces, direction = assign(support, things, direction=[1, .2])
    expected = {name: set(np.flatnonzero(m)) for (name, _, _), m in zip(things, casts, strict=True)}
    named = {name: mask for name, mask in pieces if name is not None}
    assert np.all(np.sum([m for _, m in pieces], axis=0) == support)
    assert direction is not None
    for name, mask in named.items():
        got = set(np.flatnonzero(mask))
        assert len(got & expected[name]) / len(got | expected[name]) > .76
        assert (mask[:, 80:]).any() and (mask[:, :74]).any()
    assert set(named) == set(expected)
    assert not any((m & orphan).any() for m in named.values())

    y, x = np.indices(support.shape)
    clean = np.dstack([np.broadcast_to([181, 170, 151], (*support.shape, 3)), np.full(support.shape, 255)]).astype(np.uint8)
    clean[:, 74:, :3] = [106, 135, 149]
    drawn = clean.copy()
    drawn[support, :3] = np.rint(clean[support, :3] * .62).astype(np.uint8)
    stack = layerset.LayerSet(support.shape[1], support.shape[0])
    for name, mask in (("brick", x < 74), ("slate", x >= 74), *((n, m) for n, m, _ in things)):
        image = drawn.copy()
        image[..., 3] = mask * 255
        stack.add(name, image, role="background" if name in ("brick", "slate") else "element")
    rows = [{"name": f"cast_{i}", "role": "shadow", "caster": name, "mask": mask}
            for i, (name, mask) in enumerate(pieces)]
    stack, facts = layer_shadow.split(stack, drawn, layer_shadow.on_receivers(stack, rows), clean_plate=clean)
    layer_shadow.attach_tree(stack, facts)
    assert rest_error(stack, drawn)["ok"]
    for name in named:
        owned = [f for f in facts if f["caster"] == name]
        assert {f["receiver"] for f in owned} == {"brick", "slate"}
        assert len({f["cast_id"] for f in owned}) == 1
    tree, _, _ = layer_tree.apply(stack.tree, [], [{"drop": "lantern_1"}])
    assert not any(p.get("of") == "lantern_1" for p in tree["parts"])
    assert any(p.get("of") == "lantern_2" for p in tree["parts"])


def test_cast_direction_is_inferred_from_distinct_ground_contacts():
    things, casts, _ = shadow_scene()
    # Use two separated lanes from the same three-dimensional lighting setup.
    zones = [m & (np.indices(m.shape)[1] < 59) for m in casts]
    support = np.logical_or.reduce(zones)
    _, direction = assign(support, things)
    assert direction is not None
    assert np.dot(direction, [1., .2]) > .98


def test_an_individual_cast_axis_bridges_a_gap_without_guessing_a_common_light():
    y, x = np.mgrid[:80, :128]
    actor = (abs(x - 26) < 6) & (y >= 14) & (y <= 42)
    bystander = (abs(x - 88) < 5) & (y >= 34) & (y <= 52)
    polygon = abs(y - (42 + .22 * (x - 26))) < 5
    left = polygon & (x >= 32) & (x < 45)
    right = polygon & (x >= 51) & (x < 72)
    stray = (x <= 12) & (y > 65)
    pieces, direction = assign(left | right | stray, [('actor', actor, [26, 42]), ('bystander', bystander, [88, 52])])
    assert direction is None
    named = next(mask for name, mask in pieces if name == 'actor')
    np.testing.assert_array_equal(named, left | right)
    assert not any(name == 'bystander' for name, _ in pieces)


def test_move_sheet_marks_unpainted_reveal_without_marking_original_transparency():
    pixels = np.zeros((18, 36, 4), np.float32)
    pixels[:, 24:] = 1
    original_alpha = np.zeros(pixels.shape[:2], np.float32)
    original_alpha[:, 12:] = 1
    showing, open_area = move_preview(pixels, original_alpha)
    assert open_area
    np.testing.assert_array_equal(showing[0, 0], [1, 0, 1])
    np.testing.assert_array_equal(showing[0, 25], [1, 1, 1])
    assert not np.array_equal(showing[0, 14], [1, 0, 1])


def load_tests(loader, tests, pattern):
    import unittest

    return unittest.TestSuite(unittest.FunctionTestCase(test) for name, test in globals().items() if name.startswith("test_"))
