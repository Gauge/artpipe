"""Give the clothes of a figure their skin weights and write a new .blend.

python tools/artpipe/dress_weights.py FIGURE.blend OUT.blend --body Body --garments Trousers,Shirt,Boots,Coat
    [--skirts Robe] [--chains Coat=8x4]

Name the garments from the inside out. The body must already have good weights; the clothes may have any or none.
Distances are metres: a body that is not 0.3 to 5 m high, or has no weights, is refused.
A skirt's hem follows the shin and not the foot. `--chains` hangs extra bones (chains x bones in each) from the
waist for an engine that swings them. Without such an engine leave them out: they would only stand still."""
import argparse
import json
import tempfile
from pathlib import Path

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

import cloth_bones
from biped import canonical
from cloth_weights import dress
from spatial import run_blender

LOW, HIGH = .3, 5.  # metres a body may be high
WAIST = .32       # the chains start this share of the way from the hip joints to the shoulders


def below(parents, start):
    """Every bone that hangs from `start`, itself included."""
    got = {start}
    for _ in parents:
        got |= {i for i, p in enumerate(parents) if p in got}
    return sorted(got)


def roles_of(bones):
    out = {}
    for i, b in enumerate(bones):
        out.setdefault(canonical(str(b)), i)
    return out


def hem_follows(roles, parents):
    """A map of bones: whatever hangs from the shin passes its pull to the shin."""
    out = np.eye(len(parents))
    for side in "lr":
        shin = roles.get(f"lowerleg{side}")
        if shin is not None:
            for i in below(parents, shin):
                out[i] = 0
                out[i, shin] = 1
    return out


def checked_body(name, p, w):
    """Refuse a body the distances or the weights do not fit. Returns how many of its points have no weight."""
    height = float(np.ptp(p[:, 2])) if len(p) else 0.
    if not LOW <= height <= HIGH:
        raise ValueError(f"{name} is {height:.3g} m high. All distances here are metres, so a body must be {LOW} to {HIGH:g} m high. Scale the figure first")
    bare = int((w.sum(1) < 1e-4).sum())
    if bare == len(p):
        raise ValueError(f"{name} has no weights for the bones of its skeleton, so the clothes would hang on nothing. Give the body weights first")
    return bare


def chain_net(p, t, weights, heads, roles, parents, columns, count):
    need = {"hips", "upperlegl", "upperlegr", "upperarml", "upperarmr"} - set(roles)
    if need:
        raise ValueError(f"The skeleton lacks {', '.join(sorted(need))}, so no chains can be hung")
    arms = [i for s in "lr" for i in below(parents, roles[f"upperarm{s}"])]
    loose = np.clip(1 - 2 * weights[:, arms].sum(1), 0, 1)
    hips, chest = (heads[[roles[f"{n}l"], roles[f"{n}r"]]].mean(0) for n in ("upperleg", "upperarm"))
    side = heads[roles["upperlegl"]] - heads[roles["upperlegr"]]
    front = np.cross(side, [0, 0, 1])
    front /= np.linalg.norm(front)
    centre = np.median(p[(loose > .5) & (p[:, 2] < hips[2])], axis=0) if ((loose > .5) & (p[:, 2] < hips[2])).any() else hips
    net = cloth_bones.chains(p, t, loose, centre, hips[2] + WAIST * (chest[2] - hips[2]), front, [0, 0, 1], columns, count)
    return net, cloth_bones.hang(p, weights, loose, net)


def run(figure, out, body, garments, skirts=(), chains=None, work=None):
    chains = chains or {}
    unknown = (set(skirts) | set(chains)) - set(garments)
    if unknown:
        raise ValueError(f"Not among the garments: {', '.join(sorted(unknown))}")
    from owned_paths import empty_folder, unused
    original = Path(out)
    figure, out = Path(figure).resolve(), Path(out).resolve()
    if figure == out:
        raise ValueError("Write to a new file, the source stays as it is")
    unused(original)
    if work:
        empty_folder(work)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        dest = Path(work or scratch)
        names = json.dumps([body, *garments])
        run_blender(dest, "cloth_weights_scene.py", "read", figure, names)
        z = np.load(dest / "figure.npz")
        bones, parents, heads = [str(b) for b in z["bones"]], z["parents"].tolist(), z["heads"]
        roles = roles_of(bones)
        bare = checked_body(body, z[f"{body}.p"], z[f"{body}.w"])
        hem = {"instead": hem_follows(roles, parents)}
        jobs = [(z[f"{g}.p"], z[f"{g}.t"], hem if g in skirts else {}) for g in garments]
        weights = dict(zip(garments, dress((z[f"{body}.p"], z[f"{body}.t"], z[f"{body}.w"]), jobs)))
        new, told = [], []
        for g, (columns, count) in chains.items():
            net, hung = chain_net(z[f"{g}.p"], z[f"{g}.t"], weights[g], heads, roles, parents, columns, count)
            mine = cloth_bones.bones(net, g.lower(), bones[roles["hips"]])
            np.savez(dest / f"{g}.lead.npz", p=z[f"{g}.p"], w=weights[g], bones=z["bones"])
            weights[g] = np.hstack([hung[:, :len(bones)], np.zeros((len(hung), len(new))), hung[:, len(bones):]])
            new += mine
            told.append({"part": g, "body": body, "beneath": garments[:garments.index(g)], "columns": columns, "bones": count,
                         "open": bool(net.open), "names": [m[0] for m in mine]})
        total = len(bones) + len(new)
        rows = {f"{g}.w": np.pad(w, ((0, 0), (0, total - w.shape[1]))) for g, w in weights.items()}
        if new:
            name, head, tail, parent = zip(*new)
            rows |= {"new_bones": np.array(name), "new_heads": np.array(head), "new_tails": np.array(tail), "new_parents": np.array(parent)}
        np.savez(dest / "weights.npz", **rows)
        (dest / "chains.json").write_text(json.dumps(told))
        run_blender(dest, "cloth_weights_scene.py", "write", figure, names, out)
    return {"figure": str(out), "garments": garments, "extra_bones": len(new), "body_points_without_weight": bare,
            "most_bones_per_point": max(int((w > 1e-5).sum(1).max()) for w in weights.values())}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("figure"); a.add_argument("out"); a.add_argument("--body", required=True)
    a.add_argument("--garments", required=True, help="from the inside out, with commas"); a.add_argument("--skirts", default="")
    a.add_argument("--chains", default="", help="Coat=8x4: eight chains of four bones"); a.add_argument("--work", help="keep the working files in this folder")
    args = a.parse_args(); split = lambda s: [x.strip() for x in s.split(",") if x.strip()]
    chains = {g: tuple(map(int, n.split("x"))) for g, n in (x.split("=") for x in split(args.chains))}
    if args.work: Path(args.work).mkdir(parents=True, exist_ok=True)
    print(json.dumps(run(args.figure, args.out, args.body, split(args.garments), split(args.skirts), chains, args.work)))


if __name__ == "__main__":
    main()
