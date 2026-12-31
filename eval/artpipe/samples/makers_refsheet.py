"""Original adults for the turnaround sample."""
import json


def sheet_person(options, r, out):
    path = out / "character.json"
    person = dict(age=r.randint(26, 65), height=r.uniform(1.6, 1.95), seed=r.randrange(1000000),
                  style=r.choice(["comic illustration", "painted", "photographic"]),
                  words="A fully dressed adult gardener in a green jacket, blue trousers and brown boots.")
    path.write_text(json.dumps(person), encoding="utf8")
    return path
