"""Read-only model resolution. Only Verifier opens installed weights."""
import json
from pathlib import PurePosixPath
import re

from asset25d import validate_chain
from paths import code_root
import registry
import model_records
from step_cache import digest
import weight_pins

WORK = code_root / "workflows/artpipe"
LICENSES = code_root / "docs/artpipe/LICENSES.md"
RIGHTS = ("no", "unknown", "conditional", "yes")


def load_locks(root=WORK):
    paths = [root / (name + ".lock.json") for name in ("weights", "voice", "sdxl", "multiview")]
    if root != WORK and not (root / "models/terms.json").is_file():
        return [row for path in paths for row in json.loads(path.read_text(encoding="utf-8"))]
    checkout = root.parents[1]
    indexes = [p.relative_to(checkout).as_posix() for p in paths]
    if root == WORK:
        # Every shipped pin is installable, whatever its plugin calls the lock file.
        indexes.extend(i for i in model_records.install_indexes() if i not in indexes
                       and (not i.startswith("tools/artpipe/capabilities/") or i.split("/")[3] in registry.PLUGINS))
    # Two plugins may share a file. One path with two digests still fails in Registry.
    rows = list({(row["path"], row["sha256"]): row for index in reversed(indexes)
                 for row in reversed(model_records.lock_rows(index, root=checkout, install_ids=True))}.values())[::-1]
    for row in rows:
        if row["group"] in ("sam2.1-hiera-small", "sam2.1-hiera-tiny"):
            # Some processor files share bytes across the two variants.
            row["install_id"] = "plugin." + row["path"].replace("/", ".")
    if root == WORK:
        import rigging
        rows.extend(rigging.pins())
        from user_extensions import component_row
        installed = {row["path"] for row in rows}
        for record in model_records.extension_components()[0].values():
            row = component_row(record)
            if row["path"] not in installed:   # a shipped pin wins; ./art doctor reports the conflict
                rows.append(row)
                installed.add(row["path"])
    return rows


def _facts(direct, chain):
    result = {"license": " + ".join(dict.fromkeys(c["license"] for c in direct)) or "unknown"}
    for field in ("commercial_use", "commercial_outputs"):
        result[field] = min((c[field] for c in chain), key=RIGHTS.index, default="unknown")
    return result


def _index(facts):
    return {output: {name: row[key] for name, row in facts.items()}
            for output, key in (("licenses", "license"), ("commercial_use", "commercial_use"),
                                ("commercial_outputs", "commercial_outputs"))}


class Registry:
    def __init__(self, locks=None, ledger=None):
        self.rows = load_locks() if locks is None else locks
        if ledger is None:
            ledger = model_records.terms_ledger()
        if ledger["version"] != 1:
            raise ValueError("Unsupported model terms version")
        self.terms, self.reviewed = ledger["terms"], {}
        self.tools = ledger.get("tools", {})
        for name, entry in ledger["components"].items():
            digest = entry["sha256"]
            if not re.fullmatch("[0-9a-f]{64}", digest) or digest in self.reviewed:
                raise ValueError(f"Invalid or repeated review hash for {name}")
            self.reviewed[digest] = (name, entry)
        self.by_id, self.by_path, self.groups = {}, {}, {}
        for row in self.rows:
            component = self.component(row)
            path = row["path"]
            if component["id"] in self.by_id and self.by_id[component["id"]]["path"] != path:
                # Models can share a tokenizer's bytes. Each path needs its own install ID.
                component["id"] = "plugin." + path.replace("/", ".")
            if path in self.by_path:
                raise ValueError(f"Duplicate locked path {path}")
            self.by_path[path] = component
            self.by_id[component["id"]] = component
            self.groups.setdefault(row["group"], []).append(row)
        validate_chain(self.by_path.values())
        self.ids = self.groups.keys() | self.by_id.keys()

    def component(self, row):
        """Only an exact digest inherits reviewed terms, even on a familiar path."""
        path = row["path"]
        if (not path or PurePosixPath(path).is_absolute() or any(c in path for c in ("\\", ":", "\0"))
                or any(part in ("", ".", "..") for part in path.split("/"))):
            raise ValueError(f"Invalid model path {path}")
        digest = row["sha256"]
        if (not re.fullmatch("[0-9a-f]{64}", digest) or type(row["bytes"]) is not int or row["bytes"] <= 0):
            raise ValueError(f"Invalid model pin {path}")
        name, entry = self.reviewed.get(digest, ("sha256-" + digest, {}))
        # Two tokenizers can pin identical bytes at different required paths.
        # Distinguish those copies only after matching the reviewed digest.
        # A copy given as {"id", "terms"} was obtained from another source under its own terms.
        copy = entry.get("copies", {}).get(path, name)
        name, terms_id = (copy["id"], copy["terms"]) if isinstance(copy, dict) else (copy, entry.get("terms"))
        terms = self.terms[terms_id] if entry else {}
        item = {"id": row.get("install_id", name), "path": path, "sha256": digest, "bytes": row["bytes"],
                "source": row.get("source") or row.get("url") or terms.get("source")
                          or terms.get("reference") or "unknown",
                "license": terms.get("license") or row.get("license") or "unknown",
                "parents": list(entry.get("parents", []))}
        if row.get("origin") == "user":
            item["record_sha256"] = row["record_sha256"]
        for key in ("commercial_use", "commercial_outputs"):
            item[key] = terms.get(key, "unknown")
            if item[key] not in RIGHTS:
                raise ValueError(f"Invalid {key} for {name}")
        if terms:
            item["license_source"] = terms["reference"]
        return item

    def term(self, row):
        """The reviewed terms of one locked file, or {}."""
        _, entry = self.reviewed.get(row.get("sha256"), (None, {}))
        copy = (entry.get("copies") or {}).get(row["path"])
        return self.terms.get(copy["terms"] if isinstance(copy, dict) else entry.get("terms"), {})

    def chain(self, rows):
        """Return direct components and their deduplicated transitive snapshot."""
        direct = [self.component(row) for row in rows]
        replacements = {self.reviewed[r["replaces"]][0]: c["id"] for r, c in zip(rows, direct)
                        if r.get("replaces") in self.reviewed}
        for component in direct:
            component["parents"] = [replacements.get(p, p) for p in component["parents"]]
        components = {item["id"]: item for item in direct}
        pending = direct.copy()
        while pending:
            for parent in pending.pop()["parents"]:
                if parent not in components:
                    if parent not in self.by_id:
                        raise ValueError(f"Unknown model parent {parent}")
                    components[parent] = self.by_id[parent]
                    pending.append(components[parent])
        validate_chain(components.values())
        return direct, list(components.values())

    def resolve(self, name):
        """Accept profile IDs, lock-only groups and individual component IDs."""
        import model_profiles as profiles
        profile = {}
        family = name
        if name in profiles.BASE:
            profile = {"family": name, "files": profiles.BASE[name]}
        elif name in self.by_id:
            rows = [next(row for row in self.rows if row["path"] == self.by_id[name]["path"])]
            family = rows[0]["group"]
        elif name in self.groups:
            rows = self.groups[name]
        else:
            profile = profiles.metadata(name)
        if profile:
            rows = profiles.weight_rows({name: profile}, self.rows)
        family = profile.get("family", family)
        direct, chain = self.chain(rows)
        vram = profile.get("budget", {}).get("min_vram_mib")
        if vram is None and family in registry.PLUGINS:
            vram = registry.PLUGINS[family]["resources"].get("vram_mib")
        if vram is None:
            vram = next((r["vram_mib"] for r in rows if r.get("vram_mib") is not None), None)
        measured_on = profile.get("measured_on") or next(
            (r["measured_on"] for r in rows if isinstance(r.get("measured_on"), dict)), None
        )
        result = {"id": name, "family": family, "components": chain, "vram_mib": vram,
                  **({"measured_on": measured_on} if measured_on else {}),
                  **_facts(direct, chain)}
        if len(direct) == 1:
            result["source"] = direct[0]["source"]
        return result

    def usage(self, name):
        model = self.resolve(name)
        facts = {key: model[key] for key in ("license", "commercial_use", "commercial_outputs")}
        if facts["commercial_use"] != "yes":
            if model["family"] == "anime":
                facts["notice"] = ("Anima weights are non-commercial and non-production. Commercial use of "
                                   "lawfully generated outputs is subject to licence restrictions.")
            else:
                notes = []
                for comp in model.get("components", ()):
                    _, entry = self.reviewed.get(comp.get("sha256"), (None, {}))
                    copy = (entry.get("copies") or {}).get(comp.get("path"))
                    tid = copy["terms"] if isinstance(copy, dict) else entry.get("terms")
                    term = self.terms.get(tid, {})
                    detail = " ".join(str(term.get(k, "")).strip() for k in ("threshold", "region", "notes") if term.get(k)).strip()
                    if detail and detail not in notes:
                        notes.append(detail)
                if notes:
                    prefix = "Non-commercial weights: " if facts["commercial_use"] == "no" else ""
                    facts["notice"] = prefix + " ".join(notes)
                elif facts["commercial_use"] == "no":
                    facts["notice"] = "Weights are non-commercial."
        return facts

    def summary(self, local=()):
        import model_profiles as profiles
        covered = {profiles.relative_file(slot, file) for files in profiles.BASE.values()
                   for slot, file in files.items()}
        groups = sorted({row["group"] for row in self.rows if row["path"] not in covered})
        names = [*profiles.BASE, *groups, *local]
        return {"groups": groups, **_index({name: self.resolve(name) for name in names})}

    def required(self, selected, rows):
        """Summarize only the requested profiles and auxiliary components for doctor."""
        import model_profiles as profiles
        by_path = {row["path"]: row for row in rows}
        remaining = by_path.copy()
        facts = {}
        for name, profile in selected.items():
            paths = (profiles.relative_file(k, v, profile["family"]) for k, v in profile.get("files", {}).items())
            used = [by_path[path] for path in paths if "sha256" in by_path.get(path, ())]     # a named file on the disk has no pin
            for row in used:
                remaining.pop(row["path"], None)
            facts[name] = _facts(*self.chain(used))
        for name in dict.fromkeys(r["group"] for r in remaining.values()):
            used = [r for r in remaining.values() if r["group"] == name and "sha256" in r]
            facts[name] = _facts(*self.chain(used))
        return _index(facts)


def resolve(name):
    return Registry().resolve(name)


def mesh_rows(graph, candidates):
    """Resolve the specific slots requested by a compiled TRELLIS graph."""
    slots = {"CLIPVisionLoader": ("clip_vision", "clip_name"),
             "LoadBackgroundRemovalModel": ("background_removal", "bg_removal_name"),
             "UNETLoader": ("diffusion_models", "unet_name"), "VAELoader": ("vae", "vae_name")}
    paths = {r["path"]: r for r in candidates}
    used = {}
    for node in graph.values():
        if node["class_type"] in slots:
            folder, field = slots[node["class_type"]]
            value = node["inputs"][field].replace("\\", "/")
            path = f"comfyui/models/{folder}/{value}"
            if path not in paths:
                raise ValueError(f"Unpinned mesh loader {path}")
            used[path] = paths[path]
    if not used:
        raise ValueError("No mesh weights selected")
    return list(used.values())


def base_info(name):
    record = model_records.shipped()[name]
    if record["origin"] != "base":
        raise KeyError(name)
    profile = model_records.as_metadata(record)
    return {key: profile[key] for key in ("license", "source") if key in profile}


class Verifier:
    """Check selected pins against the current installed file revisions."""
    def __init__(self, models, home=None):
        from paths import runtime_home

        self.models = models
        self.home = runtime_home if home is None else home

    def verify(self, rows):
        from paths import runtime_path
        checked = []
        for row in rows:
            observed = row.get("group") == "lora" and not ({"bytes", "sha256"} & row.keys())
            if not observed:
                if not {"bytes", "sha256"} <= row.keys():
                    raise ValueError("Unpinned model: " + row["path"])
                self.models.component(row)
            path = runtime_path(row["path"])
            stat = path.stat()
            if not path.is_file() or not stat.st_size or stat.st_size != row.get("bytes", stat.st_size):
                raise ValueError("Model digest mismatch (bytes): " + row["path"])
            digest, size = weight_pins.file_digest(self.home, path, expected=row.get("sha256"))
            if not size or size != row.get("bytes", size):
                raise ValueError("Model digest mismatch (bytes): " + row["path"])
            if digest != row.get("sha256", digest):
                raise ValueError("Model digest mismatch: " + row["path"])
            checked.append({**row, "bytes": size, "sha256": digest})
        direct, chain = self.models.chain(checked)
        for row, item in zip(rows, direct):
            item["verification"] = "verified" if "sha256" in row else "observed"
        return direct, chain


BEGIN = "<!-- artpipe-models:begin -->"
END = "<!-- artpipe-models:end -->"


def model_table(models):
    """Generate only public lock metadata. Local profiles never enter shared docs."""
    import model_profiles as profiles
    if any(row.get("origin") == "user" for row in models.rows):
        models = Registry([row for row in models.rows if row.get("origin") != "user"])
    components = sorted(models.by_id.values(), key=lambda c: c["id"])
    fingerprint = digest({"components": components, "base": profiles.BASE})
    lines = [BEGIN, f"<!-- ./art models --write-licenses | {fingerprint} -->",
             "| Model IDs | Locked components | Weight license | Out | Wts | Parents | Notes |",
             "|---|---|---|---|---|---|---|"]
    owners = {}
    for profile, files in profiles.BASE.items():
        for slot, filename in files.items():
            owners.setdefault(profiles.relative_file(slot, filename), []).append(profile)
    for row in models.rows:
        owners.setdefault(row["path"], [row["group"]])
    groups = {}
    for item in components:
        _, entry = models.reviewed.get(item["sha256"], (None, {}))
        # A copy obtained elsewhere is listed under its own terms, not the original's.
        copy = entry.get("copies", {}).get(item["path"])
        key = (copy["terms"] if isinstance(copy, dict) else entry.get("terms"), item["license"], tuple(item["parents"]))
        groups.setdefault(key, []).append(item)
    for (key, label, parents), items in groups.items():
        terms = models.terms.get(key, {})
        if terms:
            label = f"[{label}]({terms['reference']})"
        if terms.get("source"):
            label += f" ([card]({terms['source']}))"
        names = ", ".join(f"`{c['id']}`" for c in items)
        ids = sorted({name for item in items for name in owners[item["path"]]})
        notes = " ".join(terms.get(k, "") for k in ("threshold", "region", "notes")).strip()
        cells = (", ".join(ids), names, label, items[0]["commercial_outputs"], items[0]["commercial_use"],
                 ", ".join(parents) or "—", notes or "Review pending")
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    return "\n".join([*lines, END])


def license_doc(models, path=LICENSES, *, write=False):
    text = path.read_text(encoding="utf-8")
    if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(BEGIN) >= text.index(END):
        raise ValueError("Missing or ambiguous model table markers in LICENSES.md")
    updated = text[:text.index(BEGIN)] + model_table(models) + text[text.index(END) + len(END):]
    if text != updated:
        if not write:
            raise ValueError("Stale model table. Run ./art models --write-licenses")
        path.write_text(updated, encoding="utf-8")
    return {"ok": True, "components": len(models.by_id), "changed": text != updated}
