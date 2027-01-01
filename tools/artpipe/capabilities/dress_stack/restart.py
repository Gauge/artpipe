"""Restore private drawings and recover inspection pictures after interruption."""
import json
import shutil

from PIL import Image


def stage_drawings(source, layers, ids):
    """Overlay only complete view sets, preserving unrelated recorded marks."""
    for name in sorted(ids):
        folder = source/name
        if not folder.is_dir():
            continue
        target = layers/name
        prior = {f.name for f in target.glob("object_???.png")}
        incoming = {f.name for f in folder.glob("object_???.png")}
        if not incoming or prior-incoming:
            raise ValueError(f"{name}: incomplete replacement drawings. Supply all views in {folder} and rerun.")
        for picture in sorted(incoming):
            with Image.open(folder/picture) as new:
                if new.mode != "RGBA":
                    raise ValueError(f"{name}: supply {picture} with transparent background and rerun.")
                if picture in prior:
                    with Image.open(target/picture) as old:
                        if new.size != old.size:
                            raise ValueError(f"{name}: register {picture} to {old.size} and rerun.")
        shutil.copytree(folder,target,dirs_exist_ok=True)
    labels = source/"_work/00-dressed/labels"
    if labels.is_dir():
        shutil.copytree(labels,layers/"_work/00-dressed/labels",dirs_exist_ok=True)


def recover_pictures(stack):
    """Recover raw pose arrays separately. They cannot certify coverage or export."""
    index = stack/"captured.json"
    out = stack/"recovered"
    if not index.is_file() or (stack/"done").exists() or (out/"complete").exists():
        return
    from owned_paths import component, managed_work
    poses = json.loads(index.read_text())
    for label, key in poses.items():
        component(label)
        component(key)
    binding = json.loads((stack/"binding.json").read_text())
    with managed_work(stack, "recovered", "recovery", [index, stack / "binding.json"]) as out:
        _recover(stack, out, poses, binding)


def _recover(stack, out, poses, binding):
    from capabilities.objectfit.run import render_proofs
    from owned_paths import destination
    for pattern in ("binding.json","native-colour-*.npy","wrap-texture-*.png"):
        for path in stack.glob(pattern):
            shutil.copyfile(path, destination(out, path.name))
    # Link one array at a time. The 'standing' turn takes precedence over rest.
    for label,key in sorted(poses.items(),key=lambda pair: pair[0]=="standing"):
        source = stack/(key+".npz")
        if not source.is_file():
            raise FileNotFoundError(f"Missing pose array {source.name}. Rerun the same command to rebuild the stack.")
        if (out/f"{label}.done").is_file():
            continue
        linked = out/source.name
        linked.hardlink_to(source)
        try:
            (out/"pose-graphics.json").write_text(json.dumps({label:key}))
            render_proofs(out,binding["camera"])
            (out/f"{label}.done").touch()
        finally:
            if linked.exists() and not linked.is_symlink() and linked.samefile(source):
                linked.unlink()
    (out/"complete").write_text("Preview only. Coverage and export must finish before delivery.\n")
