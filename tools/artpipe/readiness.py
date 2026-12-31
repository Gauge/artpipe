"""What `./art doctor` says without a job: the goals that are ready, those that still need files, and one next command.

The list of every model file Artpipe knows is no download list. It stays in `./art doctor --full`."""
import block_jobs
import installation
import setup_settings
import ways

# Of the whole catalogue: what all of it would take. Nobody installs all of it.
CATALOGUE = ("fix_cmd", "setup_fix_cmd", "missing_or_changed", "download_bytes", "storage_error", "storage_notice", "model_needs")
FILES = "files or tools missing or changed (see missing_or_changed and fix_cmd)"
EXAMPLES = ("image", "cutout", "voice")


def goals(routes, home, hardware, models, pinned, missing_packages):
    """[(goal, runs on this computer, its installation plan)] for every main goal, as if no other job ran now."""
    judge = ways.Judge(home, hardware, pinned, models, missing_packages, idle=True)
    found = []
    for area in block_jobs.listing(routes)[0].values():
        for goal in area:
            steps = installation.defaults([goal])
            runs = all(judge(step)[0]["verdict"] != ways.UNFIT for step in steps)
            found.append((goal, runs, installation.Plan(home, models, steps, missing_packages)))
    return found


def broken(info, home):
    """Problems other than a file or tool that was never installed. An unchosen card stands in device_error."""
    absent = {tool["id"] for tool in info.get("install_plan", {}).get("tools", ()) if tool["state"] == "missing"} | {"comfyui", "gpu_device"}
    return [name for name in info.get("missing_or_changed", ())
            if name not in absent and ("/" not in name or (home / name).exists())]


def next_command(info, found, wrong, home):
    """The one command that brings this computer a step further."""
    if not setup_settings.complete(home):
        return "./art setup"
    if cmd := (info.get("device_error") or {}).get("fix_cmd"):
        return cmd
    if wrong:
        return (info.get("comfy_env") or {}).get("fix_cmd") or "./art doctor --full"
    stages = {stage for _, runs, plan in found if runs for stage in plan.setup_stages}
    pictures = any(runs for goal, runs, _ in found if goal == "image")     # without a card ComfyUI is of no use
    for stage in ("comfy", "cli") if pictures else ("cli",):      # the packages first, the rest with the goal that needs it
        if stage in stages:
            return f"./art setup --tools --stage {stage}"
    return "./art route"


def overview(report, info, found, home):
    """The short report of doctor, with the state of the goals in place of the whole catalogue."""
    ready = [goal for goal, runs, plan in found if runs and not plan.problems]
    missing = {goal: plan for goal, runs, plan in found if runs and plan.problems}
    unfit = [goal for goal, runs, _ in found if not runs]
    wrong = broken(info, home)
    storage = (info.get("storage_error") or {}).get("detail")
    reasons = [why for why in info.get("not_ok", ()) if why not in (storage, FILES)]
    if wrong:
        reasons.append("installed files or settings changed (see missing_or_changed)")
    if info.get("device_error"):
        reasons.append("the graphics card needs a decision (see device_error)")
    if not ready:
        reasons.append("no goal is ready yet (see next)")
    lines = [f"{len(ready)} of {len(found)} goals are ready."]
    if missing:
        sizes = [f"{goal} {ways.download_size(missing[goal].download)}" for goal in EXAMPLES
                 if goal in missing and missing[goal].download]
        lines.append(f"{len(missing)} more can run here once their files are installed. Each needs only its own"
                     + (f", for example {', '.join(sizes)}." if sizes else "."))
    if unfit:
        lines.append(f"{len(unfit)} cannot run on this computer. ./art route GOAL says why.")
    out = {key: value for key, value in report.items() if key not in (*CATALOGUE, "ok", "not_ok", "details")}
    if not (home / "comfyui/main.py").is_file():
        for key in ("comfy_env", "model_paths_restart"):      # not installed is no fault; next names it when a goal needs it
            out.pop(key, None)
    if wrong:
        out["missing_or_changed"] = wrong
    step = next_command(info, found, wrong, home)
    return {"ok": not reasons, **({"not_ok": reasons, "fix_cmd": step} if reasons else {}), "summary": lines,
            "next": step, "ready": " ".join(ready), "needs_files": " ".join(missing),
            **({"cannot_run": " ".join(unfit)} if unfit else {}), **out,
            "one_goal": "./art doctor --plan GOAL", "details": "./art doctor --full lists every known model file"}
