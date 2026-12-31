"""Video Depth Anything in a process of its own under one GPU lease. `run.on_card` starts it."""
import json
import os
from pathlib import Path
import sys


def main(folder):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import numpy as np
    import torch

    import broker_runner
    from capabilities.videodepth import plan, run
    import gpu_admission
    import host_info
    from paths import runtime_path

    job = json.loads((folder / "job.json").read_text())
    frames = np.load(folder / "frames.npy")
    auto = job["device"] != "cuda"
    if host_info.worker_card(torch, job["device"]) == "cpu":
        reason = "No graphics card is set up for this"
    else:
        height, width = frames.shape[1:3]
        where, need, reason = plan.place(job, (width, height))
        if where != "cpu":
            lease = {"model": f"vda-small-{plan.patches(job['resolution'], width, height)}", "transient": True, "task": "videodepth:" + folder.name,
                     "resources": {"vram_mib": need, "source": "videodepth_budget", "hard_limit": True}}
            try:
                with broker_runner.gpu(lease, 1, lambda: None, warm_weights=(str(runtime_path(plan.weights(job, [])[0]["path"])),)):
                    np.save(folder / "depth.npy", run.infer(job, frames, "cuda"))
                    print(f"videodepth: peak {torch.cuda.max_memory_reserved() // 2**20} MiB of {need} MiB", file=sys.stderr)
            except (gpu_admission.InsufficientVRAM, torch.cuda.OutOfMemoryError) as exc:
                if not auto:
                    raise
                reason = str(exc).splitlines()[0].split(". ")[0]
    (folder / "report.json").write_text(json.dumps({"reason": reason}))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main(Path(sys.argv[1]))
