"""Text to raw motion features in a separate process. Stdin gives the step, motion.npy is the answer."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def load(folder):
    """The motion model with its checkpoint and measures."""
    import numpy as np
    from safetensors.torch import load_file
    import torch
    from capabilities.textmotion.denoiser import Denoiser

    stats = {name: [np.load(folder / f"stats/motion/{name}/{part}.npy", allow_pickle=False) for part in ("mean", "std")]
             for name in ("global_root", "local_root", "body")}
    with torch.device("meta"):
        model = Denoiser()
    model.load_state_dict({k.replace("denoiser.backbone.", ""): v
                           for k, v in load_file(folder / "model.safetensors").items()}, assign=True)
    model.measure(stats)
    return model.eval()


def main():
    import numpy as np
    from tokenizers import Tokenizer
    import torch
    import capacity
    from broker_runner import gpu
    from contextlib import nullcontext
    from paths import runtime_home
    from registry import PLUGINS
    from step_measure import peak, process_peak
    from capabilities.textmotion import denoiser, encoder

    step, dest = json.load(sys.stdin), Path(sys.argv[1])
    folder = runtime_home / "models/kimodo"
    torch.set_num_threads(capacity.threads(8))
    cuda = step["device"] == "cuda"
    if cuda and not torch.cuda.is_available():
        raise ValueError("No CUDA card found. Set device to cpu, which takes several minutes")
    book = Tokenizer.from_file(str(folder / "tokenizer.json"))
    need = PLUGINS["textmotion"]["resources"]["vram_mib"]
    encoder_weights = folder / "Llama-3-Kimodo-Q4_K.gguf"
    lease = gpu({"model": "kimodo", "transient": True, "starts_short": True, "step": dest.name,
                 "resources": {"vram_mib": need, "estimated": True}}, 0, None,
                warm_weights=(encoder_weights, folder / "model.safetensors")) if cuda else nullcontext()
    with lease, torch.inference_mode():
        started = time.monotonic()
        vector = encoder.encode(step["prompt"], encoder_weights,
                                lambda text, start: book.encode(text, add_special_tokens=start).ids, step["device"])
        print("Text seconds", round(time.monotonic() - started, 1), flush=True)
        started = time.monotonic()
        model = load(folder).to(step["device"])
        x = denoiser.sample(model, vector, step["frames"], step["steps"], step["guidance"], step["seed"])
        np.save(dest / "motion.npy", x.float().cpu().numpy())
        print("Motion seconds", round(time.monotonic() - started, 1), flush=True)
        if cuda:
            peak(process_peak(torch))


if __name__ == "__main__":
    main()
