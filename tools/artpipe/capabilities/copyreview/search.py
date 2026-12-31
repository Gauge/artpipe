"""Per-step image retrieval shared by the two review plugins."""
from contextlib import nullcontext
import math

from broker_runner import gpu
import capacity
from paths import runtime_path
from registry import PLUGINS

DEFAULT_EMBED_PROMPT = "Represent the user's input."


def embed_messages(step):
    text = step.get("embed_prompt") or DEFAULT_EMBED_PROMPT
    return [{"role": "system", "content": [{"type": "text", "text": text}]},
            {"role": "user", "content": [{"type": "image"}]}]


def rank(takes, references, vectors, count):
    """Unit vectors give cosine similarity. Keep input order for ties."""
    result = {}
    for source in takes:
        scores = [(name, float(vectors[source] @ vectors[name])) for name in references]
        if not all(math.isfinite(score) for _, score in scores):
            raise ValueError("Non-finite similarity")
        result[source] = sorted(scores, key=lambda pair: -pair[1])[:count]
    return result


def shortlist(step, references, resolve):
    import torch
    from transformers import AutoProcessor, Qwen3VLModel
    from capabilities.lookreview.run import read_image

    root = runtime_path("models/qwenembed")
    processor = AutoProcessor.from_pretrained(root, local_files_only=True)
    chat = embed_messages(step)
    text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    device = step["device"]
    torch.set_num_threads(capacity.threads(8))
    need = PLUGINS["copyreview"]["engines"]["shortlist"]["cuda_mib_est"]
    request = {"model": "qwenembed", "transient": True, "starts_short": True,
               "resources": {"vram_mib": need, "estimated": True}}
    vectors = {}
    with gpu(request, 0, None, warm_weights=(root,)) if device == "cuda" else nullcontext():
        model = Qwen3VLModel.from_pretrained(root, local_files_only=True, dtype=torch.bfloat16).to(device).eval()
        with torch.inference_mode():
            for name in dict.fromkeys([*step["takes"], *references]):
                image = read_image(resolve(name), step["max_edge"])
                batch = processor(text=[text], images=[image], return_tensors="pt").to(device)
                # One unpadded sequence at a time. The publisher pools the last valid token.
                last = model(**batch, use_cache=False).last_hidden_state[0, -1].float().cpu()
                vectors[name] = torch.nn.functional.normalize(last, dim=0).numpy()
        del model, batch
        if device == "cuda":
            torch.cuda.empty_cache()
    return rank(step["takes"], references, vectors, step["shortlist"])
