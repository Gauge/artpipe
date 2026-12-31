"""CPU greedy inference for the pinned SmolVLM-256M checkpoint, one global image.

Keep preprocessing, SigLIP, the Idefics3 connector and Llama decoding here so
captioning does not scan the entire Transformers installation on a slow disk.
"""
import json

import numpy as np
from PIL import Image


def weights(path):
    # The runner verifies this specific safetensors file before execution.
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        data = f.read()
    result = {}
    header.pop("__metadata__", None)
    for name, item in header.items():
        if item["dtype"] != "BF16":
            raise ValueError("Expected BF16 SmolVLM weights")
        start, end = item["data_offsets"]
        words = np.frombuffer(data, "<u2", (end-start)//2, start)
        result[name] = (words.astype("<u4") << 16).view("<f4").reshape(item["shape"])
    return result


def linear(w, name, x):
    out = x @ w[name + ".weight"].T
    if name + ".bias" in w:
        out += w[name + ".bias"]
    return out


def attention(q, k, v, causal=False):
    scores = (q @ k.swapaxes(-1, -2)) / 8  # sqrt(64)
    if causal and q.shape[1] > 1:
        rows, cols = np.triu_indices(q.shape[1], 1)
        scores[:, rows, cols] = -np.inf
    prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
    out = (prob / prob.sum(axis=-1, keepdims=True)) @ v
    return out.transpose(1, 0, 2).reshape(q.shape[1], -1)


def vision(w, image):
    def norm(key, x):
        centered = x - x.mean(axis=-1, keepdims=True)
        unit = centered / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-6)
        return unit * w[key+".weight"] + w[key+".bias"]

    # A single 512px view, 32x32 non-overlapping 16px patches.
    pixels = np.asarray(image.resize((512, 512), Image.Resampling.LANCZOS), np.float32) / 127.5 - 1
    patches = pixels.reshape(32,16,32,16,3).transpose(0,2,4,1,3).reshape(1024,-1)
    root = "model.vision_model."
    stem = root + "embeddings.patch_embedding"
    x = patches @ w[stem+".weight"].reshape(768,-1).T + w[stem+".bias"]
    x += w[root+"embeddings.position_embedding.weight"]
    for i in range(12):
        key = root + f"encoder.layers.{i}."
        y = norm(key+"layer_norm1", x)
        heads = [linear(w, key+"self_attn."+p+"_proj", y).reshape(1024,12,64).transpose(1,0,2)
                 for p in "qkv"]
        x += linear(w, key+"self_attn.out_proj", attention(*heads))
        y = linear(w, key+"mlp.fc1", norm(key+"layer_norm2", x))
        gelu = .5 * y * (1 + np.tanh(.79788456 * (y + .044715 * y**3)))
        x += linear(w, key+"mlp.fc2", gelu)
    # Each 4x4 patch group forms one image token.
    tiles = norm(root+"post_layernorm", x).reshape(8,4,8,4,768).transpose(0,2,1,3,4)
    return linear(w, "model.connector.modality_projection.proj", tiles.reshape(64,-1))


def next_token(w, x, offset, cache):
    def norm(key, y):
        return y * w[key+".weight"] / np.sqrt((y*y).mean(axis=-1, keepdims=True) + 1e-5)

    pos = np.arange(offset, offset+len(x), dtype=np.float32)
    angle = pos[:, None] / 100000.**(np.arange(32, dtype=np.float32)/32)
    cos, sin = np.cos(angle), np.sin(angle)

    def rotate(heads):
        a, b = np.split(heads, 2, axis=-1)
        return np.concatenate((a*cos-b*sin, b*cos+a*sin), axis=-1)

    root = "model.text_model."
    for i in range(30):
        key = root + f"layers.{i}."
        y = norm(key+"input_layernorm", x)
        q, k, v = [linear(w, key+"self_attn."+p+"_proj", y).reshape(len(x),-1,64).transpose(1,0,2)
                   for p in "qkv"]
        k = rotate(k)
        if i in cache:
            k, v = [np.concatenate((old, new), axis=1) for old, new in zip(cache[i], (k,v))]
        cache[i] = k, v
        context = attention(rotate(q), k.repeat(3, axis=0), v.repeat(3, axis=0), causal=True)
        x += linear(w, key+"self_attn.o_proj", context)
        y = norm(key+"post_attention_layernorm", x)
        gate = linear(w, key+"mlp.gate_proj", y)
        activated = gate / (1 + np.exp(-gate)) * linear(w, key+"mlp.up_proj", y)
        x += linear(w, key+"mlp.down_proj", activated)
    return int(linear(w, "lm_head", norm(root+"norm", x[-1])).argmax())


def load(folder, prompt, limit):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    w = weights(folder / "model.safetensors")
    embed = w["model.text_model.embed_tokens.weight"]
    before = tokenizer.encode("<|im_start|>User:<fake_token_around_image><global-img>", add_special_tokens=False)
    after = tokenizer.encode("<fake_token_around_image>" + prompt + "<end_of_utterance>\nAssistant:",
                             add_special_tokens=False)
    stop = json.loads((folder / "generation_config.json").read_text())["eos_token_id"]

    def caption(image):
        x = np.concatenate((embed[before.ids], vision(w, image), embed[after.ids]))
        tokens, cache, offset = [], {}, 0
        for _ in range(limit):
            token = next_token(w, x, offset, cache)
            if token == stop:
                break
            tokens.append(token)
            offset += len(x)
            x = embed[[token]]
        return tokenizer.decode(tokens).strip()

    return caption
