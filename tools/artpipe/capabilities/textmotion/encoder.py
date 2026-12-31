"""Text to one 4096 vector: Llama 3 8B as LLM2Vec, read from a 4 bit GGUF one layer at a time.

Only what this one file needs: tensors stored as F32, BF16 or Q4_K, attention in both directions and the mean over the
words. One layer is in memory at a time, so the text model needs about 1 GB instead of its full size.
"""
import struct

import numpy as np
import torch
from torch.nn import functional as F

F32, Q4_K, BF16 = 0, 12, 30
PROMPT = "<|start_header_id|>user<|end_header_id|>\n\n"
END = "<|eot_id|>"
LORA_SCALE = 2
MARKS = ".!?\"])'"


def tidy(text):
    """The spelling the model was trained on: sentence case, single spaces, a full stop at the end."""
    text = " ".join(text.split())
    while text and not text[0].isalnum():
        text = text[1:]
    text = text.capitalize()
    while text and not text[-1].isalnum() and text[-1] not in MARKS:
        text = text[:-1]
    if text and text[-1] not in ".!?":
        text += "."
    for mark in ".!?":
        parts = [part.strip() for part in text.split(mark)]
        text = f"{mark} ".join(part[:1].upper() + part[1:] for part in parts).strip()
    return text


class Gguf:
    """Tensors of a GGUF file by name, read on demand."""

    def __init__(self, path):
        self.raw = np.memmap(path, np.uint8, "r")
        self.at = 0
        if bytes(self.raw[:4]) != b"GGUF" or (self.take("I"), self.take("I"))[1] != 3:
            raise ValueError(f"{path} is not a GGUF version 3 file")
        tensors, keys = self.take("Q"), self.take("Q")
        self.meta = {}
        for _ in range(keys):
            name = self.text()
            self.meta[name] = self.value(self.take("I"))
        self.rows = {}
        for _ in range(tensors):
            name = self.text()
            shape = [self.take("Q") for _ in range(self.take("I"))]
            self.rows[name] = shape[::-1], self.take("I"), self.take("Q")
        step = self.meta.get("general.alignment", 32)
        self.start = -(-self.at // step) * step

    def take(self, code):
        size = struct.calcsize("<" + code)
        value, = struct.unpack("<" + code, self.raw[self.at:self.at + size].tobytes())
        self.at += size
        return value

    def text(self):
        size = self.take("Q")
        self.at += size
        return self.raw[self.at - size:self.at].tobytes().decode()

    def value(self, kind):
        if kind == 8:
            return self.text()
        if kind == 9:
            kind, count = self.take("I"), self.take("Q")
            return [self.value(kind) for _ in range(count)]
        return self.take({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[kind])

    def tensor(self, name, device="cpu", rows=None):
        """The tensor as float32. rows picks single rows of a matrix, so a large table is never read whole."""
        shape, kind, offset = self.rows[name]
        width = shape[-1]
        size = {F32: width * 4, BF16: width * 2, Q4_K: width // 256 * 144}.get(kind)
        if size is None or kind == Q4_K and width % 256:
            raise ValueError(f"{name} is stored in a form this reader does not know ({kind})")
        count = int(np.prod(shape[:-1], dtype=np.int64))
        begin = self.start + offset
        data = self.raw[begin:begin + size * count]
        if data.size != size * count:
            raise ValueError(f"{name} is cut off. Install the file again")
        if rows is not None:
            data, shape = data.reshape(count, size)[rows], [len(rows), width]
        data = torch.from_numpy(np.array(data).reshape(-1)).to(device)
        if kind == F32:
            data = data.view(torch.float32)
        elif kind == BF16:
            data = data.view(torch.bfloat16).float()
        else:
            data = q4_k(data)
        return data.reshape(shape)


def q4_k(data):
    """Blocks of 256 values: two half floats, eight 6 bit scales and offsets, then 4 bits per value."""
    data = data.reshape(-1, 144)
    scale, low = data[:, :4].contiguous().view(torch.float16).float().unsqueeze(1).unbind(-1)
    a, b, c = data[:, 4:16].reshape(-1, 3, 4).unbind(1)
    scales = torch.cat((a & 63, c & 15 | a >> 6 << 4), 1)
    lows = torch.cat((b & 63, c >> 4 | b >> 6 << 4), 1)
    packed = data[:, 16:].reshape(-1, 4, 32)
    values = torch.stack((packed & 15, packed >> 4), 2).reshape(-1, 8, 32)
    return (scale * scales)[..., None] * values - (low * lows)[..., None]


def norm(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * weight


def turn(x, cos, sin):
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def layer(x, read, cos, sin, heads, groups):
    """One Llama block without the usual causal mask. read(name) gives a tensor of this layer."""
    def linear(name, value):
        change = F.linear(F.linear(value, read(name + "_lora_a")), read(name + "_lora_b"))
        return F.linear(value, read(name + "_base")) + LORA_SCALE * change

    count, width = x.shape
    size = width // heads
    y = norm(x, read("attn_norm"))
    q = linear("attn_q_proj", y).view(count, heads, size).transpose(0, 1)
    k, v = (linear(f"attn_{n}_proj", y).view(count, groups, size).transpose(0, 1) for n in "kv")
    k, v = (t.repeat_interleave(heads // groups, 0) for t in (turn(k, cos, sin), v))
    y = F.scaled_dot_product_attention(turn(q, cos, sin)[None], k[None], v[None])[0]
    x = x + linear("attn_o_proj", y.transpose(0, 1).reshape(count, width))
    y = norm(x, read("ffn_norm"))
    return x + linear("ffn_down_proj", F.silu(linear("ffn_gate_proj", y)) * linear("ffn_up_proj", y))


def encode(text, weights, tokenizer, device="cpu"):
    """The sentence vector (4096 values). tokenizer(text) gives token numbers, with the start token if asked."""
    text = tidy(text)
    ids = tokenizer(PROMPT + text + END, True)
    words = len(tokenizer(text + END, False))
    file = Gguf(weights)
    get = lambda key: int(file.meta["kimodo." + key])
    heads = get("heads")
    size = get("hidden_size") // heads
    x = file.tensor("token_embedding.weight", device, rows=ids)
    angle = torch.arange(len(ids), device=device)[:, None] / get("rope_theta") ** (
        torch.arange(0, size, 2, device=device) / size)
    cos, sin = (f(torch.cat((angle, angle), -1)) for f in (torch.cos, torch.sin))
    for i in range(get("layer_count")):
        x = layer(x, lambda name: file.tensor(f"layer.{i:02d}.{name}.weight", device), cos, sin, heads,
                  get("key_value_heads"))
    return norm(x, file.tensor("final_norm.weight", device))[-words:].mean(0)
