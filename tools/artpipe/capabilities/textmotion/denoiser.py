"""Kimodo's two stage motion model and its sampler: a path for the body first, then the body along that path.

Written from the Apache-2.0 reference (github.com/nv-tlabs/kimodo), cut down to one text and no keyframes. Module names
follow the checkpoint so that it loads unchanged.
"""
import math

import torch
from torch import nn

from .skeleton import FPS

ROOT, LOCAL, FEATURES = 5, 4, 369
TEXT_SLOTS = 50
BASE_STEPS = 1000


def positions(count, width, device):
    at = torch.arange(count, dtype=torch.float32, device=device)[:, None]
    at = at * 10000. ** (-torch.arange(0, width, 2, device=device).float() / width)
    return torch.stack((at.sin(), at.cos()), -1).reshape(count, width)


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.time_embed = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))


class Stage(nn.Module):
    def __init__(self, inputs, outputs, text=4096, width=1024, hidden=2048, layers=16, heads=8):
        super().__init__()
        self.embed_text = nn.Linear(text, width)
        self.embed_timestep = TimeEmbedding(width)
        self.input_linear = nn.Linear(inputs, width)
        self.output_linear = nn.Linear(width, outputs)
        self.linear_first_heading_angle = nn.Linear(2, width)
        block = nn.TransformerEncoderLayer(width, heads, hidden, 0., "gelu", batch_first=True)
        self.seqTransEncoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)

    def forward(self, x, text, time):
        """x [B, T, inputs], text [B, D], time a step number. The figure starts facing +Z."""
        batch, width = len(x), self.input_linear.out_features
        slots = torch.zeros(batch, TEXT_SLOTS, text.shape[-1], device=x.device)
        slots[:, 0] = text
        place = positions(max(BASE_STEPS, TEXT_SLOTS + 2 + x.shape[1]), width, x.device)
        clock = self.embed_timestep.time_embed(place[time]).expand(batch, 1, -1)
        heading = self.linear_first_heading_angle(torch.tensor([1., 0.], device=x.device)).expand(batch, 1, -1)
        x = torch.cat((self.embed_text(slots), clock, heading, self.input_linear(x)), 1)
        x = self.seqTransEncoder(x + place[:x.shape[1]])
        return self.output_linear(x[:, TEXT_SLOTS + 2:])


class Denoiser(nn.Module):
    def __init__(self, **size):
        super().__init__()
        body = FEATURES - ROOT
        self.root_model = Stage(FEATURES * 2, ROOT, **size)
        self.body_model = Stage(LOCAL + body + FEATURES, body, **size)

    def measure(self, stats):
        """Set the scale of the values: "global_root", "local_root" and "body" to (mean, std)."""
        for name, (mean, std) in stats.items():
            spread = (torch.as_tensor(std, dtype=torch.float32) ** 2 + 1e-5).sqrt()
            self.register_buffer(name + "_mean", torch.as_tensor(mean, dtype=torch.float32), persistent=False)
            self.register_buffer(name + "_std", spread, persistent=False)

    def local_root(self, root):
        """Turning speed, speed along the floor and height, from the path in world space."""
        root = root * self.global_root_std + self.global_root_mean
        cos, sin = root[..., 3], root[..., 4]
        turning = FPS * torch.atan2(sin[:, 1:] * cos[:, :-1] - cos[:, 1:] * sin[:, :-1],
                                    cos[:, 1:] * cos[:, :-1] + sin[:, 1:] * sin[:, :-1])
        speed = FPS * (root[:, 1:, [0, 2]] - root[:, :-1, [0, 2]])
        moving = torch.cat((turning[..., None], speed), -1)
        moving = torch.cat((moving, moving[:, -1:]), 1)  # the last frame keeps the speed before it
        return (torch.cat((moving, root[..., 1:2]), -1) - self.local_root_mean) / self.local_root_std

    def forward(self, x, text, time):
        free = torch.zeros_like(x)  # the checkpoint also takes a mask of given keyframes
        root = self.root_model(torch.cat((x, free), -1), text, time)
        body = self.body_model(torch.cat((self.local_root(root), x[..., ROOT:], free), -1), text, time)
        return torch.cat((root, body), -1)

    def finish(self, x):
        """Normalised features to metres."""
        return x * torch.cat((self.global_root_std, self.body_std)) + torch.cat((self.global_root_mean, self.body_mean))


def schedule(steps):
    """Step numbers to run and how much of the clean motion each holds, noisiest last."""
    keep = lambda t: math.cos((t + .008) / 1.008 * math.pi / 2) ** 2
    left = [1 - min(1 - keep((i + 1) / BASE_STEPS) / keep(i / BASE_STEPS), .999) for i in range(BASE_STEPS)]
    kept = torch.cumprod(torch.tensor(left), 0)
    # torch.round keeps the reference's step numbers, halves to even.
    use = (torch.arange(steps) * ((BASE_STEPS - 1) / max(1, steps - 1))).round().long().clamp(max=BASE_STEPS - 1)
    return use.tolist(), kept[use].clamp_min(1e-9).tolist()


@torch.inference_mode()
def sample(model, text, frames, steps, guidance, seed):
    """Motion features [frames, 369] in metres for a text vector."""
    device = text.device
    noise = torch.Generator("cpu").manual_seed(seed)
    x = torch.randn(1, frames, FEATURES, generator=noise).to(device)
    texts = torch.stack((text, torch.zeros_like(text)))
    use, kept = schedule(steps)
    for i in reversed(range(steps)):
        told, free = model(x.expand(2, -1, -1), texts, use[i]).chunk(2)
        clean = free + guidance * (told - free)
        rest = (x - math.sqrt(kept[i]) * clean) / math.sqrt(1 - kept[i])
        before = kept[i - 1] if i else 1.
        x = math.sqrt(before) * clean + math.sqrt(1 - before) * rest
    return model.finish(x[0])
