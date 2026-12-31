"""Isolated CPU worker for the pinned Practical-RIFE 4.26 network."""

import json
from pathlib import Path
import sys

if __name__ == "__main__":  # isolated worker (-I)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import depth_map


def network(head_ch, channels):
    """IFNet of Practical-RIFE 4.26 (https://github.com/hzwer/Practical-RIFE, MIT), for pictures with extra channels."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def warp(img, flow, grids):
        b, _, h, w = img.shape
        key = (h, w, img.device)
        if key not in grids:
            gy, gx = torch.meshgrid(
                torch.linspace(-1.0, 1.0, h, device=img.device, dtype=torch.float32),
                torch.linspace(-1.0, 1.0, w, device=img.device, dtype=torch.float32),
                indexing="ij",
            )
            grids[key] = (
                torch.stack((gx, gy), dim=0).unsqueeze(0),
                torch.tensor([(w - 1.0) / 2.0, (h - 1.0) / 2.0], dtype=torch.float32, device=img.device),
            )
        base, div = grids[key]
        norm = torch.cat((flow[:, 0:1] / div[0], flow[:, 1:2] / div[1]), dim=1).float()
        grid = (base.expand(b, -1, -1, -1) + norm).permute(0, 2, 3, 1)
        return F.grid_sample(img.float(), grid, mode="bilinear", padding_mode="border", align_corners=True).to(img.dtype)

    class Head(nn.Module):
        def __init__(self, out_ch):
            super().__init__()
            self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
            self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn3 = nn.ConvTranspose2d(16, out_ch, 4, 2, 1)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            x = self.relu(self.cnn0(x))
            x = self.relu(self.cnn1(x))
            x = self.relu(self.cnn2(x))
            return self.cnn3(x)

    class ResConv(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, 1, 1)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            return self.relu(torch.addcmul(x, self.conv(x), self.beta))

    class IFBlock(nn.Module):
        def __init__(self, in_planes, c):
            super().__init__()
            self.conv0 = nn.Sequential(
                nn.Sequential(nn.Conv2d(in_planes, c // 2, 3, 2, 1), nn.LeakyReLU(0.2, True)),
                nn.Sequential(nn.Conv2d(c // 2, c, 3, 2, 1), nn.LeakyReLU(0.2, True)),
            )
            self.convblock = nn.Sequential(*(ResConv(c) for _ in range(8)))
            self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

        def forward(self, x, flow=None, scale=1):
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) / scale
                x = torch.cat((x, flow), dim=1)
            feat = self.convblock(self.conv0(x))
            tmp = F.interpolate(self.lastconv(feat), scale_factor=scale, mode="bilinear", align_corners=False)
            return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]

    class IFNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.encode = Head(out_ch=head_ch)
            block_in = [7 + 2 * head_ch] + [8 + 4 + 8 + 2 * head_ch] * 4
            self.blocks = nn.ModuleList([IFBlock(block_in[i], channels[i]) for i in range(5)])
            self.scale_list = [16, 8, 4, 2, 1]
            self._grids = {}

        def forward(self, img0, img1, t):
            ts = torch.full((img0.shape[0], 1, img0.shape[2], img0.shape[3]), float(t),
                            device=img0.device, dtype=img0.dtype)
            f0 = self.encode(img0[:, :3])
            f1 = self.encode(img1[:, :3])
            flow = mask = feat = None
            w0, w1 = img0, img1
            for i, block in enumerate(self.blocks):
                if flow is None:
                    flow, mask, feat = block(torch.cat((img0[:, :3], img1[:, :3], f0, f1, ts), dim=1),
                                             None, scale=self.scale_list[i])
                else:
                    wf0 = warp(f0, flow[:, :2], self._grids)
                    wf1 = warp(f1, flow[:, 2:4], self._grids)
                    fd, mask, feat = block(torch.cat((w0[:, :3], w1[:, :3], wf0, wf1, ts, mask, feat), dim=1),
                                           flow, scale=self.scale_list[i])
                    flow = flow + fd
                w0 = warp(img0, flow[:, :2], self._grids)
                w1 = warp(img1, flow[:, 2:4], self._grids)
            alpha = torch.sigmoid(mask)
            return w0 * alpha + w1 * (1.0 - alpha)

    return IFNet()


def read_weights(path):
    """The tensors of a .safetensors file: the length of a JSON header, the header, the numbers. Nothing in it can run,
    and the CPU environment needs no further package."""
    import torch

    data = Path(path).read_bytes()
    start = 8 + int.from_bytes(data[:8], "little")
    kinds, found = {"F32": torch.float32, "F16": torch.float16}, {}
    for name, row in json.loads(data[8:start]).items():
        if name != "__metadata__":
            first, last = row["data_offsets"]
            found[name] = torch.frombuffer(bytearray(data[start + first:start + last]), dtype=kinds[row["dtype"]]).reshape(row["shape"]).float()
    return found


def predictor(weights, threads):
    import numpy as np
    from PIL import Image
    import torch

    torch.set_num_threads(threads)
    state = read_weights(weights)
    net = network(state["encode.cnn3.weight"].shape[1], [state[f"blocks.{i}.conv0.1.0.weight"].shape[0] for i in range(5)])
    net.load_state_dict(state)
    net.eval()

    def tensor(image):
        rgba = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().unsqueeze(0) / 255
        alpha = rgba[:, 3:]
        premul = rgba[:, :3] * alpha
        # IFNet estimates motion from the first three channels but applies its
        # flow and occlusion mask to every channel. Carry premultiplied RGBA
        # beside the neutral-gray composite, even for all-black silhouettes.
        packed = torch.cat((premul + (1 - alpha) * 0.5, premul, alpha), dim=1)
        return torch.nn.functional.pad(packed, (0, -image.width % 64, 0, -image.height % 64), "replicate")

    @torch.inference_mode()
    def predict(a, b, t):
        rgba = net(tensor(a), tensor(b), t)[0, 3:, :a.height, :a.width].permute(1, 2, 0)
        rgba[..., :3] /= rgba[..., 3:].clamp_min(1e-8)
        out = (rgba.clamp(0, 1) * 255).round().byte().numpy()
        out[out[..., 3] == 0] = 0
        return Image.fromarray(out)

    return predict


def cuts(paths):
    """The pairs (i, i + 1) where another shot begins. Frames between them would be a ghost of both pictures.

    Colours and layout both change at a cut, and far more than anywhere else in the film. Sprites that jump with every frame
    and films of two or three pictures have no such place."""
    import numpy as np
    from PIL import Image

    looks = []
    for path in paths:
        with Image.open(path) as frame:
            rgba = depth_map.eight_bit(frame).convert("RGBA")
        plain = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
        plain.alpha_composite(rgba)
        small = np.asarray(plain.convert("RGB").resize((64, 36), Image.Resampling.BOX)).astype(int)
        looks.append((small, np.bincount((small // 64).reshape(-1, 3) @ [16, 4, 1], minlength=64) / (64 * 36)))
    if len(looks) < 4:
        return set()
    colour = np.array([np.abs(a[1] - b[1]).sum() / 2 for a, b in zip(looks, looks[1:])])
    layout = np.array([np.abs(a[0] - b[0]).mean() / 255 for a, b in zip(looks, looks[1:])])
    found = (colour > .2) & (layout > .08) & (colour > 3 * np.median(colour)) & (layout > 3 * np.median(layout))
    return set(np.flatnonzero(found).tolist())


def generate(paths, folder, count, loop, predict):
    from PIL import Image

    def load(i):
        with Image.open(paths[i % len(paths)]) as frame:
            return depth_map.eight_bit(frame).convert("RGBA")

    intervals = len(paths) if loop else len(paths) - 1
    ticks = count if loop else count - 1
    index, shots = -1, cuts(paths)
    for frame in range(count):
        i, part = divmod(frame * intervals, ticks)
        if i != index:
            a = b if index >= 0 else load(0)
            b = load(i + 1) if i < intervals else None
            index = i
        if part and i in shots:
            result = a if 2 * part < ticks else b
        elif part:
            result = predict(a, b, part / ticks)
            if not isinstance(result, Image.Image) or result.size != a.size or result.mode != "RGBA":
                raise ValueError("RIFE returned an invalid frame or dimensions")
            if (not result.convert("RGB").getbbox()
                    and all(max(high for _, high in im.convert("RGB").getextrema()) > 16 for im in (a, b))):  # not a fade
                raise ValueError("RIFE returned a black frame between non-black frames")
        else:
            result = a
        result.save(folder / f"{frame:04d}.png")


if __name__ == "__main__":
    job = json.load(sys.stdin)
    predict = predictor(job["weights"], job["threads"])
    generate(job["paths"], Path(job["folder"]), job["count"], job["loop"], predict)
