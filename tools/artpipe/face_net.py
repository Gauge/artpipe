"""HRNetV2-W18 with a heatmap head: 28 points of a drawn face (needs Torch).

Written after the published layout (Sun et al., 2019) so that the MIT weights `anime-face-detector-hrnetv2` load by name.
Points: 0-4 jaw (2 is the chin), 5-7 and 8-10 brows, 11-16 and 17-22 eyes, 23 nose, 24-27 mouth (corner, top, corner, bottom)."""
import torch
from torch import nn

POINTS = 28
SIDE = 256          # input side; heatmaps are a quarter of it
PAD = 1.25          # the crop is this much larger than the face's box
MEAN, STD = (.485, .456, .406), (.229, .224, .225)
WIDTHS = (18, 36, 72, 144)


def _conv(a, b, kernel=3, stride=1):
    return [nn.Conv2d(a, b, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(b)]


class Basic(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv1, self.bn1 = _conv(width, width)
        self.conv2, self.bn2 = _conv(width, width)

    def forward(self, x):
        return torch.relu(x + self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x))))))


class Bottleneck(nn.Module):
    def __init__(self, a, width=64):
        super().__init__()
        self.conv1, self.bn1 = _conv(a, width, 1)
        self.conv2, self.bn2 = _conv(width, width)
        self.conv3, self.bn3 = _conv(width, 4 * width, 1)
        self.downsample = nn.Sequential(*_conv(a, 4 * width, 1)) if a != 4 * width else None

    def forward(self, x):
        y = torch.relu(self.bn1(self.conv1(x)))
        y = self.bn3(self.conv3(torch.relu(self.bn2(self.conv2(y)))))
        return torch.relu(y + (x if self.downsample is None else self.downsample(x)))


def _between(i, j):
    """Layers that bring branch j to the size of branch i."""
    if i == j:
        return None
    if j > i:
        return nn.Sequential(*_conv(WIDTHS[j], WIDTHS[i], 1), nn.Upsample(scale_factor=2 ** (j - i), mode="bilinear", align_corners=False))
    steps = [nn.Sequential(*_conv(WIDTHS[j], WIDTHS[j], stride=2), nn.ReLU()) for _ in range(i - j - 1)]
    return nn.Sequential(*steps, nn.Sequential(*_conv(WIDTHS[j], WIDTHS[i], stride=2)))


class Fuse(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.branches = nn.ModuleList(nn.Sequential(*(Basic(w) for _ in range(4))) for w in WIDTHS[:n])
        self.fuse_layers = nn.ModuleList(nn.ModuleList(_between(i, j) for j in range(n)) for i in range(n))

    def forward(self, xs):
        xs = [branch(x) for branch, x in zip(self.branches, xs)]
        return [torch.relu(sum(x if f is None else f(x) for f, x in zip(row, xs))) for row in self.fuse_layers]


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = _conv(3, 64, stride=2)
        self.conv2, self.bn2 = _conv(64, 64, stride=2)
        self.layer1 = nn.Sequential(Bottleneck(64), *(Bottleneck(256) for _ in range(3)))
        enter = lambda a, b, stride=1: nn.Sequential(*_conv(a, b, stride=stride), nn.ReLU())  # noqa: E731
        self.transition1 = nn.ModuleList([enter(256, 18), nn.Sequential(enter(256, 36, 2))])
        self.stage2 = nn.Sequential(Fuse(2))
        self.transition2 = nn.ModuleList([None, None, nn.Sequential(enter(36, 72, 2))])
        self.stage3 = nn.Sequential(*(Fuse(3) for _ in range(4)))
        self.transition3 = nn.ModuleList([None, None, None, nn.Sequential(enter(72, 144, 2))])
        self.stage4 = nn.Sequential(*(Fuse(4) for _ in range(3)))

    def forward(self, x):
        x = torch.relu(self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x))))))
        x = self.layer1(x)
        xs = self.stage2([step(x) for step in self.transition1])
        xs = self.stage3([*xs, self.transition2[2](xs[-1])])
        return self.stage4([*xs, self.transition3[3](xs[-1])])


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        total = sum(WIDTHS)
        self.final_layer = nn.Sequential(nn.Conv2d(total, total, 1), nn.BatchNorm2d(total), nn.ReLU(), nn.Conv2d(total, POINTS, 1))

    def forward(self, xs):
        size = xs[0].shape[2:]
        return self.final_layer(torch.cat([nn.functional.interpolate(x, size, mode="bilinear", align_corners=False) for x in xs], 1))


class FacePoints(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone, self.keypoint_head = Backbone(), Head()

    def forward(self, x):
        return self.keypoint_head(self.backbone(x))


def load(path):
    from safetensors.torch import load_file
    net = FacePoints()
    net.load_state_dict(load_file(str(path)), strict=True)
    return net.eval()
