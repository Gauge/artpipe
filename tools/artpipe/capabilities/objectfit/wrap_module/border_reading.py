"""Resolve unlabelled outline neighbours from registered views of one asset."""

import cv2
import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    gaussian_filter,
)
from scipy.spatial import cKDTree

from .grown_edges import EdgeEvidence


def appearance(rgb):
    """Lab colour and local contrast at the scale of the border sample."""
    lab = cv2.cvtColor(np.asarray(rgb, dtype=np.float32) / 255, cv2.COLOR_RGB2LAB)
    light = lab[..., 0]
    dy, dx = np.gradient(gaussian_filter(light, 0.8))
    fine = light - gaussian_filter(light, 2)
    return np.dstack(
        (
            gaussian_filter(light, 1.35) / 14,
            gaussian_filter(lab[..., 1], 1.35) / 7,
            gaussian_filter(lab[..., 2], 1.35) / 7,
            np.log1p(np.sqrt(gaussian_filter(fine**2, 2.3))),
            np.log1p(np.sqrt(gaussian_filter(dx**2, 2.3))),
            np.log1p(np.sqrt(gaussian_filter(dy**2, 2.3))),
        )
    )


def label_map(layers, order, figure):
    """Build a foreground ownership map in the recorded outer-to-inner order."""
    owner = np.where(figure, -2, -1)
    for index in reversed(range(len(order))):
        if order[index] in layers:
            owner[layers[order[index]] & figure] = index
    return owner


class BorderReader:
    """Classify patches using trusted labels from the same dressed figure."""

    def __init__(self, views, target):
        self.target = target
        self.features = {key: appearance(rgb) for key, (rgb, _) in views.items()}
        rng = np.random.default_rng(0)
        samples = {}
        for key, (_, owner) in views.items():
            for idx in np.unique(owner):
                if idx == -2:
                    continue
                interior = binary_erosion(owner == idx, iterations=3)
                points = self.features[key][interior]
                if len(points) > 1800:
                    points = points[rng.choice(len(points), 1800, replace=False)]
                if len(points):
                    samples.setdefault(idx, []).append(points)
        self.keys = np.array(sorted(samples))
        self.trees = [cKDTree(np.concatenate(samples[idx])) for idx in self.keys]

    def scores(self, features):
        if not len(features):
            return np.empty((0, len(self.trees)))
        return np.column_stack(
            [
                tree.query(features, k=min(7, tree.n))[0]
                .reshape(len(features), -1)
                .mean(1)
                for tree in self.trees
            ]
        )

    def _carry_local_edges(self, strips, confirmed, other, border):
        """Use nearby, confident strips when the same material continues."""
        start, stop = np.nonzero(confirmed)
        y, x = np.nonzero(border & ~confirmed & ~other)
        if not len(start) or not len(y):
            return
        distance, nearest = cKDTree(np.c_[start, stop]).query(np.c_[y, x])
        opposite = np.argwhere(other)
        rival = cKDTree(opposite).query(np.c_[y, x])[0] if len(opposite) else np.inf
        if not len(nearest):
            return
        mismatch = np.linalg.norm(
            strips[y, x] - strips[start[nearest], stop[nearest]], axis=1
        )
        select = (distance <= 16) & (mismatch < 0.35) & (distance + 2 < rival)
        confirmed[y[select], x[select]] = True

    def read(self, key, owners, *, thin=()):
        """Recover border ownership and appearances of declared thin overlayers."""
        seen = owners == self.target
        border = seen & ~binary_erosion(seen)
        square = np.ones((3, 3), bool)

        def near(value):
            return binary_dilation(value, structure=square) & border

        above = (owners >= 0) & (owners < self.target)
        hidden = near(above)
        own = (near(owners > self.target) | near(owners == -1)) & ~hidden
        silhouette = near(owners == -1) & own
        unchecked = border & ~hidden & ~own
        if unchecked.any():
            signed = gaussian_filter(
                distance_transform_edt(~seen) - distance_transform_edt(seen), 2
            )
            gy, gx = np.gradient(signed)
            yy, xx = np.nonzero(border)
            direction = np.c_[gy[yy, xx], gx[yy, xx]]
            direction /= np.maximum(
                1e-8, np.linalg.norm(direction, axis=1, keepdims=True)
            )
            steps = np.array([3, 5, 7, 9, 12])
            coords = np.rint(
                np.c_[yy, xx][:, None] + direction[:, None] * steps[None, :, None]
            ).astype(int)
            coords = np.clip(coords, 0, np.array(seen.shape) - 1)
            rows_all, cols_all = coords.transpose(2, 0, 1)
            strips = np.zeros_like(self.features[key])
            strips[yy, xx] = self.features[key][rows_all, cols_all].mean(axis=1)
            unresolved = unchecked[yy, xx]
            ys, xs = yy[unresolved], xx[unresolved]
            rows, cols = rows_all[unresolved], cols_all[unresolved]
            observed = self.scores(
                self.features[key][rows, cols].reshape(-1, 6)
            ).reshape(len(xs), len(steps), -1)
            under = (self.keys > self.target) | (self.keys == -1)
            over = (self.keys >= 0) & (self.keys < self.target)
            best_under = np.min(observed[:, :, under], axis=2, initial=np.inf)
            best_over = np.min(observed[:, :, over], axis=2, initial=np.inf)
            best_piece = np.min(
                observed[:, :, self.keys == self.target], axis=2, initial=np.inf
            )
            # Cast independent votes so shadows and an unrelated second
            # edge at the far end cannot contaminate the whole strip.
            weights = np.array([0.27, 0.25, 0.20, 0.16, 0.12])
            under_votes = (best_under < 0.78) & (
                best_under + 0.028 < np.minimum(best_over, best_piece)
            )
            over_votes = (best_over < 0.78) & (
                best_over + 0.028 < np.minimum(best_under, best_piece)
            )
            under_score = under_votes @ weights
            over_score = over_votes @ weights
            own_pixel = (under_score >= 0.33) & (under_score > over_score + 0.09)
            hidden_pixel = (over_score >= 0.33) & (over_score > under_score + 0.09)
            own[ys[own_pixel], xs[own_pixel]] = True
            hidden[ys[hidden_pixel], xs[hidden_pixel]] = True
            inferred = hidden_pixel[:, None] & over_votes & (owners[rows, cols] == -2)
            above[rows[inferred], cols[inferred]] = True
            backdrop = own_pixel & ((owners[rows, cols] == -1) @ weights >= 0.52)
            silhouette[ys[backdrop], xs[backdrop]] = True
            self._carry_local_edges(strips, own, hidden, border)
            self._carry_local_edges(strips, hidden, own, border)
        recovered = {}
        if thin and seen.any():
            # Correct thin-layer marks using the same appearance models.
            # Only search within the part's observed vertical span and in a
            # narrow, size-relative neighbourhood of its silhouette.
            row = np.flatnonzero(seen.any(axis=1))
            distance = distance_transform_edt(~seen)
            vicinity = (distance < max(12, 0.50 * np.ptp(row))) & (owners != -1)
            vicinity[: row[0]] = False
            vicinity[row[-1] + 1 :] = False
            y, x = np.nonzero(vicinity & ((owners == -2) | np.isin(owners, thin)))
            scores = self.scores(self.features[key][y, x])
            for idx in thin:
                if idx not in self.keys:
                    continue
                col = np.flatnonzero(self.keys == idx)[0]
                plane = np.zeros_like(seen)
                layer = scores[:, col]
                rival = np.min(scores[:, self.keys != idx], axis=1, initial=np.inf)
                distinct = (
                    (self.keys > self.target)
                    | (self.keys == -1)
                    | (self.keys == self.target)
                )
                opposing = np.min(scores[:, distinct], axis=1, initial=np.inf)
                accepted = (
                    (layer < 0.72) & (layer < rival + 0.16) & (layer + 0.045 < opposing)
                )
                plane[y[accepted], x[accepted]] = True
                recovered[idx] = plane
        return EdgeEvidence(
            seen, own, hidden, silhouette, border & ~hidden & ~own, above
        ), recovered
