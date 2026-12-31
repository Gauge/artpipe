"""Exercise transfer of neighbour evidence across registered views."""

import unittest

import numpy as np

from capabilities.objectfit.wrap_module.border_reading import BorderReader, label_map


class BorderReadingTest(unittest.TestCase):
    def test_resolves_owned_and_hidden_edges_from_another_view(self):
        owners = np.full((100, 100), -2)
        owners[32:68, 32:68] = 1
        sheet = np.full((100, 100, 3), [140, 104, 196], dtype=np.uint8)
        sheet[32:68, 32:68] = [210, 211, 210]
        sheet[29:71, 12:32] = [26, 36, 46]
        sheet[29:71, 68:88] = [146, 51, 37]
        labelled = owners.copy()
        labelled[29:71, 12:32] = 2
        labelled[29:71, 68:88] = 0
        reader = BorderReader({"source": (sheet, labelled), "target": (sheet, owners)}, 1)
        evidence, _ = reader.read("target", owners)
        self.assertTrue(evidence.own[43:57, 32].all())
        self.assertTrue(evidence.hidden[43:57, 67].all())
        self.assertTrue(evidence.unknown[32, 43:57].all())
        self.assertFalse(evidence.silhouette.any())

    def test_foreground_excludes_out_of_figure_labels(self):
        foreground = np.zeros((4, 4), bool)
        foreground[1:3, 1:3] = True
        piece = np.ones_like(foreground)
        labels = label_map({"piece": piece}, ["piece"], foreground)
        self.assertTrue((labels[foreground] == 0).all())
        self.assertTrue((labels[~foreground] == -1).all())
