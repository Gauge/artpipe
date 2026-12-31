import unittest

from capabilities.objectfit.detail_registration import supported_offsets


class ReliefEvidence(unittest.TestCase):
    def test_nearby_ambiguous_strokes_cannot_confirm_each_other(self):
        self.assertEqual(supported_offsets([(3,1,.62),(4,1,.65)],120),[])

    def test_keep_weak_neighbour_only_on_same_translation(self):
        strong = (2,-5,.90)
        neighbour = (3,-6,.57)
        unrelated = (2,8,.61)
        self.assertEqual(supported_offsets([strong,neighbour,unrelated],100),[strong,neighbour])
