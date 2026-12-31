"""SAM 3 worker: GPU memory only after the broker grant, room for the measured peak, one OOM retry."""

import contextlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import element_masks  # noqa: E402


class FakeOOM(RuntimeError):
    pass


class LeasedSegment(unittest.TestCase):
    def setUp(self):
        self.calls = []

        @contextlib.contextmanager
        def lease():
            self.calls.append("grant")
            try:
                yield
            finally:
                self.calls.append("release")

        self.lease = lease

    def run_once(self, segment, prepare=None, ahead=None):
        return element_masks.leased_segment(
            lease=self.lease,
            make_room=lambda need: self.calls.append(f"room {need}"),
            build=lambda: self.calls.append("build") or "model",
            segment=segment,
            release=lambda model: self.calls.append("free model"),
            is_oom=lambda exc: isinstance(exc, FakeOOM),
            prepare=prepare,
            ahead=ahead,
        )

    def test_model_is_built_only_after_the_grant_and_room_covers_the_measured_peak(self):
        # A waiting worker held a 726 MiB CUDA context before its grant, so the figure must cover
        # the measured peak (4796 MiB on the 16 GB host) and a context, not only the peak.
        out = self.run_once(lambda model: self.calls.append("segment") or ["masks"])
        self.assertEqual(out, ["masks"])
        need = element_masks.SAM3_VRAM_MIB
        self.assertEqual(need, 6000)
        self.assertEqual(self.calls, ["grant", f"room {need}", "build", "segment", "free model", "release"])

    def test_oom_frees_the_server_and_retries_once(self):
        tries = []

        def segment(model):
            tries.append(model)
            if len(tries) == 1:
                raise FakeOOM("CUDA out of memory")
            return ["masks"]

        self.assertEqual(self.run_once(segment), ["masks"])
        self.assertEqual(self.calls.count(f"room {element_masks.SAM3_VRAM_MIB}"), 2)

    def test_cpu_checkpoint_preparation_precedes_the_gpu_grant(self):
        self.run_once(lambda model: self.calls.append("segment"), prepare=lambda: self.calls.append("cpu load"))
        self.assertEqual(self.calls[:3], ["cpu load", "grant", f"room {element_masks.SAM3_VRAM_MIB}"])

    def test_a_worker_whose_turn_is_not_near_loads_after_the_grant_and_only_once(self):
        load = lambda: self.calls.append("cpu load")
        self.run_once(lambda model: None, prepare=load, ahead=lambda: False)
        self.assertEqual(self.calls[:3], ["grant", "cpu load", f"room {element_masks.SAM3_VRAM_MIB}"])
        self.calls.clear()
        self.run_once(lambda model: None, prepare=load, ahead=lambda: load() or True)
        self.assertEqual(self.calls[:2], ["cpu load", "grant"])
        self.assertEqual(self.calls.count("cpu load"), 1)

    def test_a_second_oom_is_raised(self):
        def segment(model):
            raise FakeOOM("CUDA out of memory")

        with self.assertRaises(FakeOOM):
            self.run_once(segment)
        self.assertEqual(self.calls[-2:], ["free model", "release"])



class DeclaredNeed(unittest.TestCase):
    """The one SAM 3 figure is the measured peak plus a margin, and every place that declares it agrees."""

    def test_figure_is_measured_peak_plus_margin_and_fits_an_8_gb_card(self):
        from segment import SAM3_MARGIN_MIB, SAM3_PEAK_MIB, SAM3_VRAM_MIB

        self.assertEqual((SAM3_PEAK_MIB, SAM3_MARGIN_MIB, SAM3_VRAM_MIB), (4800, 1200, 6000))
        self.assertGreaterEqual(SAM3_PEAK_MIB, 4796)      # highest peak measured, 16 GB host, 976-item bench
        self.assertGreaterEqual(SAM3_MARGIN_MIB, 450 + 543)  # CUDA context plus the spread between workloads
        self.assertLess(SAM3_VRAM_MIB, 7269)              # free memory of an 8 GB card: it must be able to run there

    def test_capability_manifest_declares_the_same_figure(self):
        import json
        from segment import SAM3_VRAM_MIB

        doc = json.loads((ROOT / "tools/artpipe/capabilities/segment/manifest.json").read_text())
        self.assertEqual(doc["engines"]["sam3"]["vram_mib"], SAM3_VRAM_MIB)
        self.assertEqual(doc["resources"]["vram_mib"], SAM3_VRAM_MIB)
        self.assertIn("4796", doc["engines"]["sam3"]["notes"])  # the measurement is stated with the figure


if __name__ == "__main__":
    unittest.main()
