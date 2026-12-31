"""Check byte-exact tensor equivalence on synthetic checkpoint metadata."""

from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/dev"))

import verify_pt_vs_safetensors as verifier


def text(value):
    raw = value.encode()
    return b"X" + struct.pack("<I", len(raw)) + raw


def metadata():
    # A dict containing one float tensor, offset by one element in its storage.
    storage = b"(" + text("storage") + b"ctorch\nFloatStorage\n" + text("0") + text("cpu") + b"K\x03tQ"
    dims = b"K\x01K\x02\x85K\x01\x85"
    return b"\x80\x02}(" + text("weights") + b"ctorch._utils\n_rebuild_tensor_v2\n(" + storage + dims + b"tRu."


class CheckpointEquivalenceTests(unittest.TestCase):
    def test_symbolic_tensor_retains_storage_offset_and_dimensions(self):
        tensors, ops, globals_seen = verifier.parse_pickle(metadata())
        self.assertEqual(set(tensors), {"weights"})
        tensor = tensors["weights"]
        self.assertEqual((tensor.offset, tensor.size, tensor.stride), (1, (2,), (1,)))
        self.assertEqual((tensor.storage.cls, tensor.storage.key, tensor.storage.location, tensor.storage.numel),
                         ("FloatStorage", "0", "cpu", 3))
        self.assertEqual((ops["BINPERSID"], ops["REDUCE"], ops["SETITEMS"]), (1, 1, 1))
        self.assertEqual(globals_seen, {"torch._utils _rebuild_tensor_v2", "torch FloatStorage"})
        self.assertEqual(verifier.numel((2, 3)), 6)
        self.assertTrue(verifier.contiguous((2, 1, 3), (3, 99, 1)))
        self.assertFalse(verifier.contiguous((2, 3), (1, 2)))

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "safetensors unavailable")
    def test_report_compares_tensor_slice_and_detects_payload_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            source, target, report = (base / n for n in ("source.pt", "copy.safetensors", "report.json"))
            with ZipFile(source, "w") as archive:
                archive.writestr("sample/data.pkl", metadata())
                archive.writestr("sample/data/0", struct.pack("<fff", 17., .5, -2.))
            header = json.dumps({"weights": {"shape": [2], "dtype": "F32", "data_offsets": [0, 8]}}).encode()
            expected = struct.pack("<ff", .5, -2.)
            for payload, code, status in ((expected, 0, "match"), (struct.pack("<ff", .5, 2.), 1, "bytes_differ")):
                with self.subTest(status=status), patch.object(
                    sys, "argv", ["verify", str(source), str(target), "--json", str(report)],
                ), redirect_stdout(io.StringIO()):
                    target.write_bytes(struct.pack("<Q", len(header)) + header + payload)
                    self.assertEqual(verifier.main(), code)
                    self.assertEqual(json.loads(report.read_text()), {
                        "matched": 1 if code == 0 else 0, "tensors_pt": 1, "tensors_st": 1,
                        "only_in_safetensors": [],
                        "tensors": [{"name": "weights", "shape": [2], "dtype_pt": "F32", "dtype_st": "F32",
                                     "bytes": 8, "sha256_pt": hashlib.sha256(expected).hexdigest(),
                                     "sha256_st": hashlib.sha256(payload).hexdigest(), "status": status}],
                    })
