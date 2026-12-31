"""Offline checks for safe-pool admission, isolated decoding and the review sample."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
import urllib.request
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import liked_sweep


class LikedSweepTests(unittest.TestCase):
    def test_safe_manifest_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            base = {"id": 1, "tier": "liked", "weight": 100, "nsfw_level": "None"}
            corpus.write_text(json.dumps(base) + "\n")
            self.assertEqual(list(liked_sweep.safe_rows(root)), [base])
            for bad in ({"nsfw_level": "Mature"}, {"nsfw_level": None}, {"weight": 99.5},
                        {"id": "../invalid"}, {"tier": "niche_supplement"}):
                with self.subTest(bad=bad):
                    corpus.write_text(json.dumps({**base, **bad}) + "\n")
                    with self.assertRaises(ValueError):
                        list(liked_sweep.safe_rows(root))

    def test_cdn_redirect_stays_on_https_image_hosts(self):
        redirect = liked_sweep._ImageRedirect()
        url = "https://image.civitai.com/path/example.jpg"
        request = urllib.request.Request(url)
        target = "https://blobs-b2.civitai.com/path/example.jpg"
        self.assertEqual(redirect.redirect_request(request, None, 301, "", {}, target).full_url, target)
        for target in ("https://example.com/file", "http://blobs-b2.civitai.com/file",
                       "https://blobs-b2.civitai.com@example.com/file"):
            self.assertIsNone(redirect.redirect_request(request, None, 301, "", {}, target))

    def test_decoder_keeps_native_format_and_rejects_disguised_payload(self):
        with tempfile.TemporaryDirectory() as directory, liked_sweep.IsolatedWorker() as worker:
            path = Path(directory) / "sample.part"
            path.write_bytes(b"<html>not an image</html>")
            self.assertEqual(worker.call(path)["rejected"], "UnidentifiedImageError")
            Image.new("RGB", (64, 64), "white").save(path, format="GIF")
            self.assertEqual(worker.call(path)["rejected"], "UnidentifiedImageError")
            Image.new("RGB", (64, 64), "white").save(path, format="PNG")
            result = worker.call(path)
            self.assertEqual(result["extension"], "png")
            diag = result["diagnostics"]
            self.assertIsNone(diag["style"]["declared"])
            self.assertEqual(diag["size"], [64, 64])
            self.assertTrue(any(f["metric"].startswith("catastrophic.")
                                for f in diag["findings"] if f["kind"] == "outside_range"))

    def test_sampling_keeps_extremes_and_unflagged_controls(self):
        severe = [{"id": i, "diagnostics": {"findings": [
            {"kind": "outside_range", "distance": i, "metric": "tone.clipping"}
        ]}} for i in range(40)]
        clean = [{"id": i, "diagnostics": {"findings": []}} for i in range(40, 70)]
        rows = severe + clean
        examples = liked_sweep.pick_examples(rows)
        self.assertEqual(examples, liked_sweep.pick_examples(rows))
        self.assertEqual([r["id"] for r in examples["tone"][:8]], list(range(39, 31, -1)))
        self.assertEqual(len({r["id"] for r in examples["tone"]}), 12)
        self.assertEqual(len({r["id"] for r in examples["Unflagged control"]}), 24)
        self.assertTrue(all(r in clean for r in examples["Unflagged control"]))

    def test_page_splits_on_preview_bytes_and_escapes_facts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "review"
            previews = output / "previews"
            previews.mkdir(parents=True)
            rows = []
            for iid in (1, 2, 3):
                preview = previews / f"{iid}.jpg"
                Image.new("RGB", (20, 20), "white").save(preview)
                rows.append({"id": iid, "family": "<test>", "style": "unlabelled", "weight": 100 + iid,
                             "file": f"images/{iid}.jpg", "diagnostics": {"groups": {}, "findings": [
                                 {"kind": "fact", "fact": "sample", "detail": "<script>"}
                             ]}})
            with mock.patch.object(liked_sweep, "PAGE_BYTES", 1300):
                self.assertEqual(liked_sweep.sample_page(root, output, rows),
                                 ["flagged.html", "flagged-2.html"])
            first = (output / "flagged.html").read_text()
            self.assertIn("previews/", first)
            self.assertIn("&lt;script&gt;", first)
            self.assertIn("&lt;test&gt;", first)
            self.assertNotIn("<script>", first)


if __name__ == "__main__":
    unittest.main()
