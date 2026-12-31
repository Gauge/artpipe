"""The gallery's Latest view: grouping, captions, incremental scans and loopback serving."""

from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/dev"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import latest
import review_server as server


class LatestTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name).resolve()
        self.home = self.base / "home"
        self.output = self.home / "output"
        self.output.mkdir(parents=True)
        self.now = time.time()

    def add(self, name, minutes=10, data=b"media", root=None):
        path = (root or self.output) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        stamp = self.now - minutes * 60
        os.utime(path, (stamp, stamp))
        return path

    def cards(self, hours=24, watch=()):
        view = latest.Latest(self.home, watch)
        view.refresh()
        return view.cards(hours)

    def test_one_card_per_run_or_folder_newest_first(self):
        run = "artpipe/20261216T100000Z-abc"
        self.add(run + "/manifest.json", data=json.dumps(
            {"job": {"steps": [{"kind": "depth"}, {"kind": "cutout"}]}}).encode())
        self.add(run + "/one/a.png", 30)
        newest = self.add(run + "/two/b.glb", 12)
        self.add("showcase/_charbase/front.png", 5)
        self.add("showcase/_charbase/notes.txt", 1)
        run_card, = [c for c in self.cards() if "/output/artpipe/" in c["folder"]]
        self.assertEqual((run_card["label"], run_card["more"], run_card["file"]["type"]),
                         ("depth + cutout", 1, "model"))
        self.assertEqual(run_card["file"]["path"], str(newest))
        self.assertEqual([c["label"] for c in self.cards()], ["charbase", "depth + cutout"])

    def test_contact_sheet_wins_over_newer_files(self):
        self.add("showcase/_envstyles/toon-contact.png", 40)
        self.add("showcase/_envstyles/later.png", 2)
        self.add("showcase/_envstyles/contact_shadow.png", 1)
        card, = self.cards()
        self.assertTrue(card["file"]["path"].endswith("toon-contact.png"))
        self.assertEqual((card["more"], card["caption"]), (2, "toon contact sheet"))

    def test_frame_sequence_is_one_item(self):
        for i in range(12):
            self.add(f"walker/frames/frame_{i:04}.png")
        self.add("walker/take.mp4", 30)
        for i in range(1, 5):
            self.add(f"poses/take{i}.png")
        cards = {c["label"]: c for c in self.cards()}
        self.assertEqual((cards["walker"]["file"]["sequence"], cards["walker"]["more"]), (12, 1))
        self.assertNotIn("sequence", cards["poses"]["file"])

    def test_skips_caches_temp_files_links_and_derived_folders(self):
        for name in ("work/cache/a.png", "work/tmp/a.png", "work/temp/a.png", "work/tmpu_0867mv/out/a.png", "work/.hidden/a.png",
                     "work/ComfyUI_temp_abc_00001_.png", "gallery/thumbs/a.png", "review/bundle/a.png",
                     "work/readme.txt"):
            self.add(name)
        outside = self.add("private.png", root=self.base)
        (self.output / "work/link.png").symlink_to(outside)
        self.assertEqual(self.cards(), [])

    def test_time_window(self):
        self.add("new/a.wav", 60)
        self.add("old/a.wav", 10 * 60)
        self.assertEqual([c["label"] for c in self.cards(6)], ["new"])
        self.assertEqual([c["label"] for c in self.cards(24)], ["new", "old"])

    def test_captions_from_showcase_entries_and_reports(self):
        picture = self.add("showcase/icon/potion.png")
        (picture.parent / "showcase.json").write_text(json.dumps({"examples": [
            {"caption": "A red\npotion icon.", "outputs": [{"path": "output/showcase/icon/potion.png"}]}]}))
        self.add("validation/seams/after.png")
        self.add("validation/seams/REPORT.md", data=b"intro\n# Seam fix for tiles\n")
        self.assertEqual({c["label"]: c["caption"] for c in self.cards()},
                         {"icon": "A red potion icon.", "seams": "Seam fix for tiles"})

    def test_watch_globs_name_cards_after_the_worker(self):
        trees = self.base / "trees"
        self.add("shot.png", root=trees / "showsprites/output")
        self.add("showcase/_studio3d/chair.glb", root=trees / "show3d/output")
        self.add("work/hit.ogg", root=trees / "showaudio/output")
        cards = self.cards(watch=[str(trees / "*/output"), str(trees / "missing")])
        self.assertEqual({c["label"] for c in cards}, {"showsprites", "studio3d", "showaudio"})

    def test_incremental_scan_finds_new_folders_and_files(self):
        self.add("first/a.png", 120)
        view = latest.Latest(self.home)
        view.scan()
        self.add("second/deeper/b.png", 0)
        view.scan()
        self.assertEqual(len(view.cards(24)), 2)
        self.add("second/deeper/c.png", 0)
        view.scan()
        self.assertEqual(sorted(c["more"] for c in view.cards(24)), [0, 1])

    def test_review_sheets_are_listed_newest_first_with_full_size_media(self):
        from PIL import Image
        import io
        png = io.BytesIO()
        Image.new("RGB", (30, 20), "white").save(png, "PNG")
        base = "trials/x/checkpoints/"
        self.add(base + "A-one/latest.png", 30, png.getvalue())
        self.add(base + "A-one/20261216-000000.png", 31, png.getvalue())    # dated copies are not sheets
        self.add(base + "A-one/latest.jpg", 30)
        self.add(base + "journey.png", 5, png.getvalue())
        self.add(base + "journey.jpg", 5)
        self.add("trials/x/other/latest.png", 1, png.getvalue())             # not under checkpoints
        view = latest.Latest(self.home)
        view.refresh()
        sheets = view.sheets()
        self.assertEqual([s["label"] for s in sheets], ["journey", "A-one"])
        self.assertEqual((sheets[0]["width"], sheets[0]["height"]), (30, 20))
        self.assertEqual(view.resolve(sheets[0]["id"]).name, "journey.png")
        with server.ReviewServer(self.home) as app:
            worker = threading.Thread(target=app.serve_forever, args=(.01,), daemon=True)
            worker.start()
            try:
                with closing(http.client.HTTPConnection(app.host, timeout=3)) as client:
                    client.request("GET", "/latest?24")
                    served = json.loads(client.getresponse().read())["sheets"]
                    self.assertEqual([s["label"] for s in served], ["journey", "A-one"])
                with closing(http.client.HTTPConnection(app.host, timeout=3)) as client:
                    client.request("GET", "/media/" + served[0]["id"])
                    response = client.getresponse()
                    self.assertEqual((response.status, response.read()), (200, png.getvalue()))
            finally:
                app.shutdown()
                worker.join(1)

    def test_review_sheets_at_any_depth_are_labelled_by_their_path(self):
        from PIL import Image
        import io
        png = io.BytesIO()
        Image.new("RGB", (30, 20), "white").save(png, "PNG")
        base = "trials/x/checkpoints/"
        self.add(base + "C1-refset/latest.png", 10, png.getvalue())
        self.add(base + "C1-refset/breakdown-pass-1/latest.png", 30, png.getvalue())
        self.add(base + "C1-refset/breakdown-pass-1/20261216-000000.png", 31, png.getvalue())  # dated: not a sheet
        self.add(base + "C1-refset/breakdown-pass-1/deeper/still/latest.png", 20, png.getvalue())
        self.add(base + "C1-refset/other.png", 4, png.getvalue())                             # not latest.png
        self.add("trials/x/checkpoints-archive/C5/latest.png", 50, png.getvalue())             # archive is not checkpoints
        self.add("trials/x/other/breakdown/latest.png", 60, png.getvalue())
        self.add(base + "C9-old/latest.png", 1, png.getvalue())
        self.add("trials/x/checkpoints-archive/C9-old/latest.png", 1, png.getvalue())
        self.add("trials/x/checkpoints/archive/C8-old/latest.png", 1, png.getvalue())
        view = latest.Latest(self.home)
        view.refresh()
        self.assertEqual([s["label"] for s in view.sheets()],
                         ["C9-old", "C1-refset", "C1-refset/breakdown-pass-1/deeper/still", "C1-refset/breakdown-pass-1"])
        self.assertFalse([c for c in view.cards(24) if "archive" in c["folder"]])   # archives never reach Latest

    def test_loopback_serving(self):
        trees = self.base / "trees"
        for i in range(5):
            self.add(f"frames/f{i:03}.png", root=trees / "walker/output")
        sound = self.add("voice/line.wav", data=b"sound")
        with server.ReviewServer(self.home, watch=[str(trees / "*/output")]) as app:
            worker = threading.Thread(target=app.serve_forever, args=(.01,), daemon=True)
            worker.start()

            def get(route, **headers):
                with closing(http.client.HTTPConnection(app.host, timeout=3)) as client:
                    client.request("GET", route, headers=headers)
                    response = client.getresponse()
                    return response.status, response.read()

            try:
                status, body = get("/latest?24")
                self.assertEqual(status, 200)
                cards = {c["label"]: c for c in json.loads(body)["cards"]}
                audio = cards["voice"]["file"]["id"]
                self.assertEqual(get("/media/" + audio), (200, b"sound"))
                self.assertEqual(get("/media/" + audio, Host="example.com")[0], 403)
                files = json.loads(get("/latest/" + cards["walker"]["id"])[1])["files"]
                self.assertEqual(files[0]["sequence"], 5)
                frames = json.loads(get("/animation/" + files[0]["id"])[1])["frames"]
                self.assertEqual(len(frames), 5)
                self.assertEqual(get("/media/" + frames[4]["src"]), (200, b"media"))
                self.assertEqual(get("/media/unknown")[0], 404)
                self.assertEqual(get("/latest/unknown")[0], 404)
                # A file swapped for a link after the scan is no longer served.
                sound.unlink()
                sound.symlink_to(self.add("secret.wav", root=self.base))
                self.assertEqual(get("/media/" + audio)[0], 404)
            finally:
                app.shutdown()
                worker.join(1)
        self.assertFalse((self.home / "data").exists())


if __name__ == "__main__":
    unittest.main()
