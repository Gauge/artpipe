import base64, io, sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve_hf_vlm as S  # noqa: E402


def data_url(color, size=(8, 6)):
    from PIL import Image
    buf = io.BytesIO(); Image.new("RGB", size, color).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class BuildMessages(unittest.TestCase):
    def test_images_and_text_keep_their_order(self):
        raw = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url((255, 0, 0))}},
                                           {"type": "image_url", "image_url": {"url": data_url((0, 0, 255), (4, 4))}},
                                           {"type": "text", "text": "Is there a defect?"}]}]
        msgs, images = S.build_messages(raw)
        self.assertEqual([p["type"] for p in msgs[0]["content"]], ["image", "image", "text"])
        self.assertEqual([im.size for im in images], [(8, 6), (4, 4)])
        self.assertEqual(images[0].getpixel((0, 0)), (255, 0, 0))
        self.assertIs(msgs[0]["content"][0]["image"], images[0])

    def test_plain_string_content_becomes_a_text_part(self):
        msgs, images = S.build_messages([{"role": "user", "content": "hello"}])
        self.assertEqual(msgs, [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]); self.assertEqual(images, [])

    def test_image_path_and_bare_url_string(self):
        import tempfile
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.png"; Image.new("RGBA", (5, 5), (1, 2, 3, 0)).save(p)
            msgs, images = S.build_messages([{"role": "user", "content": [{"type": "image_url", "image_url": str(p)}]}])
        self.assertEqual((images[0].mode, images[0].size, images[0].getpixel((0, 0))), ("RGB", (5, 5), (1, 2, 3)))
        self.assertEqual(msgs, [{"role": "user", "content": [{"type": "image", "image": images[0]}]}])


if __name__ == "__main__":
    unittest.main()
