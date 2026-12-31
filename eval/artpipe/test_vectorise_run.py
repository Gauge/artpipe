"""Verify the runtime adapter and its vector and optical output contracts."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

from capabilities.vectorise import run
import optical
import vectorise

SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 16"><path d="M1 1H8V8Z" fill="#416ea5"/></svg>'


class VectoriseRunTests(unittest.TestCase):
    def test_runtime_preserves_options_and_rasterises_native_optical_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dest = root / "result"
            dest.mkdir()
            source = root / "source.png"
            step = {"input": "source", "mode": "silhouette", "curve_mode": "pixel",
                    "preview_sizes": [12], "optical_sizes": [8], "seed": "17",
                    "fill_color": "#416EA5", "min_area": 1}
            rgba = np.zeros((16, 24, 4), dtype=np.uint8)
            rgba[3, 4] = [65, 110, 165, 255]

            def resolve(name):
                self.assertEqual(name, "source")
                return str(source)

            def convert(path, output, **options):
                self.assertEqual(path, source)
                self.assertEqual(output, dest)
                (output / options["svg_name"]).write_text(SVG)

            with (patch.object(vectorise, "vectorise_image", side_effect=convert) as convert_call,
                  patch.object(vectorise, "rasterise_svg", return_value=rgba) as raster,
                  patch.object(optical, "export") as export):
                result = run.run(step, str(dest), resolve, None)
            self.assertEqual(result, dest / "out.svg")
            self.assertEqual(result.read_text(), SVG)
            convert_call.assert_called_once_with(
                source, dest, mode="silhouette", colors=None, palette=None, space="oklab",
                smoothing=None, corner_threshold=None, min_area=1, layering="stacked", curve_mode="pixel",
                subpixel=None, input_source="auto", threshold=128, adaptive=False, adaptive_window=31,
                defringe=True, defringe_aa=True, denoise=0, fill_color="#416EA5", paper=None, path_precision=2,
                preview_sizes=[12], contours=None, svg_name="out.svg", meta_name="vector.json",
                write_previews=True, seed=17,
            )
            raster.assert_called_once_with(result, 24, 16, crisp_edges=True)
            sent_step, image, sent_dest, resolve_again = export.call_args.args
            self.assertIs(sent_step, step)
            self.assertEqual((image.size, image.mode, image.getpixel((4, 3))), ((24, 16), "RGBA", (65, 110, 165, 255)))
            self.assertEqual(sent_dest, dest)
            self.assertIs(resolve_again, resolve)
            with patch.object(vectorise, "measure_vector_outputs", return_value={"node_count": 3}) as measure:
                self.assertEqual(run.measure(step, str(result)), {"node_count": 3})
                measure.assert_called_once_with(step, result)

    def test_defaults_request_all_preview_scales_without_optical_export(self):
        with patch.object(vectorise, "vectorise_image") as convert, patch.object(optical, "export") as export:
            result = run.run({"input": "sample"}, Path("result"), lambda _: "resolved.png", None)
        self.assertEqual(result, Path("result/out.svg"))
        for key, value in {"mode": "layered", "curve_mode": "spline", "preview_sizes": [32, 64, 128, 256],
                           "seed": 0, "min_area": None}.items():
            self.assertEqual(convert.call_args.kwargs[key], value)
        export.assert_not_called()
