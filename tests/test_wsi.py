"""Optional WSI checks on synthetic patches only."""
import argparse
import json
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

HAS_WSI = all(importlib.util.find_spec(name) for name in
              ("h5py", "openslide", "PIL", "scipy", "matplotlib"))


class CoordinateImports(unittest.TestCase):
    def test_clam_utils_resolve_from_sibling_checkout(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "utils"
            package.mkdir()
            (package / "__init__.py").touch()
            (package / "file_utils.py").touch()
            code = (
                "import sys; sys.path.insert(1, sys.argv[1]); "
                "from utils import file_utils; "
                "from pathlib import Path; "
                "assert Path(file_utils.__file__).resolve() == Path(sys.argv[1]).resolve() / 'utils/file_utils.py'"
            )
            subprocess.run([sys.executable, "-c", code, tmp], cwd=root, check=True)


@unittest.skipUnless(HAS_WSI, "Install requirements-wsi.txt for WSI tests")
class WholeSlideTests(unittest.TestCase):
    def test_scores(self):
        from vis_utils.heatmap_utils import patch_scores
        out = dict(Y_hat=torch.tensor([1]),
                   fused_attention=torch.tensor([[1., 0.], [.1, .9], [.3, .7]]))
        for key, r, i in [("tissue", [.8, .1], [.1, .9]), ("cellular", [.5, .4], [.6, .3])]:
            out[key] = dict(diagnostic_evidence=torch.tensor(r), nondiagnostic_evidence=torch.tensor(i))
        scores = patch_scores(out, (1, 2))
        np.testing.assert_allclose(scores["fused_attention"], [.2, .8])
        np.testing.assert_allclose(scores["pure_diagnostic"], [.46, .145], atol=1e-6)
        np.testing.assert_allclose(scores["pure_nondiagnostic"], [.16, .495], atol=1e-6)

    def test_overlap_ties_and_background(self):
        from PIL import Image
        from vis_utils.heatmap_utils import rasterize, render
        xy = np.array([[0, 0], [1, 0], [3, 0]])
        args = (xy, 2, (6, 2))
        values = np.array([1., 1., 5.])
        canvas, mask = rasterize(*args, (6, 2), values)
        np.testing.assert_allclose(canvas[0], [.5, .5, .5, 1, 1, 0])
        self.assertFalse(mask[0, 5])
        thumb = Image.new("RGB", (6, 2), "white")
        layer, overlay = render(thumb, *args, values)
        self.assertEqual(layer.getpixel((5, 1))[3], 0)
        self.assertEqual(overlay.getpixel((5, 1)), (255, 255, 255))
        with self.assertRaises(ValueError):
            rasterize(*args, (6, 2), values[:2])

    def test_grid_and_encoder_are_distinct(self):
        import h5py
        from types import SimpleNamespace
        from dataset_modules.wsi import geometry, read_window
        slide = SimpleNamespace(dimensions=(1000, 1000), level_count=2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.h5"
            with h5py.File(path, "w") as f:
                c = f.create_dataset("coords", data=[[512, 0], [0, 0]])
                c.attrs.update(patch_level=0, patch_size=512)
            xy, level, size = geometry(path, slide)
            self.assertEqual(xy.tolist(), [[512, 0], [0, 0]])
            opts = argparse.Namespace(read_level=None, read_size=None, dataset=None)
            self.assertEqual(read_window(opts, level, size), (0, 512))
            opts.dataset = "BRCA"
            self.assertEqual(read_window(opts, level, size), (1, 256))
            self.assertEqual(read_window(opts, 0, 256), (0, 256))
            opts.dataset = "LUNG"
            self.assertEqual(read_window(opts, level, size), (0, 512))

    def test_encoder_footprint(self):
        from dataset_modules.wsi import footprint, read_window
        opts = argparse.Namespace(read_level=2, read_size=384, dataset=None)
        self.assertEqual(read_window(opts, 0, 768), (2, 384))
        opts.read_size = None
        with self.assertRaises(ValueError):
            read_window(opts, 0, 768)
        for ds, expected in [(4.000096, 1024), (4.000087, 1024), (2.0, 512)]:
            slide = argparse.Namespace(level_count=2, level_downsamples=(1, ds))
            self.assertEqual(footprint(slide, 1, 256), expected)
            self.assertEqual(footprint(slide, 0, 512), 512)
            with self.assertRaises(ValueError):
                footprint(slide, 2, 256)

    def test_recorded_window(self):
        from dataset_modules.wsi import heatmap_window, window_metadata
        slide = argparse.Namespace(level_count=2, level_downsamples=(1, 4), dimensions=(2048, 2048))
        xy = np.array([[0, 0], [512, 0]])
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(features=Path(tmp) / "case.pt", dataset=None,
                                      read_level=None, read_size=None)
            with self.assertRaises(ValueError):
                heatmap_window(args, slide, xy, 0, 512)
            args.read_level, args.read_size = 1, 256
            self.assertEqual(heatmap_window(args, slide, xy, 0, 512), 1024)
            record = window_metadata(slide, xy, 1, 256)
            path = args.features.with_suffix(".geometry.json")
            path.write_text(json.dumps(record), encoding="utf-8")
            args.read_level = args.read_size = None
            self.assertEqual(heatmap_window(args, slide, xy, 0, 512), 1024)
            with self.assertRaises(ValueError):
                heatmap_window(args, slide, xy[::-1], 0, 512)
            args.read_level, args.read_size = 0, 512
            with self.assertRaises(ValueError):
                heatmap_window(args, slide, xy, 0, 512)

    def test_overlapping_encoder_windows(self):
        from vis_utils.heatmap_utils import rasterize
        side = 1024
        data, covered = rasterize(np.array([[512, 0], [1024, 0]]), side,
                                  (2048, 1024), (4, 2), np.array([0., 1.]))
        np.testing.assert_array_equal(covered[0], [False, True, True, True])
        np.testing.assert_allclose(data[0], [0., .5, .75, 1.])
