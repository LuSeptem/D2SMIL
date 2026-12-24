"""Read CLAM coordinates and resolve the encoder window."""
import hashlib
import json

import h5py
import numpy as np


def geometry(path, slide):
    with h5py.File(path, "r") as f:
        rows = f["coords"]
        xy = rows[:]
        level, size = int(rows.attrs["patch_level"]), int(rows.attrs["patch_size"])
    if (xy.ndim != 2 or xy.shape[1] != 2 or not len(xy)
            or xy.dtype.kind not in "iuf" or not np.isfinite(xy).all()
            or (xy != np.floor(xy)).any() or (xy < 0).any()
            or (xy >= slide.dimensions).any() or len(np.unique(xy, axis=0)) != len(xy)
            or size <= 0 or not 0 <= level < slide.level_count):
        raise ValueError("Invalid CLAM patch coordinates or geometry")
    return xy.astype(np.int64), level, size


def add_read_options(parser):
    parser.add_argument("--read-level", type=int, help="OpenSlide pyramid level")
    parser.add_argument("--read-size", type=int, help="Square window side at the read level")
    parser.add_argument("--dataset", choices=("BRCA", "LUNG"),
                        help="Legacy preset for level-zero 256/512 px grids. LUNG reads the grid directly. "
                             "BRCA reads level 1, size 256 on a 512 px grid and level 0 otherwise.")


def read_window(args, level, size):
    if args.dataset:
        if args.read_level is not None or args.read_size is not None:
            raise ValueError("Choose either a legacy preset or explicit read options")
        if level != 0 or size not in (256, 512):
            raise ValueError("Legacy presets require a level-zero 256 or 512 pixel grid")
        if args.dataset == "BRCA" and size == 512:
            return 1, 256
    if (args.read_level is None) != (args.read_size is None):
        raise ValueError("Supply --read-level and --read-size together")
    return (level, size) if args.read_level is None else (args.read_level, args.read_size)


def footprint(slide, level, size):
    if type(level) is not int or type(size) is not int or not 0 <= level < slide.level_count or size < 1:
        raise ValueError("Invalid read size or unavailable pyramid level")
    return round(size * slide.level_downsamples[level])


def window_metadata(slide, xy, level, size):
    return dict(read_level=level, read_size=size,
                footprint_level0_px=footprint(slide, level, size),
                dimensions=list(slide.dimensions),
                coords_sha256=hashlib.sha256(xy.astype("<i8", copy=False).tobytes()).hexdigest())


def heatmap_window(args, slide, xy, level, size):
    """Check the extraction record before projecting features onto the slide."""
    path = args.features.with_suffix(".geometry.json")
    explicit = args.dataset or args.read_level is not None or args.read_size is not None
    if not path.exists():
        if not explicit:
            raise ValueError("Missing geometry file. Specify --read-level and --read-size for these features")
        return footprint(slide, *read_window(args, level, size))
    saved = json.loads(path.read_text(encoding="utf-8"))
    window = (saved.get("read_level"), saved.get("read_size"))
    if explicit and read_window(args, level, size) != window:
        raise ValueError("Requested window differs from the recorded extraction window")
    expected = window_metadata(slide, xy, *window)
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError("Slide geometry or coordinate order differs from extraction")
    return expected["footprint_level0_px"]
