"""Generate level-zero coordinates with an external CLAM checkout."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil


def create(slide, size, output, step=None):
    from wsi_core.WholeSlideImage import WholeSlideImage

    output.mkdir(parents=True, exist_ok=True)
    target = output / (slide.stem + ".h5")
    if target.exists():
        raise FileExistsError(target)
    wsi = WholeSlideImage(str(slide))
    try:
        level = wsi.wsi.get_best_level_for_downsample(64)
        wsi.segmentTissue(seg_level=level, sthresh=8, mthresh=7, close=4, use_otsu=False,
                          filter_params=dict(a_t=100, a_h=16, max_n_holes=8))
        with TemporaryDirectory(dir=output) as tmp:
            wsi.process_contours(save_path=tmp, patch_level=0, patch_size=size,
                                 step_size=size if step is None else step, use_padding=True, contour_fn="four_pt")
            files = list(Path(tmp).glob("*.h5"))
            if len(files) != 1:
                raise ValueError("CLAM produced no patch coordinates. Check tissue segmentation.")
            with files[0].open("rb") as source, target.open("xb") as dest:
                shutil.copyfileobj(source, dest)
    finally:
        wsi.wsi.close()
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slide", required=True, type=Path)
    grid = parser.add_mutually_exclusive_group(required=True)
    grid.add_argument("--patch-size", type=int, help="Patch side in level-zero pixels")
    grid.add_argument("--native-mag", type=float, help="Derive patch size for 256 pixels at nominal 20x")
    parser.add_argument("--step-size", type=int, help="Level-zero stride (default: patch size)")
    parser.add_argument("--output", type=Path, default=Path("data/patches"))
    args = parser.parse_args()
    size = args.patch_size if args.patch_size is not None else round(256 * args.native_mag / 20)
    if size < 1 or (args.step_size is not None and args.step_size < 1):
        parser.error("Patch size and stride must be positive")
    print(create(args.slide, size, args.output, args.step_size))
