"""Extract CONCH v1 features in the exact row order of CLAM patch coordinates."""
import argparse
import json
from pathlib import Path

import torch

from dataset_modules.wsi import add_read_options, geometry, read_window, window_metadata


def preprocessing(target_size=256):
    from torchvision import transforms as T
    return T.Compose([T.Resize(target_size), T.ToTensor(),
                      T.Normalize((0.48145466, 0.4578275, 0.40821073),
                                  (0.26862954, 0.26130258, 0.27577711))])


@torch.inference_mode()
def encode(slide, xy, level, size, encoder, batch_size, device, target_size=256):
    transform = preprocessing(target_size)
    features = []
    for start in range(0, len(xy), batch_size):
        points = xy[start:start + batch_size]
        images = [transform(slide.read_region(tuple(map(int, pt)), level,
                                              (size, size)).convert("RGB")) for pt in points]
        batch = torch.stack(images).to(device)
        rows = encoder.encode_image(batch, proj_contrast=False, normalize=False).float().cpu()
        if rows.shape != (len(points), 512) or not torch.isfinite(rows).all():
            raise ValueError("Invalid CONCH image features")
        features.append(rows)
    return torch.cat(features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slide", type=Path, required=True)
    add_read_options(parser)
    parser.add_argument("--target-size", type=int, default=256, help="CONCH input side in pixels")
    parser.add_argument("--coords", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/features"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    target = args.output / (args.slide.stem + ".pt")
    if args.batch_size < 1 or args.slide.stem != args.coords.stem:
        parser.error("Use a positive batch size and matching slide and coordinate basenames")
    if args.target_size < 16 or args.target_size % 16:
        parser.error("Use a positive multiple of 16 for the CONCH input size")
    metadata = target.with_suffix(".geometry.json")
    for path in (target, metadata):
        if path.exists():
            raise FileExistsError(path)
    import openslide
    from conch.open_clip_custom import create_model_from_pretrained

    model, _ = create_model_from_pretrained("conch_ViT-B-16", str(args.checkpoint))
    model.float().eval().to(args.device)
    with openslide.OpenSlide(str(args.slide)) as slide:
        xy, level, size = geometry(args.coords, slide)
        try:
            level, size = read_window(args, level, size)
            record = window_metadata(slide, xy, level, size)
        except ValueError as exc:
            parser.error(str(exc))
        record["target_size"] = args.target_size
        print("Encoder level", level, "read size", size, "downsample", slide.level_downsamples[level])
        features = encode(slide, xy, level, size, model, args.batch_size, args.device, args.target_size)
    args.output.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as f:
        torch.save(features, f)
    with metadata.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(target, tuple(features.shape), metadata)


if __name__ == "__main__":
    main()
