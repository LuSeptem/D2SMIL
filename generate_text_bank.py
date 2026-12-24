"""Generate frozen CONCH text embeddings and a checksum manifest."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mil_utils.text_utils import ENCODER, encode, prompt_spec, signature, verified_vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", type=Path, help="Prompt JSON with a new basename")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trusted CONCH v1 weights")
    parser.add_argument("--threads", type=int, default=96)
    args = parser.parse_args()
    path = args.prompt
    target, manifest = path.with_suffix(".npy"), path.with_suffix(".bank.json")
    if path.suffix != ".json" or target.exists() or manifest.exists():
        parser.error("Use a new .json basename to avoid replacing existing banks")
    document = json.loads(path.read_text(encoding="utf-8"))
    spec = prompt_spec(document)
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    vectors = encode(spec, args.checkpoint, args.threads)
    info = dict(encoder=ENCODER, checkpoint_sha256=digest.hexdigest(),
                threads=args.threads, torch_version=str(torch.__version__),
                prompt_sha256=signature(spec),
                vectors_sha256=hashlib.sha256(vectors.tobytes()).hexdigest())
    with target.open("xb") as f:
        np.save(f, vectors, allow_pickle=False)
    with manifest.open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    verified_vectors(path, document)
    print(f"Verified {target} and {manifest}")


if __name__ == "__main__":
    main()
