# D²S-MIL technical guide

[Overview](README.md) · [Dataset preparation](#dataset-preparation) · [Patient splits](#create-patient-splits) · [Text banks](#text-banks) · [Training](#training-from-features) · [Evaluation](#inference-and-evaluation)

## Installation

Run commands from the repository root. The CPU environment targets Python 3.11 on Windows and Linux x86-64.
Choose one installation method.

**uv**

```bash
uv sync --locked --python 3.11
```

Activate the environment with `source .venv/bin/activate` on Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Alternatively, prefix Python commands with `uv run --locked`.

**Conda**

```bash
conda env create -f environment.yml
conda activate d2s-mil
```

For GPU training, install a compatible CUDA build of PyTorch and [requirements.txt](requirements.txt) in a separate environment. Place `--device cuda:0` before `train` in `main.py` or after `eval.py`.

Run the demo and tests without slide data. WSI tests require the optional dependencies below.

```bash
python main.py
python -m unittest discover -s tests -v
```

## Dataset preparation

The model accepts one bag of 512-dimensional CONCH features per slide. If you already have features and corresponding text embeddings, go to [patient splits](#create-patient-splits).

### Optional preprocessing environment

For raw slides, install [CLAM](https://github.com/mahmoodlab/CLAM) and [CONCH v1](https://github.com/mahmoodlab/CONCH) in a separate environment. Request access to the [CONCH weights](https://huggingface.co/MahmoodLab/CONCH), follow their terms and place the checkpoint at `data/conch_pytorch_model.bin`. Keep weights and embeddings local.

Run these Bash commands from the repository root. Skip the clone step if CLAM is already installed at `../CLAM`.

```bash
conda create -n d2s-prep python=3.11 pip -y
conda activate d2s-prep
python -m pip install torch==2.5.1 torchvision==0.20.1
python -m pip install -r requirements-wsi.txt opencv-python-headless pandas scikit-learn
python -m pip install "transformers==4.46.3" "git+https://github.com/mahmoodlab/CONCH.git"
git clone https://github.com/mahmoodlab/CLAM.git ../CLAM
export PYTHONPATH="$(cd ../CLAM && pwd)${PYTHONPATH:+:$PYTHONPATH}"
python -c "from wsi_core.WholeSlideImage import WholeSlideImage; from conch.open_clip_custom import create_model_from_pretrained"
```

### Coordinates and features

Use a unique slide ID as the basename of each slide. The example below samples a 512-pixel grid at level 0 and resizes each 512-pixel window to 256 pixels for CONCH.

```bash
python create_coords.py --slide data/example.svs --patch-size 512 --step-size 512
python extract_features.py --slide data/example.svs --coords data/patches/example.h5 --checkpoint data/conch_pytorch_model.bin --read-level 0 --read-size 512 --target-size 256
```

- `--patch-size` and `--step-size` are in level-zero pixels. The stride defaults to the patch size. Skip coordinate generation if you already have a CLAM HDF5 file.
- The reader defaults to the HDF5 patch level and size. To override both, set `--read-level` and `--read-size` together. The level-zero footprint equals the read size multiplied by the slide's downsample at that level.
- `--target-size` sets the encoder input size (default 256). Check each slide's pyramid before choosing a level. A 256-pixel window at level 1 spans 1024 level-zero pixels when the downsample is four.

Keep `data/features/example.pt`, `example.geometry.json` and the original coordinate file together when transferring data. The JSON records the read window, input size and coordinate checksum.

## Text banks

We provide [LUNG](text/LUNG.json) and [BRCA](text/BRCA.json) prompts. For a new cohort, copy either template to `text/<dataset>.json`. Update the class names and both sets of prompts in the same class order. For each class, use the same number of diagnostic prompts in both views.

```bash
python generate_text_bank.py text/LUNG.json --checkpoint data/conch_pytorch_model.bin --threads 4
```

Run this once per prompt file in the preprocessing environment. Keep the JSON, NPY and `.bank.json` files together. If you change the prompts, generate a new bank under a fresh basename. Use `--threads` to control CPU parallelism.

Return to the [training environment](#installation) after preprocessing.

## Create patient splits

Prepare a UTF-8 CSV with one row per slide. Use the feature filename without `.pt` as the slide ID. All slides from one patient must share a label. The following rows illustrate the format.

```csv
patient_id,slide_id,label
p01,s01,LUAD
p01,s02,LUAD
p02,s03,LUSC
```

```bash
python create_splits.py --dataset LUNG --cohort data/LUNG.csv --seed 1
```

The generator reserves approximately 10% of patients per class for validation and 20% for testing in each of five splits. It draws nested 2-, 4- and 8-shot training sets from the remaining patients. Each shot represents one patient per class. All slides from each patient stay together. Patients may recur across splits.

For a custom cohort, replace `LUNG` with your cohort name. Both the split generator and batch runner look for `text/<dataset>.json` by default. Use `--bank path/to/prompts.json` to specify another location. Set `--shots` to the desired counts in both commands.

The generator creates new splits. To use the [provided example](splits/LUNG_8shots_fold_0.csv), skip generation and pass `--slides splits/LUNG_8shots_fold_0.csv` to training and evaluation. Reuse the same splits when comparing models.

## Training from features

Each `<slide_id>.pt` should contain a float32 tensor of shape `[N, 512]` or `[1, N, 512]`. A dictionary with a `features` tensor also works. Split CSV files use the columns `slide_id,label,split`, with labels matching the prompt file and partitions named `train`, `val` and optionally `test`.

```bash
python main.py train --bank text/LUNG.json --slides data/splits/LUNG/8shots/fold_0/slides.csv --features data/features --fold 0 --output outputs/LUNG_8shot_fold0
```

Use a new output directory for each run. Training writes `history.jsonl`, `best.pt` and `result.json`. The CSV passed to `--slides` determines the split. The fold index controls the sample order.

The training protocol uses one slide per step, Adam with weight decay 1e-5, five warmup epochs from 1e-5 to 2e-4 and 45 cosine epochs down to 5e-6. Only training bag CE uses label smoothing (0.08). Checkpoint selection minimizes unsmoothed validation bag CE starting at zero-based epoch 5.

## Inference and evaluation

Use a trusted checkpoint. Evaluation accepts a single feature file or a directory with a split CSV.

```bash
python eval.py --checkpoint outputs/LUNG_8shot_fold0/best.pt --features data/features/example.pt
python eval.py --checkpoint outputs/LUNG_8shot_fold0/best.pt --features data/features --slides data/splits/LUNG/8shots/fold_0/slides.csv --split test
```

Use `--split val` for validation. To load a checkpoint in Python:

```python
import torch
from models.model_d2smil import D2S_MIL
from dataset_modules.dataset_generic import load_bag

model = D2S_MIL.from_checkpoint("outputs/LUNG_8shot_fold0/best.pt").eval()
x = load_bag("data/features/example.pt", "cpu")
with torch.inference_mode():
    out = model(x)
print(model.classes, out["Y_prob"])
```

## Visualization

Run the following command in the preprocessing environment. For a uv installation, run `uv pip install -r requirements-wsi.txt` and replace `python` below with `uv run --no-sync python`.

```bash
python create_heatmaps.py --checkpoint outputs/LUNG_8shot_fold0/best.pt --slide data/example.svs --features data/features/example.pt --coords data/patches/example.h5 --output outputs/maps/example
```

The renderer uses the geometry saved next to the feature file and checks the coordinate order. For older features without a geometry file, supply the original `--read-level` and `--read-size`. Earlier reader presets are available through `--dataset` for both extraction and rendering. See `python extract_features.py --help` for their settings.

Use matching slide, feature and coordinate basenames and a new output directory. The script exports the slide overview, scores and within-slide percentile maps for predicted-class attention and the two pure states. Overlapping windows contribute their mean percentile.

## Batch experiments and result tables

Generate all required [patient splits](#create-patient-splits) first. The example CSV is for individual runs. The default grid runs three shot counts and five splits sequentially on CPU. Add `--device cuda:0` for GPU training.

```bash
python scripts/run_experiments.py --dataset LUNG --features data/features --dry-run
python scripts/run_experiments.py --dataset LUNG --features data/features --output outputs/grid
python scripts/summarize_results.py outputs/grid --output outputs/tables
```

Use `--shots 8 --folds 0` for a single run. The summary command requires all five folds per shot count and writes `folds.csv` and `summary.csv` with the mean and sample standard deviation across splits.
