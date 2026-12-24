# D²S-MIL

**Dual-Role Diagnostic and Nondiagnostic Semantic Learning for Few-Shot Whole-Slide Image Classification**

D²S-MIL uses tissue and cellular descriptions to assess how strongly each patch supports diagnostic and nondiagnostic patterns. These scores guide cross-attention over the slide. The two views are then combined to predict the tumor subtype.

![D²S-MIL framework showing the two text banks, patch aggregation and fusion of tissue and cellular views](assets/framework.png)

The [model implementation](models/model_d2smil.py) contains DRUST, FSSD, role-margin supervision and role-gated fusion.

## Installation

```bash
git clone https://github.com/LuSeptem/D2SMIL.git
cd D2SMIL
```

For a CPU demo on Windows or Linux, install [uv](https://docs.astral.sh/uv/) and run the following commands from the repository root. The demo runs a forward and backward pass on synthetic inputs without patient data or pretrained weights.

```bash
uv sync --locked --python 3.11
uv run --locked python main.py
```

For Conda, CUDA and installation checks, see the [technical guide](TECHNICAL.md#installation).

## Data preparation

Use your own cohort or follow the TCGA-LUNG example below. Each shot represents one labeled patient per class.

1. [Generate CLAM coordinates and extract frozen CONCH features](TECHNICAL.md#dataset-preparation). In the [preprocessing environment](TECHNICAL.md#optional-preprocessing-environment), run `create_coords.py` and `extract_features.py` from the repository root. Choose the read level and window size for your slides. Keep the coordinates and `.geometry.json` file with the features.
2. [Prepare a cohort CSV](TECHNICAL.md#create-patient-splits) with the columns `patient_id,slide_id,label`.
3. [Generate text embeddings](TECHNICAL.md#text-banks) with `generate_text_bank.py` from the supplied [prompts](text/) or a custom prompt file using your own authorized CONCH weights.

See [TCGA-LUNG, 8-shot, fold 0](splits/LUNG_8shots_fold_0.csv) for an actual split used in the study. Each row lists a slide ID, its label and its partition (`train`, `val` or `test`). The [split generator](TECHNICAL.md#create-patient-splits) creates new patient groups.

## Training and evaluation

The commands below create new patient splits, train D²S-MIL on the first 8-shot TCGA-LUNG split and evaluate the selected checkpoint. To use the study split instead, skip the first command and set `--slides splits/LUNG_8shots_fold_0.csv` in both remaining commands.

```bash
uv run --locked python create_splits.py --dataset LUNG --cohort data/LUNG.csv --seed 1
uv run --locked python main.py train --bank text/LUNG.json --slides data/splits/LUNG/8shots/fold_0/slides.csv --features data/features --fold 0 --output outputs/LUNG_8shot_fold0
uv run --locked python eval.py --checkpoint outputs/LUNG_8shot_fold0/best.pt --slides data/splits/LUNG/8shots/fold_0/slides.csv --features data/features
```

For training all five splits, summarizing your own runs and loading a checkpoint, see the [technical guide](TECHNICAL.md).

## Visualization

Use [`create_heatmaps.py`](create_heatmaps.py) to [render heatmaps](TECHNICAL.md#visualization) from a D²S-MIL checkpoint, the slide, its features, the saved geometry and the original CLAM coordinates. The script exports predicted-class attention and the two branch-averaged pure states.

## License

The code is available under the [MIT License](LICENSE). [CONCH](https://huggingface.co/MahmoodLab/CONCH) and the source datasets have their own terms of use.
