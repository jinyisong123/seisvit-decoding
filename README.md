seisvit-decoding — DINOv3 + LoRA for Seismic Facies Segmentation (Parihaka & F3)
================================================================================

Repository Overview
--------------------------------------------------------------------------------
This repository provides seismic facies segmentation training/evaluation code based on a DINOv3 (ViT) backbone
(with LoRA finetuning via `peft`) and multiple decoder variants:
naive / baseline FPN / SDP / ASPP / SegFormer-style / MLA / sumP8.

It includes scripts for both:
- Parihaka (NPZ volumes)
- Netherlands F3 (NPY/NPZ slices)

IMPORTANT
--------------------------------------------------------------------------------
- Datasets and pretrained weights are NOT included in this repo. You must prepare them locally.
- This repo DOES include official split definitions (NPZ) under `splits/` for reproducibility.
- Large local assets should NOT be committed to GitHub (recommended to ignore): data, weights, checkpoints, logs, outputs.

Folder Structure (key files)
--------------------------------------------------------------------------------
Entry scripts:
- train_parihaka.py     : training on Parihaka
- eval_parihaka.py      : evaluation on Parihaka
- train_f3.py           : training on F3
- eval_f3.py            : evaluation on F3

Core modules:
- dataset_parihaka.py, dataset_f3.py
- model_seismic.py, model_bridgenet.py
- load_dinov3_local.py
- Function.py, losses.py

Local-only folders (recommended, ignored by git):
- data/         : datasets
- weight/       : pretrained weights
- checkpoints/  : training outputs
- logs/         : logs (tensorboard)
- outputs/      : any exported results


1. Environment Setup
--------------------------------------------------------------------------------
1.1 Install Python packages
From the repo root:

    pip install -r requirements.txt

1.2 Install DINOv3 (required)
This project imports `dinov3.*` (e.g., `from dinov3.hub import ...`).
If you see:

    ModuleNotFoundError: No module named 'dinov3'

install DINOv3 via pip from GitHub:

    pip install "dinov3 @ git+https://github.com/facebookresearch/dinov3.git"

Recommended: add the following line to `requirements.txt` so one command installs everything:

    dinov3 @ git+https://github.com/facebookresearch/dinov3.git

Windows note:
Installing from `git+https://...` typically requires Git for Windows installed.

1.3 Quick sanity check (recommended)
Run these from repo root to quickly check syntax and dinov3 import:

    python -m compileall -q .
    python -c "import dinov3; print('dinov3 ok')"


2. Data, Weights, and Splits
--------------------------------------------------------------------------------
2.1 Splits (provided in this repo)
This repository includes the split definitions used in our experiments:

- Parihaka:  splits/parihaka/splits_current_run.npz
- F3:        splits/f3/f3_splits.npz

These split files contain ONLY split indices / slice IDs (no seismic volumes or label arrays).
They are versioned to ensure reproducibility across runs and across users.

If you want to use your own split, replace the NPZ files or update the split path variables in the scripts.

2.2 Parihaka dataset (how to obtain)
Parihaka seismic facies data are commonly distributed via the Open Seismic Repository / project pages.
Please obtain the dataset from the official source (as required by its license/terms), then prepare the local files
needed by this repo (see "2.4 Path configuration").

2.3 Netherlands F3 dataset (how to obtain)
The Netherlands Offshore F3 Block (seismic + interpretation) is publicly available and widely used for seismic
interpretation research. Please download it from its official distribution source, then prepare the local files
needed by this repo (see "2.4 Path configuration").

NOTE:
This repository does not redistribute either dataset.

2.4 Local file placement & path configuration (matches current scripts)
Many scripts in this repo use:

    ROOT = Path(__file__).resolve().parents[0]
    <SOME_PATH> = ROOT / "<filename>"

This means: by default, required local files must be placed in the SAME directory as the script file (repo root),
UNLESS you edit the path variables near the top of the scripts.

Recommended local layout (cleaner than repo root):
- place datasets under `data/`
- place pretrained weights under `weight/`
- keep splits under `splits/` (already provided)

Then update the path variables in your scripts accordingly.

Example (Parihaka training script):
- WEIGHTS_PATH   -> weight/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
- IMAGE_NPZ_PATH -> data/parihaka/data_train.npz
- LABEL_NPZ_PATH -> data/parihaka/labels_train.npz
- SPLIT_NPZ_PATH -> splits/parihaka/splits_current_run.npz

Example (F3 training/eval scripts):
- set your train/test data paths under `data/f3/...`
- set split path to `splits/f3/f3_splits.npz`


3. Training
--------------------------------------------------------------------------------
Run scripts from the repository root (recommended). In PyCharm, set the Working Directory to the repo root.

3.1 Train on Parihaka
Edit configs near the top of `train_parihaka.py` if needed (paths/decoder/hyperparams), then run:

    python train_parihaka.py

Notes:
- Default checkpoints are saved under `checkpoints/` (script-defined).
- Logs are saved under `logs/`.

Resume training:
Set RESUME_CHECKPOINT_PATH to a checkpoint file (string path) to resume.

3.2 Train on F3
Open `train_f3.py`, adjust the dataset/weight paths near the top, then run:

    python train_f3.py


4. Evaluation
--------------------------------------------------------------------------------
4.1 Evaluate Parihaka
Open `eval_parihaka.py`, set the checkpoint path and other variables as needed, then run:

    python eval_parihaka.py

4.2 Evaluate F3
Open `eval_f3.py`, set test dataset paths and checkpoint path, then run:

    python eval_f3.py


5. Reproducibility Notes
--------------------------------------------------------------------------------
- Training sets global random seeds and DataLoader worker seeds.
- Using the provided split NPZ files under `splits/` ensures consistent train/val/test splits across runs.


6. Common Issues
--------------------------------------------------------------------------------
(1) ModuleNotFoundError: No module named 'dinov3'
Install DINOv3:

    pip install "dinov3 @ git+https://github.com/facebookresearch/dinov3.git"

(2) FileNotFoundError for data/weights
Check the path variables near the top of the scripts. Many scripts default to ROOT / "<filename>",
so the required files must exist at those paths (or update the variables to match your local layout).

(3) CUDA out of memory
Reduce batch size, reduce input size, and/or reduce num_workers.


7. License
--------------------------------------------------------------------------------
See `LICENSE`.


8. Citation
--------------------------------------------------------------------------------
Citation information will be added after the accompanying manuscript is available.

================================================================================
End of README
