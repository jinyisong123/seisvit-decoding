# SeisViT-Decoding

**Depth-aligned decoding principles for thin-bed and small-extent seismic facies segmentation with plain Vision Transformers**. Zishuo Jiang, Caixia Yu and Yanfei Wang. *Applied Computing and Geosciences* **32** (2026), 100425. [Published article](https://doi.org/10.1016/j.acags.2026.100425)

SDP uses four transformer depths from a DINOv3 ViT-L/16 initialized on SAT-493M. Rank-8 LoRA adapts the attention QKV layers. The full Semantic-Depth Pyramid combines shallow and deep branches at 1/8 resolution and uses an auxiliary training head. Choose the checkpoint trained for the survey and label system you are analyzing.

> [!IMPORTANT]
> **Model Adaptation and Generalization**
>
> This method is designed for supervised seismic facies segmentation rather than zero-shot seismic interpretation. The released checkpoints were trained separately on the Parihaka and Netherlands F3 datasets using their corresponding human-interpreted facies labels.
>
> For new seismic surveys, supervised fine-tuning using representative labeled data from the target survey is recommended. Zero-shot generalization to unseen surveys has not been systematically validated.
>
> Once the model has been trained or adapted, inference does not require labels.

## Installation

Run from the repository root. The tested environment was Linux, Python 3.11.13, PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128 and an RTX 5090 (driver 570.169). The F3 training provenance records Python 3.11.13, PyTorch 2.8.0, CUDA 12.8, torchvision 0.23.0, PEFT 0.17.1, NumPy 2.2.6, Albumentations 2.0.8 and TensorBoard 2.20.0. The release tests also used OpenCV 4.12.0 (headless distribution 4.12.0.88), Pillow 11.3.0 and Transformers 4.56.1. [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
git clone https://github.com/facebookresearch/dinov3.git third_party/dinov3
git -C third_party/dinov3 checkout a3a8b2f1db6a2544dfc8b376fa23df459b9f7843
python scripts/check_env.py
python -m unittest discover -s tests -v
```

The loader discovers this checkout automatically. The upstream wheel at this revision omits the hub backbone factory. The pinned public source was tested against real weights. Its backbone, transformer and layer sources match the experimental copy. The experimental copy lacks Git metadata, so its original checkout SHA is unknown. Windows users can activate the environment with `.venv\Scripts\activate`. Multiprocessing serialization was checked with the spawn start method on Linux.

## Obtain the assets

Download the seismic and label volumes from the paper's Mendeley Data record. Obtain the SAT-493M **ViT-L/16** weights from Meta after accepting its access terms. Obtain the six trained SDP files separately from the authors. The public loader first builds and verifies the SAT backbone, then strictly loads the complete fine-tuned state. Supply **both** files even though the trained checkpoint contains the backbone. The expected filenames, epochs and SHA-256 digests are recorded in the manifest. [Data archive](https://doi.org/10.17632/gnvyh3msrj.1) · [DINOv3 code](https://github.com/facebookresearch/dinov3) · [Official weights request](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) · [Checkpoint manifest](docs/checkpoints.csv)

```text
weight/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
SDP_paper_checkpoints/Parihaka/SDP_Parihaka_seed3407_epoch57.pth  (and seeds 1557, 2025)
SDP_paper_checkpoints/F3/SDP_F3_seed3407_epoch45.pth             (and seeds 1557, 2025)
data/parihaka/{parihaka_data_train,parihaka_labels_train}.npz
data/f3/F3_{train,test1,test2}_{seismic,labels}.npy
splits/parihaka/splits_current_run.npz
splits/f3/f3_splits.npz
```

| Seed | Parihaka epoch | F3 epoch |
| --- | ---: | ---: |
| 3407 | 57 | 45 |
| 1557 | 59 | 35 |
| 2025 | 55 | 35 |

Epochs in filenames are one-based. The stored `epoch` is zero-based. Parihaka seeds 1557 and 2025 use six older `decoder.refine_p8.*` names. The loader translates them to `decoder.refine.*` before strict shape and key checks.

The SAT-493M file tested here has SHA-256 `eadcf0ffc02418b6c22a885ea1a7aaeeef84fbf0f5bb4d0b7d1d36e68a964f48`. Both surveys have six output channels. The loaders check survey identifiers in the distributed filenames and metadata when present. For a renamed legacy file, verify its SHA-256 against the manifest.

## Quick start with one unlabeled section

The included Parihaka section lets you check the weights without downloading labels. From the repository root run:

```bash
OMP_NUM_THREADS=8 python predict.py \
  --input examples/parihaka_id_slice.npy --dataset parihaka \
  --pretrained weight/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
  --ckpt SDP_paper_checkpoints/Parihaka/SDP_Parihaka_seed1557_epoch59.pth \
  --cpu_decoder --output outputs/demo
python -c "import numpy as np; a=np.load('outputs/demo/prediction.npy'); b=np.load('examples/parihaka_reference.npy'); print(a.shape, (a != b).sum())"
```

The reference printed `(1006, 590) 0`. `prediction.npy` contains zero-based class IDs at the input resolution. `facies.png` shows the segmentation, `comparison.png` adds the seismic and color key, and `inference.json` records geometry, amplitude range, weights and device. The percentile stretch is for the seismic display only. Small numerical differences can occur on different hardware. [Example source and hashes](examples/README.md)

For F3, supply the entire **source seismic volume** or its amplitude range. The following example extracts X=0 from Test1 using only amplitudes. The original test evaluation normalizes each test volume separately.

```bash
python -c "from pathlib import Path; import numpy as np; Path('outputs').mkdir(exist_ok=True); a=np.load('data/f3/F3_test1_seismic.npy',mmap_mode='r'); np.save('outputs/f3_x0.npy',a[0,:,:].T.astype('float32'))"
python predict.py --input outputs/f3_x0.npy --dataset f3 \
  --volume data/f3/F3_test1_seismic.npy \
  --pretrained weight/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
  --ckpt SDP_paper_checkpoints/F3/SDP_F3_seed3407_epoch45.pth --output outputs/f3_demo
```

You may replace `--volume` with `--amplitude_range MIN MAX` measured over that same volume. The audited Test1 and Test2 files each span −1 to 1. A section alone cannot establish the volume extrema.

## Data conventions

| Property | Parihaka | Netherlands F3 |
| --- | --- | --- |
| On disk | Separate NPZs with keys `data` and `labels`, shape (time, inline, crossline) = (1006, 782, 590) | Separate NPY arrays in (inline, crossline, time) order. Train (401,701,255), Test1 (200,701,255), Test2 (601,200,255) |
| Sections | Fix inline X or crossline Y. Vertical axis first | Transpose to (time, inline, crossline), then fix X or Y |
| Input | Fixed training extrema −5195.5 and 5137.2 | Extrema of the training volume for train/val, independently of each whole test volume at test time |
| Canvas | At least 1006 × 782 | At least 256 × 704 |
| Fixed splits | 800 train, 150 val, 200 ID, 207 OOD sections | 802 train, 300 val. Scan both views of the separate Test1 (901) and Test2 (801) volumes for TestAll |
| Raw labels | 1–6, subtract one before training and scoring | 0–5 |

Images are float32, center-padded by reflection (OpenCV REFLECT_101), scaled with `2*(x-min)/(max-min+1e-8)-1` and replicated into three channels. Ground truth gets constant padding 255, ignored in the loss and metrics. For predict.py, input is a single 2-D array with time/depth downward and horizontal trace index across. The patch stride is 16. The pinned ViT takes complete patches along each axis (62 × 48 tokens on the Parihaka canvas and 16 × 44 on F3). The decoder interpolates to the canvas size. The predictor crops off the same center padding to recover the input size. Preserve the published Parihaka canvas to reproduce its edge behavior.

| Model ID | Parihaka (raw ID) | F3 (raw ID equals model ID) |
| ---: | --- | --- |
| 0 | Basement / Other (1) | Upper North Sea |
| 1 | Slope Mudstone A (2) | Middle North Sea |
| 2 | Mass-transport deposits, MTD (3) | Lower North Sea |
| 3 | Slope Mudstone B (4) | Rijnland/Chalk |
| 4 | Slope Valley (5) | Scruff |
| 5 | Submarine Canyon (6) | Zechstein |

The mapping follows the experiment's Parihaka component census, F3 label code and Tables 1–2. [Paper](https://doi.org/10.1016/j.acags.2026.100425) · [Parihaka challenge](https://www.aicrowd.com/challenges/seismic-facies-identification-challenge#dataset) · [Original F3 benchmark](https://doi.org/10.5281/zenodo.3755060)

## Labeled evaluation

From the repository root:

```bash
python eval_parihaka.py \
  --ckpt SDP_paper_checkpoints/Parihaka/SDP_Parihaka_seed3407_epoch57.pth \
  --pretrained weight/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
  --image_npz data/parihaka/parihaka_data_train.npz --label_npz data/parihaka/parihaka_labels_train.npz \
  --batch_size 2 --num_workers 0 --save_csv outputs/parihaka_seed3407.csv \
  --paper_csv outputs/paper/parihaka_seed3407.csv

python eval_f3.py \
  --ckpt SDP_paper_checkpoints/F3/SDP_F3_seed3407_epoch45.pth \
  --pretrained weight/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
  --test1_seismic data/f3/F3_test1_seismic.npy --test1_label data/f3/F3_test1_labels.npy \
  --test2_seismic data/f3/F3_test2_seismic.npy --test2_label data/f3/F3_test2_labels.npy \
  --batch_size 8 --num_workers 2 --save_csv outputs/f3_seed3407.csv \
  --paper_csv outputs/paper/f3_seed3407.csv
```

Parihaka uses the bundled split by default. Seed 3407 used GPU batches of 2, seeds 1557 and 2025 used `--batch_size 1 --cpu_decoder` with a GPU encoder. F3 used GPU batches of 8. GPU matmul TF32 is disabled for all published SDP evaluation. cuDNN TF32 is enabled for Parihaka and disabled for F3. Evaluation runs in FP32.

The evaluators enforce matching weights for the selected decoder. A historical FPN checkpoint may omit both training-only auxiliary head tensors. Its main path must still match in full.

`--save_csv` appends the original five-decimal regional and BF1 output. F3 writes Test1, Test2 and TestAll in one inference pass. TestAll pools the confusion matrix and boundary counts before reducing them. `--paper_csv` writes all nine full-precision paper metrics per main split for the current checkpoint. `--cmd_csv PATH` additionally appends per-class component counts, CMD and class macros for each area group.

BF1 uses class-agnostic 8-neighbor boundaries, the valid domain eroded by an elliptical tolerance kernel, and globally pooled precision/recall counts. Radius is max(1, round(0.003 × canvas diagonal)), giving 4 pixels for Parihaka and 2 for F3. Both empty boundaries score 1. Each evaluator retains its original prediction-to-boundary conversion. CMD uses 8-connected components **per 2-D section**. For each GT body larger than 16 pixels, take the largest Dice overlap with any same-class predicted body in the valid domain. A missing body scores zero. Predictions have no area filter and can match multiple GT bodies. Group GT by area 17–256, 257–4096 or >4096, average over bodies within each class, then average classes equally. Parihaka uses IDs 2, 4 and 5 for CMD and 2 and 4 for minority IoU. F3 uses 4 and 5 for both. If a required class has no GT bodies in a bin, the macro is undefined (`NA`).

### Three-seed reproduction

```bash
OMP_NUM_THREADS=8 python scripts/reproduce_sdp.py --output_dir outputs/paper
python paper_results.py outputs/paper --output outputs/paper/per_seed_and_mean.csv
```

The first command runs all six evaluations including CMD and produces the summary. The second recomputes the summary from six existing full-precision CSVs. The means give each **seed** equal weight. Use full precision until the final rounding. Reference numbers below are mIoU / BF1. [All nine metrics per run and means](docs/sdp_reference.csv)

| Seed | Parihaka ID | Parihaka OOD | F3 TestAll |
| --- | --- | --- | --- |
| 3407 | 0.9208 / 0.9264 | 0.8078 / 0.7466 | 0.7659 / 0.7344 |
| 1557 | 0.9211 / 0.9313 | 0.8047 / 0.7496 | 0.7899 / 0.7392 |
| 2025 | 0.9210 / 0.9300 | 0.8095 / 0.7498 | 0.7896 / 0.7371 |
| **Mean** | **0.9210 / 0.9292** | **0.8073 / 0.7487** | **0.7818 / 0.7369** |

## Supervised training

The two commands use the data layout above and default to full SDP, two branches, fusion at 1/8, auxiliary loss and the fixed split. For one run, replace `--seeds 3407 1557 2025` with `--seed 3407`.

```bash
python train_parihaka.py --decoder SDP --seeds 3407 1557 2025 --output_dir outputs/train_parihaka
python train_f3.py --decoder SDP --seeds 3407 1557 2025 --output_dir outputs/train_f3
```

Training uses horizontal flips (p=0.5), the original weighted CE/Dice loss and epoch schedule. Parihaka uses batch 2 with 8 accumulation steps, F3 batch 8 with 2. QKV LoRA uses rank 8, alpha 16, dropout 0.05. Decoder and LoRA learning rates are 0.0004. The original added feature LayerNorms also participate in optimization. For a linear probe use `--decoder naive --linear_probe`. For adapted Naive use `--decoder naive`. Use `--split_npz` to explicitly supply another existing split. Checkpoints and TensorBoard logs are separated by dataset output directory, decoder and seed.

For SDP ablations the trainers and labeled evaluators accept `--sdp_fuse_at 4|8|16` and `--p16_only`. Use the settings of the trained model. The standalone predictor uses the full SDP settings of the six published checkpoints.

**Historical recipe detail.** The three archived Parihaka SDP optimizers recorded LoRA weight decay 0.0, while Table 9 lists 0.05. The three F3 SDP optimizers recorded 0.05. The default trainers follow the archived SDP settings. F3's final SDP/FPN/SegFormer/MLA runs saved the absolute best validation mIoU, with patience tracked separately against an improvement of more than 0.001. Parihaka retained its historical thresholded checkpoint selection. The Naive adapter now preserves PEFT's frozen backbone. Historical Naive artifacts examined for both surveys match SAT-493M on all shared base tensors. The frozen linear probe now also keeps its encoder in evaluation mode throughout head training.

Use `--resume PATH --seed SEED` with the same data, schedule and model options to continue from a saved epoch boundary. This trainer saves improved checkpoints. New files include model, optimizer, scheduler, AMP scaler, early-stop state and random-generator states. Formal F3 files include additional training provenance. Historical Parihaka files lack scaler and RNG state, so continuation from them is approximate. The older Parihaka Naive optimizer layout can differ from the corrected model. Independent fresh training also depends on the historical, unseeded Albumentations Compose and hardware. Verification of saved weights and training a new model are separate experiments.

The three-seed reference CSV covers SDP. For Naive Head the available archive contains one checkpoint per survey. The Parihaka optimizer included base parameters in its groups, but none had Adam state or differed from SAT-493M. The available Frozen Encoder run also kept the base weights fixed. In the historical code, calling `model.train()` could still enable stochastic positional encoding in this frozen probe. Its effect on the learned head is unknown.

## Intended use and limitations

This is a supervised research implementation of seismic facies semantic segmentation with a vision foundation model. Each survey's checkpoint was trained with that survey's interpreted labels. Predicting a section needs amplitudes and the corresponding checkpoint. Measuring accuracy needs co-registered human labels. Parihaka and F3 have different geologic classes and different normalization rules.

Independent training and testing on F3 assess whether the **method** works in a second survey. Zero-shot transfer of the learned weights to other surveys has not been systematically evaluated. Applying the method to a new survey generally requires defining that survey's classes and supervised adaptation with representative interpretations. SDP aims to improve delineation and geometric fidelity within the information available from the acquired and processed seismic observations. The physical resolution remains constrained by the imaging data.

## Licensing and citation

The project's own source is released under MIT. Third-party software retains its upstream terms. DINOv3 code, original pretrained weights and derivative materials are covered by Meta's DINOv3 agreement. All six fine-tuned files contain the full backbone. Distribution of these files is subject to Meta's terms, including supplying its agreement when distributing DINO Materials or derivatives. The repository MIT license alone does not grant rights to those assets. See the terms that accompany the exact distribution. [Project license](LICENSE) · [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/a3a8b2f1db6a2544dfc8b376fa23df459b9f7843/LICENSE.md)

The historical BridgeNet baseline is a PyTorch port of FlexibleBridgeNet. Its original implementation's license and attribution are pending confirmation.

The Mendeley archive states CC BY 4.0; its record identifies the original surveys and their attribution requirements. The original F3 Zenodo record lists MIT. Consult both the archive and original terms when redistributing data. The included 2-D Parihaka excerpt is credited separately. [Archive](https://doi.org/10.17632/gnvyh3msrj.1) · [Original F3 record](https://doi.org/10.5281/zenodo.3755060) · [Example credits](examples/README.md)

```bibtex
@article{jiang2026depth,
  author = {Jiang, Zishuo and Yu, Caixia and Wang, Yanfei},
  title = {Depth-aligned decoding principles for thin-bed and small-extent seismic facies segmentation with plain Vision Transformers},
  journal = {Applied Computing and Geosciences},
  volume = {32},
  pages = {100425},
  year = {2026},
  doi = {10.1016/j.acags.2026.100425}
}
```
