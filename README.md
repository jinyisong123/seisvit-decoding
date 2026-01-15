seisvit-decoding — DINOv3 + LoRA for Seismic Facies Segmentation (Parihaka & F3)
================================================================================

English | 中文
- This README is bilingual. Commands are copy-paste ready.
- 本README为双语版，命令可直接复制粘贴运行。

Repository Overview | 仓库简介
--------------------------------------------------------------------------------
EN:
This repo provides seismic facies segmentation training/evaluation code based on a DINOv3 (ViT) backbone
(with LoRA finetuning via `peft`) and multiple decoder variants (naive / baseline FPN / SDP / ASPP /
SegFormer-style / MLA / sumP8). It includes scripts for both Parihaka (NPZ volumes) and F3 (NPY/NPZ slices).

CN:
本仓库用于地震相分割训练与评估：以 DINOv3(ViT) 为 backbone，使用 LoRA(`peft`)微调，并提供多种解码器对比
（naive / baseline FPN / SDP / ASPP / SegFormer-style / MLA ）。包含 Parihaka（NPZ 体数据）与
F3（NPY/NPZ 切片数据）的训练/评估脚本。

IMPORTANT | 重要说明
--------------------------------------------------------------------------------
EN:
- Datasets and pretrained weights are NOT included in this repo. You must prepare them locally.
- Large files are ignored by `.gitignore` (recommended): data, weights, checkpoints, logs, outputs.

CN:
- 仓库不包含数据与预训练权重，需要你在本地准备。
- 建议通过 `.gitignore` 忽略大文件（data/weight/checkpoints/logs/outputs 等），避免上传到 GitHub。

Folder Structure | 目录结构（简要）
--------------------------------------------------------------------------------
EN (typical):
- train_parihaka.py / eval_parihaka.py
- train_f3.py / eval_f3.py
- dataset_parihaka.py / dataset_f3.py
- model_seismic.py / model_bridgenet.py
- load_dinov3_local.py / Function.py / losses.py
- requirements.txt / LICENSE

CN:
- 训练/评估脚本：train_parihaka.py、eval_parihaka.py、train_f3.py、eval_f3.py
- 数据集加载：dataset_parihaka.py、dataset_f3.py
- 模型：model_seismic.py、model_bridgenet.py
- 工具与加载：load_dinov3_local.py、Function.py、losses.py
- 环境与许可：requirements.txt、LICENSE


1. Environment Setup | 环境安装
--------------------------------------------------------------------------------
1.1 Install Python packages | 安装依赖
EN:
In the repo root, install dependencies:

CN:
在仓库根目录安装依赖：

    pip install -r requirements.txt

1.2 Install DINOv3 (required) | 安装 DINOv3（必须）
EN:
If you see: "ModuleNotFoundError: No module named 'dinov3'",
install DINOv3 via pip from GitHub:

CN:
如果你遇到报错："No module named 'dinov3'"，需要安装 DINOv3：

    pip install "dinov3 @ git+https://github.com/facebookresearch/dinov3.git"


Note (Windows) | 注意（Windows）:
Installing from git+https usually requires Git for Windows installed.
从 git+https 安装通常需要本机安装 Git for Windows。

1.3 Quick sanity check | 快速自检（推荐）
EN/CN:
Run these from repo root to quickly check syntax and dinov3 import:

    python -m compileall -q .
    python -c "import dinov3; print('dinov3 ok')"


2. Data & Weights Placement (MATCHES YOUR CODE PATHS) | 数据与权重放置（与你代码完全一致）
--------------------------------------------------------------------------------
IMPORTANT | 重要:
EN:
Your scripts currently use ROOT = Path(__file__).resolve().parents[0], and then load files from ROOT / "<filename>".
This means: by default, the required files must be placed in the SAME directory as the script (repo root).

CN:
你的脚本使用 ROOT = 当前脚本所在目录，然后通过 ROOT / "<filename>" 读取文件。
因此：默认情况下，必须把这些文件放在“脚本同级目录”（也就是仓库根目录）。

2.1 Parihaka training/eval default paths | Parihaka 默认路径（训练/评估）
These variables are configured in your script exactly as below:

- MODEL_NAME = "dinov3_vitl16"
- WEIGHTS_PATH          = ROOT / "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
- IMAGE_NPZ_PATH        = ROOT / "data_train.npz"
- LABEL_NPZ_PATH        = ROOT / "labels_train.npz"
- SPLIT_NPZ_PATH        = ROOT / "splits_current_run.npz"
- CHECKPOINT_DIR        = ROOT / "checkpoints" / "FPN_Pure"
- LOG_DIR               = ROOT / "logs"
- RESUME_CHECKPOINT_PATH = "" (empty means training from scratch)

So by default, you should place these files in the repo root:

EN (place here):
- ./dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
- ./data_train.npz
- ./labels_train.npz
- ./splits_current_run.npz

CN（默认放这里：仓库根目录）:
- ./dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth        （DINOv3 预训练权重）
- ./data_train.npz                                     （Parihaka seismic 体，npz 内通常 key=data）
- ./labels_train.npz                                   （Parihaka label 体，npz 内通常 key=labels）
- ./splits_current_run.npz                             （划分文件：train/val/test 或 ID/OOD）

Output folders created automatically | 输出目录（自动创建）:
- ./checkpoints/FPN_Pure/   (checkpoints)
- ./logs/                   (tensorboard/logs)

Tip | 小建议:
EN:
If you prefer putting data/weights under folders like `data/` and `weight/`, you can do that,
but then you MUST edit the path variables above to point to those new locations.

CN:
如果你更喜欢把数据/权重放到 `data/`、`weight/` 目录中，也可以；
但必须同步修改脚本顶部的路径变量（WEIGHTS_PATH/IMAGE_NPZ_PATH/LABEL_NPZ_PATH/SPLIT_NPZ_PATH）。

2.2 F3 dataset paths | F3 数据路径
EN:
F3 scripts (`train_f3.py` / `eval_f3.py`) define their own dataset paths near the top of the script.
Please open those scripts and follow the same rule: place files where the script expects, or edit the variables.

CN:
F3 脚本（train_f3.py / eval_f3.py）在脚本顶部定义了自己的数据路径。
请打开脚本查看并按其要求放置，或直接修改路径变量即可。


3. Training | 训练
--------------------------------------------------------------------------------
3.1 Train on Parihaka | 训练 Parihaka
EN:
Edit configs at the top of `train_parihaka.py` if needed (paths/decoder/hyperparams), then run:

CN:
如有需要先在 `train_parihaka.py` 顶部修改配置（路径/解码器/超参），然后运行：

    python train_parihaka.py

Notes | 说明:
EN:
- Default checkpoints are saved to: ./checkpoints/FPN_Pure/
- Logs are saved to: ./logs/

CN:
- 默认 checkpoint 保存到：./checkpoints/FPN_Pure/
- 默认日志保存到：./logs/

Resume training | 断点续训:
EN:
Set RESUME_CHECKPOINT_PATH to a checkpoint file (string path) to resume.

CN:
将 RESUME_CHECKPOINT_PATH 设置为某个 checkpoint 文件路径即可续训。

3.2 Train on F3 | 训练 F3
EN/CN:
Open `train_f3.py`, adjust the dataset/weight paths at the top, then run:

    python train_f3.py


4. Evaluation | 评估
--------------------------------------------------------------------------------
4.1 Evaluate Parihaka | 评估 Parihaka
EN/CN:
Open `eval_parihaka.py`, set the checkpoint path and other variables as needed, then run:

    python eval_parihaka.py

4.2 Evaluate F3 | 评估 F3
EN/CN:
Open `eval_f3.py`, set test dataset paths and checkpoint path, then run:

    python eval_f3.py


5. Reproducibility | 可复现性说明
--------------------------------------------------------------------------------
EN:
- Training sets global random seeds and DataLoader worker seeds.
- If `splits_current_run.npz` is kept fixed, train/val/test splits remain consistent across runs.

CN:
- 训练过程中会设置全局随机种子与 DataLoader worker 种子。
- 保留固定的 `splits_current_run.npz` 可以保证每次训练/评估划分一致，便于复现与对比实验。


6. Common Issues | 常见问题
--------------------------------------------------------------------------------
(1) No module named 'dinov3'
EN:
Install DINOv3:

    pip install "dinov3 @ git+https://github.com/facebookresearch/dinov3.git"

CN:
安装 DINOv3 依赖即可（同上）。

(2) FileNotFoundError for data/weights
EN:
Your default paths point to repo root (ROOT / "<filename>"). Put the files in repo root,
or edit the path variables at the top of the scripts.

CN:
你的默认路径指向仓库根目录（ROOT / "<filename>"）。
请把文件放在根目录，或修改脚本顶部路径变量。

(3) CUDA / GPU issues
EN:
If you see out-of-memory, reduce batch size or use a smaller image size / fewer workers.

CN:
如果显存不足，请减小 batch size，或降低输入分辨率/减少 num_workers。


7. License | 许可证
--------------------------------------------------------------------------------
EN/CN:
See `LICENSE`.


8. Citation | 引用
Citation information will be added after the accompanying manuscript is available.

================================================================================
End of README
