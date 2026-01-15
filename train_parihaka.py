import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms
from tqdm import tqdm
from torch.optim.lr_scheduler import LambdaLR
import os
import json
import numpy as np
from pathlib import Path
import albumentations as A
from dataset_parihaka import PredefinedSliceDataset
from Function import (set_global_seed, seed_worker, build_FPN_model, build_baseline_model,
                      build_naive_model, build_aspp_model, build_segformer_model, build_mla_model,
                      read_mix_weights, warmup_cosine_lambda, schedule_phase3, downsample_labels_for_aux, build_losses,
                      )

# ==============================================================================
# 1. 设置超参数和全局配置
# ==============================================================================
# --- 训练配置 ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 400
BATCH_SIZE = 2
NUM_WORKERS = 8
NUM_CLASSES = 6
SEED = 3407 ##三个种子：3407/1557/2025
# 定义梯度累积的步数
ACCUMULATION_STEPS = 8  # 模拟的批次大小将是 BATCH_SIZE * ACCUMULATION_STEPS
# --- 调参区 ---
# --- 训练有关超参 ---
LR_ENC = 1e-5  # 编码器（DINOv3）
LR_DEC = 4e-4  # 解码器（FPNPlus/heads/LayerMix）
LR_WARMUP_EPOCHS = 10 # 线性预热轮次
LR_LORA = LR_DEC  # LoRA
WD_ENC = 0.05
WD_DEC = 0.01
# --- 解码器模式：'naive' / 'baseline_fpn' / 'SDP' / 'aspp' / 'segformer' / 'mla'
DECODER_MODE = "baseline_fpn"
LINEAR_PROBE = True         # 线性探针总开关（冻结 encoder 只训 1×1 头, 只在naive时生效）
USE_P16_ONLY_MAIN = False  # 是否做“只用 P16 主头”的消融
# --- FPN区有关参数 ---
# ========= Phase-1：对f23使用AUX头确保深层引导=========
FPN_AUX = True
FPN_AUX_TARGET = 0.20
FPN_AUX_WARMUP_EPOCHS = 10
#========= Phase-3：使用LayerMix融合深层：f17，f23 浅层：f5，f11 =========
PH3_SHALLOW_START = 5  # 第 5 个 epoch 开始解冻浅层 LayerMix
PH3_DEEP_START = 10  # 第 10 个 epoch 再解冻深层 LayerMix
#========= 消融：SDP模型中融合特征的分辨率 =========
SDP_FUSE_AT = 8   # 8=默认；做消融改成 16 或 4

# --- 早停法 (Early Stopping) 的初始化 ---
patience = 20
min_delta  = 1e-3 # 小于0.001的miou提升不会重置耐心值
IGNORE_INDEX = 255
# --- 模型与路径配置 ---
MODEL_NAME = "dinov3_vitl16"
# DINOv3卫星预训练权重
ROOT = Path(__file__).resolve().parents[0]
WEIGHTS_PATH   = ROOT / "weight" / "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
IMAGE_NPZ_PATH = ROOT / "data" / "parihaka" / "data_train.npz"
LABEL_NPZ_PATH = ROOT / "data" / "parihaka" / "labels_train.npz"
SPLIT_NPZ_PATH = ROOT / "splits" / "parihaka" / "splits_current_run.npz"
CHECKPOINT_DIR = ROOT / "checkpoints"
LOG_DIR        = ROOT / "logs"
RESUME_CHECKPOINT_PATH = ""



## 不需要权重衰减的参数
no_wd_keywords = ["bias", "norm", "bn", "gn", "ln", "pos_embed", "cls_token", "register"]

def _is_backbone_param(name: str) -> bool:
    # 编码器的参数，都叫 encoder.xxx
    return name.startswith("encoder.")

def _is_no_wd(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in no_wd_keywords)

## 为不同的参数分配不同的LR和权重衰减
def build_param_groups(model, lr_enc, lr_dec, lr_lora, wd_enc, wd_dec):
    enc, enc_no_wd = [], []
    dec, dec_no_wd = [], []
    lora_params = []

    for name, p in model.named_parameters():
        # 跳过冻结参数（Linear Probe 时 encoder 会被跳过）
        if not p.requires_grad:
            continue

        # LoRA 参数：单独一组
        if "lora" in name.lower():
            lora_params.append(p)
            continue

        # LayerMix logits 一般不做 weight decay
        if "mix_shallow.logits" in name or "mix_deep.logits" in name:
            dec_no_wd.append(p)
            continue

        if _is_backbone_param(name):
            (enc_no_wd if _is_no_wd(name) else enc).append(p)
        else:
            (dec_no_wd if _is_no_wd(name) else dec).append(p)

    groups = []
    if enc:
        groups.append({"params": enc, "lr": lr_enc, "weight_decay": wd_enc})
    if enc_no_wd:
        groups.append({"params": enc_no_wd, "lr": lr_enc, "weight_decay": 0.0})
    if dec:
        groups.append({"params": dec, "lr": lr_dec, "weight_decay": wd_dec})
    if dec_no_wd:
        groups.append({"params": dec_no_wd, "lr": lr_dec, "weight_decay": 0.0})
    if lora_params:
        groups.append({"params": lora_params, "lr": lr_lora, "weight_decay": 0.0})
    return groups

def build_optimizer(model, lr_enc, lr_dec, lr_lora, wd_enc, wd_dec):
    """根据当前模型构建 AdamW 优化器（带参数分组）"""
    param_groups = build_param_groups(model, lr_enc, lr_dec, lr_lora, wd_enc, wd_dec)
    try:
        optimizer = AdamW(param_groups, fused=True)
    except TypeError:
        optimizer = AdamW(param_groups)

    # 打印各组规模核对是否分对
    def _count_params(params):
        return sum(p.numel() for p in params)

    for i, g in enumerate(param_groups):
        print(
            f"[opt] group{i}: lr={g['lr']:.2e}, "
            f"wd={g['weight_decay']}, "
            f"n_params={_count_params(g['params'])}"
        )
    return optimizer

## 通用的混淆矩阵统计：忽略 255 padding，用于 mIoU/PA/mPA/mDice
def _confusion_from_pred_gt(pred: np.ndarray, gt: np.ndarray, num_classes: int, ignore_index: int = IGNORE_INDEX):
    valid = (gt != ignore_index) & (gt >= 0) & (gt < num_classes)
    g = gt[valid].ravel()
    p = pred[valid].ravel()
    hist = np.bincount(num_classes * g + p, minlength=num_classes ** 2)
    return hist.reshape(num_classes, num_classes)

def _metrics_from_hist(hist: np.ndarray):
    tp = np.diag(hist)
    pos = hist.sum(1)
    pred_pos = hist.sum(0)
    union = pos + pred_pos - tp
    iou = tp / (union + 1e-8)
    miou = np.nanmean(iou)
    pa = tp.sum() / (hist.sum() + 1e-8)
    acc_per_class = tp / (pos + 1e-8)
    mpa = np.nanmean(acc_per_class)
    dice = 2 * tp / (pos + pred_pos + 1e-8)
    mdice = np.nanmean(dice)
    return dict(mIoU=miou, PA=pa, mPA=mpa, mDice=mdice, IoU=iou, Dice=dice, PerClassAcc=acc_per_class)


def prepare_gold_standard_dataloaders(
        image_npz_path: Path,
        label_npz_path: Path,
        image_key: str,
        label_key: str,
        orientations_to_include: list,
        batch_size: int,
        num_workers: int,
        num_classes_for_dataset: int,
        block_size: int = 50,
        return_originals=False,
        train_percentage: float = 0.7,
        split_npz_path: Path  = None,
        is_1_indexed_label: bool = True,
        fixed_stats_dir: Path = Path("fixed_stats"),
        seed = SEED

) :
    print("\n--- 正在执行数据划分策略 (一次性生成四份数据集)... ---")
    print(f"    块大小: {block_size}, ID Pool划分比例 (Train/Val/Test): 70%:15%:15%")

    # 1. 加载数据
    image_volume = np.load(image_npz_path)[image_key]
    label_volume = np.load(label_npz_path)[label_key]
    shape = image_volume.shape
    print(f"    数据加载成功，数据体尺寸 (Z, X, Y): {shape}")
    # ---- 新增：若提供 split 文件，直接复用其中的四个 slice_map ----
    if split_npz_path is not None and os.path.exists(split_npz_path):
        d = np.load(split_npz_path, allow_pickle=True)
        train_slice_map = list(d["train"])
        val_slice_map   = list(d["val"])
        id_test_slice_map = list(d["id_test"])
        ood_test_slice_map = list(d["ood_test"])
        print(f"[SPLIT] 已从 {split_npz_path} 载入固定划分，跳过随机划分。")
    ### 如果没有split 文件则启用下面的分割数据集代码
    # # 初始化“分布外测试集”的切片清单
    # ood_test_slice_map = []
    # # 初始化用于收集“分布内数据池”所有数据块的列表
    # all_id_blocks = []
    #
    # orientation_map = {'X': (1, shape[1]), 'Y': (2, shape[2])}
    #
    # for orientation in orientations_to_include:
    #     if orientation in orientation_map:
    #         axis_idx, axis_len = orientation_map[orientation]
    #         print(f"\n    正在处理 {orientation} 轴...")
    #
    #         # --- 步骤A: 划分出独立的“分布外”测试集 (后15%) ---
    #         ood_split_point = int(axis_len * 0.85)
    #         all_slices_in_orientation = [(orientation, i) for i in range(axis_len)]
    #
    #         # 将后15%的切片直接加入OOD测试集
    #         ood_test_slice_map.extend(all_slices_in_orientation[ood_split_point:])
    #         print(f"      -> 分布外测试集已分配 {len(all_slices_in_orientation[ood_split_point:])} 个切片。")
    #
    #         # --- 步骤B: 在前85%的“分布内数据池”中创建数据块 ---
    #         id_pool = all_slices_in_orientation[:ood_split_point]
    #
    #         for i in range(0, len(id_pool), block_size):
    #             block = id_pool[i: i + block_size]
    #             if len(block) == block_size:
    #                 all_id_blocks.append(block)
    #         print(f"      -> 从分布内数据池创建了 {len(range(0, len(id_pool), block_size))} 个数据块。")
    #
    # # --- 步骤C: 对“分布内数据池”的所有数据块进行全局随机划分 ---
    # print("\n    对所有分布内数据块进行全局随机打乱与分配...")
    # random.shuffle(all_id_blocks)
    # total_blocks = len(all_id_blocks)
    # #train_percentage = 0.7时就是正常情况下的实验，想要缩小训练集就可以缩小这个参数
    # train_end_idx = int(total_blocks * train_percentage)
    # val_end_idx = train_end_idx + int(total_blocks * 0.15)
    #
    # # 按70%:15%:15%的比例分配数据块
    # train_blocks = all_id_blocks[:train_end_idx]
    # val_blocks = all_id_blocks[train_end_idx:val_end_idx]
    # id_test_blocks = all_id_blocks[val_end_idx:]
    #
    # # 展开数据块，生成最终的切片清单
    # train_slice_map = [s for block in train_blocks for s in block]
    # val_slice_map = [s for block in val_blocks for s in block]
    # id_test_slice_map = [s for block in id_test_blocks for s in block]

    print(f"\n   最终数据集划分完毕:")
    print(f"   分布内训练集样本数: {len(train_slice_map)}")
    print(f"   分布内验证集样本数: {len(val_slice_map)}")
    print(f"   分布内测试集样本数: {len(id_test_slice_map)}")
    print(f"   分布外测试集样本数: {len(ood_test_slice_map)}")

    train_album_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
    ])

    val_test_album_transform = A.Compose([
    ])

    TRAIN_MIN = -5195.5
    TRAIN_MAX = 5137.2
    min_max_scaler = transforms.Lambda(
        lambda x: 2 * (x - TRAIN_MIN) / (TRAIN_MAX - TRAIN_MIN + 1e-8) - 1
    )
    common_torch_transform = transforms.Compose([
        transforms.ToTensor(),
        min_max_scaler,
        transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
    ])

    # --- 创建 Dataset 和 DataLoader 实例 ---
    train_dataset = PredefinedSliceDataset(image_volume, label_volume, train_slice_map,
                                           album_transform=train_album_transform,
                                           torch_transform=common_torch_transform, is_1_indexed_label=True,
                                           return_originals=return_originals, num_classes=num_classes_for_dataset,
                                           )

    val_dataset = PredefinedSliceDataset(image_volume, label_volume, val_slice_map,
                                         album_transform=val_test_album_transform,
                                         torch_transform=common_torch_transform, is_1_indexed_label=True,
                                         return_originals=return_originals)
    id_test_dataset = PredefinedSliceDataset(image_volume, label_volume, id_test_slice_map,
                                             album_transform=val_test_album_transform,
                                             torch_transform=common_torch_transform, is_1_indexed_label=True,
                                             return_originals=return_originals)
    ood_test_dataset = PredefinedSliceDataset(image_volume, label_volume, ood_test_slice_map,
                                              album_transform=val_test_album_transform,
                                              torch_transform=common_torch_transform, is_1_indexed_label=True,
                                              return_originals=return_originals)
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=True,
                              worker_init_fn=seed_worker,  # 让 Albumentations / numpy / random 在每个 worker 可复现
                              generator=g,
                              )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True,
                            worker_init_fn=seed_worker,)
    id_test_loader = DataLoader(id_test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,pin_memory=True,
                                worker_init_fn=seed_worker,)
    ood_test_loader = DataLoader(ood_test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,pin_memory=True,
                                 worker_init_fn=seed_worker,)
    print("\n所有四个数据加载器准备完毕！")
    # 在“原始 GT + 固定 train 切片”上离线统计一次类别权重在计算CE和Dice损失时使用
    fixed_stats_dir.mkdir(parents=True, exist_ok=True)
    alpha_path = fixed_stats_dir / f"class_weights_alpha_{Path(split_npz_path).stem}.npy"
    counts_path = fixed_stats_dir / f"class_counts_train_{Path(split_npz_path).stem}.npy"
    meta_path = fixed_stats_dir / f"class_weights_meta_{Path(split_npz_path).stem}.json"

    if alpha_path.exists():
        alpha_np = np.load(alpha_path)
        print(f"[weights] 载入固定 α: {alpha_path}")
        return train_loader, val_loader, id_test_loader, ood_test_loader, alpha_np
    else:
        print("[weights] 未找到固定 α，开始离线统计（仅原始 GT，不经 DataLoader/不做增广）...")
        counts = np.zeros(num_classes_for_dataset, dtype=np.int64)
        Z, X, Y = label_volume.shape
        for axis, idx in train_slice_map:
            i = int(idx)
            if axis == 'X' and 0 <= i < X:
                mask = label_volume[:, i, :]
            elif axis == 'Y' and 0 <= i < Y:
                mask = label_volume[:, :, i]
            else:
                continue
            if is_1_indexed_label:
                mask = mask.astype(np.int64) - 1
            else:
                mask = mask.astype(np.int64)
            valid = (mask >= 0) & (mask < num_classes_for_dataset)
            if np.any(valid):
                counts += np.bincount(mask[valid].ravel(), minlength=num_classes_for_dataset)

        # 由计数得到 α（均值=1 的归一化）
        total = int(counts.sum())
        freq = counts / max(total, 1)
        inv = 1.0 / (freq + 1e-3)
        alpha_np = (inv / inv.mean()).astype(np.float32)

        np.save(counts_path, counts)
        np.save(alpha_path, alpha_np)
        meta = {
            "split": str(split_npz_path),
            "num_classes": int(num_classes_for_dataset),
            "is_1_indexed": bool(is_1_indexed_label),
            "total_pixels": int(counts.sum()),
            "counts": counts.tolist(),
            "alpha": alpha_np.tolist(),
            "alpha_norm": "mean1",
            "note": "仅用原始 GT + 固定 train 切片；不经 DataLoader/不做任何增广或裁剪"
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[weights] 固定 α 已写出: {alpha_path}")
        return train_loader, val_loader, id_test_loader, ood_test_loader, alpha_np


# ==============================================================================
# 3. 主训练函数
# ==============================================================================

def main(seed: int = SEED):
    # 1) 固定所有随机源
    set_global_seed(seed, deterministic=True)
    print(f"[RUN] SEED = {seed}")
    """主执行函数"""

    #  为不同 seed 单独建目录
    ckpt_dir_seed = CHECKPOINT_DIR / f"seed_{seed}"
    log_dir_seed  = LOG_DIR / f"seed_{seed}"
    ckpt_dir_seed.mkdir(parents=True, exist_ok=True)
    log_dir_seed.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("开始DINOv3地震相识别微调任务 (单GPU模式)")
    print(f"设备: {DEVICE}")
    print(f"批次大小: {BATCH_SIZE}")
    print("=" * 50)

    #  准备数据
    train_dataloader, val_dataloader, id_test_loader, ood_test_loader,alpha_np = prepare_gold_standard_dataloaders(
        image_npz_path=IMAGE_NPZ_PATH,
        label_npz_path=LABEL_NPZ_PATH,
        image_key='data',
        label_key='labels',
        orientations_to_include=['X', 'Y'],
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        block_size=50,  # 您选择的块大小
        num_classes_for_dataset=NUM_CLASSES,
        split_npz_path=SPLIT_NPZ_PATH,
        is_1_indexed_label=True,  # ★ 与 Dataset 保持一致
        fixed_stats_dir=Path("fixed_stats"),
        seed=seed,
    )

    # # 只在训练集上计算类别权重
    ce_weight = torch.from_numpy(alpha_np).float().to(DEVICE)
    dice_weight = ce_weight.clone()
    print(f'[weights] 固定类别权重 α：{ce_weight.cpu().numpy().round(4).tolist()}')

    # --- 构建模型 ---
    if DECODER_MODE == "naive":
        print("[MODEL] 使用 Naive Head：DINOv3 + 1×1 Conv.")
        model = build_naive_model(NUM_CLASSES, MODEL_NAME, WEIGHTS_PATH).to(DEVICE)
        # ===== Linear Probe：冻结 encoder，仅训 1×1 头 =====
        if LINEAR_PROBE:
            # 优先用模型方法
            if hasattr(model, "set_freeze_encoder"):
                model.set_freeze_encoder(True)
            else:
                # 兼容：直接按前缀冻结
                for n, p in model.named_parameters():
                    if n.startswith(("encoder.", "backbone.", "base.")):
                        p.requires_grad = False
                if hasattr(model, "encoder"):
                    model.encoder.eval()
            # 检查
            frozen = sum(p.numel() for n, p in model.named_parameters() if not p.requires_grad)
            trainable = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad)
            print(f"[LinearProbe] frozen={frozen:,} | trainable={trainable:,} (should ~ only 1x1 head)")
    elif DECODER_MODE == "baseline_fpn":
        print("[MODEL] 使用朴素 FPN 解码器 (SETR-MLA 风格变体).")
        model = build_baseline_model(NUM_CLASSES, MODEL_NAME, WEIGHTS_PATH).to(DEVICE)

    elif DECODER_MODE == "SDP":
        print("[MODEL] 使用语义深度金字塔 FPNPlus 解码器.")
        model = build_FPN_model(NUM_CLASSES, MODEL_NAME, WEIGHTS_PATH,p16_only=USE_P16_ONLY_MAIN,fuse_at=SDP_FUSE_AT).to(DEVICE)
    elif DECODER_MODE == "segformer":
        print("[MODEL] 使用 SegFormer-style MLP 解码头 (4 层 ViT 特征拼接).")
        model = build_segformer_model(
            NUM_CLASSES,
            MODEL_NAME,
            WEIGHTS_PATH,
            embed_dim=256,  # 可以根据需要调，例如 128 / 256
        ).to(DEVICE)
    elif DECODER_MODE == "mla":
        print("[MODEL] 使用经典 SETR-MLA 解码器 (4 层 ViT 特征 1/16→1/4 concat).")
        model = build_mla_model(
            NUM_CLASSES,
            MODEL_NAME,
            WEIGHTS_PATH,
            mid_channels=256,  # 相当于论文里的 hidden channels
        ).to(DEVICE)
    elif DECODER_MODE == "aspp":
        print("[MODEL] 使用 ASPP 头（H/16，多空洞率 + 图像级池化）.")
        model = build_aspp_model(NUM_CLASSES, MODEL_NAME, WEIGHTS_PATH, out_ch=256, aspp_rates=(1, 6, 12, 18)).to(
            DEVICE)
    else:
        raise ValueError(f"Unknown DECODER_MODE = {DECODER_MODE}")

    # --- 初始化优化器、损失函数和调度器 ---
    optimizer = build_optimizer(
        model,
        lr_enc=LR_ENC,
        lr_dec=LR_DEC,
        lr_lora=LR_LORA,
        wd_enc=WD_ENC,
        wd_dec=WD_DEC,
    )
    ## 损失函数
    facies_loss_fn, aux_ce = build_losses(
        num_classes=NUM_CLASSES,
        ce_weight=ce_weight,
        dice_weight=dice_weight,
        device=DEVICE,
        ignore_index=IGNORE_INDEX,
    )
    ## 学习率调度
    scheduler = LambdaLR(optimizer,lr_lambda=lambda e: warmup_cosine_lambda(e, LR_WARMUP_EPOCHS, EPOCHS),)

    writer = SummaryWriter(log_dir=log_dir_seed)
    # 初始化 GradScaler
    scaler = GradScaler()
    start_epoch = 0
    best_val_miou = 0.0
    patience_counter = 0
    # 恢复checkpoint的逻辑
    if RESUME_CHECKPOINT_PATH and os.path.exists(RESUME_CHECKPOINT_PATH):
        print(f"\n--- 正在从断点恢复训练: {RESUME_CHECKPOINT_PATH} ---")
        checkpoint = torch.load(RESUME_CHECKPOINT_PATH, map_location=DEVICE)

        # 直接加载
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print("学习率调度器状态恢复成功。")
        else:
            print("警告: 在断点文件中未找到学习率调度器状态。")
        start_epoch = checkpoint['epoch'] + 1
        # 兼容旧的checkpoint（可能保存的是loss）
        best_val_miou = checkpoint.get('miou', checkpoint.get('loss', 0.0))

        print(f"恢复成功！将从 Epoch {start_epoch} 开始训练。")
        print(f"已记录的最佳验证mIoU为: {best_val_miou:.4f}")
    else:
        print("\n--- 将从头开始进行新的训练 ---")

    # --- 开始训练循环 ---
    for epoch in range(start_epoch, EPOCHS):
        print(f"\n--- Epoch {epoch + 1}/{EPOCHS} ---")
        # Phase-1: 只 warm-up Aux 权重，其它增强已静音
        if FPN_AUX:
            aux_weight = FPN_AUX_TARGET * min(1.0, (epoch + 1) / FPN_AUX_WARMUP_EPOCHS)
            print(f"当前 Aux 权重: {aux_weight:.3f}")
        else:
            aux_weight = 0.0
            print(f"消融阶段-当前 Aux 权重: {aux_weight:.3f}")
        if DECODER_MODE == "SDP":
            # 只对 FPNPlus (SDP) 做 LayerMix 的分阶段解冻：先浅层，再深层
            schedule_phase3(model, epoch, PH3_SHALLOW_START, PH3_DEEP_START)
        else:
            print(f"当前解码器不使用 LayerMix 分阶段调度")

        # --- 训练阶段 ---
        model.train()
        train_epoch_loss = 0
        optimizer.zero_grad()  # 在epoch开始时清零梯度
        train_pbar = tqdm(enumerate(train_dataloader), total=len(train_dataloader), desc="训练中")
        # 使用单解码器的dataloader中只有images和labels
        for i, (images, labels) in train_pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            with autocast():
                out = model(images)
                if isinstance(out, dict):
                    facies_logits = out["main"]
                    aux_logits = out.get("aux", None)
                else:
                    facies_logits = out
                    aux_logits = None

                loss_facies = facies_loss_fn(facies_logits, labels)

                # --- Aux 头损失（深层 f23） ---
                loss_aux = facies_logits.new_tensor(0.0)
                if aux_logits is not None and aux_weight > 0.0:
                    labels_aux = downsample_labels_for_aux(labels, aux_logits)
                    loss_aux = aux_ce(aux_logits, labels_aux)

                total_loss = loss_facies + aux_weight * loss_aux
                # 将损失根据累积步数进行缩放
                loss = total_loss / ACCUMULATION_STEPS
            # 使用 scaler 缩放损失并进行反向传播
            scaler.scale(loss).backward()

            # 只有当累积了足够步数时，才进行权重更新
            if (i + 1) % ACCUMULATION_STEPS == 0:
                scaler.unscale_(optimizer)  # 先反缩放
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            train_epoch_loss += total_loss.item()  # 直接累加 total_loss
            train_pbar.set_postfix(loss=f"{total_loss.item():.4f}")

        # epoch结束时，如果还有未更新的梯度，则更新
        if (len(train_dataloader) % ACCUMULATION_STEPS != 0):
            scaler.unscale_(optimizer)  # 先反缩放
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        # --- 验证阶段 ---
        model.eval()
        val_epoch_loss = 0
        #  在线累计混淆矩阵（忽略 255）
        hist_total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)


        val_pbar = tqdm(val_dataloader, desc="验证中", leave=False)
        with torch.no_grad():
            for images, labels in val_pbar:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                with autocast():
                    out = model(images)
                    facies_logits = out["main"] if isinstance(out, dict) else out
                    loss_facies = facies_loss_fn(facies_logits, labels)
                val_epoch_loss += loss_facies.item()

                # mIoU/PA/mPA/mDice：只在 gt!=255 区域统计
                preds = torch.argmax(facies_logits, dim=1).cpu().numpy()
                gts = labels.cpu().numpy()
                for n in range(preds.shape[0]):
                    hist_total += _confusion_from_pred_gt(preds[n], gts[n], NUM_CLASSES, ignore_index=IGNORE_INDEX)


        # --- 记录与更新 ---
        avg_train_loss = train_epoch_loss / len(train_dataloader)
        avg_val_loss = val_epoch_loss / len(val_dataloader)
        current_lr = optimizer.param_groups[0]['lr']

        res_val = _metrics_from_hist(hist_total)
        current_val_miou = float(res_val["mIoU"])
        iou_per_class = res_val["IoU"]

        w_sh, w_dp = (None, None)
        if DECODER_MODE == "SDP":
            w_sh, w_dp = read_mix_weights(model)
        print(f"[LayerMix] shallow={w_sh}  deep={w_dp}")

        print(f"Epoch {epoch + 1} | 训练Loss: {avg_train_loss:.4f} | 验证Loss: {avg_val_loss:.4f} | LR: {current_lr:.6f} | " 
            f"Val mIoU: {current_val_miou:.4f} | [LayerMix] shallow={w_sh}  deep={w_dp}")

        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        writer.add_scalar('Loss/validation', avg_val_loss, epoch)
        writer.add_scalar('Learning_Rate', current_lr, epoch)
        writer.add_scalar('Metrics/mIoU_validation', current_val_miou, epoch)

        scheduler.step()


        # 早停逻辑：只根据 mIoU 判断并保存最佳模型
        delta = (current_val_miou - best_val_miou) if best_val_miou is not None else float('inf')
        if (best_val_miou is None) or (current_val_miou > best_val_miou + min_delta):
            best_val_miou = current_val_miou

            patience_counter = 0  # 重置耐心计数器

            checkpoint_path = ckpt_dir_seed / f"seed:{seed}_{epoch + 1}轮_mIoU_{best_val_miou:.4f}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'miou': float(best_val_miou),  # 保存 miou
            }, checkpoint_path)

            if best_val_miou is not None and delta != float('inf'):
                print(
                    f"🎉 发现更优模型 (mIoU)，提升 {delta:.6f} ≥ min_delta={min_delta:.4f}，已保存至: {checkpoint_path}")
            else:
                print(f"🎉 首次记录最佳 mIoU，已保存至: {checkpoint_path}")

        else:
            patience_counter += 1
            if current_val_miou > best_val_miou:
                # 有微小提升但未达到 min_delta，不重置耐心、不保存
                print(
                    f"mIoU 略有提升 {delta:.6f}，但未超过 min_delta={min_delta:.4f}。当前耐心: {patience_counter}/{patience}")
            else:
                print(f"mIoU 没有改善。当前耐心: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print(f"mIoU 已连续 {patience} 个 epoch 未达到 min_delta 提升（{min_delta:.4f}），触发早停。")
            break

    writer.close()
    print("\n训练完成！")


# ==============================================================================
# 4. 脚本入口
# ==============================================================================
# if __name__ == "__main__":
#     main()
if __name__ == "__main__":
    seeds = [2025,1557]

    for s in seeds:
        print("\n" + "=" * 80)
        print(f"========= Start training with seed = {s} =========")
        print("=" * 80 + "\n")

        main(seed=s)

        torch.cuda.empty_cache()
