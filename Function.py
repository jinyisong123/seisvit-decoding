import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import cv2
import os
from pathlib import Path
import random
import json, time
from losses import SegLoss
from load_dinov3_local import load_dinov3_from_local
from peft import get_peft_model, LoraConfig
import torch.nn.functional as F
from model_seismic import (
    Dinov3EncoderWithFeatures,
    SeismicFaciesModelWithFPN,
    SeismicFaciesModelBaseline,
    SeismicFaciesModelNaive,
    SeismicFaciesModelASPP,
    SeismicFaciesModelSegFormer,
    SeismicFaciesModelMLA,
    SeismicFaciesModelSumP8
)


def build_losses(num_classes, ce_weight, dice_weight, device, ignore_index=255):
    """主损失和aux头损失"""
    facies_loss_fn = SegLoss(
        num_classes=num_classes,
        ignore_index=ignore_index,
        label_smoothing=0.02,
        ce_weight=ce_weight,
        dice_class_weights=dice_weight,
    ).to(device)

    aux_ce = torch.nn.CrossEntropyLoss(
        weight=ce_weight,
        ignore_index=ignore_index,
        label_smoothing=0.0,
    ).to(device)
    return facies_loss_fn, aux_ce

def downsample_labels_for_aux(labels: torch.Tensor, aux_logits: torch.Tensor) -> torch.Tensor:
    """把标签下采样到 aux_logits 的空间尺寸，保持 ignore_index=255。为了计算aux头的损失"""
    h, w = aux_logits.shape[-2:]
    labels_ds = F.interpolate(
        labels.unsqueeze(1).float(),
        size=(h, w),
        mode="nearest",
    ).squeeze(1).long()
    return labels_ds

def schedule_phase3(model, epoch, shallow_start, deep_start):
    """分阶段解冻 LayerMix（先浅层，再深层）"""
    if not hasattr(model, "decoder"):
        return

    for mix_name in ["mix_shallow", "mix_deep"]:
        if not hasattr(model.decoder, mix_name):
            continue

        mix = getattr(model.decoder, mix_name)
        if not hasattr(mix, "logits"):
            continue

        if epoch < shallow_start:
            with torch.no_grad():
                mix.logits.zero_()
            mix.logits.requires_grad = False

        elif shallow_start <= epoch < deep_start:
            if mix_name == "mix_shallow":
                was_frozen = (mix.logits.requires_grad is False)
                mix.logits.requires_grad = True
                if was_frozen and mix.logits.numel() == 2:
                    with torch.no_grad():
                        mix.logits.copy_(torch.tensor([-0.05, 0.05], device=mix.logits.device))
            else:
                with torch.no_grad():
                    mix.logits.zero_()
                mix.logits.requires_grad = False

        else:
            was_frozen = (mix.logits.requires_grad is False)
            mix.logits.requires_grad = True
            if was_frozen and mix.logits.numel() == 2:
                with torch.no_grad():
                    mix.logits.copy_(torch.tensor([-0.05, 0.05], device=mix.logits.device))


def warmup_cosine_lambda(current_epoch: int, warmup_epochs: int, total_epochs: int) -> float:
    """warmup + cosine lr schedule"""
    if current_epoch < warmup_epochs:
        return float(current_epoch + 1) / float(max(1, warmup_epochs))
    progress = float(current_epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    progress = min(1.0, max(0.0, progress))
    return 0.5 * (1.0 + math.cos(math.pi * progress))

def set_global_seed(seed: int = 3407, deterministic: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
def seed_worker(worker_id: int):
    # 让每个 DataLoader worker 拿到不同但可复现的子种子
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def read_mix_weights(model):
    def get_w(mix):
        if not hasattr(mix, "logits"): return None
        w = torch.softmax(mix.logits.detach().cpu(), dim=0)
        return [float(x) for x in w]

    ms = getattr(getattr(model, "decoder", None), "mix_shallow", None)
    md = getattr(getattr(model, "decoder", None), "mix_deep", None)
    return get_w(ms), get_w(md)
def bf1_counts_from_semantic_logits(facies_logits: torch.Tensor,
                                    gt_labels: torch.Tensor,
                                    tol_ratio: float = 0.003) -> tuple[int,int,int,int]:
    """
    从分割出的logits计算边界BF1指标
    输入:
      facies_logits: (B,C,H,W) 语义分割输出（未softmax亦可）
      gt_labels:     (B,H,W)   语义GT (0-indexed)
      tol_ratio:     容差占对角线比例 (默认 0.003 ≈ 4px@1006x782)
    输出:
      (sum_tp_prec, sum_pred_pos, sum_tp_rec, sum_gt_pos)
    """
    if isinstance(facies_logits, torch.Tensor):
        logits = facies_logits.detach().cpu()
    else:
        logits = torch.from_numpy(facies_logits)
    gtl = gt_labels.detach().cpu().numpy()

    B, C, H, W = logits.shape
    # 预测语义掩码
    pred = torch.argmax(logits, dim=1).numpy()

    # 容差核（建议椭圆核更接近欧氏距离）
    r = max(1, int(round(tol_ratio * (H**2 + W**2) ** 0.5)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))

    sum_tp_prec = sum_pred_pos = sum_tp_rec = sum_gt_pos = 0

    for i in range(B):
        b_pred = labels_to_boundary(pred[i])
        b_gt   = labels_to_boundary(gtl[i])

        if b_pred.sum() == 0 and b_gt.sum() == 0:
            continue

        dil_gt   = cv2.dilate(b_gt,   kernel, iterations=1)
        dil_pred = cv2.dilate(b_pred, kernel, iterations=1)

        tp_prec = int((b_pred & dil_gt).sum())
        tp_rec  = int((b_gt   & dil_pred).sum())

        sum_tp_prec  += tp_prec
        sum_pred_pos += int(b_pred.sum())
        sum_tp_rec   += tp_rec
        sum_gt_pos   += int(b_gt.sum())

    return sum_tp_prec, sum_pred_pos, sum_tp_rec, sum_gt_pos
def labels_to_boundary(mask: np.ndarray, connectivity: int = 8, ignore_index: int | None = None) -> np.ndarray:
    """
    将多类语义 mask (H,W) 转为二值边界图 (uint8, {0,1}).
    边界定义：与任一 4/8 邻域像素类别不同。
    """
    m = mask.copy()
    if ignore_index is not None:
        m = m.astype(np.int32)
        m[m == ignore_index] = -999999

    H, W = m.shape
    b = np.zeros((H, W), dtype=np.uint8)

    # 4邻域
    b[:, 1:]  |= (m[:, 1:]  != m[:, :-1])
    b[1:, :]  |= (m[1:, :]  != m[:-1, :])
    b[:, :-1] |= (m[:, :-1] != m[:, 1:])
    b[:-1, :] |= (m[:-1, :] != m[1:, :])

    if connectivity == 8:
        b[1:, 1:]   |= (m[1:, 1:]   != m[:-1, :-1])
        b[1:, :-1]  |= (m[1:, :-1]  != m[:-1, 1:])
        b[:-1, 1:]  |= (m[:-1, 1:]  != m[1:, :-1])
        b[:-1, :-1] |= (m[:-1, :-1] != m[1:, 1:])
    return b
def compute_bf1_from_counts(sum_tp_prec, sum_pred_pos, sum_tp_rec, sum_gt_pos):
    """由累计计数计算 Precision/Recall/F1（含退化情形处理）。"""
    if sum_pred_pos == 0 and sum_gt_pos == 0:
        return 1.0, 1.0, 1.0
    precision = (sum_tp_prec / sum_pred_pos) if sum_pred_pos > 0 else 0.0
    recall    = (sum_tp_rec  / sum_gt_pos)  if sum_gt_pos  > 0 else 0.0
    bf1 = (2*precision*recall / (precision+recall)) if (precision+recall) > 0 else 0.0
    return precision, recall, bf1

def export_current_split(train_loader, val_loader, id_test_loader, ood_test_loader,out_npz: str = "splits_current_run.npz",meta_json: str = "splits_current_run.meta.json"):
    def _map_from_loader(loader):
        # Dataset_Crop.PredefinedSliceDataset 有 slice_map 属性
        # 元素形如 ('X', idx) / ('Y', idx)
        return list(getattr(loader.dataset, "slice_map"))

    split = {
        "train":   np.array(_map_from_loader(train_loader), dtype=object),
        "val":     np.array(_map_from_loader(val_loader), dtype=object),
        "id_test": np.array(_map_from_loader(id_test_loader), dtype=object),
        "ood_test":np.array(_map_from_loader(ood_test_loader), dtype=object),
    }
    np.savez_compressed(out_npz, **split)

    # 额外保存元信息，便于复现实验
    meta = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cwd": str(Path.cwd()),
        "counts": {k: int(len(v)) for k, v in split.items()},
    }
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[SPLIT] 切片划分已导出到: {out_npz}，统计信息写入: {meta_json}")
    print(f"[SPLIT] 计数: {meta['counts']}")

def calculate_class_weights(dataloader: DataLoader, num_classes: int):
    """遍历数据加载器一次，计算类别权重。"""
    print("\n--- 正在计算训练集的类别权重... ---")
    class_counts = torch.zeros(num_classes, dtype=torch.float)
    # 修正: 适配 Dataloader 返回的三个值
    for _, labels, _ in tqdm(dataloader, desc="计算权重中"):
        # labels已经是0-indexed的二维图
        class_counts += torch.bincount(labels.flatten(), minlength=num_classes)

    # 计算逆频率权重
    total_pixels = class_counts.sum()
    class_weights = total_pixels / (num_classes * class_counts)

    # 归一化权重 (可选，但推荐)
    class_weights = class_weights / class_weights.mean()

    print(f"   类别像素数: {class_counts.int().tolist()}")
    print(f"   计算出的类别权重 (alpha): {class_weights.tolist()}")
    return class_weights

def build_naive_model(num_classes: int, dinov3_model_name: str, weights_path: str) -> nn.Module:
    """
    构建 DINOv3 + 最简单 Naive Head 的模型：
      - 不用 FPN，不用 Aux，只测编码器 + 线性头的上限。
    """
    print("\n--- 构建 Naive Head 模型 (DINOv3 + 1×1 Conv) ---")
    encoder_base = load_dinov3_from_local(dinov3_model_name, weights_path)

    # 与 FPN 模型保持一致：给 ViT 套 LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["qkv"],
        lora_dropout=0.05,
        bias="none",
    )
    lora_encoder_base = get_peft_model(encoder_base, lora_config)
    lora_encoder_base.print_trainable_parameters()

    encoder = Dinov3EncoderWithFeatures(lora_encoder_base)
    model = SeismicFaciesModelNaive(encoder, num_classes)
    return model
def build_baseline_model(num_classes: int, dinov3_model_name: str, weights_path: str, ) -> nn.Module:
    print("\n--- 构建模型中.. ---")
    # 1. 加载预训练的DINOv3编码器 (这部分逻辑不变)
    encoder_base = load_dinov3_from_local(dinov3_model_name, weights_path)
    # 2. 应用LoRA进行高效微调 (这部分逻辑不变)
    lora_config = LoraConfig(r=8,lora_alpha=16,target_modules=["qkv"],lora_dropout=0.05,bias="none",)
    lora_encoder_base = get_peft_model(encoder_base, lora_config)
    print("LoRA 应用完成。编码器可训练参数:")
    lora_encoder_base.print_trainable_parameters()
    # 3. 将LoRA编码器用我们新的封装器包裹起来
    encoder = Dinov3EncoderWithFeatures(lora_encoder_base) # 确保传入image_size
    print("  微调策略: LoRA ")
    # 4. 创建新的、包含Mask2Former的完整模型
    model = SeismicFaciesModelBaseline(encoder, num_classes,use_aux_head=True)
    return model


def build_flat_sum_p8_model(num_classes: int, dinov3_model_name: str, weights_path: str,
                            out_ch: int = 256) -> nn.Module:
    encoder_base = load_dinov3_from_local(dinov3_model_name, weights_path)

    lora_config = LoraConfig(
        r=8, lora_alpha=16, target_modules=["qkv"], lora_dropout=0.05, bias="none",
    )
    lora_encoder_base = get_peft_model(encoder_base, lora_config)
    print("LoRA 应用完成。编码器可训练参数:")
    lora_encoder_base.print_trainable_parameters()

    encoder = Dinov3EncoderWithFeatures(lora_encoder_base)
    model = SeismicFaciesModelSumP8(encoder, num_classes=num_classes, out_ch=out_ch, use_aux_head=True)
    return model


def build_mla_model(
    num_classes: int,
    dinov3_model_name: str,
    weights_path: str,
    mid_channels: int = 256,
) -> nn.Module:
    """
    DINOv3 ViT-L/16 + 经典 SETR-MLA 解码头
    用法与 build_segformer_model / build_FPN_model 保持一致，方便在训练脚本里切换 DECODER_MODE。
    """
    print("\n--- 构建 MLA 模型 (DINOv3 + Classic MLA) ---")
    # 1. 加载预训练 DINOv3 主干
    encoder_base = load_dinov3_from_local(dinov3_model_name, weights_path)

    # 2. 套 LoRA，和其他 build_* 完全一致
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["qkv"],
        lora_dropout=0.05,
        bias="none",
    )
    lora_encoder_base = get_peft_model(encoder_base, lora_config)
    print("LoRA 应用完成。编码器可训练参数:")
    lora_encoder_base.print_trainable_parameters()

    # 3. 包一层 Dinov3EncoderWithFeatures，输出 [f5,f11,f17,f23]@1/16
    encoder = Dinov3EncoderWithFeatures(lora_encoder_base)

    # 4. 封装成 MLA 模型（内部调用 ClassicMLADecoder）
    model = SeismicFaciesModelMLA(
        encoder=encoder,
        num_classes=num_classes,
        use_aux_head=True,
    )
    return model

def build_segformer_model(
    num_classes: int,
    dinov3_model_name: str,
    weights_path: str,
    embed_dim: int = 256,
):
    """
    DINOv3 ViT-L/16 + SegFormer-style MLP 解码头
    用法与 build_aspp_model / build_FPN_model 保持一致，方便在训练脚本中切换.
    """
    encoder_base = load_dinov3_from_local(dinov3_model_name, weights_path)
    # 2. 应用LoRA进行高效微调 (这部分逻辑不变)
    lora_config = LoraConfig(r=8,lora_alpha=16,target_modules=["qkv"],lora_dropout=0.05,bias="none",)
    lora_encoder_base = get_peft_model(encoder_base, lora_config)
    print("LoRA 应用完成。编码器可训练参数:")
    lora_encoder_base.print_trainable_parameters()
    # 3. 将LoRA编码器用我们新的封装器包裹起来
    encoder = Dinov3EncoderWithFeatures(lora_encoder_base) # 确保传入image_size
    # ===== 2. 封装成 SegFormer-style 模型 =====
    model = SeismicFaciesModelSegFormer(
        encoder=encoder,
        num_classes=num_classes,
        embed_dim=embed_dim,
    )
    return model

# ====== NEW: 构建函数，和你已有的 build_* 风格一致 ======
def build_aspp_model(num_classes: int, dinov3_model_name: str, weights_path: str,
                     out_ch: int = 256, aspp_rates=(1, 6, 12, 18)):
    """
    返回 SeismicFaciesModelASPP
    - 复用你已有的 DINOv3 加载 & 包装逻辑（与其他 build_* 保持一致）
    """
    # 加载你的 DINOv3 主干（略）——这里复用你已有的封装方式
    encoder_base = load_dinov3_from_local(dinov3_model_name, weights_path)
    lora_config = LoraConfig(r=8,lora_alpha=16,target_modules=["qkv"],lora_dropout=0.05,bias="none",)
    lora_encoder_base = get_peft_model(encoder_base, lora_config)
    print("LoRA 应用完成。编码器可训练参数:")
    lora_encoder_base.print_trainable_parameters()
    encoder = Dinov3EncoderWithFeatures(lora_encoder_base)
    model = SeismicFaciesModelASPP(encoder, num_classes=num_classes, out_ch=out_ch, aspp_rates=aspp_rates)
    return model

def build_FPN_model(num_classes: int, dinov3_model_name: str, weights_path: str,p16_only=False, fuse_at: int = 8) -> nn.Module:
    print("\n--- 构建模型中.. ---")
    # 1. 加载预训练的DINOv3编码器 (这部分逻辑不变)
    encoder_base = load_dinov3_from_local(dinov3_model_name, weights_path)
    # 2. 应用LoRA进行高效微调 (这部分逻辑不变)
    lora_config = LoraConfig(r=8,lora_alpha=16,target_modules=["qkv"],lora_dropout=0.05,bias="none",)
    lora_encoder_base = get_peft_model(encoder_base, lora_config)
    print("LoRA 应用完成。编码器可训练参数:")
    lora_encoder_base.print_trainable_parameters()
    # 3. 将LoRA编码器用我们新的封装器包裹起来
    encoder = Dinov3EncoderWithFeatures(lora_encoder_base) # 确保传入image_size
    print("  微调策略: LoRA ")
    # 4. 创建新的FPN完整模型
    model = SeismicFaciesModelWithFPN(encoder, num_classes,p16_only=p16_only, fuse_at=fuse_at)
    return model

# ==========计算mIoU/mDice/PA/mPA的辅助函数=========
class SegmentationMetrics:
    def __init__(self, num_classes: int, ignore_index: int = 255, device=None):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.device = device   # 或 torch.device('cpu')
        self.confusion_matrix = torch.zeros((num_classes, num_classes),
                                            dtype=torch.int64, device=self.device)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, labels: torch.Tensor, valid_mask: torch.Tensor = None):
        """
        preds:  (B, H, W)  预测类别（已argmax）
        labels: (B, H, W)  GT 类别，padding=ignore_index
        valid_mask: (B, H, W) 可选的额外有效区（bool/0-1），会与 labels 的有效区求交
        """
        preds = preds.to(self.confusion_matrix.device).long()
        labels = labels.to(self.confusion_matrix.device).long()

        preds_flat = preds.view(-1)
        labels_flat = labels.view(-1)

        # 基于标签的有效像素：忽略 padding=ignore_index
        k = (labels_flat != self.ignore_index) & (labels_flat >= 0) & (labels_flat < self.num_classes)

        # 叠加外部有效掩码（如 small-mIoU 的小目标区域）
        if valid_mask is not None:
            valid_mask = valid_mask.to(self.confusion_matrix.device).view(-1).bool()
            k = k & valid_mask

        if not k.any():
            return  # 本批没有有效像素

        inds = self.num_classes * labels_flat[k] + preds_flat[k]
        binc = torch.bincount(inds, minlength=self.num_classes ** 2)
        self.confusion_matrix += binc.view(self.num_classes, self.num_classes)

    def get_results(self):
        """从混淆矩阵计算所有指标"""
        cm = self.confusion_matrix.float().cpu().numpy()
        eps = 1e-12

        # Pixel Accuracy
        pa = float(np.trace(cm)) / (cm.sum() + eps)

        # Per-class Accuracy & mPA
        denom_pa = cm.sum(axis=1)  # 每类GT像素
        class_acc = np.divide(np.diag(cm), denom_pa, out=np.full(self.num_classes, np.nan, dtype=float), where=denom_pa > 0)
        mpa = np.nanmean(class_acc)

        # IoU & mIoU
        intersection = np.diag(cm)
        union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
        iou = np.divide(intersection, union, out=np.full(self.num_classes, np.nan, dtype=float), where=union > 0)
        miou = np.nanmean(iou)

        # Dice & mean Dice
        denom_dice = cm.sum(axis=1) + cm.sum(axis=0)
        dice = np.divide(2 * intersection, denom_dice, out=np.full(self.num_classes, np.nan, dtype=float), where=denom_dice > 0)
        mean_dice = np.nanmean(dice)

        return {
            "Pixel Accuracy": pa,
            "Mean Pixel Accuracy": mpa,
            "Per-class Accuracy": class_acc,
            "IoU": iou,
            "mIoU": miou,
            "Dice": dice,
            "Mean Dice": mean_dice
        }

    def reset(self):
        self.confusion_matrix.zero_()

# ---- 取指标的通用取键器：兼容不同命名 ----
def _get_metric(d, candidates, default=0.0):
    for k in candidates:
        if k in d:
            return float(d[k])
    return float(default)
