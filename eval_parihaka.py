import json
from pathlib import Path
from datetime import datetime
from typing import Union, Dict
import csv
import cv2
import numpy as np
import torch
from tqdm import tqdm
import torch
from train_parihaka import build_FPN_model, prepare_gold_standard_dataloaders, SEED as TRAIN_SEED
from Function import (
    build_baseline_model,
    build_naive_model,
    build_aspp_model,
    build_segformer_model,
    build_mla_model, build_flat_sum_p8_model,
)

# ==============================================================================
# 评估配置
# ==============================================================================
## 模型权重
ROOT = Path(__file__).resolve().parents[0]
CHECKPOINT_PATH = ""  # set via --ckpt
## Dinov3的预训练模型权重
DINOV3_PRETRAIN_WEIGHTS = ""  # set via --pretrained
IMAGE_NPZ_PATH = ROOT / "data_train.npz"
LABEL_NPZ_PATH = ROOT / "labels_train.npz"
## 我们固定的测试集划分
SPLIT_NPZ_PATH = ROOT / "splits_current_run.npz"
SEED = TRAIN_SEED
IMAGE_KEY = "data"
LABEL_KEY = "labels"
ORIENTATIONS_TO_INCLUDE = ["X", "Y"]
# 解码器模式：'naive' / 'baseline_fpn' / 'SDP' / 'aspp' / 'segformer' / 'mla'/ 'sum_p8'
DECODER_MODE = "SDP"
# SDP 消融开关
USE_P16_ONLY_MAIN = False
DINOV3_MODEL_NAME = "dinov3_vitl16"
NUM_CLASSES = 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 2
NUM_WORKERS = 8
facies_names = [
    "Facies 1",
    "Facies 2",
    "Facies 3",
    "Facies 4",
    "Facies 5",
    "Facies 6",
]
# BF1：语义边界与细 GT 边界之间的容差（对角线比例）
BOUNDARY_TOL_RATIO = 0.003   # ~3–5 px @ 1006x782
# 结果 CSV
NEW_RESULTS_CSV = Path("outputs") / "metrics_eval_v2.csv"
def _fmt5(x):
    """标量格式化为 5 位小数；None/NaN 返回空字符串。"""
    try:
        if x is None:
            return ""
        xv = float(x)
        if xv != xv:  # NaN
            return ""
        return f"{xv:.5f}"
    except Exception:
        return ""


def _kv(name, value):
    v = _fmt5(value)
    return f"{name}={v}" if v != "" else f"{name}="


# ==============================================================================
# BF1 相关工具（仅保留“语义口径”：由主分割 logits 导出边界）
# ==============================================================================


def labels_to_boundary(
    mask: np.ndarray, connectivity: int = 8, ignore_index: int | None = None
) -> np.ndarray:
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

    # 4 邻域
    b[:, 1:] |= m[:, 1:] != m[:, :-1]
    b[1:, :] |= m[1:, :] != m[:-1, :]
    b[:, :-1] |= m[:, :-1] != m[:, 1:]
    b[:-1, :] |= m[:-1, :] != m[1:, :]

    if connectivity == 8:
        b[1:, 1:] |= m[1:, 1:] != m[:-1, :-1]
        b[1:, :-1] |= m[1:, :-1] != m[:-1, 1:]
        b[:-1, 1:] |= m[:-1, 1:] != m[1:, :-1]
        b[:-1, :-1] |= m[:-1, :-1] != m[1:, 1:]

    return b


def bf1_counts_from_semantic_logits(
    facies_logits: torch.Tensor,
    gt_labels: torch.Tensor,
    tol_ratio: float = BOUNDARY_TOL_RATIO,
) -> tuple[int, int, int, int]:
    """
    基于语义 argmax 的边界来计算 BF1 的累计计数（TP/PredPos/TP_r/GTPos）。

    - 先从预测语义标签 & GT 标签导出“类无关细边界”；
    - 在有效区(valid_mask)内做形态学膨胀匹配（带容差）；
    - 忽略 padding=255。
    """
    logits = facies_logits.detach().cpu()
    gtl = gt_labels.detach().cpu().numpy()

    B, C, H, W = logits.shape
    pred = torch.argmax(logits, dim=1).cpu().numpy()

    # 与训练阶段一致的容差半径
    r = max(1, int(round(tol_ratio * (H**2 + W**2) ** 0.5)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    sum_tp_prec = 0
    sum_pred_pos = 0
    sum_tp_rec = 0
    sum_gt_pos = 0

    for i in range(B):
        # 类无关细边界；GT 生成时忽略 255
        b_pred = labels_to_boundary(pred[i], connectivity=8, ignore_index=None).astype(
            np.uint8
        )
        b_gt = labels_to_boundary(
            gtl[i], connectivity=8, ignore_index=255
        ).astype(np.uint8)

        # 有效区遮罩 + 向内收缩 r，避免容差膨胀跨接缝
        valid = (gtl[i] != 255).astype(np.uint8)
        valid_shrink = cv2.erode(valid, ker, iterations=1).astype(bool)

        b_pred = (b_pred.astype(bool) & valid_shrink).astype(np.uint8)
        b_gt = (b_gt.astype(bool) & valid_shrink).astype(np.uint8)

        if b_pred.sum() == 0 and b_gt.sum() == 0:
            continue

        dil_gt = cv2.dilate(b_gt, ker, iterations=1)
        dil_pred = cv2.dilate(b_pred, ker, iterations=1)

        sum_tp_prec += int((b_pred & dil_gt).sum())  # Precision 视角 TP
        sum_pred_pos += int(b_pred.sum())
        sum_tp_rec += int((b_gt & dil_pred).sum())   # Recall 视角 TP
        sum_gt_pos += int(b_gt.sum())

    return sum_tp_prec, sum_pred_pos, sum_tp_rec, sum_gt_pos


def compute_bf1_from_counts(
    sum_tp_prec: int,
    sum_pred_pos: int,
    sum_tp_rec: int,
    sum_gt_pos: int,
) -> tuple[float, float, float]:
    """
    由累计计数计算 Precision / Recall / BF1。
    """
    if sum_pred_pos == 0 and sum_gt_pos == 0:
        # 预测和 GT 都没有边界：视为完美匹配
        return 1.0, 1.0, 1.0

    precision = (sum_tp_prec / sum_pred_pos) if sum_pred_pos > 0 else 0.0
    recall = (sum_tp_rec / sum_gt_pos) if sum_gt_pos > 0 else 0.0
    bf1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, bf1


# ==============================================================================
# 语义分割指标（mIoU / Dice / Pixel Accuracy 等）
# ==============================================================================


class SegmentationMetrics:
    def __init__(self, num_classes: int, ignore_index: int = 255, device=None):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.device = device if device is not None else DEVICE
        self.confusion_matrix = torch.zeros(
            (num_classes, num_classes),
            dtype=torch.int64,
            device=self.device,
        )

    @torch.no_grad()
    def update(
        self,
        preds: torch.Tensor,
        labels: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ):
        """
        preds:  (B, H, W)  预测类别（已 argmax）
        labels: (B, H, W)  GT 类别，padding=ignore_index
        valid_mask: (B, H, W) 可选的额外有效区（bool/0-1），会与 labels 的有效区求交
        """
        preds = preds.to(self.confusion_matrix.device).long()
        labels = labels.to(self.confusion_matrix.device).long()

        preds_flat = preds.view(-1)
        labels_flat = labels.view(-1)

        # 基于标签的有效像素：忽略 padding=ignore_index
        k = (labels_flat != self.ignore_index) & (labels_flat >= 0) & (
            labels_flat < self.num_classes
        )

        # 叠加外部有效掩码（如 small-mIoU 的小目标区域）
        if valid_mask is not None:
            valid_mask = valid_mask.to(self.confusion_matrix.device).view(-1).bool()
            k = k & valid_mask

        if not k.any():
            return  # 本批没有有效像素

        inds = self.num_classes * labels_flat[k] + preds_flat[k]
        binc = torch.bincount(inds, minlength=self.num_classes**2)
        self.confusion_matrix += binc.view(self.num_classes, self.num_classes)

    def get_results(self):
        """从混淆矩阵计算所有指标。"""
        cm = self.confusion_matrix.float().cpu().numpy()
        eps = 1e-12

        # Pixel Accuracy
        pa = float(np.trace(cm)) / (cm.sum() + eps)

        # Per-class Accuracy & mPA
        denom_pa = cm.sum(axis=1)  # 每类 GT 像素
        class_acc = np.divide(
            np.diag(cm),
            denom_pa,
            out=np.full(self.num_classes, np.nan, dtype=float),
            where=denom_pa > 0,
        )
        mpa = np.nanmean(class_acc)

        # IoU & mIoU
        intersection = np.diag(cm)
        union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
        iou = np.divide(
            intersection,
            union,
            out=np.full(self.num_classes, np.nan, dtype=float),
            where=union > 0,
        )
        miou = np.nanmean(iou)

        # Dice & mean Dice
        denom_dice = cm.sum(axis=1) + cm.sum(axis=0)
        dice = np.divide(
            2 * intersection,
            denom_dice,
            out=np.full(self.num_classes, np.nan, dtype=float),
            where=denom_dice > 0,
        )
        mean_dice = np.nanmean(dice)

        # FWIoU：Frequency Weighted IoU
        total_gt = denom_pa.sum()
        if total_gt > 0:
            weights = denom_pa / total_gt
            fwiou = float(np.nansum(weights * iou))
        else:
            fwiou = float("nan")

        return {
            "Pixel Accuracy": pa,
            "Mean Pixel Accuracy": mpa,  # = MCA
            "Per-class Accuracy": class_acc,  # = CA
            "IoU": iou,
            "mIoU": miou,
            "Dice": dice,
            "Mean Dice": mean_dice,
            "FWIoU": fwiou,
            "MCA": mpa,
            "CA": class_acc,
        }

    def reset(self):
        self.confusion_matrix.zero_()


# ==============================================================================
# 统一获取模型的语义 logits（不再处理边界分支）
# ==============================================================================


def extract_facies_logits(outputs: Union[torch.Tensor, Dict[str, torch.Tensor]]) -> torch.Tensor:
    """
    从模型输出中取出主语义分割 logits，形状应为 (B, C, H, W)。

    在我的代码下：
      - Naive / Baseline(无先验)：直接返回 logits Tensor
      - 其它解码器 / 启用先验时：返回 dict，主 logits 存在 outputs["main"]
    """
    if isinstance(outputs, dict):
        if "main" not in outputs:
            raise KeyError(f"期望 dict 输出中包含键 'main'，实际 keys={list(outputs.keys())}")
        facies_logits = outputs["main"]
    else:
        facies_logits = outputs

    if not isinstance(facies_logits, torch.Tensor):
        raise TypeError(f"期望得到 torch.Tensor，实际类型为 {type(facies_logits)}")

    if facies_logits.ndim != 4:
        raise ValueError(
            f"主分割 logits 维度应为 4，形状 (B,C,H,W)，当前 ndim={facies_logits.ndim}, shape={tuple(facies_logits.shape)}"
        )

    return facies_logits


# ==============================================================================
# 通用评估流程：mIoU + Dice + BF1（语义口径）
# ==============================================================================


def run_evaluation(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    dataset_name: str,
    extra_metrics: dict | None = None,
):
    """
    在给定 dataloader 上评估模型，并打印与保存结果。

    当前版本只依赖“主语义分割 head”：
      - 区域指标：mIoU / Dice / Pixel Accuracy / MCA / FWIoU
      - BF1：由语义 argmax 导出边界，与细 GT 边界对比
    """
    metrics_calculator = SegmentationMetrics(num_classes=NUM_CLASSES)

    # BF1（语义口径）的累计计数
    bf1_sem_tp_p = 0
    bf1_sem_pred = 0
    bf1_sem_tp_r = 0
    bf1_sem_gt = 0

    pbar = tqdm(dataloader, desc=f"在 {dataset_name} 上计算指标")

    model.eval()
    with torch.no_grad():
        for batch in pbar:
            # 常见的三元组格式: (image, label, boundary_label)
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                images, facies_labels = batch[0], batch[1]
            else:
                images, facies_labels = batch

            images = images.to(device)
            facies_labels = facies_labels.to(device)

            outputs = model(images)

            facies_logits = extract_facies_logits(outputs)

            # 区域指标
            predictions = facies_logits.argmax(dim=1)
            metrics_calculator.update(predictions, facies_labels)

            # BF1（语义口径）
            s_tp_p, s_pred, s_tp_r, s_gt = bf1_counts_from_semantic_logits(
                facies_logits,
                facies_labels,
                tol_ratio=BOUNDARY_TOL_RATIO,
            )
            bf1_sem_tp_p += s_tp_p
            bf1_sem_pred += s_pred
            bf1_sem_tp_r += s_tp_r
            bf1_sem_gt += s_gt

    results = metrics_calculator.get_results()

    print("\n" + "=" * 60)
    print(f"量化评估结果: {dataset_name}")
    print("=" * 60)
    print(f"  全局像素准确率 (PA):   {results['Pixel Accuracy']:.4f}")
    print(f"  平均像素准确率 (mPA): {results['Mean Pixel Accuracy']:.4f}")
    print(f"  平均 Dice 系数:       {results['Mean Dice']:.4f}")
    print(f"  平均交并比 (mIoU):    {results['mIoU']:.4f}")
    print(f"  平均类别准确率 (MCA): {results['MCA']:.4f}")
    print(f"  频率加权交并比 (FWIoU): {results['FWIoU']:.4f}")
    print("-" * 60)
    print("  各类别详细指标:")
    print(f"  {'类别':<12} | {'IoU':<8} | {'Dice':<8} | {'Accuracy':<8}")
    print(f"  {'-' * 12} | {'-' * 8} | {'-' * 8} | {'-' * 8}")
    for i in range(NUM_CLASSES):
        name = facies_names[i]
        iou = results["IoU"][i]
        dice = results["Dice"][i]
        acc = results["Per-class Accuracy"][i]
        print(f"  {name:<12} | {iou:<8.4f} | {dice:<8.4f} | {acc:<8.4f}")
    print("=" * 60 + "\n")

    # BF1（语义口径）
    sem_P, sem_R, sem_F1 = compute_bf1_from_counts(
        bf1_sem_tp_p,
        bf1_sem_pred,
        bf1_sem_tp_r,
        bf1_sem_gt,
    )
    print(
        f"[BF1 | semantic→thin] {dataset_name}: "
        f"F1={sem_F1:.4f} (P={sem_P:.4f}, R={sem_R:.4f}), tol={BOUNDARY_TOL_RATIO}"
    )

    # 结果写入 CSV
    NEW_RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not NEW_RESULTS_CSV.exists()) or (NEW_RESULTS_CSV.stat().st_size == 0)

    with NEW_RESULTS_CSV.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                [
                    "timestamp",
                    "dataset",
                    "mIoU",
                    "MCA",
                    "FWIoU",
                    "BF1",
                    "PA",
                    "MPA",
                    "Mean_Dice",
                    "CA_per_class",
                    "IoU_per_class",
                ]
            )

        # 将逐类 CA / IoU 转为 5 位小数的 JSON 数组
        ca_list = results["CA"].tolist()
        ca_list_5 = [
            None if (v != v) else float(f"{float(v):.5f}") for v in ca_list
        ]  # NaN→None

        iou_list = results["IoU"].tolist()
        iou_list_5 = [
            None if (v != v) else float(f"{float(v):.5f}") for v in iou_list
        ]

        writer.writerow(
            [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                dataset_name,
                _kv("miou", results["mIoU"]),
                _kv("mca", results["MCA"]),
                _kv("fwiou", results["FWIoU"]),
                _kv("bf1", sem_F1),
                _kv("PA", results["Pixel Accuracy"]),
                _kv("MPA", results["Mean Pixel Accuracy"]),
                _kv("mean_dice", results["Mean Dice"]),
                f"CA_per_class={json.dumps(ca_list_5, ensure_ascii=False)}",
                f"IoU_per_class={json.dumps(iou_list_5, ensure_ascii=False)}",
            ]
        )

    print(f"已将结果追加写入: {NEW_RESULTS_CSV.resolve()}\n")

    return {
        "mIoU": float(results["mIoU"]),
        "BF1": float(sem_F1),
        "PA": float(results["Pixel Accuracy"]),
        "mPA": float(results["Mean Pixel Accuracy"]),
        "MeanDice": float(results["Mean Dice"]),
        "IoU_per_class": results["IoU"].tolist(),
    }


# ==============================================================================
# 脚本入口：加载模型 & 在 ID / OOD 测试集上运行评估
# ==============================================================================


def _legacy_main():
    print("=" * 60)
    print("开始在 '分布内' 和 '分布外' 测试集上进行模型量化评估...")
    print(f"加载模型权重自: {CHECKPOINT_PATH}")
    print("=" * 60)

    # 1. 构建模型并加载权重
    print("\n正在构建模型并加载预训练权重...")
    if DECODER_MODE == "baseline_fpn":
        print("[MODEL] 使用朴素 FPN 解码器 (SETR-MLA 风格变体).")
        model = build_baseline_model(
            NUM_CLASSES,
            DINOV3_MODEL_NAME,
            DINOV3_PRETRAIN_WEIGHTS,
        )
    elif DECODER_MODE == "SDP":
        print("[MODEL] 使用语义深度金字塔 SDP 解码器.")
        model = build_FPN_model(
            NUM_CLASSES,
            DINOV3_MODEL_NAME,
            DINOV3_PRETRAIN_WEIGHTS,
            p16_only=USE_P16_ONLY_MAIN,
        )
    elif DECODER_MODE == "naive":
        print("[MODEL] 使用 Naive Head：DINOv3 + 1×1 Conv.")
        model = build_naive_model(
            NUM_CLASSES,
            DINOV3_MODEL_NAME,
            DINOV3_PRETRAIN_WEIGHTS,
        ).to(DEVICE)
    elif DECODER_MODE == "aspp":
        print("[MODEL] 使用 ASPP 头（H/16 多空洞率 + 图像级池化）.")
        model = build_aspp_model(
            NUM_CLASSES,
            DINOV3_MODEL_NAME,
            DINOV3_PRETRAIN_WEIGHTS,
            out_ch=256,
            aspp_rates=(1, 6, 12, 18),
        ).to(DEVICE)
    elif DECODER_MODE == "mla":
        print("[MODEL] 使用经典 SETR-MLA 解码器 (4 层 ViT 特征 1/16→1/4 concat).")
        model = build_mla_model(
            NUM_CLASSES,
            DINOV3_MODEL_NAME,
            DINOV3_PRETRAIN_WEIGHTS,
            mid_channels=256,

        ).to(DEVICE)
    elif DECODER_MODE == "segformer":
        print("[MODEL] 使用 SegFormer-style MLP 解码头 (4 层 ViT 特征拼接).")
        model = build_segformer_model(
            NUM_CLASSES,
            DINOV3_MODEL_NAME,
            DINOV3_PRETRAIN_WEIGHTS,
            embed_dim=256,

        ).to(DEVICE)
    elif DECODER_MODE == "sum_p8":
        print("[MODEL] 消融实验：四层投影 -> 上采样至1/8 -> sum -> head")
        model = build_flat_sum_p8_model(NUM_CLASSES, DINOV3_MODEL_NAME, DINOV3_PRETRAIN_WEIGHTS, out_ch=256).to(DEVICE)
    else:
        raise ValueError(
            f"未知的 DECODER_MODE = {DECODER_MODE}，请使用 "
            f"'naive' / 'baseline_fpn' / 'SDP' / 'aspp' / 'segformer' / 'mla'"
        )

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    missing = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    print("[load] missing:", missing.missing_keys, " unexpected:", missing.unexpected_keys)
    model.to(DEVICE)
    print("模型加载成功！")

    # 2. 准备数据集
    print("\n正在准备数据集...")
    train_loader, val_loader, id_test_loader, ood_test_loader, _ = prepare_gold_standard_dataloaders(
        image_npz_path=IMAGE_NPZ_PATH,
        label_npz_path=LABEL_NPZ_PATH,
        image_key=IMAGE_KEY,
        label_key=LABEL_KEY,
        orientations_to_include=ORIENTATIONS_TO_INCLUDE,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        block_size=50,  # 与训练时保持一致
        num_classes_for_dataset=NUM_CLASSES,
        split_npz_path=SPLIT_NPZ_PATH,
        is_1_indexed_label=True,
        seed=SEED,
    )
    print(f"\n分布内 (ID) 测试集已就绪，包含 {len(id_test_loader.dataset)} 个样本。")
    print(f"分布外 (OOD) 测试集已就绪，包含 {len(ood_test_loader.dataset)} 个样本。")

    # 3. 在 ID / OOD 上运行评估
    run_evaluation(
        model,
        id_test_loader,
        DEVICE,
        "ID Test",
        extra_metrics=None,
    )

    run_evaluation(
        model,
        ood_test_loader,
        DEVICE,
        "OOD Test",
        extra_metrics=None,
    )

    print("所有评估任务完成！")


def cli_main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Evaluate on Parihaka (ID/OOD) using your existing loaders.")
    parser.add_argument("--ckpt", type=str, required=True, help="Checkpoint path (.pth)")
    parser.add_argument("--pretrained", type=str, default="", help="DINOv3 pretrained weights path")
    parser.add_argument("--decoder", type=str, default="SDP",
                        choices=["naive","baseline_fpn","SDP","aspp","segformer","mla","sum_p8"],
                        help="Decoder mode")
    parser.add_argument("--save_csv", type=str, default="outputs/metrics_eval_v2.csv", help="CSV to append metrics")
    args = parser.parse_args()

    global CHECKPOINT_PATH, DINOV3_PRETRAIN_WEIGHTS, DECODER_MODE, NEW_RESULTS_CSV
    CHECKPOINT_PATH = args.ckpt
    DINOV3_PRETRAIN_WEIGHTS = args.pretrained
    DECODER_MODE = args.decoder
    NEW_RESULTS_CSV = Path(args.save_csv)

    if not CHECKPOINT_PATH:
        raise ValueError("You must provide --ckpt")
    _legacy_main()

if __name__ == "__main__":
    cli_main()
