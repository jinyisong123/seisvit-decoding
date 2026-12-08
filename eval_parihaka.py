import json
from pathlib import Path
from datetime import datetime
from typing import Union, Dict
import csv
import cv2
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from paper_results import paper_row, write_rows
from metrics_cmd import ComponentDice
from checkpoint_io import check_sdp_config, load_evaluation_state, place_sdp, set_sdp_precision
from preprocessing import AmplitudeTransform, PARIHAKA_RANGE
from dataset_parihaka import PredefinedSliceDataset
from Function import (
    build_FPN_model,
    build_baseline_model,
    build_naive_model,
    build_aspp_model,
    build_segformer_model,
    build_mla_model, build_flat_sum_p8_model,
)

# ==============================================================================
# 评估配置
# ==============================================================================
ROOT = Path(__file__).resolve().parent
## Dinov3的预训练模型权重
DINOV3_PRETRAIN_WEIGHTS = ROOT / "weight" / "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
IMAGE_NPZ_PATH = ROOT / "data" / "parihaka" / "parihaka_data_train.npz"
LABEL_NPZ_PATH = ROOT / "data" / "parihaka" / "parihaka_labels_train.npz"
## 我们固定的测试集划分
SPLIT_NPZ_PATH = ROOT / "splits" / "parihaka" / "splits_current_run.npz"
IMAGE_KEY = "data"
LABEL_KEY = "labels"
# 解码器模式：'naive' / 'baseline_fpn' / 'SDP' / 'aspp' / 'segformer' / 'mla'/ 'sum_p8'
DECODER_MODE = "SDP"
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
    *,
    csv_path: Path = NEW_RESULTS_CSV,
    cmd_csv: Path | None = None,
    paper_rows=None,
):
    """
    在给定 dataloader 上评估模型，并打印与保存结果。

    当前版本只依赖“主语义分割 head”：
      - 区域指标：mIoU / Dice / Pixel Accuracy / MCA / FWIoU
      - BF1：由语义 argmax 导出边界，与细 GT 边界对比
    """
    cmd = ComponentDice("parihaka") if cmd_csv is not None or paper_rows is not None else None
    metrics_calculator = SegmentationMetrics(num_classes=NUM_CLASSES, device=torch.device("cpu"))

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

            outputs = model(images)

            facies_logits = extract_facies_logits(outputs)

            # 区域指标
            predictions = facies_logits.argmax(dim=1)
            metrics_calculator.update(predictions, facies_labels)
            if cmd is not None:
                for gt, pred in zip(facies_labels.cpu().numpy(), predictions.cpu().numpy()):
                    cmd.update(gt, pred)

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

    if cmd_csv is not None:
        cmd.write_csv(cmd_csv, dataset_name)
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

    if paper_rows is not None:
        paper_rows.append(paper_row("parihaka", dataset_name.removesuffix(" Test"), results["mIoU"],
                                    results["FWIoU"], sem_F1, results["MCA"], results["IoU"], cmd))

    # 结果写入 CSV
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = (not csv_path.exists()) or (csv_path.stat().st_size == 0)

    with csv_path.open("a", newline="") as f:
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

    print(f"已将结果追加写入: {csv_path.resolve()}\n")

    return {
        "mIoU": float(results["mIoU"]),
        "BF1": float(sem_F1),
        "FWIoU": float(results["FWIoU"]),
        "MCA": float(results["MCA"]),
        "PA": float(results["Pixel Accuracy"]),
        "mPA": float(results["Mean Pixel Accuracy"]),
        "MeanDice": float(results["Mean Dice"]),
        "IoU_per_class": results["IoU"].tolist(),
    }


# ==============================================================================
# 脚本入口：加载模型 & 在 ID / OOD 测试集上运行评估
# ==============================================================================


_normalize_parihaka = AmplitudeTransform(*PARIHAKA_RANGE)


def test_loaders(image_path, label_path, split_path, batch_size, num_workers):
    with np.load(image_path) as f:
        images = f[IMAGE_KEY]
    with np.load(label_path) as f:
        labels = f[LABEL_KEY]
    if images.shape != labels.shape:
        raise ValueError(f"Parihaka image and label shapes differ: {images.shape} vs {labels.shape}")
    with np.load(split_path, allow_pickle=True) as f:
        maps = {key: list(f[key]) for key in ("id_test", "ood_test")}
    for split, name in (("id_test", "ID Test"), ("ood_test", "OOD Test")):
        dataset = PredefinedSliceDataset(images, labels, maps[split],
                                         torch_transform=_normalize_parihaka, is_1_indexed_label=True)
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False,
                            pin_memory=DEVICE.type == "cuda")
        yield name, loader


def load_parihaka_weights(model, checkpoint_path, decoder):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if decoder == "SDP":
        check_sdp_config(checkpoint, checkpoint_path, "parihaka",
                         fuse_at=model.decoder.fuse_at, p16_only=model.decoder.p16_only)
    return load_evaluation_state(model, checkpoint, decoder, parihaka=True)


def evaluate_checkpoint(args):
    print("=" * 60)
    print("开始在 '分布内' 和 '分布外' 测试集上进行模型量化评估...")
    print(f"加载模型权重自: {args.ckpt}")
    print("=" * 60)

    # 1. 构建模型并加载权重
    print("\n正在构建模型并加载预训练权重...")
    if args.decoder == "baseline_fpn":
        print("[MODEL] 使用朴素 FPN 解码器 (SETR-MLA 风格变体).")
        model = build_baseline_model(
            NUM_CLASSES,
            DINOV3_MODEL_NAME,
            args.pretrained,
        )
    elif args.decoder == "SDP":
        print("[MODEL] 使用语义深度金字塔 SDP 解码器.")
        model = build_FPN_model(
            NUM_CLASSES,
            DINOV3_MODEL_NAME,
            args.pretrained,
            p16_only=args.p16_only, fuse_at=args.sdp_fuse_at,
        )
    elif args.decoder == "naive":
        print("[MODEL] 使用 Naive Head：DINOv3 + 1×1 Conv.")
        model = build_naive_model(
            NUM_CLASSES,
            DINOV3_MODEL_NAME,
            args.pretrained,
        )
    elif args.decoder == "aspp":
        print("[MODEL] 使用 ASPP 头（H/16 多空洞率 + 图像级池化）.")
        model = build_aspp_model(
            NUM_CLASSES,
            DINOV3_MODEL_NAME,
            args.pretrained,
            out_ch=256,
            aspp_rates=(1, 6, 12, 18),
        )
    elif args.decoder == "mla":
        print("[MODEL] 使用经典 SETR-MLA 解码器 (4 层 ViT 特征 1/16→1/4 concat).")
        model = build_mla_model(
            NUM_CLASSES,
            DINOV3_MODEL_NAME,
            args.pretrained,
            mid_channels=256,

        )
    elif args.decoder == "segformer":
        print("[MODEL] 使用 SegFormer-style MLP 解码头 (4 层 ViT 特征拼接).")
        model = build_segformer_model(
            NUM_CLASSES,
            DINOV3_MODEL_NAME,
            args.pretrained,
            embed_dim=256,

        )
    elif args.decoder == "sum_p8":
        print("[MODEL] 消融实验：四层投影 -> 上采样至1/8 -> sum -> head")
        model = build_flat_sum_p8_model(NUM_CLASSES, DINOV3_MODEL_NAME, args.pretrained, out_ch=256)
    else:
        raise ValueError(f"Unknown decoder: {args.decoder}")

    load_parihaka_weights(model, args.ckpt, args.decoder)
    if args.decoder == "SDP":
        place_sdp(model, DEVICE, args.cpu_decoder)
    else:
        model.to(DEVICE)

    paper_rows = [] if args.paper_csv else None
    for name, loader in test_loaders(args.image_npz, args.label_npz, args.split_npz, args.batch_size, args.num_workers):
        print(f"{name}: {len(loader.dataset)} slices")
        run_evaluation(model, loader, DEVICE, name, csv_path=args.save_csv, cmd_csv=args.cmd_csv, paper_rows=paper_rows)
    if paper_rows is not None:
        write_rows(args.paper_csv, [dict(row, checkpoint=args.ckpt.name) for row in paper_rows])


def cli_main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on the Parihaka ID and OOD test splits.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Trained checkpoint (.pth)")
    parser.add_argument("--pretrained", type=Path, default=DINOV3_PRETRAIN_WEIGHTS, help="DINOv3 pretrained weights")
    parser.add_argument("--decoder", default=DECODER_MODE,
                        choices=["naive", "baseline_fpn", "SDP", "aspp", "segformer", "mla", "sum_p8"])
    parser.add_argument("--image_npz", type=Path, default=IMAGE_NPZ_PATH, help="Volume with the 'data' array")
    parser.add_argument("--label_npz", type=Path, default=LABEL_NPZ_PATH, help="Volume with the 'labels' array")
    parser.add_argument("--split_npz", type=Path, default=SPLIT_NPZ_PATH, help="Fixed split file")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--cpu_decoder", action="store_true", help="Run only the SDP encoder on GPU to save VRAM")
    parser.add_argument("--sdp_fuse_at", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--p16_only", action="store_true")
    parser.add_argument("--save_csv", type=Path, default=NEW_RESULTS_CSV, help="CSV to append metrics to")
    parser.add_argument("--cmd_csv", type=Path, help="Also write component-level paper metrics")
    parser.add_argument("--paper_csv", type=Path, help="Write full-precision paper metrics including CMD")
    args = parser.parse_args()
    for option in ("ckpt", "pretrained", "image_npz", "label_npz", "split_npz"):
        path = getattr(args, option)
        if not path.is_file():
            parser.error(f"--{option} file not found: {path}")
    if args.cpu_decoder and args.decoder != "SDP":
        parser.error("--cpu_decoder is supported for SDP")
    if (args.p16_only or args.sdp_fuse_at != 8) and args.decoder != "SDP":
        parser.error("Fusion options apply to SDP only")
    if args.decoder == "SDP":
        set_sdp_precision("parihaka")
    evaluate_checkpoint(args)


if __name__ == "__main__":
    cli_main()
