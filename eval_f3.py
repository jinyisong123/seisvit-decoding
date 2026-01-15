import torch
import numpy as np
from pathlib import Path
from torch import nn
from tqdm import tqdm
import cv2
from dataset_f3 import build_f3_test_loader
from Function import (
    build_FPN_model, build_baseline_model, build_naive_model, build_aspp_model,
    compute_bf1_from_counts, build_segformer_model, build_mla_model, build_flat_sum_p8_model,
)
import csv
import json
from datetime import datetime
from model_bridgenet import FlexibleBridgeNet2D

# 设备与基础配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 6
IGNORE_INDEX = 255  # 与 F3 dataloader 中 padding 约定一致
# F3 评估结果的 CSV 输出路径
F3_RESULTS_CSV = Path(__file__).with_name("metrics_eval_f3.csv")
# ==============================================================
# 1. 基础分割指标：从混淆矩阵计算 mIoU / PA / mPA / mean Dice
# ==============================================================

def _confusion_from_pred_gt(
    pred: np.ndarray,
    gt: np.ndarray,
    num_classes: int,
    ignore_index: int = IGNORE_INDEX,
):
    """
    单张图的混淆矩阵（忽略 255）。
    pred, gt: H×W
    """
    valid = (gt != ignore_index) & (gt >= 0) & (gt < num_classes)
    g = gt[valid].ravel()
    p = pred[valid].ravel()
    hist = np.bincount(num_classes * g + p, minlength=num_classes ** 2)
    return hist.reshape(num_classes, num_classes)


def _metrics_from_hist(hist: np.ndarray):
    """
    从整体混淆矩阵计算：
    - Pixel Accuracy
    - Mean Pixel Accuracy (MCA)
    - Per-class Accuracy (CA)
    - IoU / mIoU
    - Dice / Mean Dice
    - FWIoU
    """
    tp = np.diag(hist)
    denom_pa = hist.sum(1)          # 每类 GT 像素数 t_c
    pred_pos = hist.sum(0)          # 每类预测为该类的像素数
    union = denom_pa + pred_pos - tp

    # IoU & mIoU
    iou = np.divide(
        tp, union,
        out=np.full_like(tp, np.nan, dtype=float),
        where=union > 0
    )
    miou = np.nanmean(iou)

    # Pixel Accuracy
    pa = tp.sum() / (hist.sum() + 1e-8)

    # Per-class Accuracy & Mean Pixel Accuracy
    class_acc = np.divide(
        tp, denom_pa,
        out=np.full_like(tp, np.nan, dtype=float),
        where=denom_pa > 0
    )
    mpa = np.nanmean(class_acc)

    # Dice & Mean Dice
    denom_dice = denom_pa + pred_pos
    dice = np.divide(
        2 * tp, denom_dice,
        out=np.full_like(tp, np.nan, dtype=float),
        where=denom_dice > 0
    )
    mean_dice = np.nanmean(dice)

    # === FWIoU：Frequency Weighted IoU ===
    # 类频 t_c：每类 GT 像素数；权重 w_c = t_c / sum(t_c)
    total_gt = denom_pa.sum()
    if total_gt > 0:
        weights = denom_pa / total_gt
        # 没有 GT 的类别 IoU 是 NaN，用 0 计入（权重为 0 也不会影响）
        fwiou = float(np.nansum(weights * iou))
    else:
        fwiou = float("nan")

    return {
        "Pixel Accuracy": pa,
        "Mean Pixel Accuracy": mpa,     # = MCA
        "Per-class Accuracy": class_acc,  # = CA（逐类）
        "IoU": iou,
        "mIoU": miou,
        "Dice": dice,
        "Mean Dice": mean_dice,
        # 新增：
        "FWIoU": fwiou,
        "MCA": mpa,                    # 别名：MCA
        "CA": class_acc,               # 别名：CA
    }
def _fmt5(x):
    """将标量格式化为保留 5 位小数的字符串；None/NaN 返回空串"""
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


def write_results_to_csv(
    dataset_name: str,
    results: dict,
    bf1_sem: float,
    csv_path: Path = F3_RESULTS_CSV,
):
    """
    将评估结果追加写入 CSV，表头风格和 Parihaka 版保持一致：
    timestamp, dataset, mIoU, MCA, FWIoU, BF1_sem, BF1_bd, PA, MPA, Mean_Dice, CA_per_class, IoU_per_class
    这里 F3 没有 BD 分支，BF1_bd 留空即可。
    """
    write_header = (not csv_path.exists()) or (csv_path.stat().st_size == 0)

    with csv_path.open("a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "timestamp", "dataset",
                "mIoU", "MCA", "FWIoU",
                "BF1_sem", "BF1_bd",
                "PA", "MPA", "Mean_Dice",
                "CA_per_class",
                "IoU_per_class",
            ])

        # 将逐类 CA（numpy 向量）转为 5 位小数的 JSON 数组
        ca_list = results["CA"].tolist()
        ca_list_5 = [
            None if (v != v) else float(f"{float(v):.5f}")
            for v in ca_list
        ]  # NaN→None

        # 将逐类 IoU（numpy 向量）转为 5 位小数的 JSON 数组
        iou_list = results["IoU"].tolist()
        iou_list_5 = [
            None if (v != v) else float(f"{float(v):.5f}")
            for v in iou_list
        ]

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            dataset_name,
            _kv("miou", results["mIoU"]),
            _kv("mca", results["MCA"]),
            _kv("fwiou", results["FWIoU"]),
            _kv("bf1_sem", bf1_sem),
            _kv("bf1_bd", None),  # F3 暂无 BD 分支
            _kv("PA", results["Pixel Accuracy"]),
            _kv("MPA", results["Mean Pixel Accuracy"]),
            _kv("mean_dice", results["Mean Dice"]),
            f"CA_per_class={json.dumps(ca_list_5, ensure_ascii=False)}",
            f"IoU_per_class={json.dumps(iou_list_5, ensure_ascii=False)}",
        ])

    print(f"已将 {dataset_name} 的结果追加写入: {csv_path.resolve()}\n")



# ==============================================================
# 2. 语义 BF1（thin boundary，忽略 padding=255）
#    基本逻辑与 F3 训练脚本中的 _bf1_counts_from_semantic_logits_ignore 一致
# ==============================================================

def _labels_to_boundary(
    lbl: np.ndarray,
    connectivity: int = 8,
    ignore_index: int | None = None,
):
    """
    简单的“语义边界”提取：
    只要 8 邻域存在类别变化，就认为该像素在边界上。
    """
    h, w = lbl.shape
    if ignore_index is not None:
        tmp = lbl.copy()
        tmp[lbl == ignore_index] = -9999
        lbl = tmp

    k = 1 if connectivity == 8 else 0
    boundary = np.zeros_like(lbl, dtype=np.uint8)
    for dy in (-k, 0, k):
        for dx in (-k, 0, k):
            if dy == 0 and dx == 0:
                continue
            y0 = max(0, -dy); y1 = min(h, h - dy)
            x0 = max(0, -dx); x1 = min(w, w - dx)
            diff = (lbl[y0:y1, x0:x1] != lbl[y0+dy:y1+dy, x0+dx:x1+dx]).astype(np.uint8)
            boundary[y0:y1, x0:x1] |= diff
    return boundary


def bf1_counts_from_semantic_logits_ignore(
    facies_logits: torch.Tensor,
    gt_labels: torch.Tensor,
    tol_ratio: float = 0.003,
    ignore_index: int = IGNORE_INDEX,
):
    """
    计算“语义边界”的 TP / PredPos / TP_rec / GTPos 统计量，
    方便后面用 compute_bf1_from_counts 统一算 BF1。
    - 忽略标签为 ignore_index 的 padding 区域；
    - 对 valid 区域做一次腐蚀，避免切片边缘的伪边界；
    - tol_ratio 控制边界匹配的容差半径（和 Pariahka 一致设为 0.003）。
    """
    probs = torch.softmax(facies_logits, dim=1)
    pred = probs.argmax(1).detach().cpu().numpy()
    gtl = gt_labels.detach().cpu().numpy()
    B, H, W = pred.shape

    # 根据对角线长度给一个大约 3px 左右的容差
    r = max(1, int(round(tol_ratio * (H**2 + W**2) ** 0.5)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    tp_p = pred_pos = tp_r = gt_pos = 0
    for i in range(B):
        # 有效区域（非 padding）
        valid = (gtl[i] != ignore_index).astype(np.uint8)
        valid_shrink = cv2.erode(valid, ker, iterations=1).astype(bool)

        # thin boundary（预测、GT）
        b_pred = _labels_to_boundary(pred[i], connectivity=8, ignore_index=None).astype(bool) & valid_shrink
        b_gt = _labels_to_boundary(gtl[i], connectivity=8, ignore_index=ignore_index).astype(bool) & valid_shrink

        # 带容差的匹配：对方 dilate 一圈
        b_pred_d = cv2.dilate(b_pred.astype(np.uint8), ker, 1).astype(bool)
        b_gt_d = cv2.dilate(b_gt.astype(np.uint8), ker, 1).astype(bool)

        tp_p += int((b_pred & b_gt_d).sum())
        pred_pos += int(b_pred.sum())
        tp_r += int((b_gt & b_pred_d).sum())
        gt_pos += int(b_gt.sum())

    return tp_p, pred_pos, tp_r, gt_pos


# ==============================================================
# 3. 打印工具
# ==============================================================

def _fmt5(x):
    """标量 → 保留 5 位小数的字符串；None/NaN → 空串"""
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


def _print_metrics(dataset_name: str, res: dict, bf1: float):
    iou = res["IoU"]
    ca = res["CA"]
    print(
        f"\n[{dataset_name}] "
        f"mIoU={_fmt5(res['mIoU'])}, "
        f"FWIoU={_fmt5(res['FWIoU'])}, "
        f"PA={_fmt5(res['Pixel Accuracy'])}, "
        f"MPA={_fmt5(res['Mean Pixel Accuracy'])}, "
        f"mean_dice={_fmt5(res['Mean Dice'])}, "
        f"BF1_sem={_fmt5(bf1)}"
    )
    print(f"  IoU_per_class={np.round(iou, 5).tolist()}")
    print(f"  CA_per_class={np.round(ca, 5).tolist()}")



# ==============================================================
# 4. 主评估函数：对一个 dataloader 跑完整指标
# ==============================================================
def build_bridgenet_f3(num_classes: int) -> torch.nn.Module:
    """
    在 F3 上评估用的 BridgeNet 结构，和你训练 F3-Bridgenet 时保持一致：
    - 单通道输入 (in_channels=1)，后面评估时会把 3 通道切回 1 通道
    """
    model = FlexibleBridgeNet2D(
        in_channels=1,          # ★ 单通道灰度
        num_classes=num_classes,
        up_down_times=4,
        kernels_all=[4, 8, 16, 32, 64, 128],
        kernel_size=3,
        pool_size_all=2,
        use_BN=True,
        drop_rate=0.0,
        conv2act_repeat=2,
        dilation_rate=1,
        res_case=3,
        res_number=1,
        act_hide=1,
        act_last=None,
        final_minus=False,
    )
    return model

def evaluate_on_loader(
    model: torch.nn.Module,
    dataloader,
    dataset_name: str,
    device: torch.device = DEVICE,
    csv_path: Path | None = F3_RESULTS_CSV,
):
    model.eval()
    hist_total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    bf1_tp_prec_sum = 0
    bf1_pred_pos_sum = 0
    bf1_tp_rec_sum = 0
    bf1_gt_pos_sum = 0

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f"Eval {dataset_name}"):
            images = images.to(device)
            labels = labels.to(device)

            out = model(images)
            # 与现有代码保持一致：模型输出 dict 时使用 out["main"]
            facies_logits = out["main"] if isinstance(out, dict) else out

            # 混淆矩阵
            preds = torch.argmax(facies_logits, dim=1).cpu().numpy()
            gts = labels.cpu().numpy()
            for n in range(preds.shape[0]):
                hist_total += _confusion_from_pred_gt(
                    preds[n], gts[n], NUM_CLASSES, ignore_index=IGNORE_INDEX
                )

            # 语义边界 BF1 统计
            tp_p, pred_pos, tp_r, gt_pos = bf1_counts_from_semantic_logits_ignore(
                facies_logits, labels, tol_ratio=0.003, ignore_index=IGNORE_INDEX
            )
            bf1_tp_prec_sum += tp_p
            bf1_pred_pos_sum += pred_pos
            bf1_tp_rec_sum += tp_r
            bf1_gt_pos_sum += gt_pos

    res = _metrics_from_hist(hist_total)
    prec_b, rec_b, bf1 = compute_bf1_from_counts(
        bf1_tp_prec_sum, bf1_pred_pos_sum, bf1_tp_rec_sum, bf1_gt_pos_sum
    )
    _print_metrics(dataset_name, res, bf1)
    # 写入 CSV
    if csv_path is not None:
        write_results_to_csv(dataset_name, res, bf1, csv_path=csv_path)

    return res, (prec_b, rec_b, bf1)
def evaluate_on_two_loaders_combined(
    model: torch.nn.Module,
    dataloader1,
    dataloader2,
    dataset_name: str,
    device: torch.device = DEVICE,
    csv_path: Path | None = F3_RESULTS_CSV,
):
    """
    在两个 dataloader (Test1 + Test2) 上联合计算一个混淆矩阵和一组 BF1 统计，
    用于得到 Alaudah / U-Segformer-Hyper 那种 "Test1+Test2" 综合指标。
    """
    model.eval()
    hist_total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    bf1_tp_prec_sum = 0
    bf1_pred_pos_sum = 0
    bf1_tp_rec_sum = 0
    bf1_gt_pos_sum = 0

    with torch.no_grad():
        # 先跑 Test1
        for images, labels in tqdm(dataloader1, desc=f"Eval {dataset_name} (part 1/2)"):
            images = images.to(device)
            labels = labels.to(device)

            out = model(images)
            facies_logits = out["main"] if isinstance(out, dict) else out

            preds = torch.argmax(facies_logits, dim=1).cpu().numpy()
            gts = labels.cpu().numpy()
            for n in range(preds.shape[0]):
                hist_total += _confusion_from_pred_gt(
                    preds[n], gts[n], NUM_CLASSES, ignore_index=IGNORE_INDEX
                )

            tp_p, pred_pos, tp_r, gt_pos = bf1_counts_from_semantic_logits_ignore(
                facies_logits, labels, tol_ratio=0.003, ignore_index=IGNORE_INDEX
            )
            bf1_tp_prec_sum += tp_p
            bf1_pred_pos_sum += pred_pos
            bf1_tp_rec_sum += tp_r
            bf1_gt_pos_sum += gt_pos

        # 再跑 Test2
        for images, labels in tqdm(dataloader2, desc=f"Eval {dataset_name} (part 2/2)"):
            images = images.to(device)
            labels = labels.to(device)

            out = model(images)
            facies_logits = out["main"] if isinstance(out, dict) else out

            preds = torch.argmax(facies_logits, dim=1).cpu().numpy()
            gts = labels.cpu().numpy()
            for n in range(preds.shape[0]):
                hist_total += _confusion_from_pred_gt(
                    preds[n], gts[n], NUM_CLASSES, ignore_index=IGNORE_INDEX
                )

            tp_p, pred_pos, tp_r, gt_pos = bf1_counts_from_semantic_logits_ignore(
                facies_logits, labels, tol_ratio=0.003, ignore_index=IGNORE_INDEX
            )
            bf1_tp_prec_sum += tp_p
            bf1_pred_pos_sum += pred_pos
            bf1_tp_rec_sum += tp_r
            bf1_gt_pos_sum += gt_pos

    # 统一从“Test1+Test2”的总混淆矩阵里算指标
    res = _metrics_from_hist(hist_total)
    prec_b, rec_b, bf1 = compute_bf1_from_counts(
        bf1_tp_prec_sum, bf1_pred_pos_sum, bf1_tp_rec_sum, bf1_gt_pos_sum
    )

    _print_metrics(dataset_name, res, bf1)

    if csv_path is not None:
        write_results_to_csv(dataset_name, res, bf1, csv_path=csv_path)

    return res, (prec_b, rec_b, bf1)
def evaluate_on_loader_bridgenet(
    model: torch.nn.Module,
    dataloader,
    dataset_name: str,
    device: torch.device = DEVICE,
    csv_path: Path | None = F3_RESULTS_CSV,
):
    """
    给 BridgeNet 用的评估函数：
    - DataLoader 仍然输出 3 通道张量 (B,3,H,W)
    - 这里在前向前自动裁成 (B,1,H,W)，和训练 F3-Bridgenet 时保持一致
    - 其它指标计算逻辑完全沿用现有实现
    """
    model.eval()
    hist_total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    bf1_tp_prec_sum = 0
    bf1_pred_pos_sum = 0
    bf1_tp_rec_sum = 0
    bf1_gt_pos_sum = 0

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f"Eval {dataset_name} [BridgeNet]"):
            images = images.to(device)
            labels = labels.to(device)

            # ★ 核心：3 通道 → 1 通道
            if images.shape[1] > 1:
                images = images[:, :1, :, :]

            out = model(images)
            facies_logits = out["main"] if isinstance(out, dict) else out

            # 1) 混淆矩阵
            preds = torch.argmax(facies_logits, dim=1).cpu().numpy()
            gts = labels.cpu().numpy()
            for n in range(preds.shape[0]):
                hist_total += _confusion_from_pred_gt(
                    preds[n], gts[n], NUM_CLASSES, ignore_index=IGNORE_INDEX
                )

            # 2) 语义边界 BF1 统计（和原版完全一致）
            tp_p, pred_pos, tp_r, gt_pos = bf1_counts_from_semantic_logits_ignore(
                facies_logits, labels, tol_ratio=0.003, ignore_index=IGNORE_INDEX
            )
            bf1_tp_prec_sum += tp_p
            bf1_pred_pos_sum += pred_pos
            bf1_tp_rec_sum += tp_r
            bf1_gt_pos_sum += gt_pos

    res = _metrics_from_hist(hist_total)
    prec_b, rec_b, bf1 = compute_bf1_from_counts(
        bf1_tp_prec_sum, bf1_pred_pos_sum, bf1_tp_rec_sum, bf1_gt_pos_sum
    )
    _print_metrics(dataset_name, res, bf1)
    if csv_path is not None:
        write_results_to_csv(dataset_name, res, bf1, csv_path=csv_path)

    return res, (prec_b, rec_b, bf1)

# ==============================================================
# 5. 根据 decoder_mode 构建模型 + 加载权重
# ==============================================================

class BridgeNetEvalWrapper(nn.Module):
    """
    评估 BridgeNet 时用的小封装：
    - DataLoader 仍然输出 (B, 3, H, W)
    - 这里在 forward 里自动裁成 (B, 1, H, W) 再送进 BridgeNet
    - 其它解码器（naive/baseline/SDP/aspp）不受影响
    """
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict:
        # x: (B, C, H, W)
        if x.ndim == 4 and x.shape[1] > 1:
            x = x[:, :1, :, :]   # 只取第一个通道 → 单通道灰度
        return self.net(x)
def build_model_for_eval(
    decoder_mode: str,
    num_classes: int,
    model_name: str,
    weights_path: str | Path,
    checkpoint_path: str | Path,
    p16_only: bool = False,
):
    """
    和你训练脚本里构建模型的逻辑保持一致：
    - decoder_mode: "naive" / "baseline_fpn" / "SDP" / "aspp" / "bridgenet"
    """
    if decoder_mode == "naive":
        model = build_naive_model(num_classes, model_name, weights_path)
    elif decoder_mode == "baseline_fpn":
        model = build_baseline_model(num_classes, model_name, weights_path)
    elif decoder_mode == "SDP":
        model = build_FPN_model(
            num_classes, model_name, weights_path,
            p16_only=p16_only,
        )
    elif decoder_mode == "aspp":
        model = build_aspp_model(
            num_classes, model_name, weights_path,
            out_ch=256, aspp_rates=(1, 6, 12, 18),
        )
    elif decoder_mode == "mla":
        print("[MODEL] 使用经典 SETR-MLA 解码器 (4 层 ViT 特征 1/16→1/4 concat).")
        model = build_mla_model(
            NUM_CLASSES,
            model_name,
            weights_path,
            mid_channels=256,  # 相当于论文里的 hidden channels
        ).to(DEVICE)
    elif decoder_mode == "segformer":
        print("[MODEL] 使用 SegFormer-style MLP 解码头 (4 层 ViT 特征拼接).")
        model = build_segformer_model(num_classes, model_name, weights_path,embed_dim=256,
        ).to(DEVICE)
    elif decoder_mode == "bridgenet":
        # ★ 新增：BridgeNet 不用 Dinov3 权重，直接构建 CNN
        model = build_bridgenet_f3(num_classes)
    elif decoder_mode == "sum_p8":
        print("[MODEL] 消融实验：四层投影 -> 上采样至1/8 -> sum -> head")
        model = build_flat_sum_p8_model(NUM_CLASSES, model_name, weights_path, out_ch=256).to(DEVICE)
    else:
        raise ValueError(f"Unknown decoder_mode={decoder_mode}")

    # 下面这段加载 ckpt 的逻辑对 BridgeNet 同样适用
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt.get("model_state_dict", ckpt)
    missing = model.load_state_dict(state_dict, strict=False)
    print("[load] missing:", missing.missing_keys, " unexpected:", missing.unexpected_keys)

    model.to(DEVICE)
    return model



# ==============================================================
# 6. main：构建 F3 Test1 / Test2 的 dataloader + 评估
# ==============================================================

def cli_main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Evaluate on F3 test_once (test1/test2).")
    parser.add_argument("--ckpt", type=str, required=True, help="Checkpoint path (.pth)")
    parser.add_argument("--pretrained", type=str, required=False, default="", help="DINOv3 pretrained weights (not used for bridgenet)")
    parser.add_argument("--decoder", type=str, default="SDP",
                        choices=["naive","baseline_fpn","SDP","aspp","segformer","mla","sum_p8","bridgenet"],
                        help="Decoder mode")
    parser.add_argument("--model_name", type=str, default="dinov3_vitl16")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--num_classes", type=int, default=6)
    parser.add_argument("--test1_seismic", type=str, required=True)
    parser.add_argument("--test1_label", type=str, required=True)
    parser.add_argument("--test2_seismic", type=str, required=True)
    parser.add_argument("--test2_label", type=str, required=True)
    parser.add_argument("--save_csv", type=str, default="", help="If set, append metrics to this csv")
    args = parser.parse_args()

    global NUM_CLASSES
    NUM_CLASSES = args.num_classes

    test1_loader = build_f3_test_loader(
        image_npy_path=Path(args.test1_seismic),
        label_npy_path=Path(args.test1_label),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_classes=args.num_classes,
        is_1_indexed_label=False,
    )
    test2_loader = build_f3_test_loader(
        image_npy_path=Path(args.test2_seismic),
        label_npy_path=Path(args.test2_label),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_classes=args.num_classes,
        is_1_indexed_label=False,
    )

    weights_path = Path(args.pretrained) if args.pretrained else Path("")
    model = build_model_for_eval(
        decoder_mode=args.decoder,
        num_classes=args.num_classes,
        model_name=args.model_name,
        weights_path=weights_path,
        checkpoint_path=Path(args.ckpt),
    )

    # Evaluate
    res1 = evaluate_on_loader(model, test1_loader, dataset_name="F3-Test1", device=DEVICE, csv_path=None)
    res2 = evaluate_on_loader(model, test2_loader, dataset_name="F3-Test2", device=DEVICE, csv_path=None)
    res_all = evaluate_on_two_loaders_combined(model, test1_loader, test2_loader, dataset_name="F3-TestAll", device=DEVICE, csv_path=None)

    if args.save_csv:
        csv_path = Path(args.save_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_results_to_csv(csv_path, res1)
        write_results_to_csv(csv_path, res2)
        write_results_to_csv(csv_path, res_all)
        print(f"[OK] Metrics appended to: {csv_path.resolve()}")

if __name__ == "__main__":
    cli_main()
