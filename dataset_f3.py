
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from pathlib import Path
import albumentations as A
import random
import json
import os
import time
import uuid

import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
import random
import albumentations as A


class PredefinedSliceDataset(Dataset):

    def __init__(
            self,
            image_volume: np.ndarray,
            label_volume: np.ndarray,
            slice_map,
            album_transform=None,
            torch_transform=None,
            is_1_indexed_label: bool = False,
            num_classes: int = 6,
            target_height: int = 256,
            target_width: int = 704,
    ):
        self.image_volume = image_volume
        self.label_volume = label_volume
        self.slice_map = slice_map
        self.album_transform = album_transform
        self.torch_transform = torch_transform
        self.is_1_indexed_label = is_1_indexed_label
        self.num_classes = num_classes
        self.target_height = target_height
        self.target_width = target_width

    def __len__(self):
        return len(self.slice_map)

    def __getitem__(self, idx):
        axis, index = self.slice_map[idx]
        # 1) 取切片
        if axis == "X":
            image_slice = self.image_volume[:, index, :]
            label_slice = self.label_volume[:, index, :]
        elif axis == "Y":
            image_slice = self.image_volume[:, :, index]
            label_slice = self.label_volume[:, :, index]
        else:
            image_slice = self.image_volume[index, :, :]
            label_slice = self.label_volume[index, :, :]

        image_slice = image_slice.astype(np.float32)
        mask_slice = label_slice.astype(np.uint8)
        if self.is_1_indexed_label:
            mask_slice = (mask_slice - 1).astype(np.uint8)

        H, W = mask_slice.shape
        Ht, Wt = self.target_height, self.target_width

        # 2) 中心 padding：图像用镜像，标签用 255
        pt = max((Ht - H) // 2, 0)
        pb = max(Ht - H - pt, 0)
        pl = max((Wt - W) // 2, 0)
        pr = max(Wt - W - pl, 0)

        if pt or pb or pl or pr:
            image_p = cv2.copyMakeBorder(
                image_slice, pt, pb, pl, pr, borderType=cv2.BORDER_REFLECT_101
            )
            mask_p = cv2.copyMakeBorder(
                mask_slice, pt, pb, pl, pr, borderType=cv2.BORDER_CONSTANT, value=255
            )
        else:
            image_p = image_slice
            mask_p = mask_slice

        # 3) albumentations
        if self.album_transform is not None:
            transformed = self.album_transform(image=image_p, mask=mask_p)
            image_p = transformed["image"]
            mask_p = transformed["mask"]

        # 4) torch_transform（包含 ToTensor + minmax + repeat(3,1,1)）
        if self.torch_transform is not None:
            image_tensor = self.torch_transform(image_p)
        else:
            image_tensor = torch.from_numpy(image_p).float().unsqueeze(0)

        label_tensor = torch.from_numpy(mask_p).long()
        return image_tensor, label_tensor


def seed_worker(worker_id: int):
    """让 DataLoader 的每个 worker 有可复现的 numpy/random 随机数。"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def prepare_f3_dataloaders(
    image_npy_path: Path,
    label_npy_path: Path,
    batch_size: int,
    num_workers: int,
    num_classes: int = 6,
    use_orientations=("X", "Y"),
    block_size: int = 50,
    train_ratio: float = 0.7,
    val_ratio: float = 0.3,
    # F3 标签是 0–5，所以默认就按 0-index 处理
    is_1_indexed_label: bool = False,
    seed: int = 3407,
    # ★ 新增：F3 划分文件路径，如果给了就会优先读取这个文件
    split_npz_path: Path | None = None,
):
    """
    F3 Netherlands 训练/验证集 dataloader 构建函数（只负责 train+val，不在训练体中再切 test）。
    - 输入: train_seismic.npy, train_label.npy （shape ≈ (X, Y, Z) = (inline, crossline, time)）
    - 切片逻辑:
        * X 轴：按 inline 方向切，得到 255×701 的剖面
        * Y 轴：按 crossline 方向切，得到 255×401 的剖面
        * X 轴每 50 张为一个 block，Y 轴同理
        * 先在各自轴上做 block 级别 7:3 划分，再把 X/Y 的切片混合成最终 train / val
    - split_npz_path:
        * 若文件已存在：直接读取其中的 train/val 划分（不再随机）
        * 若文件不存在：本次按上面逻辑随机划分，并保存到该文件
    - 输出: train_loader, val_loader, alpha_np
    """
    assert abs(train_ratio + val_ratio - 1.0) < 1e-6, \
        f"这里只做 train/val 划分，train_ratio + val_ratio 应该为 1，目前是 {train_ratio + val_ratio}"

    image_npy_path = Path(image_npy_path)
    label_npy_path = Path(label_npy_path)
    split_npz_path = Path(split_npz_path) if split_npz_path is not None else None

    # 1) 读取 F3 训练立体
    img = np.load(image_npy_path)  # 你给的: (X-inline, Y-crossline, Z-time)
    lbl = np.load(label_npy_path)

    if img.ndim != 3:
        raise ValueError(f"F3 seismic 期望是 3D 体, 实际 shape={img.shape}")

    img = img.astype(np.float32)
    lbl = lbl.astype(np.int16)

    # 2) 统一成 (Z, X, Y) = (time, inline, crossline)
    image_volume = np.transpose(img, (2, 0, 1))
    label_volume = np.transpose(lbl, (2, 0, 1))

    Z, X, Y = image_volume.shape
    print(f"[F3] train volume shape (Z, X, Y) = {image_volume.shape}")

    # ------------------------------------------------------
    # 3) 如果有 split 文件，优先复用固定划分
    # ------------------------------------------------------
    if split_npz_path is not None and split_npz_path.exists():
        d = np.load(split_npz_path, allow_pickle=True)
        # 保存时我们会把 train/val 以 object 数组存进去，这里还原成 list[tuple]
        train_slice_map = [tuple(x) for x in d["train"]]
        val_slice_map   = [tuple(x) for x in d["val"]]
        print(f"[F3] 已从 {split_npz_path} 载入固定 train/val 划分，跳过随机划分。")
    else:
        # --------------------------------------------------
        # 4) 没有 split 文件 → 按 block 逻辑生成 train/val
        # --------------------------------------------------
        def build_blocks(n_slices: int, axis_name: str, block_size: int):
            if n_slices <= 0:
                return []
            blocks = []
            n_full_blocks = max(1, n_slices // block_size)
            # 前 n_full_blocks - 1 个 block 固定长度 = block_size
            for b in range(n_full_blocks - 1):
                start = b * block_size
                end = min(start + block_size, n_slices)
                blocks.append([(axis_name, i) for i in range(start, end)])
            # 最后一个 block 吃掉所有剩余切片
            start_last = (n_full_blocks - 1) * block_size
            if start_last < n_slices:
                blocks.append([(axis_name, i) for i in range(start_last, n_slices)])
            return blocks

        blocks_X = build_blocks(X, "X", block_size) if "X" in use_orientations else []
        blocks_Y = build_blocks(Y, "Y", block_size) if "Y" in use_orientations else []

        print(
            f"[F3] X 轴共有 {len(blocks_X)} 个 block, "
            f"Y 轴共有 {len(blocks_Y)} 个 block (目标 block_size ≈ {block_size})."
        )

        rng = np.random.RandomState(seed)

        def split_blocks(blocks, name: str):
            if not blocks:
                return [], []
            idx = np.arange(len(blocks))
            rng.shuffle(idx)
            # 按 block 数目 7:3 来切
            n_train_blocks = max(1, int(round(len(blocks) * train_ratio)))
            # 保证 val 至少留 1 个 block
            if n_train_blocks >= len(blocks):
                n_train_blocks = len(blocks) - 1

            train_idx = idx[:n_train_blocks]
            val_idx = idx[n_train_blocks:]

            train_blocks = [blocks[i] for i in train_idx]
            val_blocks = [blocks[i] for i in val_idx]

            print(f"[F3] {name}: train_blocks={len(train_blocks)}, val_blocks={len(val_blocks)}")
            return train_blocks, val_blocks

        train_blocks_X, val_blocks_X = split_blocks(blocks_X, "X 轴")
        train_blocks_Y, val_blocks_Y = split_blocks(blocks_Y, "Y 轴")

        # 展平成最终的 slice_map：[(axis, index), ...]
        train_slice_map = [s for blk in (train_blocks_X + train_blocks_Y) for s in blk]
        val_slice_map   = [s for blk in (val_blocks_X + val_blocks_Y) for s in blk]

        print(f"[F3] 最终切片数: train={len(train_slice_map)}, val={len(val_slice_map)}")

        # 4.1) ★ 新增：把这次划分固化到 split 文件，供后续复用
        if split_npz_path is not None:
            split_npz_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                split_npz_path,
                train=np.array(train_slice_map, dtype=object),
                val=np.array(val_slice_map, dtype=object),
                block_size=np.array(block_size),
                seed=np.array(seed),
                use_orientations=np.array(use_orientations, dtype=object),
            )
            print(f"[F3] 本次随机划分已保存到 {split_npz_path}，之后将直接复用该划分。")

    # ------------------------------------------------------
    # 5) 幅度归一化 + Dataset/DataLoader（下面逻辑不变）
    # ------------------------------------------------------
    train_min = float(image_volume.min())
    train_max = float(image_volume.max())
    print(f"[F3] 振幅归一化: min={train_min:.1f}, max={train_max:.1f}")

    min_max_scaler = transforms.Lambda(
        lambda x: 2 * (x - train_min) / (train_max - train_min + 1e-8) - 1
    )

    common_torch_transform = transforms.Compose([
        transforms.ToTensor(),                         # [H, W] -> [1, H, W]
        min_max_scaler,                                # 振幅归一化到 [-1, 1]
        transforms.Lambda(lambda x: x.repeat(3, 1, 1)) # 单道灰度复制到 3 通道
    ])

    train_album_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
    ])
    val_album_transform = A.Compose([])

    # 目标尺寸：你说 padding 到 704×256，这里 H=256, W=704
    target_h, target_w = 256, 704

    train_dataset = PredefinedSliceDataset(
        image_volume, label_volume, train_slice_map,
        album_transform=train_album_transform,
        torch_transform=common_torch_transform,
        is_1_indexed_label=is_1_indexed_label,
        num_classes=num_classes,
        target_height=target_h,
        target_width=target_w,
    )
    val_dataset = PredefinedSliceDataset(
        image_volume, label_volume, val_slice_map,
        album_transform=val_album_transform,
        torch_transform=common_torch_transform,
        is_1_indexed_label=is_1_indexed_label,
        num_classes=num_classes,
        target_height=target_h,
        target_width=target_w,
    )

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    # 6) 在 train_slice_map 上统计类别频率，算 α（class weights）
    counts = np.zeros(num_classes, dtype=np.int64)
    for axis, idx in train_slice_map:
        i = int(idx)
        if axis == "X" and 0 <= i < X:
            mask = label_volume[:, i, :]
        elif axis == "Y" and 0 <= i < Y:
            mask = label_volume[:, :, i]
        else:
            continue

        if is_1_indexed_label:
            mask = mask.astype(np.int64) - 1
        else:
            mask = mask.astype(np.int64)

        valid = (mask >= 0) & (mask < num_classes)
        if np.any(valid):
            counts += np.bincount(mask[valid].ravel(), minlength=num_classes)

    total = int(counts.sum())
    freq = counts / max(total, 1)
    inv = 1.0 / (freq + 1e-3)
    alpha_np = (inv / inv.mean()).astype(np.float32)
    print(f"[F3] 类别像素计数: {counts.tolist()}")
    print(f"[F3] 归一化 α: {alpha_np.round(4).tolist()}")

    return train_loader, val_loader, alpha_np



def build_f3_test_loader(
    image_npy_path: Path,
    label_npy_path: Path,
    batch_size: int,
    num_workers: int,
    num_classes: int = 6,
    use_orientations=("X", "Y"),
    is_1_indexed_label: bool = False,
    seed: int = 1557,
):
    """
    用于 test1 / test2 的 dataloader 构建函数。
    - 输入: 对应的 test*_seismic.npy, test*_label.npy （同样假定为 (X, Y, Z)）
    - 输出: test_loader（把该体里的 X/Y 切片都扫一遍）
    注意：这里的归一化是就地按该测试体的 min/max 做的，
          简单、稳定，你如果以后想强制用 train 的 min/max 也可以再改。
    """
    image_npy_path = Path(image_npy_path)
    label_npy_path = Path(label_npy_path)

    img = np.load(image_npy_path)
    lbl = np.load(label_npy_path)

    if img.ndim != 3:
        raise ValueError(f"F3 seismic 期望是 3D 体, 实际 shape={img.shape}")

    img = img.astype(np.float32)
    lbl = lbl.astype(np.int16)

    # 与 train 一致: (X, Y, Z) -> (Z, X, Y)
    image_volume = np.transpose(img, (2, 0, 1))
    label_volume = np.transpose(lbl, (2, 0, 1))

    Z, X, Y = image_volume.shape
    print(f"[F3-Test] volume shape (Z, X, Y) = {image_volume.shape}")

    # 构造该体的所有 X/Y 剖面
    slice_map = []
    if "X" in use_orientations:
        for x in range(X):
            slice_map.append(("X", x))
    if "Y" in use_orientations:
        for y in range(Y):
            slice_map.append(("Y", y))

    print(f"[F3-Test] 总共有 {len(slice_map)} 张 2D 切片 (X + Y).")

    # 归一化：就地用该 test 体的 min/max
    vmin = float(image_volume.min())
    vmax = float(image_volume.max())
    print(f"[F3-Test] 振幅归一化: min={vmin:.1f}, max={vmax:.1f}")

    min_max_scaler = transforms.Lambda(
        lambda x: 2 * (x - vmin) / (vmax - vmin + 1e-8) - 1
    )

    common_torch_transform = transforms.Compose([
        transforms.ToTensor(),
        min_max_scaler,
        transforms.Lambda(lambda x: x.repeat(3, 1, 1))
    ])

    album_transform = A.Compose([])

    target_h, target_w = 256, 704

    test_dataset = PredefinedSliceDataset(
        image_volume, label_volume, slice_map,
        album_transform=album_transform,
        torch_transform=common_torch_transform,
        is_1_indexed_label=is_1_indexed_label,
        num_classes=num_classes,
        target_height=target_h,
        target_width=target_w,
    )

    g = torch.Generator()
    g.manual_seed(seed)

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
    )

    return test_loader
