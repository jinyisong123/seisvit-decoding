import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
import albumentations as A


class PredefinedSliceDataset(Dataset):
    """
    二维切片数据集（瘦身版）：
      - 根据 slice_map 从 3D 体中取出 X / Y / Z 方向整幅切片
      - 标签从 1-index 转为 0-index，再按需 pad 到 target_height × target_width
      - 不再预先生成边界 mask，只返回 image + label
      - Albumentations 做同步增广，返回 (image, label) 两个张量
    """
    def __init__(
        self,
        image_volume,
        label_volume,
        slice_map,
        album_transform=None,
        torch_transform=None,
        is_1_indexed_label=True,
        return_originals=False,
        num_classes: int = 6,
        target_height: int = 1006,
        target_width: int = 782,
    ):
        self.image_volume = image_volume   # 3D 体: (Z, X, Y) 或类似
        self.label_volume = label_volume
        self.slice_map = slice_map         # [(axis, index), ...]
        self.album_transform = album_transform
        self.torch_transform = torch_transform
        self.is_1_indexed_label = is_1_indexed_label
        self.return_originals = return_originals
        self.num_classes = num_classes

        self.target_height = target_height
        self.target_width = target_width

        self.original_length = len(self.slice_map)

    def __len__(self):
        return self.original_length

    def __getitem__(self, idx):
        original_idx = idx % self.original_length

        # 1) 按 axis / index 取切片
        axis, index = self.slice_map[original_idx]
        if axis == "X":
            image_slice = self.image_volume[:, index, :]   # (Z, Y)
            label_slice = self.label_volume[:, index, :]
        elif axis == "Y":
            image_slice = self.image_volume[:, :, index]   # (Z, X)
            label_slice = self.label_volume[:, :, index]
        else:  # 'Z'
            image_slice = self.image_volume[index, :, :]   # (X, Y)
            label_slice = self.label_volume[index, :, :]

        image_slice = image_slice.astype(np.float32)
        mask_slice = label_slice.astype(np.uint8)

        # 2) 标签 1-index -> 0-index
        if self.is_1_indexed_label:
            mask_slice = (mask_slice - 1).astype(np.uint8)
        else:
            mask_slice = mask_slice.copy()

        H, W = mask_slice.shape

        # 3) 不做裁剪，整幅 padding 到 (target_height, target_width)
        image_c = image_slice
        mask_c = mask_slice

        Ht, Wt = self.target_height, self.target_width
        h, w = image_c.shape[:2]

        pt = max((Ht - h) // 2, 0)
        pb = max(Ht - h - pt, 0)
        pl = max((Wt - w) // 2, 0)
        pr = max(Wt - w - pl, 0)

        if pt or pb or pl or pr:
            # 图像：镜像补齐
            image_c = cv2.copyMakeBorder(
                image_c, pt, pb, pl, pr,
                borderType=cv2.BORDER_REFLECT_101
            )
            # 标签：padding = 255（忽略）
            mask_c = cv2.copyMakeBorder(
                mask_c, pt, pb, pl, pr,
                borderType=cv2.BORDER_CONSTANT,
                value=255,
            )

        # 4) Albumentations 同步增广
        if self.album_transform is not None:
            # 这里使用单一 mask，而不是 masks=[...]
            transformed = self.album_transform(image=image_c, mask=mask_c)
            image = transformed["image"]
            facies_mask_aug = transformed["mask"]
        else:
            image = image_c
            facies_mask_aug = mask_c

        # 5) 转为张量
        if self.torch_transform is not None:
            image_tensor = self.torch_transform(image)
        else:
            # 默认视为单通道 (1, H, W)
            image_tensor = torch.from_numpy(image).float().unsqueeze(0)

        label_tensor = torch.from_numpy(facies_mask_aug).long()

        if self.return_originals:
            # 归一化到 0~255 方便可视化
            display_image = (image_slice - image_slice.min()) / (image_slice.max() - image_slice.min() + 1e-8) * 255.0
            display_image = display_image.astype(np.uint8)
            return image_tensor, label_tensor, display_image, label_slice.copy()
        else:
            return image_tensor, label_tensor
