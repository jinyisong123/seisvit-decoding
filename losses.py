import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """
    多类 Soft Dice，支持 ignore_index 与类权重
    logits: (B,C,H,W), target: (B,H,W) in {0..C-1} or ignore_index
    """
    def __init__(self, smooth=1.0, ignore_index=None, class_weights: torch.Tensor | None = None, eps: float = 1e-7):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index
        self.register_buffer("class_weights", None, persistent=False)
        if class_weights is not None:
            cw = torch.as_tensor(class_weights, dtype=torch.float32)
            # 归一化到和为1，避免数值过大
            self.register_buffer("class_weights", cw / (cw.sum() + eps), persistent=False)

    def forward(self, logits, target):
        probs = F.softmax(logits, dim=1)      # (B,C,H,W)
        n, c, h, w = probs.shape

        # one-hot 标签
        onehot = torch.zeros(n, c, h, w, device=logits.device, dtype=probs.dtype)
        if self.ignore_index is not None:
            valid = (target != self.ignore_index)
            safe = target.clone()
            safe[~valid] = 0
            onehot.scatter_(1, safe.unsqueeze(1), 1.0)
            # 把 ignore 像素的贡献抹掉
            probs = probs * valid.unsqueeze(1)
            onehot = onehot * valid.unsqueeze(1)
        else:
            onehot.scatter_(1, target.unsqueeze(1), 1.0)

        inter = (probs * onehot).sum(dim=(0,2,3))               # (C,)
        denom = probs.sum(dim=(0,2,3)) + onehot.sum(dim=(0,2,3))# (C,)
        dice = (2*inter + self.smooth) / (denom + self.smooth)  # (C,)
        per_class_loss = 1.0 - dice

        if (self.class_weights is not None) and (self.class_weights.numel()==per_class_loss.numel()):
            return (self.class_weights * per_class_loss).sum()
        else:
            return per_class_loss.mean()

class SegLoss(nn.Module):
    """
    稳妥默认：CE(支持类权重+label_smoothing) + SoftDice(支持类权重)
    """
    def __init__(self, num_classes, ignore_index=255, label_smoothing=0.02,
                 dice_smooth=1.0, ce_weight: torch.Tensor | None = None,
                 dice_class_weights: torch.Tensor | None = None):
        super().__init__()
        ce_kwargs = dict(label_smoothing=label_smoothing)
        if ignore_index is not None:
            ce_kwargs['ignore_index'] = int(ignore_index)
        if ce_weight is not None:
            ce_kwargs['weight'] = ce_weight.float()
        self.ce   = nn.CrossEntropyLoss(**ce_kwargs)
        self.dice = SoftDiceLoss(smooth=dice_smooth, ignore_index=ignore_index,
                                 class_weights=dice_class_weights)

    def forward(self, logits, target):
        return self.ce(logits, target) + self.dice(logits, target)



