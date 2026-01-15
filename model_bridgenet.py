# model_bridgenet.py
from typing import Optional, Sequence
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.nn.functional as F


class ThresholdedReLU(nn.Module):
    def __init__(self, theta: float = 1.0):
        super().__init__()
        self.theta = theta

    def forward(self, x):
        return torch.where(x > self.theta, x, torch.zeros_like(x))


def build_activation(act_hide: int, num_channels: int):
    """
    对应 Keras 里的 act_hide:
      0: None
      1: ReLU
      2: LeakyReLU
      3: PReLU
      4: ELU
      5: ThresholdedReLU
    """
    if act_hide == 0:
        return None
    if act_hide == 1:
        return nn.ReLU(inplace=True)
    if act_hide == 2:
        return nn.LeakyReLU(0.3, inplace=True)
    if act_hide == 3:
        return nn.PReLU(num_parameters=num_channels)
    if act_hide == 4:
        return nn.ELU(alpha=1.0, inplace=True)
    if act_hide == 5:
        return ThresholdedReLU(theta=1.0)
    return nn.ReLU(inplace=True)


class ConvBlockNoRes(nn.Module):
    """
    不带残差的 conv stack，对应 Keras 里的 conv_block0
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        drop_rate: float = 0.0,
        use_bn: bool = True,
        act_hide: int = 1,
        conv2act_repeat: int = 2,
    ):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.layers = nn.ModuleList()
        self.dropout = nn.Dropout2d(drop_rate) if drop_rate > 0 else nn.Identity()

        for i in range(conv2act_repeat):
            conv = nn.Conv2d(
                in_channels if i == 0 else out_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                bias=not use_bn,
            )
            bn = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
            act = build_activation(act_hide, out_channels) or nn.Identity()
            self.layers.append(
                nn.ModuleDict({"conv": conv, "bn": bn, "act": act})
            )

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer["conv"](out)
            out = self.dropout(out)
            out = layer["bn"](out)
            out = layer["act"](out)
        return out


class ConvBlockResBasic(nn.Module):
    """
    残差版本的 conv stack，对应 Keras 里的 conv_block2/3/4 思路
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        drop_rate: float = 0.0,
        use_bn: bool = True,
        act_hide: int = 1,
        conv2act_repeat: int = 2,
    ):
        super().__init__()
        padding = dilation * (kernel_size // 2)

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList() if use_bn else None
        self.acts = nn.ModuleList()

        ic = in_channels
        for _ in range(conv2act_repeat):
            conv = nn.Conv2d(
                ic,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                bias=not use_bn,
            )
            self.convs.append(conv)
            if use_bn:
                self.bns.append(nn.BatchNorm2d(out_channels))
            self.acts.append(build_activation(act_hide, out_channels) or nn.Identity())
            ic = out_channels

        self.dropout = nn.Dropout2d(drop_rate) if drop_rate > 0 else nn.Identity()

        if in_channels != out_channels:
            self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        else:
            self.proj = nn.Identity()

        self.out_act = build_activation(act_hide, out_channels) or nn.Identity()

    def forward(self, x):
        identity = self.proj(x)
        out = x
        for i, conv in enumerate(self.convs):
            out = conv(out)
            out = self.dropout(out)
            if self.bns is not None:
                out = self.bns[i](out)
            out = self.acts[i](out)
        out = out + identity
        out = self.out_act(out)
        return out


class DownBlock(nn.Module):
    """
    编码器 down block: conv_block + pooling
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        pool_size_all: int = 2,
        use_res: bool = False,
        **kwargs,
    ):
        super().__init__()
        Block = ConvBlockResBasic if use_res else ConvBlockNoRes
        self.conv = Block(in_channels, out_channels, **kwargs)
        self.pool = nn.MaxPool2d(kernel_size=pool_size_all, stride=pool_size_all)

    def forward(self, x):
        feat = self.conv(x)
        down = self.pool(feat)
        return feat, down


class UpBlock(nn.Module):
    """
    解码器 up block: conv_block + 上采样 + concat skip
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        pool_size_all: int = 2,
        use_res: bool = False,
        **kwargs,
    ):
        super().__init__()
        Block = ConvBlockResBasic if use_res else ConvBlockNoRes
        self.conv = Block(in_channels, out_channels, **kwargs)
        # 这里仍然保留一个按倍数上采样的层，但真正对齐尺寸在 forward 里做
        self.upsample = nn.Upsample(
            scale_factor=pool_size_all, mode="nearest"
        )

    def forward(self, x, skip):
        # 先卷积
        x = self.conv(x)

        # 再粗略上采样一倍（保持和 Keras UpSampling2D 的语义一致）
        x = self.upsample(x)

        # ★ 关键：无论上面得到的尺寸如何，最后都强制对齐到 skip 的 H、W ★
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")

        # 通道维拼接
        x = torch.cat([x, skip], dim=1)
        return x


class OutBlock(nn.Module):
    """
    输出 block: conv stack + 1x1 conv → num_classes
    """

    def __init__(
        self,
        in_channels,
        mid_channels,
        num_classes,
        kernel_size=3,
        dilation=1,
        drop_rate=0.0,
        use_bn=True,
        act_hide=1,
        conv2act_repeat=2,
    ):
        super().__init__()
        self.conv_block = ConvBlockNoRes(
            in_channels,
            mid_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            drop_rate=drop_rate,
            use_bn=use_bn,
            act_hide=act_hide,
            conv2act_repeat=conv2act_repeat,
        )
        self.final_conv = nn.Conv2d(mid_channels, num_classes, kernel_size=1)

    def forward(self, x):
        x = self.conv_block(x)
        x = self.final_conv(x)
        return x


class FlexibleBridgeNet2D(nn.Module):
    """
    PyTorch 版 FlexibleBridgeNet（2D）

    输入: (B, in_channels, H, W)
    输出: (B, num_classes, H, W) —— 直接 logits，交给 CrossEntropy / 你的 SegLoss 即可。
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 6,
        up_down_times: int = 4,
        kernels_all: Optional[Sequence[int]] = None,
        kernel_size: int = 3,
        pool_size_all: int = 2,
        use_BN: bool = True,
        drop_rate: float = 0.0,
        conv2act_repeat: int = 2,
        dilation_rate: int = 1,
        res_case: int = 3,
        res_number: int = 1,  # 这里只保留接口，内部用的是 basic 残差块
        act_hide: int = 1,
        act_last: Optional[str] = None,
        final_minus: bool = False,
    ):
        super().__init__()
        assert up_down_times >= 1
        if kernels_all is None:
            kernels_all = [16, 32, 64, 128, 256, 512]

        if len(kernels_all) < up_down_times + 1:
            raise ValueError("len(kernels_all) 必须 ≥ up_down_times + 1")
        if len(kernels_all) > up_down_times + 1:
            kernels_all = list(kernels_all[: up_down_times + 1])
        else:
            kernels_all = list(kernels_all)

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.up_down_times = up_down_times
        self.kernels_all = kernels_all
        self.final_minus = final_minus

        # res_case != 0 时使用残差块
        use_res = res_case != 0

        # ---------------- Encoder ----------------
        self.down_blocks = nn.ModuleList()
        enc_in_ch = in_channels
        for k in self.kernels_all[:-1]:
            db = DownBlock(
                enc_in_ch,
                k,
                kernel_size=kernel_size,
                dilation=dilation_rate,
                drop_rate=drop_rate,
                use_bn=use_BN,
                act_hide=act_hide,
                conv2act_repeat=conv2act_repeat,
                use_res=use_res,
                pool_size_all=pool_size_all,
            )
            self.down_blocks.append(db)
            enc_in_ch = k

        # ---------------- Decoder ----------------
        self.up_blocks = nn.ModuleList()
        k_rev = list(self.kernels_all)[::-1]
        dec_in_ch = self.kernels_all[-2]  # 进入 decoder 第一层的通道数
        skip_channels = self.kernels_all[:-1]

        for i in range(up_down_times):
            filters = k_rev[i]
            cat_ch = skip_channels[-1 - i]
            ub = UpBlock(
                dec_in_ch,
                filters,
                kernel_size=kernel_size,
                dilation=dilation_rate,
                drop_rate=drop_rate,
                use_bn=use_BN,
                act_hide=act_hide,
                conv2act_repeat=conv2act_repeat,
                use_res=use_res,
                pool_size_all=pool_size_all,
            )
            self.up_blocks.append(ub)
            dec_in_ch = filters + cat_ch  # concat 之后作为下一层输入

        mid_channels = k_rev[-1]
        self.out_block = OutBlock(
            in_channels=dec_in_ch,
            mid_channels=mid_channels,
            num_classes=num_classes,
            kernel_size=kernel_size,
            dilation=dilation_rate,
            drop_rate=drop_rate,
            use_bn=use_BN,
            act_hide=act_hide,
            conv2act_repeat=conv2act_repeat,
        )

        # 最后一层激活（训练时一般不用）
        if act_last == "sigmoid":
            self.last_act = nn.Sigmoid()
        elif act_last == "softmax":
            self.last_act = nn.Softmax(dim=1)
        elif act_last == "tanh":
            self.last_act = nn.Tanh()
        else:
            self.last_act = None

    def forward(self, x):
        """
        x: (B, C_in, H, W)
        """
        input_x = x
        skips = []
        out = x

        # Encoder
        for db in self.down_blocks:
            feat, out = db(out)
            skips.append(feat)

        # Decoder
        for i, ub in enumerate(self.up_blocks):
            skip = skips[-1 - i]
            out = ub(out, skip)

        # Head
        out = self.out_block(out)

        if self.final_minus:
            # 对应 Keras 里的 final_minus: subtract([input_layer, output_layer])
            # 注意这里假设输入通道!=num_classes 时，你只想要 out；默认 False
            out = input_x - out

        if self.last_act is not None:
            out = self.last_act(out)

        return out
