import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

# =============================================================================
# 1. 编码器封装
#    对每个输出特征图都进行了Layer Normalization。
# ==============================================================================
class Dinov3EncoderWithFeatures(nn.Module):
    """
    使用官方 get_intermediate_layers 函数并对输出特征进行归一化。
    为解码器提供了尺度一致的特征输入。
    """

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        # DINOv3 ViT-L 的特征维度
        self.feature_dims = [1024, 1024, 1024, 1024]

        # 我们要提取的层级索引
        self.feature_indices = [5, 11, 17, 23]

        # 为每个要提取的特征层创建一个独立的LayerNorm实例
        self.norm_layers = nn.ModuleList(
            [nn.LayerNorm(dim) for dim in self.feature_dims]
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        H, W = x.shape[-2:]

        # 使用 reshape=True 直接获取图像格式的特征图，代码更简洁
        selected_features = self.encoder.get_intermediate_layers(x, n=self.feature_indices, reshape=True)

        output_features = []
        for i, feat in enumerate(selected_features):

            # 为了应用 LayerNorm，我们需要先将形状变回 (B, N, C)
            B, C, Hp, Wp = feat.shape
            feat_reshaped = feat.flatten(2).permute(0, 2, 1)  # (B, C, N) -> (B, N, C)

            # 应用对应的归一化层
            norm_feat = self.norm_layers[i](feat_reshaped)

            # 再将形状变回 (B, C, H_patch, W_patch)
            norm_feat_reshaped = norm_feat.permute(0, 2, 1).reshape(B, C, Hp, Wp)

            output_features.append(norm_feat_reshaped)

        return output_features


# ==============================================================================
# 2. FPN头 获得金字塔形状的特征
# ==============================================================================

class FPN_SEG_Head(nn.Module):
    """
    更“教科书式”的 FPN 解码器，适合作为 baseline：
      - 仅做 top-down + lateral 融合
      - 只用最终一层 P 特征做分割（不再 concat 所有层）
      - 整体结构: lateral conv -> top-down add -> (3x3 conv + GN + ReLU) -> 1x1 classifier
    """
    def __init__(self, encoder_dims, hidden_channels=256, num_classes=6,use_aux_head: bool = True,):
        super().__init__()

        # 1) 侧边 1x1 卷积：统一通道，从深到浅处理
        self.lateral_convs = nn.ModuleList()
        for in_channels in reversed(encoder_dims):  # e.g. [f23, f17, f11, f5]
            self.lateral_convs.append(
                nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
            )

        # 2) 顶层输出卷积：只在最终的 P 上做一次 3x3 conv
        self.output_conv = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            GN(hidden_channels),
            nn.ReLU(inplace=True),
        )

        # 3) 最后分类器：从 hidden_channels -> num_classes
        self.classifier = nn.Conv2d(hidden_channels, num_classes, kernel_size=1)

        # Aux head（挂在最深层 f23 的 lateral 后，尺度 H/16）
        self.use_aux_head = use_aux_head
        self.aux_head = nn.Conv2d(hidden_channels, num_classes, kernel_size=1) if use_aux_head else None

    def forward(self, features: list, H: int, W: int):
        """
        features: [f5, f11, f17, f23]  (从浅到深)
        H, W: 原始图像大小，用于最后上采样
        """
        # 统一改成从深到浅
        features = list(reversed(features))  # [f23, f17, f11, f5]

        # --- Top-Down FPN 路径 ---
        # 先处理最深一层 (f23)
        prev_feat = self.lateral_convs[0](features[0])  # shape: (B, hidden, H/16, W/16)

        # NEW: aux logits @ H/16
        aux_logits = self.aux_head(prev_feat) if self.aux_head is not None else None
        # 依次向浅层走，每次将上一层上采样后相加
        for i in range(1, len(features)):
            cur_feat = self.lateral_convs[i](features[i])  # 当前层的 1x1 通道统一

            # 在 DINOv3 下，各层空间尺寸通常相同，这里写成 interpolate 以保持通用性
            prev_upsampled = F.interpolate(
                prev_feat, size=cur_feat.shape[-2:], mode='bilinear', align_corners=False
            )
            # FPN 的核心：深层语义 + 浅层细节做逐元素相加
            prev_feat = cur_feat + prev_upsampled

        # 此时 prev_feat 就是最终的金字塔顶层 P
        p_final = self.output_conv(prev_feat)             # (B, hidden, H/16, W/16)
        logits_low = self.classifier(p_final)             # (B, num_classes, H/16, W/16)

        # 上采样回原图分辨率
        logits = F.interpolate(logits_low, size=(H, W), mode='bilinear', align_corners=False)
        out = {"main": logits, "aux": aux_logits}
        return out

# ----------------------------
# 亚像素上采样：把 1/16 -> 1/8，便于浅层专注边界与细节
# ----------------------------
def GN(ch, groups=32):
    g = min(groups, ch)
    return nn.GroupNorm(g, ch)
class UpProject(nn.Module):
    def __init__(self, in_ch: int, scale: int = 2):
        super().__init__()
        k = scale * scale
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, in_ch * k, 3, padding=1, bias=False),
            GN(in_ch * k),
            nn.GELU(),
            nn.PixelShuffle(scale),
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False),
            nn.GELU()
        )
    def forward(self, x):
        return self.proj(x)
class LayerMix(nn.Module):
    def __init__(self, n_branches: int):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(n_branches))  # 初始均匀
    def forward(self, feats: List[torch.Tensor]) -> torch.Tensor:
        w = torch.softmax(self.logits, dim=0)
        y = 0
        for i, f in enumerate(feats):
            y = y + w[i] * f
        return y

# ====== NEW: ASPP blocks ======
class ASPPConv(nn.Module):
    def __init__(self, in_ch, out_ch, dilation):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            GN(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)

class ASPPPooling(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            GN(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        # image-level pooling
        h, w = x.shape[-2:]
        y = F.adaptive_avg_pool2d(x, 1)
        y = self.proj(y)
        y = F.interpolate(y, size=(h, w), mode='bilinear', align_corners=False)
        return y

class ASPP(nn.Module):
    """
    DeepLabV3 风格 ASPP：rates 适配 OS=16 的分辨率，默认 (1, 6, 12, 18)
    输入/输出通道都是 mid_ch，便于串到分类头前
    """
    def __init__(self, in_ch: int, mid_ch: int = 256, rates=(1, 6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(in_ch, mid_ch, 1, bias=False), GN(mid_ch), nn.ReLU(inplace=True))
        ])
        for r in rates[1:]:
            self.branches.append(ASPPConv(in_ch, mid_ch, dilation=r))
        self.global_pool = ASPPPooling(in_ch, mid_ch)

        concat_ch = mid_ch * (len(self.branches) + 1)  # +1 for image pooling
        self.project = nn.Sequential(
            nn.Conv2d(concat_ch, mid_ch, kernel_size=1, bias=False),
            GN(mid_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.1)
        )

    def forward(self, x):
        feats = [b(x) for b in self.branches]
        feats.append(self.global_pool(x))
        y = torch.cat(feats, dim=1)
        return self.project(y)

# ====== ASPP 版模型封装 ======
class SeismicFaciesModelASPP(nn.Module):
    """
    Encoder: Dinov3EncoderWithFeatures  -> 取 f23, 1x1 变换为 out_ch
    Decoder: ASPP(in=out_ch, mid=out_ch) @ H/16  -> 1x1 分类 -> 上采样
    Aux:     直接在 l23(H/16) 上挂一个 1x1 分类作深监督（可与现有训练脚本对接）
    """
    def __init__(self, encoder: Dinov3EncoderWithFeatures, num_classes: int,
                 out_ch: int = 256, aspp_rates=(1, 6, 12, 18)):
        super().__init__()
        self.encoder = encoder
        in_ch = encoder.feature_dims[-1]  # 1024 for ViT-L/16
        self.lat23 = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.aspp = ASPP(in_ch=out_ch, mid_ch=out_ch, rates=aspp_rates)
        self.head_main = nn.Conv2d(out_ch, num_classes, kernel_size=1)
        self.head_aux  = nn.Conv2d(out_ch, num_classes, kernel_size=1)  # 用 l23 作 aux

    def forward(self, x: torch.Tensor):
        B, _, H, W = x.shape
        f5, f11, f17, f23 = self.encoder(x)   # 全是 H/16
        l23 = self.lat23(f23)                 # (B, C=out_ch, H/16, W/16)

        aux_logits_low = self.head_aux(l23)   # (B, K, H/16, W/16) for deep supervision

        y = self.aspp(l23)                    # (B, C, H/16, W/16)
        logits_low = self.head_main(y)        # (B, K, H/16, W/16)
        logits = F.interpolate(logits_low, size=(H, W), mode='bilinear', align_corners=False)

        return {"main": logits, "aux": aux_logits_low}

class SegFormerMLPDecoder(nn.Module):
    """
    SegFormer-style MLP 解码头（适配 ViT-L/16 的四层语义特征）:
      - 输入: [f5, f11, f17, f23]，均为 1/16 分辨率 (B, C_i, H/16, W/16)
      - 每层先用 1×1 Conv + GN + GELU 统一到 embed_dim
      - 将四个层级在空间对齐后在通道维拼接，再用轻量 3×3 Conv 融合
      - 主头在融合特征上做 1×1 分类并上采样到原始 H×W
      - Aux 头直接挂在最深层 f23 上，做 H/16 分辨率的深监督
    """

    def __init__(self, encoder_dims, embed_dim: int = 256, num_classes: int = 6,
                 use_aux_head: bool = True,):
        super().__init__()
        assert len(encoder_dims) == 4, "期望四个层级特征 [f5,f11,f17,f23]"
        self.embed_dim = embed_dim
        self.num_classes = num_classes

        # 每个层级一个线性投影 (conv 版 MLP)
        self.proj_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c_in, embed_dim, kernel_size=1, bias=False),
                GN(embed_dim),
                nn.GELU()
            )
            for c_in in encoder_dims
        ])

        # 融合后的轻量卷积
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, kernel_size=3, padding=1, bias=False),
            GN(embed_dim),
            nn.GELU(),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
            GN(embed_dim),
            nn.GELU()
        )

        # 主头 & Aux 头
        self.head_main = nn.Conv2d(embed_dim, num_classes, kernel_size=1)
        self.use_aux_head = use_aux_head
        if use_aux_head:
            self.head_aux = nn.Conv2d(embed_dim, num_classes, kernel_size=1)
        else:
            self.head_aux = None


    def forward(self, feats: List[torch.Tensor], H: int, W: int) -> dict:
        """
        feats: [f5,f11,f17,f23], 形状均为 (B,C,H/16,W/16)
        """
        assert len(feats) == 4, "SegFormerMLPDecoder 期望 feats 为 4 层特征"

        # 1) 所有层统一到 embed_dim
        proj_feats = []
        for f, proj in zip(feats, self.proj_layers):
            proj_feats.append(proj(f))

        # 2) 在空间上对齐后拼接（对 ViT-L/16 四层本身同分辨率）
        target_hw = proj_feats[0].shape[-2:]
        proj_feats = [
            F.interpolate(p, size=target_hw, mode="bilinear", align_corners=False)
            for p in proj_feats
        ]

        # 3) 轻量卷积融合
        fused = torch.cat(proj_feats, dim=1)  # (B, 4*embed_dim, H/16, W/16)
        fused = self.fuse_conv(fused)  # (B, embed_dim, H/16, W/16)

        # 4) 主头：在 H/16 上分类，再上采到 H×W
        logits_low = self.head_main(fused)  # (B,K,H/16,W/16)
        logits = F.interpolate(
            logits_low, size=(H, W),
            mode="bilinear", align_corners=False
        )

        # 5) Aux 头：挂在最深层 f23 的投影上 (H/16)
        aux_logits = None
        if self.use_aux_head and (self.head_aux is not None):
            deepest = proj_feats[-1]  # 已经是 embed_dim, H/16, W/16
            aux_logits = self.head_aux(deepest)
        out = {
            "main": logits,  # (B,K,H,W)
            "aux": aux_logits,  # (B,K,H/16,W/16) 或 None
        }
        return out

class ClassicMLADecoder(nn.Module):
    """
    更贴近原始 SETR-MLA 的 Multi-Level Aggregation：
      - 输入: [f5, f11, f17, f23]，均为 1/16 分辨率
      - 每条分支：
          1×1 Conv  -> 3×3 Conv -> 3×3 Conv  （全在 1/16 上）
          然后上采样 4× 到 1/4 分辨率
      - 在 1/4 上按通道拼接 4 条分支 → 3×3 Conv 融合 → 1×1 分类
        最后上采样 4× 到原始分辨率 (H, W)
      - 额外接口：
          * aux_head: 用 1/4 的 fused 特征做一个辅助 logits
    """
    def __init__(self,
                 encoder_dims: List[int],
                 mid_channels: int = 256,
                 num_classes: int = 6,
                 use_aux_head: bool = True,):
        super().__init__()
        assert len(encoder_dims) == 4

        self.use_aux_head = use_aux_head

        # 4 条“平行分支”：1×1 → 3×3 → 3×3（都在 1/16 上）
        self.conv1 = nn.ModuleList()  # 1×1
        self.conv2 = nn.ModuleList()  # 第一个 3×3
        self.conv3 = nn.ModuleList()  # 第二个 3×3

        for in_ch in encoder_dims:  # [f5, f11, f17, f23]，顺序无所谓，只要一致
            self.conv1.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, mid_channels, kernel_size=1, bias=False),
                    GN(mid_channels),
                    nn.GELU(),
                )
            )
            self.conv2.append(
                nn.Sequential(
                    nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
                    GN(mid_channels),
                    nn.GELU(),
                )
            )
            self.conv3.append(
                nn.Sequential(
                    nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
                    GN(mid_channels),
                    nn.GELU(),
                )
            )

        # 1/4 分辨率上的融合 + 分类
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(mid_channels * 4, mid_channels, kernel_size=3, padding=1, bias=False),
            GN(mid_channels),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(mid_channels, num_classes, kernel_size=1)

        # 辅助头：在 1/4 分辨率上
        if use_aux_head:
            self.aux_head = nn.Conv2d(mid_channels, num_classes, kernel_size=1)
        else:
            self.aux_head = None

    def forward(self, feats: List[torch.Tensor], H: int, W: int):
        """
        feats: [f5, f11, f17, f23]，都已经 reshape 成 1/16 分辨率 (B, C, H/16, W/16)
        """
        assert len(feats) == 4

        quarter_h, quarter_w = H // 4, W // 4

        branch_quarter = []
        for idx, (f, c1, c2, c3) in enumerate(zip(feats, self.conv1, self.conv2, self.conv3)):
            x = c1(f)       # 1×1
            x = c2(x)       # 3×3
            x = c3(x)       # 3×3   （仍然在 1/16）

            # 从 1/16 → 1/4
            x_up = F.interpolate(
                x,
                size=(quarter_h, quarter_w),
                mode="bilinear",
                align_corners=False,
            )
            branch_quarter.append(x_up)

        # 1/4 上按通道拼接
        fused = torch.cat(branch_quarter, dim=1)  # (B, 4*mid_channels, H/4, W/4)
        fused = self.fuse_conv(fused)             # (B, mid_channels, H/4, W/4)

        # 主头：1/4 → 1
        logits_low = self.classifier(fused)       # (B, K, H/4, W/4)
        logits = F.interpolate(
            logits_low,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )

        # 辅助头：保持在 1/4 分辨率
        aux_logits = self.aux_head(fused) if self.aux_head is not None else None

        return {
            "main": logits,
            "aux": aux_logits,
        }


class SumP8Decoder(nn.Module):
    """
    Ablation (PS / no-refine):
      f5,f11,f17,f23 -> 1x1 proj (all @1/16) -> PixelShuffle up to 1/8 -> avg-sum -> head
      Aux: still on deepest @1/16 to keep training pipeline consistent.
    """
    def __init__(self, encoder_dims, out_ch: int = 256, num_classes: int = 6, use_aux_head: bool = True):
        super().__init__()
        assert len(encoder_dims) == 4
        self.use_aux_head = use_aux_head

        self.proj_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c_in, out_ch, kernel_size=1, bias=False),
                GN(out_ch),
                nn.GELU()
            ) for c_in in encoder_dims
        ])

        # 用PixelShuffle 上采样模块（1/16 -> 1/8）
        self.up16_to_8 = UpProject(out_ch, scale=2)

        self.head_main = nn.Conv2d(out_ch, num_classes, kernel_size=1)  # @1/8
        self.head_aux = nn.Conv2d(out_ch, num_classes, kernel_size=1) if use_aux_head else None  # @1/16

    def forward(self, feats: List[torch.Tensor], out_size: Optional[Tuple[int, int]] = None) -> dict:
        assert len(feats) == 4

        proj16 = [proj(f) for f, proj in zip(feats, self.proj_layers)]  # (B,out_ch,H/16,W/16)

        aux_logits = None
        if self.use_aux_head and (self.head_aux is not None):
            aux_logits = self.head_aux(proj16[-1])

        # 3) 用 PixelShuffle 上采样至 1/8
        proj8 = [self.up16_to_8(p) for p in proj16]  # (B,out_ch,H/8,W/8)
        fused = torch.stack(proj8, dim=0).mean(dim=0)

        # 4) main head @1/8 -> full res
        logits_low = self.head_main(fused)  # (B,K,H/8,W/8)
        if out_size is not None:
            logits = F.interpolate(logits_low, size=out_size, mode="bilinear", align_corners=False)
        else:
            logits = logits_low

        return {"main": logits, "aux": aux_logits}


# ----------------------------
# 真金字塔解码头：P16（深） -> 上采样到 P8 + 浅层升到 P8，融合&细化；附带 Aux 头
# ----------------------------
class FPNPlus(nn.Module):
    def __init__(self, in_ch: int = 1024, out_ch: int = 256, num_classes: int = 6,
                 p16_only: bool = False,fuse_at: int = 8):
        super().__init__()
        self.num_classes = num_classes
        ## 消融实验-只用P16来做最终预测
        self.p16_only = p16_only
        ## 消融实验
        assert fuse_at in (4, 8, 16)
        self.fuse_at = fuse_at
        # 浅层 1/16 -> 1/8
        self.up5  = UpProject(in_ch, scale=2)
        self.up11 = UpProject(in_ch, scale=2)

        # 侧向 1x1 统一通道
        self.lat5   = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.lat11  = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.lat17  = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.lat23  = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)

        # LayerMix：深（f17,f23）在 P16、浅（f5,f11）在 P8
        self.mix_deep    = LayerMix(n_branches=2)
        self.mix_shallow = LayerMix(n_branches=2)

        # P8 精炼
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            GN(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            GN(out_ch),
            nn.GELU(),
        )
        # 主预测头：接在P8上预测 facies
        self.head_main = nn.Conv2d(out_ch, num_classes, kernel_size=1)  # H/8
        # Aux 头：挂在f23上
        self.head_aux  = nn.Conv2d(out_ch, num_classes, kernel_size=1)  # H/16（挂在最深层）

    def forward(self, feats: List[torch.Tensor],
                out_size: Optional[Tuple[int, int]] = None,) -> dict:
        # feats: [f5,f11,f17,f23]，全在 1/16
        f5, f11, f17, f23 = feats

        # ---------- 深层路径：l17/l23 ----------
        l17 = self.lat17(f17)  # H/16
        l23 = self.lat23(f23)  # H/16

        # 深层在 P16 融合
        p16 = self.mix_deep([l17, l23])  # H/16

        # 深层 Aux，挂在最深层通道统一后的特征（l23）
        aux_logits = self.head_aux(l23)  # H/16

        # ---------- 分支一：P16-only 消融（只用 P16 出主头） ----------
        if self.p16_only:
            # 主头直接作用在 P16
            logits_p16 = self.head_main(p16)  # (B,C,H/16,W/16)
            if out_size is not None:
                logits_main = F.interpolate(
                    logits_p16, size=out_size,
                    mode="bilinear", align_corners=False
                )
            else:
                # 从 H/16 直接上采到原图 -> scale_factor=16
                logits_main = F.interpolate(
                    logits_p16, scale_factor=16.0,
                    mode="bilinear", align_corners=False
                )
            out = {"main": logits_main, "aux": aux_logits}
            return out

        # ---------- 分支二：完整语义金字塔（原来的 P8 路径） ----------

        # 浅层上采样到 1/8
        f5_up = self.up5(f5)
        f11_up = self.up11(f11)

        # 侧向统一通道
        l5 = self.lat5(f5_up)  # H/8
        l11 = self.lat11(f11_up)  # H/8

        # 浅层在 P8 融合
        q8 = self.mix_shallow([l5, l11])  # H/8

        if self.fuse_at == 8:
            q = q8
        elif self.fuse_at == 16:
            # 推荐用 area / avgpool 做下采样，少 alias
            q = F.interpolate(q8, size=p16.shape[-2:], mode="area")  # -> 1/16
            # 或者：q = F.avg_pool2d(q8, kernel_size=2, stride=2)
        elif self.fuse_at == 4:
            q = F.interpolate(q8, size=(p16.shape[-2]*4, p16.shape[-1]*4), mode="bilinear", align_corners=False)  # -> 1/4
        else:
            raise ValueError(f"Unsupported fuse_at={self.fuse_at}, expected 4/8/16")

        # 深层 P16 上采样到 H/8
        p16_up = F.interpolate(
            p16, size=q.shape[-2:],
            mode="bilinear", align_corners=False
        )  # -> H/8

        # # 融合后的特征：浅层（细节） + 自顶向下深层（语义）
        fuse_input = q + p16_up

        ## Refine
        fused = self.refine(fuse_input)  # H/8

        # 主头 -> 全分辨率
        logits_low = self.head_main(fused)  # H/8
        if out_size is not None:
            logits_main = F.interpolate(logits_low, size=out_size,mode="bilinear", align_corners=False)
        else:
            logits_main = F.interpolate(logits_low, scale_factor=float(self.fuse_at) ,mode="bilinear", align_corners=False)

        out = {"main": logits_main, "aux": aux_logits}
        return out


# ==============================================================================
# 3. 最终模型组装
# ==============================================================================
class SeismicFaciesModelNaive(nn.Module):
    """
    最简单的 Naive Head：
      - 编码器：Dinov3EncoderWithFeatures
      - 解码器：单层 1×1 Conv + 上采样
      - forward：返回 tensor (B, K, H, W)
    """
    def __init__(self, encoder: Dinov3EncoderWithFeatures, num_classes: int,freeze_encoder: bool = False):
        super().__init__()
        self.encoder = encoder
        in_ch = self.encoder.feature_dims[-1]   # 这里是 1024
        self.head = nn.Conv2d(in_ch, num_classes, kernel_size=1)
        self._adapter_trainable = {name for name, p in encoder.named_parameters() if p.requires_grad}
        self.set_freeze_encoder(freeze_encoder)

    @torch.no_grad()
    def _encoder_forward_nograd(self, x: torch.Tensor):
        # 只包 encoder，后续解码器/头仍正常建图
        return self.encoder(x)

    def set_freeze_encoder(self, flag: bool = True):
        self.freeze_encoder = flag
        for name, parameter in self.encoder.named_parameters():
            parameter.requires_grad_(not flag and name in self._adapter_trainable)
        self.encoder.train(self.training and not flag)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2:]
        # —— Linear Probe 时不建图跑 encoder，省显存/算力
        if self.freeze_encoder:
            feats = self._encoder_forward_nograd(x)  # [f5,f11,f17,f23]@H/16
        else:
            feats = self.encoder(x)

        f23  = feats[-1]             # 只用最深层语义

        logits_16 = self.head(f23)   # (B, K, H/16, W/16)
        logits    = F.interpolate(logits_16,size=(H, W),mode="bilinear",align_corners=False)
        return logits                 # 纯 tensor，(B, K, H, W)

class SeismicFaciesModelSegFormer(nn.Module):
    """
    DINOv3 ViT-L/16 编码器 + SegFormer-style MLP 解码头
      - 不再使用 LayerMix / CLS 引导等增强，作为“现代 Transformer 解码器”对比基线
      - forward 返回 dict，便于与现有训练脚本对接：
            out = {"main": logits_full_res, "aux": logits_low_res}
    """
    def __init__(self, encoder: Dinov3EncoderWithFeatures, num_classes: int,
                 embed_dim: int = 256):
        super().__init__()
        self.encoder = encoder
        self.decoder = SegFormerMLPDecoder(
            encoder_dims=self.encoder.feature_dims,
            embed_dim=embed_dim,
            num_classes=num_classes,
            use_aux_head=True,
        )

    def forward(self, x: torch.Tensor) -> dict:
        H, W = x.shape[-2:]
        feats = self.encoder(x)                # [f5,f11,f17,f23] @ 1/16
        out = self.decoder(feats, H, W)        # dict: {"main","aux"}
        return out


class SeismicFaciesModelSumP8(nn.Module):
    def __init__(self, encoder: Dinov3EncoderWithFeatures, num_classes: int,
                 out_ch: int = 256, use_aux_head: bool = True):
        super().__init__()
        self.encoder = encoder
        self.decoder = SumP8Decoder(
            encoder_dims=self.encoder.feature_dims,
            out_ch=out_ch,
            num_classes=num_classes,
            use_aux_head=use_aux_head,
        )

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2:]
        feats = self.encoder(x)  # [f5,f11,f17,f23] @1/16
        return self.decoder(feats, out_size=(H, W))


class SeismicFaciesModelBaseline(nn.Module):
    """
    朴素 FPN 基线：
      - 编码器：Dinov3EncoderWithFeatures
      - 解码器：FPN_SEG_Head
    """
    def __init__(
        self,
        encoder: Dinov3EncoderWithFeatures,
        num_classes: int,
        use_aux_head: bool = True
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = FPN_SEG_Head(
            encoder_dims=self.encoder.feature_dims,
            hidden_channels=256,
            num_classes=num_classes,
            use_aux_head=use_aux_head,
        )

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2:]
        feats = self.encoder(x)                # [f5,f11,f17,f23] @ 1/16
        out = self.decoder(feats, H, W)      # dict: {"main","aux"}

        # 输出格式与 FPNPlus 保持一致：main / aux
        return out

class SeismicFaciesModelMLA(nn.Module):
    def __init__(self,
                 encoder: Dinov3EncoderWithFeatures,
                 num_classes: int,
                 use_aux_head: bool = True,):
        super().__init__()
        self.encoder = encoder
        self.decoder = ClassicMLADecoder(
            encoder_dims=self.encoder.feature_dims,
            mid_channels=256,
            num_classes=num_classes,
            use_aux_head=use_aux_head,
        )

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2:]
        feats = self.encoder(x)     # [f5,f11,f17,f23] @ 1/16
        out = self.decoder(feats, H, W)
        return out

class SeismicFaciesModelWithFPN(nn.Module):
    def __init__(self, encoder: Dinov3EncoderWithFeatures, num_classes: int,p16_only=False,fuse_at: int = 8):
        super().__init__()
        self.encoder = encoder
        self.num_classes = num_classes
        # 用新的真金字塔头（含 LayerMix + CLS 引导 + Aux 头）
        self.decoder = FPNPlus(in_ch=self.encoder.feature_dims[0],
                               out_ch=256,
                               num_classes=num_classes,
                               p16_only=p16_only,
                               fuse_at=fuse_at,
                               )

    def forward(self, x: torch.Tensor):
        H, W = x.shape[-2:]
        # 网格特征（1/16）
        features = self.encoder(x)  # [f5,f11,f17,f23]@1/16
        out = self.decoder(features, out_size=(H, W))

        return out
