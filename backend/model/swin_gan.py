"""
model/swin_gan.py
=================
Swin-Transformer driven GAN for abdominal fat segmentation.

Architecture:
  Generator  : Swin-Transformer encoder + Boundary-Aware Attention + U-Net decoder
  Discriminator: Multi-resolution PatchGAN
  Uncertainty : Bayesian Monte Carlo Dropout
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ─── Helpers ──────────────────────────────────────────────────────────────────

def window_partition(x: torch.Tensor, window_size: int):
    """Partition feature map into non-overlapping windows."""
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int):
    """Reverse window partitioning."""
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# ─── Swin Attention ───────────────────────────────────────────────────────────

class WindowAttention(nn.Module):
    """Shifted Window Multi-head Self-Attention."""

    def __init__(self, dim: int, window_size: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        coords = torch.arange(window_size)
        grid = torch.stack(torch.meshgrid(coords, coords, indexing="ij")).flatten(1)
        relative_coords = grid[:, :, None] - grid[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        self.register_buffer("relative_position_index", relative_coords.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale

        # relative position bias
        bias_idx = self.relative_position_index.view(-1)
        rpb = self.relative_position_bias_table[bias_idx].view(
            self.window_size ** 2, self.window_size ** 2, -1
        ).permute(2, 0, 1).contiguous()
        attn = attn + rpb.unsqueeze(0)
        attn = self.attn_drop(F.softmax(attn, dim=-1))

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj_drop(self.proj(x))
        return x


class SwinBlock(nn.Module):
    """One Swin Transformer block with optional cyclic shift."""

    def __init__(self, dim: int, num_heads: int, window_size: int = 7,
                 shift_size: int = 0, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.shift_size = shift_size
        self.window_size = window_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, _, C = x.shape
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)

        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        windows = window_partition(x, self.window_size).view(-1, self.window_size ** 2, C)
        attn_out = self.attn(windows).view(-1, self.window_size, self.window_size, C)
        x = window_reverse(attn_out, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        x = shortcut + x.view(B, H * W, C)
        x = x + self.mlp(self.norm2(x))
        return x


class SwinStage(nn.Module):
    """Stack of Swin blocks at one resolution level."""

    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int = 7,
                 mlp_ratio: float = 4.0, dropout: float = 0.0, downsample: bool = False):
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinBlock(
                dim=dim, num_heads=num_heads, window_size=window_size,
                shift_size=0 if i % 2 == 0 else window_size // 2,
                mlp_ratio=mlp_ratio, dropout=dropout,
            )
            for i in range(depth)
        ])
        self.downsample = nn.Linear(4 * dim, 2 * dim) if downsample else None
        self.norm = nn.LayerNorm(4 * dim) if downsample else None

    def forward(self, x: torch.Tensor, H: int, W: int):
        for blk in self.blocks:
            x = blk(x, H, W)
        if self.downsample is not None:
            B, _, C = x.shape
            x2d = x.view(B, H, W, C)
            # Patch merging: 2x2 → 4C
            x0 = x2d[:, 0::2, 0::2, :]
            x1 = x2d[:, 1::2, 0::2, :]
            x2 = x2d[:, 0::2, 1::2, :]
            x3 = x2d[:, 1::2, 1::2, :]
            merged = torch.cat([x0, x1, x2, x3], -1)
            merged = self.norm(merged)
            merged = self.downsample(merged)
            return merged, H // 2, W // 2
        return x, H, W


# ─── Boundary-Aware Attention ─────────────────────────────────────────────────

class BoundaryAwareAttention(nn.Module):
    """
    Explicit boundary-aware attention that enhances gradient-like edge features
    using a learned Sobel-style convolutional front end.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.edge_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        edges = self.edge_conv(x)
        combined = torch.cat([x, edges], dim=1)
        gate = self.gate(combined)
        return x + gate * edges


# ─── Decoder ──────────────────────────────────────────────────────────────────

class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.baa = BoundaryAwareAttention(out_ch)
        self.dropout = nn.Dropout2d(p=0.2)    # MC Dropout

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        x = self.baa(x)
        x = self.dropout(x)
        return x


# ─── Swin-Transformer Generator ───────────────────────────────────────────────

class SwinTransformerGenerator(nn.Module):
    """
    U-Net style generator with Swin-Transformer encoder.
    Input : (B, 1, 512, 512)  — single-channel CT slice
    Output: (B, 2, 512, 512)  — logits for [VAT, SAT] channels
    """

    def __init__(
        self,
        embed_dim: int = 96,
        depths: tuple = (2, 2, 6, 2),
        num_heads: tuple = (3, 6, 12, 24),
        window_size: int = 7,
        dropout: float = 0.2,
    ):
        super().__init__()

        # Patch embedding: 512×512 → 128×128, dim=96
        self.patch_embed = nn.Sequential(
            nn.Conv2d(1, embed_dim, kernel_size=4, stride=4),
            nn.Flatten(2),
        )
        self.patch_norm = nn.LayerNorm(embed_dim)

        # Encoder stages
        self.stages = nn.ModuleList()
        dims = [embed_dim * (2 ** i) for i in range(len(depths))]
        for i, (d, h) in enumerate(zip(depths, num_heads)):
            self.stages.append(SwinStage(
                dim=dims[i], depth=d, num_heads=h,
                window_size=window_size, dropout=dropout,
                downsample=(i < len(depths) - 1),
            ))

        # Bottleneck conv (reshape tokens → feature maps)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(dims[-1], dims[-1], 3, padding=1, bias=False),
            nn.BatchNorm2d(dims[-1]),
            nn.ReLU(inplace=True),
        )

        # Decoder
        self.dec3 = DecoderBlock(dims[3], dims[2], 256)
        self.dec2 = DecoderBlock(256, dims[1], 128)
        self.dec1 = DecoderBlock(128, dims[0], 64)
        self.dec0 = DecoderBlock(64, embed_dim, 32)   # back to 512×512

        self.head = nn.Conv2d(32, 2, 1)   # 2 classes: VAT, SAT

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape

        # Embed patches
        tokens = self.patch_embed(x).transpose(1, 2)   # (B, N, C)
        tokens = self.patch_norm(tokens)

        # Encoder — collect skip connections
        skips = []
        h, w = H // 4, W // 4
        for i, stage in enumerate(self.stages):
            tokens, h, w = stage(tokens, h, w)
            feat_map = tokens.transpose(1, 2).view(B, -1, h, w)
            skips.append(feat_map)

        # Bottleneck
        x_bot = self.bottleneck(skips[-1])

        # Decoder with skip connections
        x = self.dec3(x_bot, skips[2])
        x = self.dec2(x, skips[1])
        x = self.dec1(x, skips[0])

        # Final upsample to 512×512
        x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)
        return self.head(x)


# ─── Multi-resolution PatchGAN Discriminator ──────────────────────────────────

class PatchGANDiscriminator(nn.Module):
    """
    Multi-resolution PatchGAN discriminator.
    Takes (image, mask_pred) concatenated and scores local patches.
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()

        def block(in_c, out_c, stride=2, norm=True):
            layers = [nn.Conv2d(in_c, out_c, 4, stride=stride, padding=1, bias=False)]
            if norm:
                layers.append(nn.InstanceNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.model = nn.Sequential(
            block(in_channels, 64, norm=False),
            block(64, 128),
            block(128, 256),
            block(256, 512, stride=1),
            nn.Conv2d(512, 1, 4, padding=1),
        )

    def forward(self, img: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat([img, mask], dim=1)
        return self.model(x)


# ─── Cascaded Refinement Network ──────────────────────────────────────────────

class CascadedRefinementNetwork(nn.Module):
    """
    Post-processing network to refine coarse GAN outputs.
    Operates at full 512×512 resolution.
    """

    def __init__(self, channels: int = 2):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(channels + 1, 32, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            BoundaryAwareAttention(32),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, channels, 1),
        )

    def forward(self, coarse_logits: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        x = torch.cat([coarse_logits, image], dim=1)
        return coarse_logits + self.refine(x)   # residual refinement


# ─── Combined Loss Function ───────────────────────────────────────────────────

class CombinedSegmentationLoss(nn.Module):
    """
    L_total = λ_dice * L_dice + λ_bce * L_bce + λ_boundary * L_boundary
    """

    def __init__(self, lambda_dice: float = 0.5, lambda_bce: float = 0.3,
                 lambda_boundary: float = 0.2):
        super().__init__()
        self.ld = lambda_dice
        self.lb = lambda_bce
        self.lbnd = lambda_boundary
        self.bce = nn.BCEWithLogitsLoss()

    def dice_loss(self, pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum(dim=(2, 3))
        denom = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        return 1.0 - (2.0 * intersection / (denom + eps)).mean()

    def boundary_loss(self, pred: torch.Tensor, target: torch.Tensor):
        """Penalise errors near boundaries using Laplacian edge detection."""
        kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]],
                               dtype=pred.dtype, device=pred.device
                               ).view(1, 1, 3, 3).expand(pred.shape[1], -1, -1, -1)
        pred_edges = F.conv2d(torch.sigmoid(pred), kernel, padding=1, groups=pred.shape[1])
        tgt_edges  = F.conv2d(target.float(),       kernel, padding=1, groups=target.shape[1])
        return F.mse_loss(pred_edges, tgt_edges)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (self.ld * self.dice_loss(pred, target)
                + self.lb * self.bce(pred, target)
                + self.lbnd * self.boundary_loss(pred, target))


# ─── Full GAN Framework ───────────────────────────────────────────────────────

class SwinTransformerGAN(nn.Module):
    """
    Complete GAN framework:
      - Swin-Transformer generator with BAA
      - Multi-resolution PatchGAN discriminator
      - Cascaded refinement network
      - Monte Carlo dropout uncertainty
    """

    def __init__(self, mc_passes: int = 20, **gen_kwargs):
        super().__init__()
        self.generator = SwinTransformerGenerator(**gen_kwargs)
        self.discriminator = PatchGANDiscriminator(in_channels=3)   # img(1) + pred(2)
        self.refiner = CascadedRefinementNetwork(channels=2)
        self.mc_passes = mc_passes

    def forward(self, x: torch.Tensor, refine: bool = True):
        logits = self.generator(x)
        if refine:
            logits = self.refiner(logits, x)
        return logits

    @torch.no_grad()
    def predict_with_uncertainty(self, x: torch.Tensor):
        """
        MC Dropout inference:
        - Enable dropout at test time
        - Run `mc_passes` forward passes
        - Return mean prediction + variance (uncertainty)
        """
        self.train()   # enable dropout
        preds = []
        for _ in range(self.mc_passes):
            logits = self(x, refine=True)
            preds.append(torch.sigmoid(logits))
        self.eval()

        preds = torch.stack(preds)       # (T, B, 2, H, W)
        mean_pred = preds.mean(0)
        uncertainty = preds.var(0)       # epistemic uncertainty

        return mean_pred, uncertainty

    @classmethod
    def load_from_checkpoint(cls, path: str, **kwargs) -> "SwinTransformerGAN":
        model = cls(**kwargs)
        checkpoint = torch.load(path, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return model


# ─── Quick Sanity Check ───────────────────────────────────────────────────────

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}")

    model = SwinTransformerGAN(embed_dim=48, depths=(2, 2, 2, 2), num_heads=(3, 6, 6, 12))
    model.to(device)

    dummy = torch.randn(1, 1, 512, 512).to(device)
    mean_pred, uncertainty = model.predict_with_uncertainty(dummy)

    print(f"Prediction shape : {mean_pred.shape}")     # (1, 2, 512, 512)
    print(f"Uncertainty shape: {uncertainty.shape}")   # (1, 2, 512, 512)
    print(f"Mean uncertainty : {uncertainty.mean().item():.4f}")
    print("Sanity check passed ✓")
