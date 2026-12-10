import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =========================================================
# Fourier Scale Embedding
# =========================================================
class FourierScaleEmbedding(nn.Module):
    """Fourier encoding of the continuous target scale."""
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=device) * -(math.log(10000.0) / (half - 1))
        )
        emb = x * freqs[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


# =========================================================
# Continuous Scale-aware Proxy Synthesis (CSPS)
# =========================================================
class CSPS(nn.Module):
    """Continuous scale-aware proxy synthesis (CSPS)."""

    def __init__(self, channels, kernel_size=3):
        super().__init__()

        self.channels = channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2

        # =============================
        # 1. Scale Embedding
        # =============================
        self.scale_embedding = FourierScaleEmbedding(64)

        # =============================
        # 2. Implicit Kernel Predictor
        # (加入 feature-aware)
        # =============================
        self.kernel_mlp = nn.Sequential(
            nn.Linear(64 + 2 + 1, 128),  # +1: local feature
            nn.ReLU(inplace=True),
            nn.Linear(128, kernel_size * kernel_size)
        )

        # =============================
        # 3. Offset Predictor
        # =============================
        self.offset_conv = nn.Sequential(
            nn.Conv2d(channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, 3, padding=1)
        )

        # =============================
        # 4. Spectral Mixing (HSI关键)
        # =============================
        self.spectral_mix = nn.Conv2d(channels, channels, 1)

        # =============================
        # 5. Global Context（弱化版）
        # =============================
        self.global_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid()
        )

        # =============================
        # 6. Scale Modulation（弱化版）
        # =============================
        self.scale_mod = nn.Linear(64, channels * 2)

        # 调制强度（非常关键）
        self.scale_alpha = nn.Parameter(torch.tensor(0.1))
        self.global_alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, scale):
        B, C, H, W = x.shape
        device = x.device

        HR_H, HR_W = int(H * scale), int(W * scale)

        # =====================================================
        # 1. Bicubic Base（稳定关键）
        # =====================================================
        base = F.interpolate(x, size=(HR_H, HR_W), mode='bicubic', align_corners=False)

        # =====================================================
        # 2. Offset（稳定化）
        # =====================================================
        offset_lr = self.offset_conv(x)
        offset_hr = F.interpolate(offset_lr, size=(HR_H, HR_W), mode='bilinear', align_corners=False)

        # clamp（关键！！）
        offset_hr = torch.tanh(offset_hr) * 0.5

        offset_hr[:, 0] *= 2.0 / max(W - 1, 1)
        offset_hr[:, 1] *= 2.0 / max(H - 1, 1)
        offset_hr = offset_hr.permute(0, 2, 3, 1)

        # =====================================================
        # 3. Grid
        # =====================================================
        yy, xx = torch.meshgrid(
            torch.arange(HR_H, device=device),
            torch.arange(HR_W, device=device),
            indexing='ij'
        )

        yy = (yy + 0.5) / scale - 0.5
        xx = (xx + 0.5) / scale - 0.5

        grid = torch.stack((xx, yy), dim=-1)

        grid[..., 0] = grid[..., 0] * 2.0 / max(W - 1, 1) - 1.0
        grid[..., 1] = grid[..., 1] * 2.0 / max(H - 1, 1) - 1.0

        grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)

        deformable_grid = grid + offset_hr

        # =====================================================
        # 4. Sampling
        # =====================================================
        fea = F.grid_sample(x, deformable_grid, padding_mode='zeros', align_corners=True)

        # =====================================================
        # 5. Feature-aware Kernel
        # =====================================================
        scale_tensor = torch.tensor([[scale]], device=device).repeat(B, 1)
        scale_emb = self.scale_embedding(scale_tensor)

        coord_flat = grid.view(B, -1, 2)
        scale_emb_exp = scale_emb.unsqueeze(1).repeat(1, coord_flat.shape[1], 1)

        # 🔥 加入局部特征（关键创新）
        local_feat = fea.mean(dim=1, keepdim=True)  # B,1,H,W
        local_feat = local_feat.view(B, -1, 1)

        kernel_input = torch.cat([coord_flat, scale_emb_exp, local_feat], dim=-1)

        kernel = self.kernel_mlp(kernel_input)
        kernel = kernel.view(B, HR_H, HR_W, self.kernel_size ** 2)

        # 🔥 核心稳定操作（必须）
        kernel = torch.softmax(kernel, dim=-1)

        kernel_flat = kernel.permute(0, 3, 1, 2).unsqueeze(1)

        # =====================================================
        # 6. Dynamic Filtering
        # =====================================================
        fea_unfold = F.unfold(fea, self.kernel_size, padding=self.padding)
        fea_unfold = fea_unfold.view(B, C, self.kernel_size ** 2, HR_H, HR_W)

        out = (fea_unfold * kernel_flat).sum(dim=2)

        # =====================================================
        # 7. Spectral Mixing
        # =====================================================
        out = self.spectral_mix(out)

        # =====================================================
        # 8. Global Context（弱作用）
        # =====================================================
        g = self.global_proj(x)
        out = out * (1 + self.global_alpha * g)

        # =====================================================
        # 9. Scale Modulation（弱作用）
        # =====================================================
        scale_mod = self.scale_mod(scale_emb)
        gamma, beta = scale_mod.chunk(2, dim=1)

        out = out * (1 + self.scale_alpha * gamma[..., None, None]) + \
              self.scale_alpha * beta[..., None, None]

        # =====================================================
        # 10. Final Output（稳定关键）
        # =====================================================
        return base + out
