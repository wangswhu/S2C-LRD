import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from mamba_ssm import Mamba


def make_group_norm(num_channels, max_groups=4):
    for num_groups in range(max_groups, 0, -1):
        if num_channels % num_groups == 0:
            return nn.GroupNorm(num_groups, num_channels)
    return nn.GroupNorm(1, num_channels)


# =====================================================================
# 1. Adaptive Detail-sensitive Pyramid Enhancement (ADPE) - 精简版
# 去除了原版低效的 while/break 动态循环，改为固定层数的静态图，提速防崩。
# =====================================================================
class ADPE(nn.Module):
    """Adaptive detail-sensitive pyramid enhancement (ADPE)."""
    def __init__(self, semantic_dim, levels=1, kernel_size=3, sigma_max=1.5):
        super().__init__()
        self.levels = levels
        self.kernel_size = kernel_size
        self.sigma_max = sigma_max
        self.sigma_predictor = nn.Sequential(
            nn.Conv2d(semantic_dim, semantic_dim, 1),
            nn.Sigmoid()
        )

    def get_dynamic_gaussian_kernel(self, sigma):
        device = sigma.device
        k = self.kernel_size
        x = torch.arange(k, device=device).float().view(-1, 1) - k // 2
        y = torch.arange(k, device=device).float().view(1, -1) - k // 2
        sigma_sq = sigma ** 2 + 1e-8
        kernel = (1 / (2 * np.pi * sigma_sq)) * torch.exp(-(x ** 2 + y ** 2) / (2 * sigma_sq))
        return kernel / kernel.sum(dim=[2, 3], keepdim=True)

    def dynamic_gaussian_blur(self, x):
        N, C, H, W = x.shape
        sigma = self.sigma_predictor(x).mean(dim=[2, 3], keepdim=True) * self.sigma_max
        kernel = self.get_dynamic_gaussian_kernel(sigma).view(N * C, 1, self.kernel_size, self.kernel_size)
        x_blur = F.conv2d(x.view(1, N * C, H, W), kernel, padding='same', groups=N * C)
        return x_blur.view(N, C, H, W)

    def forward(self, x_h):
        pyramid = [x_h]
        # 1. 下采样与动态模糊
        for _ in range(self.levels):
            x_down = F.avg_pool2d(pyramid[-1], 2, 2)
            pyramid.append(self.dynamic_gaussian_blur(x_down))

        # 2. 逐层上采样残差增强
        enhanced = pyramid[-1]
        for i in range(len(pyramid) - 2, -1, -1):
            enhanced = F.interpolate(enhanced, size=pyramid[i].shape[2:], mode='nearest')
            enhanced = enhanced + pyramid[i]

        return enhanced + x_h  # 残差连接


# =====================================================================
# 2. Bidirectional Spatial-Spectral State-space Context Aggregation (BSSCA) - 整合版
# =====================================================================
class BidirectionalSpatialSpectralFusion(nn.Module):
    """Forward/reverse state propagation and branch projection inside BSSCA."""
    def __init__(self, channel, d_state=16, d_conv=4, expand=2):
        super().__init__()
        # 特征拼接后的降维投影
        self.fusion_proj = nn.Linear(channel * 2, channel)

        # 核心：双向 Mamba 扫描
        # 前向扫描提取正向序列依赖
        self.mamba_fwd = Mamba(d_model=channel, d_state=d_state, d_conv=d_conv, expand=expand)
        # 反向扫描提取逆向序列依赖
        self.mamba_bwd = Mamba(d_model=channel, d_state=d_state, d_conv=d_conv, expand=expand)

        # 映射回独立的分支
        self.spa_proj = nn.Linear(channel, channel)
        self.spe_proj = nn.Linear(channel, channel)

        # 归一化层
        self.norm1 = nn.LayerNorm(channel)
        self.norm2 = nn.LayerNorm(channel)

    def forward(self, spa_t, spe_t):
        # spa_t, spe_t shape: (B, N, C)

        # 1. 跨模态拼接与特征压缩
        # 将空间和光谱特征在通道维度拼接，并降维回 C
        fused = torch.cat([spa_t, spe_t], dim=-1)  # (B, N, 2C)
        fused = self.fusion_proj(fused)  # (B, N, C)

        # 2. 双向 Mamba 序列扫描
        # --- 前向扫描 ---
        out_fwd = self.mamba_fwd(fused)

        # --- 反向扫描 ---
        # 沿序列维度 N (dim=1) 翻转，模拟反向序列感知
        fused_flipped = torch.flip(fused, dims=[1])
        out_bwd = self.mamba_bwd(fused_flipped)
        # 将结果再次翻转回原序列对齐位置
        out_bwd = torch.flip(out_bwd, dims=[1])

        # 融合双向特征
        mamba_out = out_fwd + out_bwd  # (B, N, C)

        # 3. 信息分发与残差连接
        spa_out = self.norm1(self.spa_proj(mamba_out) + spa_t)
        spe_out = self.norm2(self.spe_proj(mamba_out) + spe_t)

        return spa_out, spe_out


class HierarchicalSpatialSpectralFusion(nn.Module):
    """Hierarchical spatial-spectral fusion of local interactions and global weights."""
    def __init__(self, channel):
        super().__init__()
        self.low_fusion = nn.Sequential(nn.Conv2d(channel * 2, channel, 3, 1, 1), nn.ReLU(True),
                                        nn.Conv2d(channel, channel, 1))
        self.high_fusion = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channel * 2, channel // 4, 1),
                                         nn.ReLU(True), nn.Conv2d(channel // 4, channel * 2, 1), nn.Sigmoid())
        self.final_fusion = nn.Sequential(nn.Conv2d(channel * 2, channel, 1), make_group_norm(channel), nn.ReLU(True))

    def forward(self, spa, spe):
        low_fused = self.low_fusion(torch.cat([spa, spa * spe], dim=1))
        high_w = self.high_fusion(torch.cat([spa, spe], dim=1))
        w_spa, w_spe = torch.chunk(high_w, 2, dim=1)
        high_fused = spa * w_spa + spe * w_spe
        return self.final_fusion(torch.cat([low_fused, high_fused], dim=1))


class BSSCA(nn.Module):
    """Bidirectional spatial-spectral state-space context aggregation (BSSCA)."""
    def __init__(self, channel, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.spa_mamba = nn.Sequential(Mamba(d_model=channel, d_state=d_state, d_conv=d_conv, expand=expand))
        self.spe_mamba = nn.Sequential(Mamba(d_model=1, d_state=d_state, d_conv=d_conv, expand=expand))

        self.spa_proj = nn.Sequential(make_group_norm(channel), nn.ReLU())
        self.spe_proj = nn.Sequential(make_group_norm(channel), nn.ReLU())

        self.bidirectional_fusion = BidirectionalSpatialSpectralFusion(
            channel=channel,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )
        self.fusion = HierarchicalSpatialSpectralFusion(channel)

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. 独立 Mamba 提取
        x_spa = self.spa_proj(
            self.spa_mamba(x.permute(0, 2, 3, 1).reshape(B, -1, C)).reshape(B, H, W, C).permute(0, 3, 1, 2))
        x_spe = self.spe_proj(self.spe_mamba(x.reshape(B, -1).unsqueeze(-1)).reshape(B, C, H, W))

        # 2. Bidirectional spatial-spectral state-space fusion
        spa_t, spe_t = x_spa.flatten(2).transpose(1, 2), x_spe.flatten(2).transpose(1, 2)
        spa_enh, spe_enh = self.bidirectional_fusion(spa_t, spe_t)

        spa_enh = spa_enh.transpose(1, 2).reshape(B, C, H, W)
        spe_enh = spe_enh.transpose(1, 2).reshape(B, C, H, W)

        # 3. 层级融合 + 残差
        return self.fusion(spa_enh, spe_enh) + x


# =====================================================================
# 3. Multi-granular Spectral-Spatial Frequency Decomposition (MSFD) - 精简版
# =====================================================================
class LearnableFrequencyDecomposition(nn.Module):
    """Four learned depthwise filters producing one low- and three high-frequency-like responses."""
    def __init__(self, in_channels):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(in_channels, in_channels, 3, 1, 1, groups=in_channels) for _ in range(4)])
        means = [0.25, -0.25, -0.25, 0.25]
        for conv, m in zip(self.convs, means):
            nn.init.normal_(conv.weight, mean=m, std=0.01)
            nn.init.zeros_(conv.bias)

    def forward(self, x):
        return [conv(x) for conv in self.convs]  # Learned low/high-frequency-like responses


class CrossStageLinearAttention(nn.Module):
    """Cross-stage linear attention conditioned on the preceding low-frequency-like response."""
    def __init__(self, channel):
        super().__init__()
        self.q = nn.Conv2d(channel, channel // 4, 1)
        self.k = nn.Conv2d(channel, channel // 4, 1)
        self.v = nn.Conv2d(channel, channel, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, current_x, previous_low_frequency):
        if previous_low_frequency is None: return current_x
        B, C, H, W = current_x.shape

        # 展平空间维度：(B, H*W, C//4)
        query = self.q(current_x).flatten(2).transpose(1, 2)
        key = self.k(previous_low_frequency).flatten(2).transpose(1, 2)
        # Value：(B, H*W, C)
        value = self.v(previous_low_frequency).flatten(2).transpose(1, 2)

        # === 核心魔法：线性注意力结合律 ===

        # 1. 分别对 Q 和 K 做归一化（替代原版高耗能的全局 Softmax）
        # 让网络在保持非线性的同时，剥离 N x N 的绑定
        query = F.softmax(query, dim=-1)
        key = F.softmax(key, dim=1)  # 在空间序列维度归一化

        # 2. 先计算 (K^T * V) -> 生成极小的全局上下文特征矩阵
        # key.transpose(1, 2) 形状为 (B, C//4, H*W)
        # value 形状为 (B, H*W, C)
        # context 形状仅为 (B, C//4, C) -> 在这里也就是 (B, 4, 16)！
        context = torch.bmm(key.transpose(1, 2), value)

        # 3. 再计算 Q * Context
        # query 形状为 (B, H*W, C//4)
        # context 形状为 (B, C//4, C)
        # out 形状为 (B, H*W, C) -> 完美还原所需输出，全程规避 N x N 矩阵
        out = torch.bmm(query, context)

        # 恢复空间维度: (B, H*W, C) -> (B, C, H*W) -> (B, C, H, W)
        out = out.transpose(1, 2).reshape(B, C, H, W)

        return self.gamma * out + current_x


class MSFD(nn.Module):
    """Multi-granular spectral-spatial frequency decomposition (MSFD)."""
    def __init__(self, semantic_dim, num_stages=3):
        super().__init__()
        self.num_stages = num_stages
        in_c = semantic_dim // 4
        self.decomposition_layers = nn.ModuleList([LearnableFrequencyDecomposition(in_c) for _ in range(num_stages)])
        self.cross_stage_attention = nn.ModuleList([CrossStageLinearAttention(in_c) for _ in range(num_stages)])

        self.conv_in = nn.ModuleList([nn.Conv2d(semantic_dim, in_c, 1) for _ in range(2)])
        self.encoder_l = nn.Conv2d(in_c, semantic_dim, 1)
        self.encoder_h = nn.Conv2d(in_c, semantic_dim, 1)

    def forward(self, x):
        x_l_in, x_h_in = self.conv_in[0](x), self.conv_in[1](x)

        def process_branch(feat):
            scales, previous_low_frequency = [], None
            for i in range(self.num_stages):
                feat = self.cross_stage_attention[i](feat, previous_low_frequency)
                low_frequency, high_frequency_1, high_frequency_2, high_frequency_3 = self.decomposition_layers[i](feat)
                scales.append((low_frequency, high_frequency_1, high_frequency_2, high_frequency_3))
                previous_low_frequency, feat = low_frequency, low_frequency
            return scales

        scales_l = process_branch(x_l_in)
        scales_h = process_branch(x_h_in)
        all_scales = scales_l + scales_h

        f_l = sum([s[0] for s in all_scales])
        f_h = sum([sum(s[1:]) for s in all_scales])

        # 【修改】：只返回低频和高频特征
        return self.encoder_l(f_l), self.encoder_h(f_h)


# =====================================================================
# 4. Frequency-Context Decoupled Semantic Prior Module (FCDSP)
# =====================================================================
class FCDSP(nn.Module):
    """Frequency-context decoupled semantic prior (FCDSP): MSFD, ADPE, BSSCA and FSR."""
    def __init__(self, band, semantic_dim=64, num_stages=3):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(band, semantic_dim, 1), make_group_norm(semantic_dim), nn.ReLU())

        self.msfd = MSFD(semantic_dim, num_stages)
        self.adpe = ADPE(semantic_dim)
        self.adpe_scale = nn.Parameter(torch.tensor(0.3))
        self.bssca = BSSCA(semantic_dim)

        self.fsr_gate = nn.Sequential(nn.Conv2d(semantic_dim, semantic_dim, 1, bias=False), nn.ReLU(),
                                  nn.Conv2d(semantic_dim, semantic_dim, 1, bias=False), nn.Sigmoid())
        self.fsr_high_frequency_weight = nn.Parameter(torch.tensor(0.3))

        # self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(semantic_dim, num_classes))

    def freeze_and_eval(self):
        self.set_freeze(True)
        self.eval()

    def unfreeze_and_train(self):
        self.set_freeze(False)
        self.train()

    def set_freeze(self, is_frozen):
        """
        核心控制方法
        :param is_frozen: True=冻结权重, False=开启训练
        """
        for param in self.parameters():
            param.requires_grad = not is_frozen

    def forward(self, x):
        if x.dim() == 5: x = x.squeeze(1)  # 处理 (B, 1, C, H, W)
        x = self.proj(x)

        x_l, x_h = self.msfd(x)

        # 2. 独立增强
        # x_h = self.adpe(x_h)
        x_h = x_h + self.adpe_scale * (self.adpe(x_h) - x_h)
        x_l = self.bssca(x_l)

        return self.frequency_guided_semantic_recomposition(x_h, x_l)

    def frequency_guided_semantic_recomposition(self, x_h, x_l):
        """Frequency-guided semantic recomposition (FSR), as defined in the paper."""
        gate_w = self.fsr_gate(x_h + x_l)
        fused = self.fsr_high_frequency_weight * gate_w * x_h + (1 - self.fsr_high_frequency_weight * gate_w) * x_l
        return fused


# ---------------------------------------------------------------------
# Paper module names: MSFD, ADPE, BSSCA and FSR
# ---------------------------------------------------------------------

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = FCDSP(band=128, semantic_dim=128, num_stages=3).to(device)
    input = torch.rand(1, 128, 64, 64).to(device)

    out_data = net(input)
    print("output shape:", out_data.shape)
    print('# parameters(M): {:.3f}'.format(sum(param.numel() for param in net.parameters()) / 1e6))

    from thop import profile

    macs, params = profile(net, inputs=(input,))
    print(f"Params(M): {params / (1000 ** 2):.3f} | FLOPs(G): {macs / (1000 ** 3):.3f}")
