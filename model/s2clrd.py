import torch
import torch.nn as nn
import math
from model.CSPS import CSPS
from model.FCDSP import FCDSP
import torch.nn.functional as F
from functools import partial
from typing import Callable
import torch.nn.init as init

try:
    from timm.models.layers import DropPath, trunc_normal_
except ImportError:
    class DropPath(nn.Module):
        def __init__(self, drop_prob=0.):
            super().__init__()
            self.drop_prob = float(drop_prob)

        def forward(self, x):
            if not self.training or self.drop_prob == 0.:
                return x
            keep_prob = 1. - self.drop_prob
            if keep_prob <= 0.:
                return torch.zeros_like(x)
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            mask = x.new_empty(shape).bernoulli_(keep_prob)
            return x * mask / keep_prob
    def trunc_normal_(tensor, mean=0., std=1.):
        return nn.init.trunc_normal_(tensor, mean=mean, std=std)

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except ImportError as exc:
    raise ImportError(
        "S2C-LRD requires the real mamba_ssm selective-scan backend. "
        "Install a Mamba build compatible with your PyTorch/CUDA environment."
    ) from exc

try:
    from einops import repeat
except ImportError:
    def repeat(x, pattern, **axes):
        if pattern == "n -> d n":
            return x.unsqueeze(0).expand(axes["d"], -1)
        if pattern == "d n -> r d n":
            return x.unsqueeze(0).expand(axes["r"], -1, -1)
        if pattern == "n1 -> r n1":
            return x.unsqueeze(0).expand(axes["r"], -1)
        raise NotImplementedError(f"Unsupported repeat pattern: {pattern}")


"""
Scale-semantic-controlled Latent Residual Diffusion Network (S2C-LRD).
FCDSP and CSPS provide semantic and proxy priors. SSDR regulates diffusion,
and PLDR performs proxy-confidence-guided latent denoising reconstruction.
"""

# =========================================================
# 1. 扩散模型基础组件 (保持不变)
# =========================================================
class SinusoidalPosEmbed(nn.Module):
    """扩散时间步的正弦位置编码"""
    def __init__(self, dim, scale=1.0):
        super().__init__()
        self.dim = dim
        self.scale = scale

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * self.scale * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class DiscreteDDPMScheduler(nn.Module):
    """DDPM 扩散调度器  负责计算扩散过程的噪声调度  前向扩散 反向去噪  速度目标计算等"""
    def __init__(self, num_train_timesteps=100, beta_start=0.0001, beta_end=0.02):
        super().__init__()
        self.num_train_timesteps = num_train_timesteps
        betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer('betas', betas)

    def get_noise_schedule(self, t, shape):
        sqrt_alpha = self.sqrt_alphas_cumprod[t].reshape(-1, *([1] * (len(shape) - 1)))
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, *([1] * (len(shape) - 1)))
        return sqrt_alpha, sqrt_one_minus_alpha

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha, sqrt_sigma = self.get_noise_schedule(t, x0.shape)
        return sqrt_alpha * x0 + sqrt_sigma * noise, noise

    def get_velocity_target(self, x0, noise, t):
        sqrt_alpha, sqrt_sigma = self.get_noise_schedule(t, x0.shape)
        return sqrt_alpha * noise - sqrt_sigma * x0

    def predict_velocity_from_x0(self, x_t, x0_pred, t):
        sqrt_alpha, sqrt_sigma = self.get_noise_schedule(t, x_t.shape)
        return (sqrt_alpha * x_t - x0_pred) / sqrt_sigma

    def p_sample(self, x_t, x0_pred, t, deterministic=True, noise=None):
        """
        从 x_t 采样到 x_{t-1}。

        deterministic=True:
            使用 DDIM eta=0 风格的确定性更新，推荐用于 SR 验证/测试。
        deterministic=False:
            使用标准 DDPM posterior 形式，可用于需要随机性的采样。
        """
        view_shape = (-1,) + (1,) * (x_t.ndim - 1)

        alpha_bar_t = self.alphas_cumprod[t].view(view_shape)

        # t == 0 时直接返回预测的 x0
        if t.min().item() == 0:
            return x0_pred

        alpha_bar_prev = self.alphas_cumprod[t - 1].view(view_shape)

        # 根据 x_t 和 x0_pred 反推出 eps_pred
        eps_pred = (x_t - torch.sqrt(alpha_bar_t) * x0_pred) / torch.sqrt(
            torch.clamp(1.0 - alpha_bar_t, min=1e-8)
        )

        if deterministic:
            # DDIM eta=0: 不额外注入随机噪声
            x_prev = (
                    torch.sqrt(alpha_bar_prev) * x0_pred
                    + torch.sqrt(torch.clamp(1.0 - alpha_bar_prev, min=1e-8)) * eps_pred
            )
            return x_prev

        # 标准 DDPM posterior sampling
        if noise is None:
            noise = torch.randn_like(x_t)

        beta_t = self.betas[t].view(view_shape)
        alpha_t = 1.0 - beta_t

        mean = (1.0 / torch.sqrt(alpha_t)) * (
                x_t - beta_t / torch.sqrt(torch.clamp(1.0 - alpha_bar_t, min=1e-8)) * eps_pred
        )

        posterior_var = beta_t * (1.0 - alpha_bar_prev) / torch.clamp(
            1.0 - alpha_bar_t, min=1e-8
        )
        posterior_var = torch.clamp(posterior_var, min=1e-20)

        return mean + torch.sqrt(posterior_var) * noise

def round_scale_interpolate(img, scale_factor):
    # 获取原始尺寸
    _, _, h, w = img.shape
    # 将 scale_factor 转换为 float 类型
    if isinstance(scale_factor, torch.Tensor):
        scale_factor = scale_factor.item()
    # 计算新尺寸并四舍五入
    new_h = round(h * scale_factor)
    new_w = round(w * scale_factor)
    # 使用计算后的尺寸进行插值
    return F.interpolate(img, size=(new_h, new_w), mode='bicubic', align_corners=False)

# 轻量级自编码器 将图像映射到隐空间再重建
class LightweightAutoencoder(nn.Module):
    """Shared lightweight encoder and decoder for the latent base and residual."""
    def __init__(self, in_channels, latent_channels):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, latent_channels, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(latent_channels, latent_channels, 3, 1, 1)
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, latent_channels, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(latent_channels, in_channels, 3, 1, 1)
        )
    def encode(self, x): return self.encoder(x)
    def decode(self, z): return self.decoder(z)


# =========================================================
# 2. 去噪器与解耦语义模块 (已修改)
# =========================================================
class LabelMappingHead(nn.Module):
    """Stage-I label-mapping head for semantic supervision of FCDSP."""
    def __init__(self, sem_dim, num_classes):
        super().__init__()
        self.mapper = nn.Conv2d(sem_dim, num_classes, kernel_size=1)

    def forward(self, f_sem):
        return self.mapper(f_sem)


class FourierScaleEmbedding(nn.Module):
    """Fourier scale embedding shared by the diffusion controller and denoiser."""
    def __init__(self, dim=128):
        super().__init__()
        self.dim = dim

    def forward(self, scale, batch_size, device):
        if isinstance(scale, torch.Tensor):
            scale_tensor = scale.to(device=device, dtype=torch.float32).reshape(-1, 1)
            if scale_tensor.shape[0] == 1:
                scale_tensor = scale_tensor.repeat(batch_size, 1)
        else:
            scale_tensor = torch.full((batch_size, 1), float(scale), device=device)

        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=device, dtype=torch.float32)
            * -(math.log(10000.0) / max(half - 1, 1))
        )
        emb = scale_tensor * freqs[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class SSDR(nn.Module):
    """Scale-semantic diffusion regulation (SSDR): joint scale-semantic control signals."""
    def __init__(self, sem_dim, time_dim=128, scale_dim=128, noise_strength=0.20):
        super().__init__()
        self.noise_strength = noise_strength
        self.scale_to_sem = nn.Sequential(
            nn.Linear(scale_dim, sem_dim),
            nn.SiLU(),
            nn.Linear(sem_dim, sem_dim)
        )
        self.scale_to_time = nn.Sequential(
            nn.Linear(scale_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

        self.noise_map = nn.Sequential(
            nn.Conv2d(sem_dim * 2, sem_dim, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(sem_dim, 1, 1),
            nn.Tanh()
        )
        self.cond_gate = nn.Sequential(
            nn.Conv2d(sem_dim * 2, sem_dim, 1),
            nn.Sigmoid()
        )
        self.residual_gate = nn.Sequential(
            nn.Conv2d(sem_dim * 2, sem_dim, 1),
            nn.Sigmoid()
        )
        self.high_freq_gate = nn.Sequential(
            nn.Conv2d(sem_dim * 2, sem_dim, 1),
            nn.Sigmoid()
        )
        self.time_bias = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(sem_dim * 2, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )

    def forward(self, z_semantic, scale_emb):
        B, _, H, W = z_semantic.shape
        scale_sem = self.scale_to_sem(scale_emb).view(B, -1, 1, 1).expand(-1, -1, H, W)
        joint = torch.cat([z_semantic, scale_sem], dim=1)

        noise_scale = 1.0 + self.noise_strength * self.noise_map(joint)
        return {
            "noise_scale": noise_scale,
            "cond_gate": self.cond_gate(joint),
            "residual_gate": self.residual_gate(joint),
            "high_freq_gate": self.high_freq_gate(joint),
            "time_bias": self.time_bias(joint) + self.scale_to_time(scale_emb)
        }


# =========================================================
# 3. PLDR: proxy-confidence-guided latent denoising reconstruction
# =========================================================
class AGCA(nn.Module):
    """Adaptive graph channel attention (AGCA)."""
    def __init__(self, in_channel, ratio=4):
        super().__init__()
        hide_channel = max(in_channel // ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1 = nn.Conv2d(in_channel, hide_channel, kernel_size=1, bias=False)
        self.softmax = nn.Softmax(2)
        self.register_buffer('A0', torch.eye(hide_channel), persistent=False)
        self.A2 = nn.Parameter(torch.zeros((hide_channel, hide_channel)), requires_grad=True)
        init.constant_(self.A2, 1e-6)
        self.conv2 = nn.Conv1d(1, 1, kernel_size=1, bias=False)
        self.conv3 = nn.Conv1d(1, 1, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.conv4 = nn.Conv2d(hide_channel, in_channel, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv1(y)
        B, C, _, _ = y.size()
        y = y.flatten(2).transpose(1, 2)
        A1 = self.softmax(self.conv2(y)).expand(B, C, C)
        A = (self.A0 * A1) + self.A2
        y = torch.matmul(y, A)
        y = self.relu(self.conv3(y))
        y = y.transpose(1, 2).view(-1, C, 1, 1)
        y = self.sigmoid(self.conv4(y))
        return x * y


class ChannelDependencyRecalibration(nn.Module):
    """Channel-dependency recalibration using AGCA."""
    def __init__(self, num_feat, compress_ratio=3):
        super().__init__()
        hidden = max(num_feat // compress_ratio, 1)
        self.layers = nn.Sequential(
            nn.Conv2d(num_feat, hidden, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(hidden, num_feat, 3, 1, 1),
            AGCA(num_feat, ratio=4)
        )

    def forward(self, x):
        return self.layers(x)


class MultiScaleLocalEnhancement(nn.Module):
    """Parallel 1x1, 3x3 and 5x5 convolutions for multiscale local enhancement."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, padding=0)
        self.conv3 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=5, padding=2)
        self.relu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.bn3 = nn.BatchNorm2d(hidden_dim)
        self.bn5 = nn.BatchNorm2d(hidden_dim)

    def forward(self, x):
        out1 = self.bn1(self.relu(self.conv1(x)))
        out2 = self.bn3(self.relu(self.conv3(x)))
        out3 = self.bn5(self.relu(self.conv5(x)))
        return out1 + out2 + out3


class DirectionalStateSpaceScan(nn.Module):
    """Four-direction selective state-space scan used inside PLDR. Adapted from MambaHSISR."""
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=3,
            expand=2.,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
            **kwargs,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)
        self.selective_scan = selective_scan_fn
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1,
                dt_init_floor=1e-4, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32, device=device), "n -> d n", d=d_inner).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor):
        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = torch.stack([
            x.view(B, -1, L),
            torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)
        ], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)

        out_y = self.selective_scan(
            xs, dts, As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
        y1, y2, y3, y4 = self.forward_core(x)
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class DirectionalStateSpaceDenoisingUnit(nn.Module):
    """Direction-selective state-space denoising unit with local enhancement and channel recalibration."""
    def __init__(
            self,
            hidden_dim: int,
            drop_path: float = 0.,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0.,
            d_state: int = 16,
            expand: float = 2.,
    ):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.directional_state_space = DirectionalStateSpaceScan(d_model=hidden_dim, d_state=d_state, expand=expand, dropout=attn_drop_rate)
        self.drop_path = DropPath(drop_path)
        self.skip_scale = nn.Parameter(torch.ones(hidden_dim))
        self.channel_recalibration = ChannelDependencyRecalibration(hidden_dim)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.skip_scale2 = nn.Parameter(torch.ones(hidden_dim))
        self.local_enhancement = MultiScaleLocalEnhancement(hidden_dim)

    def forward(self, input, x_size):
        B, L, C = input.shape
        input = input.view(B, x_size[0], x_size[1], C).contiguous()
        x = self.ln_1(input)
        x = input * self.skip_scale + self.drop_path(self.directional_state_space(x))
        x = self.local_enhancement(x.permute(0, 3, 1, 2).contiguous())
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x * self.skip_scale2 + self.channel_recalibration(
            self.ln_2(x).permute(0, 3, 1, 2).contiguous()
        ).permute(0, 2, 3, 1).contiguous()
        return x.view(B, -1, C).contiguous()


class TemporalModulation(nn.Module):
    """Temporal scale-shift modulation of latent denoising features."""
    def __init__(self, time_dim, feat_dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, feat_dim * 2))

    def forward(self, x, t_emb):
        scale_shift = self.mlp(t_emb)
        scale, shift = scale_shift.chunk(2, dim=1)
        return x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]


class PLDRDenoiser(nn.Module):
    """Direction-selective state-space denoising backbone inside PLDR.

    PLDR also uses proxy-confidence-aware conditioning and residual refinement
    implemented by S2CLRD.pldr_prior_conditioning and pldr_residual_refinement.
    """
    def __init__(
            self,
            channels,
            time_dim=128,
            denoiser_feats=256,
            n_blocks=4,
            d_state=16,
            mlp_ratio=2.,
            drop_path_rate=0.05,
            **kwargs,
    ):
        super().__init__()
        self.denoiser_feats = denoiser_feats
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim)
        )
        self.head = nn.Conv2d(channels, denoiser_feats, 3, 1, 1)
        self.time_mod1 = TemporalModulation(time_dim, denoiser_feats)
        dpr = torch.linspace(0, drop_path_rate, n_blocks).tolist() if n_blocks > 1 else [drop_path_rate]
        self.blocks = nn.ModuleList([
            DirectionalStateSpaceDenoisingUnit(
                hidden_dim=denoiser_feats,
                drop_path=dpr[i],
                d_state=d_state,
                expand=mlp_ratio,
            )
            for i in range(n_blocks)
        ])
        self.norm = nn.LayerNorm(denoiser_feats)
        self.fusion = nn.Conv2d(denoiser_feats, denoiser_feats, 3, 1, 1)
        self.time_mod2 = TemporalModulation(time_dim, denoiser_feats)
        self.tail = nn.Conv2d(denoiser_feats, channels, 3, 1, 1)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, t_emb):
        t_emb = self.time_mlp(t_emb)
        x = self.head(x)
        residual = x
        x = self.time_mod1(x, t_emb)
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        x_size = (H, W)
        for blk in self.blocks:
            tokens = blk(tokens, x_size)
        tokens = self.norm(tokens)
        x = tokens.transpose(1, 2).view(B, C, H, W).contiguous()
        x = self.fusion(x)
        x = self.time_mod2(x, t_emb)
        x = x + residual
        return self.tail(x)


# =========================================================
# 4. Complete S2C-LRD model

#chikusei noise_strength=0.20
# =========================================================
class S2CLRD(nn.Module):
    """Scale-semantic-controlled Latent Residual Diffusion Network (S2C-LRD)."""
    def __init__(self, in_channels, latent_dim=128, num_classes=16, noise_strength=0.20, denoiser_feats=256):
        super().__init__()
        self.latent_dim = latent_dim
        self.denoiser_feats = denoiser_feats
        # 语义条件开关：True  -> 使用冻结语义条件（当前默认版本）False -> 纯扩散对照版，不使用语义条件
        self.use_semantic_condition = True

        # ==================== 解耦语义分支 ====================
        self.fcdsp = FCDSP(in_channels, semantic_dim=latent_dim)
        self.label_mapping_head = LabelMappingHead(sem_dim=latent_dim, num_classes=num_classes)

        # ==================== 超分重建分支 ====================
        self.autoencoder = LightweightAutoencoder(in_channels, latent_dim)
        self.csps = CSPS(in_channels)

        # ==================== 扩散模块 ====================
        self.timestep_embedding = SinusoidalPosEmbed(128)
        self.scale_embedding = FourierScaleEmbedding(128)
        self.scheduler = DiscreteDDPMScheduler()

        # ==================== 条件融合模块 ====================
        self.condition_fusion_projection = nn.Conv2d(latent_dim * 3, latent_dim, 1, 1, 0)
        self.ssdr = SSDR(
            sem_dim=latent_dim,
            time_dim=128,
            scale_dim=128,
            noise_strength=noise_strength
        )
        self.proxy_confidence_head = nn.Sequential(
            nn.Conv2d(latent_dim * 2, latent_dim, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(latent_dim, 1, 1),
            nn.Sigmoid()
        )

        # ==================== 扩散去噪主干 ====================
        self.pldr_denoiser = PLDRDenoiser(
            channels=latent_dim,
            time_dim=128,
            denoiser_feats=denoiser_feats,
            n_blocks=4,
            d_state=16,
            mlp_ratio=2.0,
            drop_path_rate=0.05
        )




    # ---------------------------------------------------------
    # 新增核心接口：设置训练状态
    # ---------------------------------------------------------
    def set_training_phase(self, current_epoch, phase1_epochs):
        if current_epoch < phase1_epochs:
            # -------- Phase1: 只训练语义模块 --------
            self.fcdsp.set_freeze(False)
            self.fcdsp.train()
            self.label_mapping_head.train()
            for p in self.label_mapping_head.parameters():
                p.requires_grad = True

            for p in self.autoencoder.parameters():
                p.requires_grad = False
            for p in self.csps.parameters():
                p.requires_grad = False
            for p in self.condition_fusion_projection.parameters():
                p.requires_grad = False
            for p in self.ssdr.parameters():
                p.requires_grad = False
            for p in self.proxy_confidence_head.parameters():
                p.requires_grad = False
            for p in self.pldr_denoiser.parameters():
                p.requires_grad = False

        else:
            # -------- Phase2: 冻结语义模块，只训练 SR 扩散模块 --------
            self.fcdsp.set_freeze(True)
            self.fcdsp.eval()
            self.label_mapping_head.eval()
            for p in self.label_mapping_head.parameters():
                p.requires_grad = False

            for p in self.autoencoder.parameters():
                p.requires_grad = True
            for p in self.csps.parameters():
                p.requires_grad = True
            for p in self.condition_fusion_projection.parameters():
                p.requires_grad = True
            for p in self.ssdr.parameters():
                p.requires_grad = True
            for p in self.proxy_confidence_head.parameters():
                p.requires_grad = True
            for p in self.pldr_denoiser.parameters():
                p.requires_grad = True

    # ---------------------------------------------------------
    # 新增接口：阶段一专用前向传播 (高效)
    # ---------------------------------------------------------
    def set_semantic_condition(self, enabled: bool):
        self.use_semantic_condition = enabled

    def get_semantic_input(self, lr_patch, scale):
        # 语义模块统一只吃 bicubic(LR)
        return round_scale_interpolate(lr_patch, scale)

    def forward_semantic_train(self, lr_patch, scale):
        # Phase1: 正常训练语义模块
        x_sem = self.get_semantic_input(lr_patch, scale)
        z_semantic = self.fcdsp(x_sem)
        y_pred = self.label_mapping_head(z_semantic)
        return x_sem, z_semantic, y_pred

    @torch.no_grad()
    def extract_frozen_semantic(self, lr_patch, scale):
        # Phase2 / sample: 固定语义模块，只提特征，不回传梯度
        self.fcdsp.eval()
        self.label_mapping_head.eval()

        x_sem = self.get_semantic_input(lr_patch, scale)
        z_semantic = self.fcdsp(x_sem).detach()
        return x_sem, z_semantic

    def forward_phase1(self, lr_patch, scale):
        x_sem, z_semantic, y_pred = self.forward_semantic_train(lr_patch, scale)
        return {"y_pred": y_pred, "x_sem": x_sem}

    def get_scale_embedding(self, scale, batch_size, device):
        return self.scale_embedding(scale, batch_size=batch_size, device=device)

    def get_diffusion_control(self, z_semantic, scale):
        scale_emb = self.get_scale_embedding(scale, z_semantic.shape[0], z_semantic.device)
        if self.use_semantic_condition:
            return self.ssdr(z_semantic, scale_emb)

        B, C, H, W = z_semantic.shape
        device = z_semantic.device
        return {
            "noise_scale": torch.ones(B, 1, H, W, device=device, dtype=z_semantic.dtype),
            "cond_gate": torch.ones_like(z_semantic),
            "residual_gate": torch.ones_like(z_semantic),
            "high_freq_gate": torch.ones_like(z_semantic),
            "time_bias": torch.zeros(B, 128, device=device, dtype=z_semantic.dtype)
        }

    def q_sample_semantic_controlled(self, x0, t, control, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)

        sqrt_alpha, sqrt_sigma = self.scheduler.get_noise_schedule(t, x0.shape)
        sigma = sqrt_sigma * control["noise_scale"]
        z_t = sqrt_alpha * x0 + sigma * noise
        return z_t, noise, sigma

    def get_controlled_velocity_target(self, x0, noise, t, sigma):
        sqrt_alpha, _ = self.scheduler.get_noise_schedule(t, x0.shape)
        return sqrt_alpha * noise - sigma * x0

    def predict_controlled_velocity_from_x0(self, x_t, x0_pred, t, sigma):
        sqrt_alpha, _ = self.scheduler.get_noise_schedule(t, x_t.shape)
        return (sqrt_alpha * x_t - x0_pred) / torch.clamp(sigma, min=1e-8)

    def p_sample_semantic_controlled(self, x_t, x0_pred, t, control, deterministic=True, noise=None):
        view_shape = (-1,) + (1,) * (x_t.ndim - 1)
        alpha_bar_t = self.scheduler.alphas_cumprod[t].view(view_shape)

        if t.min().item() == 0:
            return x0_pred

        alpha_bar_prev = self.scheduler.alphas_cumprod[t - 1].view(view_shape)
        sigma_t = torch.sqrt(torch.clamp(1.0 - alpha_bar_t, min=1e-8)) * control["noise_scale"]
        sigma_prev = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev, min=1e-8)) * control["noise_scale"]
        eps_pred = (x_t - torch.sqrt(alpha_bar_t) * x0_pred) / torch.clamp(sigma_t, min=1e-8)

        x_prev = torch.sqrt(alpha_bar_prev) * x0_pred + sigma_prev * eps_pred
        if deterministic:
            return x_prev

        if noise is None:
            noise = torch.randn_like(x_t)
        beta_t = self.scheduler.betas[t].view(view_shape)
        return x_prev + torch.sqrt(torch.clamp(beta_t, min=1e-20)) * control["noise_scale"] * noise

    def get_proxy_confidence(self, z_proxy, z_semantic):
        if not self.use_semantic_condition:
            return torch.ones(
                z_proxy.shape[0],
                1,
                z_proxy.shape[2],
                z_proxy.shape[3],
                device=z_proxy.device,
                dtype=z_proxy.dtype
            )
        return self.proxy_confidence_head(torch.cat([z_proxy, z_semantic], dim=1))

    def pldr_prior_conditioning(self, z_t, z_proxy, z_semantic, control, proxy_confidence):
        z_proxy = z_proxy * control["cond_gate"] * proxy_confidence
        z_semantic = z_semantic * control["cond_gate"]
        z_input = torch.cat([z_t, z_proxy, z_semantic], dim=1)
        return self.condition_fusion_projection(z_input)

    def pldr_residual_refinement(self, z0_res_pred, control, proxy_confidence):
        # residual_gain = 1.0 + 0.10 * (control["residual_gate"] - 0.5)
        # high_freq_gain = 1.0 + 0.20 * (1.0 - proxy_confidence) * control["high_freq_gate"]
        residual_gain = 1.0 + 0.05 * (control["residual_gate"] - 0.5)
        high_freq_gain = 1.0 + 0.10 * (1.0 - proxy_confidence) * control["high_freq_gate"]
        return z0_res_pred * residual_gain * high_freq_gain

    # ---------------------------------------------------------
    # 原有的完整前向传播 (用于阶段二训练)
    # ---------------------------------------------------------
    def forward(self, lr_patch, hr_patch, scale, t):
        # 0. 准备低频基底特征
        lms = round_scale_interpolate(lr_patch, scale)
        lms_ae = self.autoencoder.encode(lms)

        # 1. SR 主支路保持原来的上采样模块，不变
        sr_proxy_pixel = self.csps(lr_patch, scale)
        z_proxy = self.autoencoder.encode(sr_proxy_pixel)

        # 2. 语义条件可切换：
        #    True  -> 使用冻结语义条件
        #    False -> 使用全零语义占位，做纯扩散对照实验
        if self.use_semantic_condition:
            _, z_semantic = self.extract_frozen_semantic(lr_patch, scale)
        else:
            z_semantic = torch.zeros_like(z_proxy)
        control = self.get_diffusion_control(z_semantic, scale)
        proxy_confidence = self.get_proxy_confidence(z_proxy, z_semantic)

        y_pred = None

        # 3. HR 编码
        z0_hr_gt_absolute = self.autoencoder.encode(hr_patch)
        hr_ae_recon = self.autoencoder.decode(z0_hr_gt_absolute)

        # 4. 计算隐空间高频残差
        z0_hr_res = (z0_hr_gt_absolute - lms_ae) * control["high_freq_gate"]

        # 5. 前向扩散（对残差加噪）
        z_t, noise, sigma = self.q_sample_semantic_controlled(z0_hr_res, t, control)

        # 6. 条件融合
        t_emb = self.timestep_embedding(t) + control["time_bias"]
        z_input = self.pldr_prior_conditioning(z_t, z_proxy, z_semantic, control, proxy_confidence)

        # 7. 去噪
        z0_res_pred = self.pldr_denoiser(z_input, t_emb)
        z0_res_pred = self.pldr_residual_refinement(z0_res_pred, control, proxy_confidence)

        # 8. Velocity 目标
        v_target = self.get_controlled_velocity_target(z0_hr_res, noise, t, sigma)
        v_pred = self.predict_controlled_velocity_from_x0(z_t, z0_res_pred, t, sigma)

        # 9. 解码重建
        z0_absolute_pred = z0_res_pred + lms_ae
        hr_img_pred = self.autoencoder.decode(z0_absolute_pred)

        return {
            "v_pred": v_pred,
            "v_target": v_target,
            "hr_pred": hr_img_pred,
            "y_pred": y_pred,
            "sr_proxy": sr_proxy_pixel,
            "hr_ae_recon": hr_ae_recon,
            "diffusion_control": control,
            "proxy_confidence": proxy_confidence,
            "z_residual_gt": z0_hr_res,
            "z_residual_pred": z0_res_pred
        }

    # ---------------------------------------------------------
    # 推理采样 (保持不变)
    # ---------------------------------------------------------
    @torch.no_grad()
    def sample(self, lr_patch, scale, num_steps=100, deterministic=True):
        """
        推理采样。
        deterministic=True:
            推荐默认值，使用确定性 DDIM 采样，适合 PSNR/SSIM/SAM 评价。
        deterministic=False:
            使用随机 DDPM posterior 采样。
        """
        B = lr_patch.size(0)
        device = lr_patch.device

        # 0. 准备低频基底特征
        lms = round_scale_interpolate(lr_patch, scale)
        lms_ae = self.autoencoder.encode(lms)

        # 1. SR proxy 条件
        sr_proxy_pixel = self.csps(lr_patch, scale)
        z_proxy = self.autoencoder.encode(sr_proxy_pixel)

        # 2. 固定语义条件
        if self.use_semantic_condition:
            _, z_semantic = self.extract_frozen_semantic(lr_patch, scale)
        else:
            z_semantic = torch.zeros_like(z_proxy)

        # 3. 初始化隐空间残差噪声
        _, _, HR_H, HR_W = lms_ae.shape
        z_t = torch.randn(
            B,
            self.latent_dim,
            HR_H,
            HR_W,
            device=device
        )

        # 4. 采样步数映射
        # 如果 num_steps < 训练扩散步数，则均匀跳步采样
        total_steps = self.scheduler.num_train_timesteps

        if num_steps >= total_steps:
            timesteps = list(range(total_steps - 1, -1, -1))
        else:
            timesteps = torch.linspace(
                total_steps - 1,
                0,
                steps=num_steps,
                device=device
            ).long().tolist()

        # 去重，防止小步数时重复 timestep
        timesteps = sorted(list(set(timesteps)), reverse=True)
        control = self.get_diffusion_control(z_semantic, scale)
        proxy_confidence = self.get_proxy_confidence(z_proxy, z_semantic)

        for step in timesteps:
            t = torch.full((B,), step, device=device, dtype=torch.long)
            t_emb = self.timestep_embedding(t) + control["time_bias"]

            z_input = self.pldr_prior_conditioning(z_t, z_proxy, z_semantic, control, proxy_confidence)

            z0_res_pred = self.pldr_denoiser(z_input, t_emb)
            z0_res_pred = self.pldr_residual_refinement(z0_res_pred, control, proxy_confidence)

            z_t = self.p_sample_semantic_controlled(
                x_t=z_t,
                x0_pred=z0_res_pred,
                t=t,
                control=control,
                deterministic=deterministic
            )

        # 5. 残差隐变量 + 低频基底，再解码
        z0_absolute_final = z_t + lms_ae
        hr_img = self.autoencoder.decode(z0_absolute_final)

        return hr_img


# =========================================================
# 5. 数据集适配函数 (保持不变)
# =========================================================
def s2clrd(dataset, latent_dim=120, denoiser_feats=256):
    model = None
    if dataset == 'chikusei':
        model = S2CLRD(in_channels=128, latent_dim=latent_dim, denoiser_feats=denoiser_feats, num_classes=19)
    elif dataset == 'gf5b':
        model = S2CLRD(in_channels=150, latent_dim=latent_dim, denoiser_feats=denoiser_feats, num_classes=19)
    elif dataset == 'zy1f':
        model = S2CLRD(in_channels=76, latent_dim=latent_dim, denoiser_feats=denoiser_feats, num_classes=19)
    elif dataset == 'houston':
        model = S2CLRD(in_channels=50, latent_dim=latent_dim, denoiser_feats=denoiser_feats, num_classes=20)
    elif dataset == 'yilang':
        model = S2CLRD(in_channels=28, latent_dim=latent_dim, denoiser_feats=denoiser_feats, num_classes=11)
    elif dataset == 'pc':
        model = S2CLRD(in_channels=102, latent_dim=latent_dim, denoiser_feats=denoiser_feats, num_classes=9)
    elif dataset == 'xiongan':
        model = S2CLRD(in_channels=256, latent_dim=latent_dim, denoiser_feats=denoiser_feats, num_classes=18)
    elif dataset == 'botswana':
        model = S2CLRD(in_channels=145, latent_dim=latent_dim, denoiser_feats=denoiser_feats, num_classes=14)
    return model


# =========================================================
# 6. 完整推理复杂度统计
# =========================================================
class _FullDDIMInferenceWrapper(nn.Module):
    """Expose the complete deterministic DDIM sampling path to THOP."""

    def __init__(self, model, scale, num_steps):
        super().__init__()
        self.model = model
        self.scale = scale
        self.num_steps = num_steps

    def forward(self, lr_patch):
        return self.model.sample(
            lr_patch,
            scale=self.scale,
            num_steps=self.num_steps,
            deterministic=True,
        )


if __name__ == "__main__":
    """
    统计 Chikusei 数据集在 scale=4 时的参数量与完整推理 FLOPs。

    说明：
    1) 参数量单位为 M。
    2) FLOPs 单位为 G，统计完整的 100 步确定性 DDIM 推理路径。
    3) 默认输入 LR patch 为 32×32；scale=4 时，对应 HR patch 为 128×128。
       如果你的论文/实验统一使用其他 patch size，只需要修改 H、W 即可。
    4) THOP 可能遗漏自定义算子、插值和部分函数式操作；所有方法比较时应统一口径。
    """
    import warnings

    # ---------------------------------------------------------
    # 1. 设备配置
    # ---------------------------------------------------------
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    # ---------------------------------------------------------
    # 2. Chikusei + scale=4 配置
    # ---------------------------------------------------------
    dataset = "chikusei"
    scale = 4
    num_steps = 1
    B, C, H, W = 1, 128, 32, 32

    model = s2clrd(dataset=dataset).to(device)
    model.eval()

    lr = torch.randn(B, C, H, W, device=device)

    # ---------------------------------------------------------
    # 3. 参数量统计，单位 M
    # ---------------------------------------------------------
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params_m = total_params / 1e6
    trainable_params_m = trainable_params / 1e6

    # ---------------------------------------------------------
    # 4. FLOPs 统计，单位 G
    # ---------------------------------------------------------
    try:
        from thop import profile
    except ImportError as exc:
        raise ImportError(
            "未安装 thop，无法统计 FLOPs。请先运行：pip install thop"
        ) from exc

    # 包装 sample()，使 THOP 累计一次条件准备、100 次去噪和一次最终解码。
    inference_model = _FullDDIMInferenceWrapper(
        model=model,
        scale=scale,
        num_steps=num_steps,
    ).eval()

    # THOP 对部分自定义算子、插值和函数式操作可能不会完整统计。
    with torch.no_grad():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            flops, _ = profile(
                inference_model,
                inputs=(lr,),
                verbose=False,
            )

    flops_g = flops / 1e9

    print("=" * 70)
    print("S2CLRD complexity statistics")
    print("=" * 70)
    print(f"Dataset      : {dataset}")
    print(f"Scale        : x{scale}")
    print(f"LR input     : {tuple(lr.shape)}")
    print("Sampling     : deterministic DDIM")
    print(f"DDIM steps   : {num_steps}")
    print("-" * 70)
    print(f"Params       : {total_params_m:.3f} M")
    print(f"Trainable    : {trainable_params_m:.3f} M")
    print(f"Full {num_steps}-step DDIM inference FLOPs: {flops_g:.3f} G")
    print("=" * 70)
