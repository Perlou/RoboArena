"""latent 后端的世界模型：卷积自编码器 + 隐空间动作条件时空因果 Transformer + 任务判定头。

设计要点：
- 3 级步长 2 下采样（8× 下采样：96×96 → 12×12，32×32 → 4×4），保留足够的空间精度以重建细小前景目标。
- 全部使用 GroupNorm / LayerNorm（不用 BatchNorm），保证批量推理与逐个推理数值一致（FR-W3）。
- 动力学模块采用分解式时空注意力（时间因果注意力 + 帧内空间注意力）与 AdaLN-Zero 动作调制，
  加上零初始化残差输出（z_{t+1} = z_t + Δz），计算量小且静态背景不易随自回归展开漂移。
- 任务判定头拼接二维坐标网格（CoordConv）与空间 softmax，保留空间位置信息；
  对任务声明的周期性角度维度（TaskSpec.angle_fields）用 (sin, cos) 回归再经 atan2 折回 (-π, π]。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from roboarena.core.errors import ConfigError
from roboarena.tasks.api import TaskSpec

DOWNSAMPLE = 8  # 3 层步长为 2 的下采样：96→12、32→4

LATENT_PARAMS = (
    "context_frames",
    "latent_channels",
    "ae_width",
    "d_model",
    "n_heads",
    "n_layers",
    "readout_hidden",
    "use_success_head",
    "latent_bound",
)


def _num_groups(channels: int) -> int:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


def _gn(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(_num_groups(channels), channels)


class ResBlock(nn.Module):
    """3×3 残差卷积块（GroupNorm + SiLU）。"""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _gn(in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            _gn(out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )
        self.skip: nn.Module = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.skip(x) + self.net(x)


def _downsample_factor(frame_shape: tuple[int, int, int]) -> int:
    """小分辨率（≤64）用 4× 下采样（32→8），常规分辨率用 8×（96→12）。"""
    h, w, _ = frame_shape
    return 4 if min(h, w) <= 64 else 8


class ConvEncoder(nn.Module):
    """[B, 3, H, W]（取值 0–1）→ [B, C, H/ds, W/ds] float32（逐格点软限幅到 [-4, 4]，保持平移等变）。"""

    def __init__(self, width: int, latent_channels: int, downsample: int) -> None:
        super().__init__()
        w1, w2, w3 = width, width * 2, width * 4
        layers: list[nn.Module] = [
            nn.Conv2d(3, w1, 4, stride=2, padding=1),  # /2
            nn.SiLU(),
            nn.Conv2d(w1, w2, 4, stride=2, padding=1),  # /4
            nn.SiLU(),
        ]
        top_ch = w2
        if downsample == 8:
            layers += [
                nn.Conv2d(w2, w3, 4, stride=2, padding=1),  # /8
                nn.SiLU(),
            ]
            top_ch = w3
        layers += [
            nn.Conv2d(top_ch, top_ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(top_ch, latent_channels, 3, padding=1),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return 4.0 * torch.tanh(self.net(x - 0.5) / 4.0)


class ConvDecoder(nn.Module):
    """[B, C, H/ds, W/ds] float32 → [B, 3, H, W] float32（线性输出，纯白/纯黑背景上梯度不饱和）。"""

    def __init__(self, latent_channels: int, width: int, downsample: int) -> None:
        super().__init__()
        w1, w2, w3 = width, width * 2, width * 4
        top_ch = w3 if downsample == 8 else w2
        layers: list[nn.Module] = [
            nn.Conv2d(latent_channels, top_ch, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(top_ch, top_ch, 3, padding=1),
            nn.SiLU(),
        ]
        if downsample == 8:
            layers += [
                nn.ConvTranspose2d(w3, w2, 4, stride=2, padding=1),  # ×2 (/4)
                nn.SiLU(),
            ]
        layers += [
            nn.ConvTranspose2d(w2, w1, 4, stride=2, padding=1),  # ×4 (/2)
            nn.SiLU(),
            nn.ConvTranspose2d(w1, 3, 4, stride=2, padding=1),  # ×8 (full)
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z) + 0.5


class STAdaLNBlock(nn.Module):
    """分解式时空因果 Transformer 层（时间因果注意力 → 帧内空间注意力 → MLP），每路带 AdaLN-Zero 动作调制。"""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm_t = nn.LayerNorm(d_model, elementwise_affine=False)
        self.qkv_t = nn.Linear(d_model, 3 * d_model)
        self.proj_t = nn.Linear(d_model, d_model)

        self.norm_s = nn.LayerNorm(d_model, elementwise_affine=False)
        self.qkv_s = nn.Linear(d_model, 3 * d_model)
        self.proj_s = nn.Linear(d_model, d_model)

        self.norm_m = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

        # 9 路调制（时间、空间、MLP 各 shift/scale/gate），零初始化使每层起点接近恒等映射
        ada_proj = nn.Linear(d_model, 9 * d_model)
        nn.init.zeros_(ada_proj.weight)
        nn.init.zeros_(ada_proj.bias)
        self.ada = nn.Sequential(nn.SiLU(), ada_proj)

    def _attn(
        self,
        qkv_layer: nn.Linear,
        proj_layer: nn.Linear,
        x: Tensor,
        *,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        """x [N, L, D] → [N, L, D]。"""
        n, length, d = x.shape
        qkv = qkv_layer(x).reshape(n, length, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k_t, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k_t, v, attn_mask=attn_mask)
        return proj_layer(out.transpose(1, 2).reshape(n, length, d))

    def forward(self, x: Tensor, cond: Tensor, temporal_mask: Tensor) -> Tensor:
        """x [B, K, S, D], cond [B, K, D], temporal_mask [K, K] bool → [B, K, S, D]。"""
        b, k, s, d = x.shape
        sh_t, sc_t, g_t, sh_s, sc_s, g_s, sh_m, sc_m, g_m = self.ada(cond).unsqueeze(2).chunk(9, dim=-1)

        # 1) 时间因果注意力（每个空间格点独立沿时间维关注 0..t）
        ht = self.norm_t(x) * (1.0 + sc_t) + sh_t  # [B, K, S, D]
        ht_in = ht.permute(0, 2, 1, 3).reshape(b * s, k, d)
        ht_out = self._attn(self.qkv_t, self.proj_t, ht_in, attn_mask=temporal_mask)
        x = x + g_t * ht_out.reshape(b, s, k, d).permute(0, 2, 1, 3)

        # 2) 帧内空间注意力（每一帧内部所有空间格点全连通）
        hs = self.norm_s(x) * (1.0 + sc_s) + sh_s  # [B, K, S, D]
        hs_in = hs.reshape(b * k, s, d)
        hs_out = self._attn(self.qkv_s, self.proj_s, hs_in)
        x = x + g_s * hs_out.reshape(b, k, s, d)

        # 3) 前馈网络
        hm = self.norm_m(x) * (1.0 + sc_m) + sh_m
        x = x + g_m * self.mlp(hm)
        return x


class LatentDynamics(nn.Module):
    """隐空间动作条件时空因果 Transformer：([B, K, C, h, w], [B, K, A]) → [B, C, h, w]。"""

    def __init__(
        self,
        latent_channels: int,
        grid_h: int,
        grid_w: int,
        context_frames: int,
        action_dim: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        latent_bound: float = 0.0,
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.context_frames = context_frames
        self.latent_bound = float(latent_bound)
        num_spatial = grid_h * grid_w

        self.in_proj = nn.Linear(latent_channels, d_model)
        self.spatial_pos = nn.Parameter(torch.randn(1, 1, num_spatial, d_model) * 0.02)
        self.temporal_pos = nn.Parameter(torch.randn(1, context_frames, 1, d_model) * 0.02)
        self.action_mlp = nn.Sequential(
            nn.Linear(action_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList([STAdaLNBlock(d_model, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, latent_channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # 严格因果时间掩码：[K, K] bool，下三角（含对角线）为 True
        t_idx = torch.arange(context_frames)
        self.register_buffer("temporal_mask", t_idx[:, None] >= t_idx[None, :], persistent=False)

    def forward(self, latents: Tensor, actions_norm: Tensor) -> Tensor:
        b, k, c, h, w = latents.shape
        if k != self.context_frames or (h, w) != (self.grid_h, self.grid_w):
            raise ValueError(
                f"隐状态形状为 {tuple(latents.shape)}，期望时间长度 {self.context_frames} 与空间尺寸 ({self.grid_h}, {self.grid_w})"
            )
        tokens = latents.permute(0, 1, 3, 4, 2).reshape(b, k, h * w, c)  # [B, K, S, C]
        cond = self.action_mlp(actions_norm)  # [B, K, D]
        x = self.in_proj(tokens) + self.spatial_pos + self.temporal_pos + cond.unsqueeze(2)
        mask = self.temporal_mask
        assert isinstance(mask, Tensor)
        for block in self.blocks:
            x = block(x, cond, mask)
        last_tokens = self.out_proj(self.out_norm(x[:, -1]))  # [B, S, C]
        delta = last_tokens.reshape(b, h, w, c).permute(0, 3, 1, 2)  # [B, C, h, w]
        next_z = latents[:, -1] + delta
        if self.latent_bound > 0.0:
            next_z = self.latent_bound * torch.tanh(next_z / self.latent_bound)
        return next_z


class _SpatialSoftmax2d(nn.Module):
    """[B, C, h, w] → [B, 2C]：每个通道激活的空间期望坐标（-1 到 1）。"""

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        prob = torch.softmax(x.reshape(b, c, h * w), dim=-1).reshape(b, c, h, w)
        ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype)
        ex = (prob.sum(dim=2) * xs).sum(dim=-1)
        ey = (prob.sum(dim=3) * ys).sum(dim=-1)
        return torch.cat([ex, ey], dim=1)


class TaskReadoutHead(nn.Module):
    """从单帧隐特征图 [B, C, h, w] 读出任务进度 progress（0–1）与任务声明的各标签字段。"""

    def __init__(
        self,
        latent_channels: int,
        spec: TaskSpec,
        hidden: int,
        label_stats: Mapping[str, Mapping[str, list[float]]] | None = None,
        *,
        use_success_head: bool = False,
    ) -> None:
        super().__init__()
        self.label_fields = dict(spec.label_fields)
        self.angle_fields = {k: tuple(int(i) for i in v) for k, v in spec.angle_fields.items()}
        self.use_success_head = bool(use_success_head)
        c_mid = max(latent_channels, 32)
        self.conv = nn.Sequential(
            nn.Conv2d(latent_channels + 2, c_mid, 3, padding=1),
            ResBlock(c_mid, c_mid),
            _gn(c_mid),
            nn.SiLU(),
        )
        # 空间 softmax 前接无归一化的线性投影，允许网络输出尖锐的空间注意力分布
        self.spatial_logits = nn.Conv2d(c_mid, c_mid, 1)
        self.spatial_softmax = _SpatialSoftmax2d()
        self.trunk = nn.Sequential(
            nn.Linear(4 * c_mid, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.progress_head = nn.Linear(hidden, 1)
        self.success_head: nn.Linear | None = nn.Linear(hidden, 1) if self.use_success_head else None

        self._field_meta: dict[str, tuple[int, tuple[int, ...], tuple[int, ...]]] = {}
        heads: dict[str, nn.Module] = {}
        for name, dim in sorted(self.label_fields.items()):
            ang_set = set(self.angle_fields.get(name, ()))
            lin_idx = tuple(i for i in range(dim) if i not in ang_set)
            ang_idx = tuple(sorted(ang_set))
            self._field_meta[name] = (dim, lin_idx, ang_idx)
            heads[name] = nn.Linear(hidden, len(lin_idx) + 2 * len(ang_idx))

            # 非角度维度的均值与标准差（用于归一化回归与还原到环境坐标）
            stat = (label_stats or {}).get(name)
            if stat is not None and len(stat.get("mean", ())) == dim and len(stat.get("std", ())) == dim:
                mean = torch.tensor([float(stat["mean"][i]) for i in lin_idx], dtype=torch.float32)
                std = torch.tensor([max(float(stat["std"][i]), 1e-3) for i in lin_idx], dtype=torch.float32)
            else:
                mean = torch.zeros(len(lin_idx), dtype=torch.float32)
                std = torch.ones(len(lin_idx), dtype=torch.float32)
            self.register_buffer(f"mean__{name}", mean)
            self.register_buffer(f"std__{name}", std)
        self.label_heads = nn.ModuleDict(heads)

    def _stats(self, name: str) -> tuple[Tensor, Tensor]:
        mean = getattr(self, f"mean__{name}")
        std = getattr(self, f"std__{name}")
        assert isinstance(mean, Tensor) and isinstance(std, Tensor)
        return mean, std

    def _features(self, latents: Tensor) -> Tensor:
        b, _, h, w = latents.shape
        ys = torch.linspace(-1.0, 1.0, h, device=latents.device, dtype=latents.dtype)
        xs = torch.linspace(-1.0, 1.0, w, device=latents.device, dtype=latents.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)  # [B, 2, h, w]
        feat = self.conv(torch.cat([latents, coords], dim=1))
        pooled = torch.cat(
            [
                self.spatial_softmax(self.spatial_logits(feat)),
                feat.mean(dim=(2, 3)),
                feat.amax(dim=(2, 3)),
            ],
            dim=1,
        )
        return self.trunk(pooled)

    def read_raw(self, latents: Tensor) -> dict[str, Any]:
        """返回用于训练损失的原始预测：progress 在 (0, 1)，可选 success_logit，标签分线性与角度 (sin, cos)。"""
        h = self._features(latents)
        progress = torch.sigmoid(self.progress_head(h)).squeeze(-1)  # [B]
        labels: dict[str, dict[str, Tensor]] = {}
        for name, (_, lin_idx, ang_idx) in self._field_meta.items():
            raw = self.label_heads[name](h)
            n_lin = len(lin_idx)
            lin = raw[:, :n_lin]
            ang_raw = raw[:, n_lin:].reshape(latents.shape[0], len(ang_idx), 2)
            labels[name] = {
                "linear": lin,
                "sin": ang_raw[:, :, 0],
                "cos": ang_raw[:, :, 1],
            }
        out: dict[str, Any] = {"progress": progress, "labels": labels}
        if self.success_head is not None:
            out["success_logit"] = self.success_head(h).squeeze(-1)
        return out

    def read_task(self, latents: Tensor) -> dict[str, Tensor]:
        """还原到环境尺度与主值角度 (-π, π]，返回 {"progress": [B], **labels}（开启独立成功头时附 success_prob）。"""
        raw = self.read_raw(latents)
        out: dict[str, Tensor] = {"progress": raw["progress"]}
        if "success_logit" in raw:
            out["success_prob"] = torch.sigmoid(raw["success_logit"])
        b = latents.shape[0]
        for name, (dim, lin_idx, ang_idx) in self._field_meta.items():
            part = raw["labels"][name]
            vec = torch.empty((b, dim), device=latents.device, dtype=torch.float32)
            if lin_idx:
                mean, std = self._stats(name)
                lin_val = part["linear"] * std + mean
                for pos, col in enumerate(lin_idx):
                    vec[:, col] = lin_val[:, pos]
            if ang_idx:
                angles = torch.atan2(part["sin"], part["cos"])
                for pos, col in enumerate(ang_idx):
                    vec[:, col] = angles[:, pos]
            out[name] = vec
        return out

    def field_meta(self, name: str) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
        return self._field_meta[name]

    def field_stats(self, name: str) -> tuple[Tensor, Tensor]:
        return self._stats(name)


class LatentWorldModel(nn.Module):
    """实现 WorldModel 协议的隐空间世界模型。"""

    def __init__(
        self,
        spec: TaskSpec,
        *,
        context_frames: int = 4,
        latent_channels: int = 32,
        ae_width: int = 32,
        d_model: int = 192,
        n_heads: int = 4,
        n_layers: int = 4,
        readout_hidden: int = 128,
        use_success_head: bool = False,
        latent_bound: float = 0.0,
        label_stats: Mapping[str, Mapping[str, list[float]]] | None = None,
    ) -> None:
        super().__init__()
        h_img, w_img, channels = spec.frame_shape
        downsample = _downsample_factor(spec.frame_shape)
        if channels != 3 or h_img % downsample != 0 or w_img % downsample != 0:
            raise ConfigError(
                f"latent 世界模型要求 RGB 画面且高宽能被 {downsample} 整除，当前是 {spec.frame_shape}"
            )
        self.spec = spec
        self.context_frames = context_frames
        self.downsample = downsample
        self.grid_h = h_img // downsample
        self.grid_w = w_img // downsample
        self.latent_channels = latent_channels
        self.latent_bound = float(latent_bound)

        self.encoder = ConvEncoder(ae_width, latent_channels, downsample)
        self.decoder = ConvDecoder(latent_channels, ae_width, downsample)
        self.dynamics = LatentDynamics(
            latent_channels=latent_channels,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
            context_frames=context_frames,
            action_dim=spec.action_dim,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            latent_bound=self.latent_bound,
        )
        self.readout = TaskReadoutHead(
            latent_channels,
            spec,
            readout_hidden,
            label_stats=label_stats,
            use_success_head=use_success_head,
        )

        self.register_buffer("action_low", torch.as_tensor(spec.action_low, dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(spec.action_high, dtype=torch.float32))

    def _normalize_actions(self, actions: Tensor) -> Tensor:
        low = self.action_low
        high = self.action_high
        assert isinstance(low, Tensor) and isinstance(high, Tensor)
        return (actions.float() - low) / (high - low) * 2.0 - 1.0

    def encode(self, frames: Tensor) -> Tensor:
        """[B, T, H, W, 3] uint8 → [B, T, C, h, w] float32。"""
        b, t, h, w, c = frames.shape
        x = frames.reshape(b * t, h, w, c).permute(0, 3, 1, 2).float() / 255.0
        z = self.encoder(x)
        return z.reshape(b, t, self.latent_channels, self.grid_h, self.grid_w)

    def predict(self, latents: Tensor, actions: Tensor) -> Tensor:
        """[B, K, C, h, w], [B, K, A]（环境坐标）→ [B, C, h, w] float32。"""
        actions_norm = self._normalize_actions(actions)
        return self.dynamics(latents, actions_norm)

    def decode_float(self, latents: Tensor) -> Tensor:
        """[B, C, h, w] → [B, 3, H, W] float32（取值 0–1），供训练损失可微使用。"""
        return self.decoder(latents)

    def decode(self, latents: Tensor) -> Tensor:
        """[B, C, h, w] float32 → [B, H, W, 3] uint8。"""
        img = self.decoder(latents)  # [B, 3, H, W] in [0, 1]
        return (img.permute(0, 2, 3, 1).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)

    def read_raw(self, latents: Tensor) -> dict[str, Any]:
        return self.readout.read_raw(latents)

    def read_task(self, latents: Tensor) -> dict[str, Tensor]:
        """[B, C, h, w] float32 → {"progress": [B], **labels}。"""
        return self.readout.read_task(latents)


def psnr_from_mse(mse: float) -> float:
    """由 [0, 1] 像素空间 MSE 计算 PSNR（dB）。"""
    if mse <= 1e-12:
        return 120.0
    return float(-10.0 * math.log10(mse))
