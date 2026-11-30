"""第二个世界模型后端：隐空间扩散世界模型（FR-W5，v0.4）。

完全实现同一个 WorldModel 协议（encode / predict / decode / read_task），评测器、NeuralSim、服务与前端零改动即可切换。
做法：
- 复用 ConvEncoder / ConvDecoder / TaskReadoutHead 与分解式时空 AdaLN-Zero Transformer；
- 在隐空间对一步残差 Δz = z_{t+1} - z_t 做余弦噪声日程的 x0 预测去噪；
- 推理时走 sample_steps 步确定性 DDIM（η=0、从零初始状态迭代去噪），保证批量与逐个展开数值一致（FR-W3）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from roboarena.core.errors import ConfigError
from roboarena.tasks.api import TaskSpec
from roboarena.worldmodel.latent import (
    LATENT_PARAMS,
    ConvDecoder,
    ConvEncoder,
    STAdaLNBlock,
    TaskReadoutHead,
    _downsample_factor,
)

DIFFUSION_PARAMS = (*LATENT_PARAMS, "diffusion_steps", "sample_steps", "diffusion_init")
_FIXED_NOISE_SEED = 20260501


def _cosine_alpha_bar(steps: int) -> Tensor:
    """Nichol & Dhariwal 余弦噪声日程 ᾱ_t（长度 steps，float32）。"""
    t = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
    f = torch.cos((t + 0.008) / 1.008 * math.pi / 2.0) ** 2
    ab = (f[1:] / f[0]).clamp(1e-4, 0.9999)
    return ab.to(torch.float32)


def _sinusoidal_embedding(t: Tensor, dim: int) -> Tensor:
    """时间步 t [B] → 正弦位置编码 [B, dim]。"""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class LatentResidualDenoiser(nn.Module):
    """给定历史隐状态、归一化动作、加噪残差与扩散时间步，预测干净残差 Δz = z_{t+1} - z_t。"""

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
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.context_frames = context_frames
        self.d_model = d_model
        num_spatial = grid_h * grid_w

        self.in_proj = nn.Linear(latent_channels, d_model)
        self.noisy_proj = nn.Linear(latent_channels, d_model)
        self.spatial_pos = nn.Parameter(torch.randn(1, 1, num_spatial, d_model) * 0.02)
        self.temporal_pos = nn.Parameter(torch.randn(1, context_frames, 1, d_model) * 0.02)
        self.action_mlp = nn.Sequential(
            nn.Linear(action_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList([STAdaLNBlock(d_model, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, latent_channels)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        t_idx = torch.arange(context_frames)
        self.register_buffer("temporal_mask", t_idx[:, None] >= t_idx[None, :], persistent=False)

    def forward(
        self,
        latents: Tensor,
        actions_norm: Tensor,
        noisy_delta: Tensor,
        timesteps: Tensor,
    ) -> Tensor:
        """latents [B, K, C, h, w], actions_norm [B, K, A], noisy_delta [B, C, h, w], timesteps [B] → Δz_hat [B, C, h, w]。"""
        b, k, c, h, w = latents.shape
        if k != self.context_frames or (h, w) != (self.grid_h, self.grid_w):
            raise ValueError(
                f"隐状态形状为 {tuple(latents.shape)}，期望时间长度 {self.context_frames} 与空间尺寸 ({self.grid_h}, {self.grid_w})"
            )
        tokens = latents.permute(0, 1, 3, 4, 2).reshape(b, k, h * w, c)  # [B, K, S, C]
        noisy_tok = noisy_delta.permute(0, 2, 3, 1).reshape(b, h * w, c)  # [B, S, C]
        t_emb = self.time_mlp(_sinusoidal_embedding(timesteps, self.d_model))  # [B, D]
        cond = self.action_mlp(actions_norm) + t_emb.unsqueeze(1)  # [B, K, D]

        x = self.in_proj(tokens) + self.spatial_pos + self.temporal_pos + cond.unsqueeze(2)
        # 把当前加噪残差注入最后一帧空间 token
        last_added = x[:, -1] + self.noisy_proj(noisy_tok)
        x = torch.cat([x[:, :-1], last_added.unsqueeze(1)], dim=1)

        mask = self.temporal_mask
        assert isinstance(mask, Tensor)
        for block in self.blocks:
            x = block(x, cond, mask)
        out_tok = self.out_proj(self.out_norm(x[:, -1]))  # [B, S, C]
        return out_tok.reshape(b, h, w, c).permute(0, 3, 1, 2)


class DiffusionWorldModel(nn.Module):
    """实现 WorldModel 协议的隐空间少步 DDIM 扩散世界模型（FR-W5）。"""

    def __init__(
        self,
        spec: TaskSpec,
        *,
        context_frames: int = 4,
        latent_channels: int = 32,
        ae_width: int = 32,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        readout_hidden: int = 128,
        use_success_head: bool = False,
        latent_bound: float = 0.0,
        diffusion_steps: int = 20,
        sample_steps: int = 4,
        diffusion_init: str = "zeros",
        label_stats: Mapping[str, Mapping[str, list[float]]] | None = None,
    ) -> None:
        super().__init__()
        h_img, w_img, channels = spec.frame_shape
        downsample = _downsample_factor(spec.frame_shape)
        if channels != 3 or h_img % downsample != 0 or w_img % downsample != 0:
            raise ConfigError(
                f"diffusion 世界模型要求 RGB 画面且高宽能被 {downsample} 整除，当前是 {spec.frame_shape}"
            )
        if not 1 <= sample_steps <= diffusion_steps:
            raise ConfigError(f"sample_steps={sample_steps} 应在 1 到 diffusion_steps={diffusion_steps} 之间")
        if diffusion_init not in ("zeros", "fixed_noise", "flow"):
            raise ConfigError(f"不支持的 diffusion_init={diffusion_init!r}，应为 zeros、fixed_noise 或 flow")

        self.spec = spec
        self.context_frames = context_frames
        self.downsample = downsample
        self.grid_h = h_img // downsample
        self.grid_w = w_img // downsample
        self.latent_channels = latent_channels
        self.latent_bound = float(latent_bound)
        self.diffusion_steps = diffusion_steps
        self.sample_steps = sample_steps
        self.diffusion_init = diffusion_init

        self.encoder = ConvEncoder(ae_width, latent_channels, downsample)
        self.decoder = ConvDecoder(latent_channels, ae_width, downsample)
        self.denoiser = LatentResidualDenoiser(
            latent_channels=latent_channels,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
            context_frames=context_frames,
            action_dim=spec.action_dim,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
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
        self.register_buffer("alphas_bar", _cosine_alpha_bar(diffusion_steps))
        # 仅在新模式注册固定噪底，保持 diffusion_init="zeros" 与 v0.4 检查点 state_dict 100% 兼容
        if diffusion_init != "zeros":
            noise_rng = np.random.default_rng(_FIXED_NOISE_SEED)
            base_noise = noise_rng.standard_normal((1, latent_channels, self.grid_h, self.grid_w)).astype(
                np.float32
            )
            self.register_buffer("init_noise", torch.from_numpy(base_noise))
        else:
            self.init_noise: Tensor | None = None

    def _normalize_actions(self, actions: Tensor) -> Tensor:
        low = self.action_low
        high = self.action_high
        assert isinstance(low, Tensor) and isinstance(high, Tensor)
        return (actions.float() - low) / (high - low) * 2.0 - 1.0

    def encode(self, frames: Tensor) -> Tensor:
        b, t, h, w, c = frames.shape
        x = frames.reshape(b * t, h, w, c).permute(0, 3, 1, 2).float() / 255.0
        z = self.encoder(x)
        return z.reshape(b, t, self.latent_channels, self.grid_h, self.grid_w)

    def _apply_bound(self, next_z: Tensor) -> Tensor:
        if self.latent_bound > 0.0:
            return self.latent_bound * torch.tanh(next_z / self.latent_bound)
        return next_z

    def predict_train_step(
        self,
        latents: Tensor,
        actions: Tensor,
        target_latent: Tensor,
        rng: np.random.Generator,
    ) -> Tensor:
        """训练阶段：用确定性 NumPy 发生器采样时间步与高斯噪声，预测去噪后的下一步隐状态。"""
        b = latents.shape[0]
        device = latents.device
        actions_norm = self._normalize_actions(actions)
        eps_np = rng.standard_normal(size=tuple(target_latent.shape)).astype(np.float32)
        eps = torch.from_numpy(eps_np).to(device=device, dtype=torch.float32)
        delta_true = target_latent - latents[:, -1]

        if self.diffusion_init == "flow":
            # Rectified Flow（x1 参数化）：u ∈ [0, 0.98]，从标准高斯噪声到干净残差的直线插值
            u_np = rng.uniform(0.0, 0.98, size=b).astype(np.float32)
            u = torch.from_numpy(u_np).to(device=device, dtype=torch.float32)
            u_view = u.reshape(b, 1, 1, 1)
            noisy_delta = (1.0 - u_view) * eps + u_view * delta_true
            t_cont = u * float(max(self.diffusion_steps - 1, 1))
            delta_pred = self.denoiser(latents, actions_norm, noisy_delta, t_cont)
            return self._apply_bound(latents[:, -1] + delta_pred)

        ab_buf = self.alphas_bar
        assert isinstance(ab_buf, Tensor)
        t_np = rng.integers(0, self.diffusion_steps, size=b)
        t_tensor = torch.from_numpy(t_np).to(device=device, dtype=torch.long)
        ab = ab_buf[t_tensor].reshape(b, 1, 1, 1)
        noisy_delta = torch.sqrt(ab) * delta_true + torch.sqrt(1.0 - ab) * eps
        delta_pred = self.denoiser(latents, actions_norm, noisy_delta, t_tensor)
        return self._apply_bound(latents[:, -1] + delta_pred)

    def predict(self, latents: Tensor, actions: Tensor) -> Tensor:
        """推理阶段：少步确定性采样（DDIM 或 Rectified Flow Euler），严格批量独立（FR-W3）。"""
        b = latents.shape[0]
        device = latents.device
        actions_norm = self._normalize_actions(actions)

        if self.diffusion_init == "flow":
            base = self.init_noise
            assert isinstance(base, Tensor)
            x = base.to(device=device, dtype=latents.dtype).expand(b, -1, -1, -1).clone()
            u_grid = np.linspace(0.0, 1.0, self.sample_steps + 1, dtype=np.float32)
            x1 = x
            scale_t = float(max(self.diffusion_steps - 1, 1))
            for i in range(self.sample_steps):
                u_cur = float(u_grid[i])
                t_cur = torch.full((b,), u_cur * scale_t, device=device, dtype=torch.float32)
                x1 = self.denoiser(latents, actions_norm, x, t_cur)
                if i + 1 < self.sample_steps:
                    u_next = float(u_grid[i + 1])
                    denom = max(1.0 - u_cur, 1e-4)
                    vel = (x1 - x) / denom
                    x = x + (u_next - u_cur) * vel
            return self._apply_bound(latents[:, -1] + x1)

        ab_buf = self.alphas_bar
        assert isinstance(ab_buf, Tensor)
        # 等间隔选取去噪时间步（从 T-1 降到 0）
        schedule = np.linspace(self.diffusion_steps - 1, 0, self.sample_steps, dtype=np.int64)
        if self.diffusion_init == "fixed_noise":
            base = self.init_noise
            assert isinstance(base, Tensor)
            x = base.to(device=device, dtype=latents.dtype).expand(b, -1, -1, -1).clone()
        else:
            x = torch.zeros_like(latents[:, -1])
        x0 = x
        for i, step_idx in enumerate(schedule):
            t_cur = torch.full((b,), int(step_idx), device=device, dtype=torch.long)
            ab_t = ab_buf[int(step_idx)]
            x0 = self.denoiser(latents, actions_norm, x, t_cur)
            if i + 1 < len(schedule):
                ab_prev = ab_buf[int(schedule[i + 1])]
                eps_hat = (x - torch.sqrt(ab_t) * x0) / torch.sqrt(1.0 - ab_t).clamp_min(1e-4)
                x = torch.sqrt(ab_prev) * x0 + torch.sqrt(1.0 - ab_prev) * eps_hat
        return self._apply_bound(latents[:, -1] + x0)

    def decode_float(self, latents: Tensor) -> Tensor:
        return self.decoder(latents)

    def decode(self, latents: Tensor) -> Tensor:
        img = self.decoder(latents)
        return (img.permute(0, 2, 3, 1).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)

    def read_raw(self, latents: Tensor) -> dict[str, Any]:
        return self.readout.read_raw(latents)

    def read_task(self, latents: Tensor) -> dict[str, Tensor]:
        return self.readout.read_task(latents)
