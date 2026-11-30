"""第三个世界模型后端：结构化状态-视觉双流世界模型（hybrid，v0.5）。

核心设计（严格任务无关，仅依赖 TaskSpec.label_fields、angle_fields 与 progress）：
1. 统一隐状态向量 z_t = [s_t, z_app] ∈ R^{D_s + D_a}，无缝满足 WorldModel 协议与 NeuralSim 滚动窗口。
2. 推理期零特权：reset() 仅输入真实第 0 帧 RGB 画面，由 VisualStateEncoder 估计初始状态 s_0、
   AppearanceEncoder 提取静态场景外观 z_app；之后每一步完全在神经网络内部自回归。
3. 低维抗漂移动力学 StateDynamicsNet：在紧凑状态空间预测状态残差，线性维带平滑边界软限幅，
   周期角度维在 SO(2) 单位圆上做精确旋转更新，外观向量 z_app 恒等透传不漂移。
4. 多尺度 CoordConv-FiLM 条件神经渲染器 ConditionalFrameRenderer：由 (s_t, z_app) 生成清晰 RGB 画面，
   第 300 步画质与第 1 步一致，彻底消除长视野视觉糊化。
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
from roboarena.worldmodel.latent import ResBlock, _downsample_factor, _gn, _SpatialSoftmax2d

HYBRID_PARAMS = (
    "context_frames",
    "ae_width",
    "appearance_dim",
    "state_hidden",
    "state_layers",
    "readout_hidden",
    "use_success_head",
)

STATE_LIN_BOUND = 4.5  # 标准化线性状态软限幅上界（覆盖 ±4.5σ 合法工作空间，防止长视野飞出边界）


def _coord_grid(b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """构造 [-1, 1] 二维空间坐标网格 [B, 2, h, w]。"""
    ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)


class TaskStateCodec(nn.Module):
    """由 TaskSpec 动态构造的任务无关状态编解码器：线性维标准化，角度维 (sin, cos) 单位圆编码。"""

    def __init__(
        self,
        spec: TaskSpec,
        label_stats: Mapping[str, Mapping[str, list[float]]] | None = None,
    ) -> None:
        super().__init__()
        if not spec.label_fields:
            raise ConfigError(
                f"任务 {spec.name} 未声明任何 label_fields，无法使用 hybrid 后端；请改用 latent 或 diffusion"
            )
        self.label_fields = dict(spec.label_fields)
        self.angle_fields = {k: tuple(int(i) for i in v) for k, v in spec.angle_fields.items()}

        # 为每个标签字段记录其在紧凑状态向量中的切片位置
        self._field_meta: dict[str, tuple[int, tuple[int, ...], tuple[int, ...], int, int]] = {}
        lin_positions: list[int] = []
        ang_pair_starts: list[int] = []
        cursor = 0
        for name in sorted(self.label_fields):
            dim = self.label_fields[name]
            ang_set = set(self.angle_fields.get(name, ()))
            lin_idx = tuple(i for i in range(dim) if i not in ang_set)
            ang_idx = tuple(sorted(ang_set))
            lin_start = cursor
            for _ in lin_idx:
                lin_positions.append(cursor)
                cursor += 1
            ang_start = cursor
            for _ in ang_idx:
                ang_pair_starts.append(cursor)
                cursor += 2
            self._field_meta[name] = (dim, lin_idx, ang_idx, lin_start, ang_start)

            stat = (label_stats or {}).get(name)
            if stat is not None and len(stat.get("mean", ())) == dim and len(stat.get("std", ())) == dim:
                mean = torch.tensor([float(stat["mean"][i]) for i in lin_idx], dtype=torch.float32)
                std = torch.tensor([max(float(stat["std"][i]), 1e-3) for i in lin_idx], dtype=torch.float32)
            else:
                mean = torch.zeros(len(lin_idx), dtype=torch.float32)
                std = torch.ones(len(lin_idx), dtype=torch.float32)
            self.register_buffer(f"mean__{name}", mean)
            self.register_buffer(f"std__{name}", std)

        self.state_dim = cursor
        self.lin_positions = tuple(lin_positions)
        self.ang_pair_starts = tuple(ang_pair_starts)
        self.n_lin = len(lin_positions)
        self.n_ang = len(ang_pair_starts)
        # 动力学增量维度：线性增量 n_lin + 每个角度的标量角增量 Δθ（n_ang）
        self.delta_dim = self.n_lin + self.n_ang

    def _stats(self, name: str) -> tuple[Tensor, Tensor]:
        mean = getattr(self, f"mean__{name}")
        std = getattr(self, f"std__{name}")
        assert isinstance(mean, Tensor) and isinstance(std, Tensor)
        return mean, std

    def field_meta(self, name: str) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
        dim, lin_idx, ang_idx, _, _ = self._field_meta[name]
        return dim, lin_idx, ang_idx

    def field_stats(self, name: str) -> tuple[Tensor, Tensor]:
        return self._stats(name)

    def pack_labels(self, labels: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """把环境坐标标签字典打包成 (state [N, D_s], valid_mask [N, D_s] bool)。缺失/NaN 位置置 0 且 mask=False。"""
        first = next(iter(labels.values()))
        n = first.shape[0]
        device = first.device
        state = torch.zeros((n, self.state_dim), device=device, dtype=torch.float32)
        mask = torch.zeros((n, self.state_dim), device=device, dtype=torch.bool)

        for name in sorted(self._field_meta):
            if name not in labels:
                continue
            _, lin_idx, ang_idx, lin_start, ang_start = self._field_meta[name]
            val = labels[name].float()  # [N, dim]
            if lin_idx:
                mean, std = self._stats(name)
                lin_v = val[:, list(lin_idx)]
                ok = torch.isfinite(lin_v)
                normed = (torch.where(ok, lin_v, mean) - mean) / std
                state[:, lin_start : lin_start + len(lin_idx)] = torch.where(
                    ok, normed, torch.zeros_like(normed)
                )
                mask[:, lin_start : lin_start + len(lin_idx)] = ok
            if ang_idx:
                ang_v = val[:, list(ang_idx)]
                ok = torch.isfinite(ang_v)
                safe = torch.where(ok, ang_v, torch.zeros_like(ang_v))
                s_val = torch.where(ok, torch.sin(safe), torch.zeros_like(safe))
                c_val = torch.where(ok, torch.cos(safe), torch.ones_like(safe))
                for i in range(len(ang_idx)):
                    pos = ang_start + 2 * i
                    state[:, pos] = s_val[:, i]
                    state[:, pos + 1] = c_val[:, i]
                    mask[:, pos] = ok[:, i]
                    mask[:, pos + 1] = ok[:, i]
        return state, mask

    def unpack_labels(self, state: Tensor) -> dict[str, Tensor]:
        """将紧凑状态向量 [..., D_s] 还原为环境坐标标签字典。"""
        orig_shape = state.shape[:-1]
        flat = state.reshape(-1, self.state_dim)
        n = flat.shape[0]
        out: dict[str, Tensor] = {}
        for name in sorted(self._field_meta):
            dim, lin_idx, ang_idx, lin_start, ang_start = self._field_meta[name]
            vec = torch.empty((n, dim), device=flat.device, dtype=torch.float32)
            if lin_idx:
                mean, std = self._stats(name)
                lin_raw = flat[:, lin_start : lin_start + len(lin_idx)] * std + mean
                for pos, col in enumerate(lin_idx):
                    vec[:, col] = lin_raw[:, pos]
            if ang_idx:
                for i, col in enumerate(ang_idx):
                    pos = ang_start + 2 * i
                    vec[:, col] = torch.atan2(flat[:, pos], flat[:, pos + 1])
            out[name] = vec.reshape(*orig_shape, dim)
        return out

    def project_state(self, raw_state: Tensor) -> Tensor:
        """将任意原始预测投影到合法状态流形：线性维平滑软限幅，角度 (sin, cos) 归一化到单位圆。"""
        parts: list[Tensor] = []
        for name in sorted(self._field_meta):
            _, lin_idx, ang_idx, lin_start, ang_start = self._field_meta[name]
            if lin_idx:
                lin = raw_state[..., lin_start : lin_start + len(lin_idx)]
                parts.append(STATE_LIN_BOUND * torch.tanh(lin / STATE_LIN_BOUND))
            if ang_idx:
                for i in range(len(ang_idx)):
                    pos = ang_start + 2 * i
                    pair = raw_state[..., pos : pos + 2]
                    parts.append(F.normalize(pair, dim=-1, eps=1e-6))
        return torch.cat(parts, dim=-1)

    def apply_delta(self, prev_state: Tensor, raw_delta: Tensor) -> Tensor:
        """在合法流形上执行一步状态更新：线性维加残差并软限幅，角度维执行精确 SO(2) 旋转。"""
        parts: list[Tensor] = []
        lin_cur = 0
        ang_cur = self.n_lin
        for name in sorted(self._field_meta):
            _, lin_idx, ang_idx, lin_start, ang_start = self._field_meta[name]
            if lin_idx:
                k_l = len(lin_idx)
                nxt = prev_state[..., lin_start : lin_start + k_l] + raw_delta[..., lin_cur : lin_cur + k_l]
                parts.append(STATE_LIN_BOUND * torch.tanh(nxt / STATE_LIN_BOUND))
                lin_cur += k_l
            if ang_idx:
                for i in range(len(ang_idx)):
                    pos = ang_start + 2 * i
                    s0 = prev_state[..., pos]
                    c0 = prev_state[..., pos + 1]
                    d_theta = math.pi * torch.tanh(raw_delta[..., ang_cur] / math.pi)
                    sd, cd = torch.sin(d_theta), torch.cos(d_theta)
                    s1 = s0 * cd + c0 * sd
                    c1 = c0 * cd - s0 * sd
                    pair = F.normalize(torch.stack([s1, c1], dim=-1), dim=-1, eps=1e-6)
                    parts.append(pair)
                    ang_cur += 1
        return torch.cat(parts, dim=-1)

    def state_loss(self, pred: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
        """计算预测状态与目标状态的综合损失（线性维 SmoothL1 + 角度维 MSE）。"""
        total = pred.new_zeros(())
        if self.n_lin > 0:
            idx = list(self.lin_positions)
            p_l, t_l = pred[..., idx], target[..., idx]
            err = F.smooth_l1_loss(p_l, t_l, beta=0.05, reduction="none")
            if mask is not None:
                m_l = mask[..., idx].float()
                denom = m_l.sum()
                if denom > 0:
                    total = total + (err * m_l).sum() / denom
            else:
                total = total + err.mean()
        if self.n_ang > 0:
            ang_cols: list[int] = []
            for p in self.ang_pair_starts:
                ang_cols.extend((p, p + 1))
            p_a, t_a = pred[..., ang_cols], target[..., ang_cols]
            err = F.mse_loss(p_a, t_a, reduction="none")
            if mask is not None:
                m_a = mask[..., ang_cols].float()
                denom = m_a.sum()
                if denom > 0:
                    total = total + (err * m_a).sum() / denom
            else:
                total = total + err.mean()
        return total


class VisualStateEncoder(nn.Module):
    """纯 RGB 画面 [B, 3, H, W]（0–1）→ 物理状态原始向量 [B, D_s]（经 CoordConv + SpatialSoftmax 精确定位）。"""

    def __init__(self, width: int, state_dim: int, downsample: int) -> None:
        super().__init__()
        w1, w2, w3 = width, width * 2, width * 4
        layers: list[nn.Module] = [
            nn.Conv2d(5, w1, 4, stride=2, padding=1),
            ResBlock(w1, w1),
            nn.Conv2d(w1, w2, 4, stride=2, padding=1),
            ResBlock(w2, w2),
        ]
        top_ch = w2
        if downsample == 8:
            layers += [
                nn.Conv2d(w2, w3, 4, stride=2, padding=1),
                ResBlock(w3, w3),
            ]
            top_ch = w3
        layers += [_gn(top_ch), nn.SiLU()]
        self.backbone = nn.Sequential(*layers)
        self.spatial_logits = nn.Conv2d(top_ch, top_ch, 1)
        self.spatial_softmax = _SpatialSoftmax2d()
        self.head = nn.Sequential(
            nn.Linear(4 * top_ch, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, state_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        b, _, h, w = x.shape
        coords = _coord_grid(b, h, w, x.device, x.dtype)
        feat = self.backbone(torch.cat([x - 0.5, coords], dim=1))
        pooled = torch.cat(
            [
                self.spatial_softmax(self.spatial_logits(feat)),
                feat.mean(dim=(2, 3)),
                feat.amax(dim=(2, 3)),
            ],
            dim=1,
        )
        return self.head(pooled)


class AppearanceEncoder(nn.Module):
    """从画面提取跨帧不变的静态场景外观向量 z_app [B, D_a]（取值 (-1, 1)）。"""

    def __init__(self, width: int, appearance_dim: int, downsample: int) -> None:
        super().__init__()
        w1, w2, w3 = max(width // 2, 16), width, width * 2
        layers: list[nn.Module] = [
            nn.Conv2d(5, w1, 4, stride=2, padding=1),
            _gn(w1),
            nn.SiLU(),
            nn.Conv2d(w1, w2, 4, stride=2, padding=1),
            _gn(w2),
            nn.SiLU(),
        ]
        top_ch = w2
        if downsample == 8:
            layers += [
                nn.Conv2d(w2, w3, 4, stride=2, padding=1),
                _gn(w3),
                nn.SiLU(),
            ]
            top_ch = w3
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Sequential(
            nn.Linear(top_ch * 2, appearance_dim),
            nn.SiLU(),
            nn.Linear(appearance_dim, appearance_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        b, _, h, w = x.shape
        coords = _coord_grid(b, h, w, x.device, x.dtype)
        feat = self.conv(torch.cat([x - 0.5, coords], dim=1))
        pooled = torch.cat([feat.mean(dim=(2, 3)), feat.amax(dim=(2, 3))], dim=1)
        return torch.tanh(self.proj(pooled))


class _FiLMResBlock(nn.Module):
    """带 CoordConv 与条件 FiLM 仿射调制的残差卷积块（全部 GroupNorm，严格批量独立）。"""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int) -> None:
        super().__init__()
        self.norm1 = _gn(in_ch)
        self.conv1 = nn.Conv2d(in_ch + 2, out_ch, 3, padding=1)
        self.norm2 = _gn(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip: nn.Module = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1)
        self.film1 = nn.Linear(cond_dim, out_ch * 2)
        self.film2 = nn.Linear(cond_dim, out_ch * 2)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        b, _, h, w = x.shape
        coords = _coord_grid(b, h, w, x.device, x.dtype)
        h1 = self.conv1(torch.cat([F.silu(self.norm1(x)), coords], dim=1))
        g1, b1 = self.film1(cond).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h1 = self.norm2(h1) * (1.0 + g1) + b1
        h2 = self.conv2(F.silu(h1))
        g2, b2 = self.film2(cond).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        return self.skip(x) + h2 * (1.0 + g2) + b2


class ConditionalFrameRenderer(nn.Module):
    """状态-外观条件神经渲染器：(s_t [B, D_s], z_app [B, D_a]) → RGB 画面 [B, 3, H, W]。"""

    def __init__(
        self,
        state_dim: int,
        appearance_dim: int,
        width: int,
        grid_h: int,
        grid_w: int,
        downsample: int,
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.downsample = downsample
        w1, w2, w3 = width, width * 2, width * 4
        top_ch = w3 if downsample == 8 else w2
        cond_dim = max(width * 4, 128)

        self.cond_mlp = nn.Sequential(
            nn.Linear(state_dim + appearance_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        # 初始空间底图（可学习位置基 + 外观全局注入），随后逐级上采样 + FiLM 渲染刚体与前景
        self.base_grid = nn.Parameter(torch.randn(1, top_ch, grid_h, grid_w) * 0.02)
        self.app_bias = nn.Linear(appearance_dim, top_ch)
        self.block_top = _FiLMResBlock(top_ch, top_ch, cond_dim)

        self.up_blocks = nn.ModuleList()
        if downsample == 8:
            self.up_blocks.append(_FiLMResBlock(w3, w2, cond_dim))
        self.up_blocks.append(_FiLMResBlock(w2, w1, cond_dim))
        self.up_blocks.append(_FiLMResBlock(w1, w1, cond_dim))

        self.out_head = nn.Sequential(
            _gn(w1),
            nn.SiLU(),
            nn.Conv2d(w1, 3, 3, padding=1),
        )

    def forward(self, state: Tensor, appearance: Tensor) -> Tensor:
        b = state.shape[0]
        cond = self.cond_mlp(torch.cat([state, appearance], dim=-1))
        h = self.base_grid.expand(b, -1, -1, -1) + self.app_bias(appearance).unsqueeze(-1).unsqueeze(-1)
        h = self.block_top(h, cond)
        for block in self.up_blocks:
            h = F.interpolate(h, scale_factor=2.0, mode="nearest")
            h = block(h, cond)
        return self.out_head(h) + 0.5


class _ResMLPBlock(nn.Module):
    """Pre-LayerNorm 残差前馈块（用于低维状态动力学与判定头，严格批量独立）。"""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden * 2)
        self.fc2 = nn.Linear(hidden * 2, hidden)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class StateDynamicsNet(nn.Module):
    """低维动作条件物理动力学：([B, K, D_s], [B, K, A], [B, D_a]) → 原始状态增量 [B, delta_dim]。"""

    def __init__(
        self,
        state_dim: int,
        delta_dim: int,
        context_frames: int,
        action_dim: int,
        appearance_dim: int,
        hidden: int,
        n_layers: int,
    ) -> None:
        super().__init__()
        self.context_frames = context_frames
        # 每步特征拼接：s_t、一阶速度差分 (s_t - s_{t-1})、动作 a_t；再拼全局静态外观 z_app
        in_dim = context_frames * (2 * state_dim + action_dim) + appearance_dim
        self.in_proj = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, delta_dim)
        # 零初始化起点为恒等映射，使训练初期稳定
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, states: Tensor, actions_norm: Tensor, appearance: Tensor) -> Tensor:
        b, k, _ = states.shape
        if k != self.context_frames:
            raise ValueError(f"状态历史长度为 {k}，期望 {self.context_frames}")
        vel = torch.zeros_like(states)
        if k > 1:
            vel[:, 1:] = states[:, 1:] - states[:, :-1]
        seq_feat = torch.cat([states, vel, actions_norm], dim=-1).reshape(b, -1)
        h = self.in_proj(torch.cat([seq_feat, appearance], dim=-1))
        for block in self.blocks:
            h = block(h)
        return self.out_proj(self.out_norm(h))


class StateReadoutHead(nn.Module):
    """从紧凑状态 s_t 与外观 z_app 读出任务进度 progress 与可选成功概率 success_prob。"""

    def __init__(
        self,
        state_dim: int,
        appearance_dim: int,
        hidden: int,
        *,
        use_success_head: bool = False,
    ) -> None:
        super().__init__()
        self.use_success_head = bool(use_success_head)
        self.net = nn.Sequential(
            nn.Linear(state_dim + appearance_dim, hidden),
            nn.SiLU(),
            _ResMLPBlock(hidden),
            _ResMLPBlock(hidden),
            nn.LayerNorm(hidden),
        )
        self.progress_head = nn.Linear(hidden, 1)
        self.success_head: nn.Linear | None = nn.Linear(hidden, 1) if self.use_success_head else None

    def forward(self, state: Tensor, appearance: Tensor) -> dict[str, Tensor]:
        h = self.net(torch.cat([state, appearance], dim=-1))
        out: dict[str, Tensor] = {"progress": torch.sigmoid(self.progress_head(h)).squeeze(-1)}
        if self.success_head is not None:
            out["success_logit"] = self.success_head(h).squeeze(-1)
        return out


class HybridWorldModel(nn.Module):
    """实现 WorldModel 协议的结构化状态-视觉双流世界模型（hybrid 后端，v0.5）。"""

    def __init__(
        self,
        spec: TaskSpec,
        *,
        context_frames: int = 4,
        ae_width: int = 32,
        appearance_dim: int = 128,
        state_hidden: int = 256,
        state_layers: int = 4,
        readout_hidden: int = 128,
        use_success_head: bool = True,
        label_stats: Mapping[str, Mapping[str, list[float]]] | None = None,
    ) -> None:
        super().__init__()
        h_img, w_img, channels = spec.frame_shape
        downsample = _downsample_factor(spec.frame_shape)
        if channels != 3 or h_img % downsample != 0 or w_img % downsample != 0:
            raise ConfigError(
                f"hybrid 世界模型要求 RGB 画面且高宽能被 {downsample} 整除，当前是 {spec.frame_shape}"
            )
        self.spec = spec
        self.context_frames = context_frames
        self.downsample = downsample
        self.grid_h = h_img // downsample
        self.grid_w = w_img // downsample
        self.appearance_dim = appearance_dim

        self.codec = TaskStateCodec(spec, label_stats=label_stats)
        self.state_dim = self.codec.state_dim
        self.latent_dim = self.state_dim + self.appearance_dim

        self.state_encoder = VisualStateEncoder(ae_width, self.state_dim, downsample)
        self.appearance_encoder = AppearanceEncoder(ae_width, appearance_dim, downsample)
        self.dynamics = StateDynamicsNet(
            state_dim=self.state_dim,
            delta_dim=self.codec.delta_dim,
            context_frames=context_frames,
            action_dim=spec.action_dim,
            appearance_dim=appearance_dim,
            hidden=state_hidden,
            n_layers=state_layers,
        )
        self.renderer = ConditionalFrameRenderer(
            state_dim=self.state_dim,
            appearance_dim=appearance_dim,
            width=ae_width,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
            downsample=downsample,
        )
        # 保留 .readout 属性与 field_meta 委托，便于训练/验证评估代码统一调用
        self.readout = StateReadoutHead(
            self.state_dim,
            appearance_dim,
            readout_hidden,
            use_success_head=use_success_head,
        )

        self.register_buffer("action_low", torch.as_tensor(spec.action_low, dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(spec.action_high, dtype=torch.float32))

    def _normalize_actions(self, actions: Tensor) -> Tensor:
        low = self.action_low
        high = self.action_high
        assert isinstance(low, Tensor) and isinstance(high, Tensor)
        return (actions.float() - low) / (high - low) * 2.0 - 1.0

    def split_latent(self, latents: Tensor) -> tuple[Tensor, Tensor]:
        """将统一隐向量 [..., D_s + D_a] 切分为 (state [..., D_s], appearance [..., D_a])。"""
        return latents[..., : self.state_dim], latents[..., self.state_dim :]

    def encode_frames_float(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """[N, 3, H, W] float32（0–1）→ (投影后的 state [N, D_s], appearance [N, D_a])。"""
        state = self.codec.project_state(self.state_encoder(x))
        app = self.appearance_encoder(x)
        return state, app

    def encode(self, frames: Tensor) -> Tensor:
        """[B, T, H, W, 3] uint8 → [B, T, D_s + D_a] float32。"""
        b, t, h, w, c = frames.shape
        x = frames.reshape(b * t, h, w, c).permute(0, 3, 1, 2).float() / 255.0
        state, app = self.encode_frames_float(x)
        return torch.cat([state, app], dim=-1).reshape(b, t, self.latent_dim)

    def predict_state(self, states: Tensor, actions: Tensor, appearance: Tensor) -> Tensor:
        """[B, K, D_s], [B, K, A]（环境坐标）, [B, D_a] → 下一步合法状态 [B, D_s]。"""
        actions_norm = self._normalize_actions(actions)
        raw_delta = self.dynamics(states, actions_norm, appearance)
        return self.codec.apply_delta(states[:, -1], raw_delta)

    def predict(self, latents: Tensor, actions: Tensor) -> Tensor:
        """[B, K, D_s + D_a], [B, K, A]（环境坐标）→ [B, D_s + D_a] float32。"""
        states, apps = self.split_latent(latents)
        app = apps[:, -1]
        next_state = self.predict_state(states, actions, app)
        return torch.cat([next_state, app], dim=-1)

    def decode_float(self, latents: Tensor) -> Tensor:
        """[B, D_s + D_a] → [B, 3, H, W] float32（0–1）。"""
        state, app = self.split_latent(latents)
        return self.renderer(state, app)

    def decode(self, latents: Tensor) -> Tensor:
        """[B, D_s + D_a] float32 → [B, H, W, 3] uint8。"""
        img = self.decode_float(latents)
        return (img.permute(0, 2, 3, 1).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)

    def read_raw(self, latents: Tensor) -> dict[str, Any]:
        """返回 progress 与可选 success_logit（供统一验证与损失计算使用）。"""
        state, app = self.split_latent(latents)
        return self.readout(state, app)

    def read_task(self, latents: Tensor) -> dict[str, Tensor]:
        """[B, D_s + D_a] → {"progress": [B], ("success_prob": [B]), **labels}。"""
        state, app = self.split_latent(latents)
        raw = self.readout(state, app)
        out: dict[str, Tensor] = {"progress": raw["progress"]}
        if "success_logit" in raw:
            out["success_prob"] = torch.sigmoid(raw["success_logit"])
        out.update(self.codec.unpack_labels(state))
        return out
