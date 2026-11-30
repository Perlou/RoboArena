"""世界模型测试（FR-W1、FR-W2、FR-M3）：玩具任务过拟合、角度周期读出、CPU 逐位续训、快照与 CLI。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from roboarena.cli import main
from roboarena.config import load_config
from roboarena.core.errors import ConfigError, ConflictError, NotFoundError
from roboarena.data.dataset import build_dataset
from roboarena.eval import service
from roboarena.eval.openloop import run_openloop
from roboarena.eval.replay import replay_episode
from roboarena.store.registry import checkpoint_path, delete_artifact, get_artifact, register_artifact
from roboarena.store.runs import read_metrics
from roboarena.store.workspace import Workspace
from roboarena.tasks import get_task
from roboarena.tasks.api import TaskSpec
from roboarena.worldmodel import build_worldmodel, list_worldmodel_backends
from roboarena.worldmodel.hybrid import HybridWorldModel
from roboarena.worldmodel.latent import LatentWorldModel
from roboarena.worldmodel.train import compute_batch_losses, train_worldmodel

from .conftest import QUICK


def _quick_cfg(tmp_path: Path, *extra: str):
    return load_config(QUICK, [f'workspace.root="{tmp_path / "ws"}"', *extra])


def test_worldmodel_registry_lists_latent():
    backends = list_worldmodel_backends()
    assert {"latent", "diffusion", "hybrid"} <= set(backends)
    with pytest.raises(NotFoundError, match="世界模型后端"):
        build_worldmodel(
            "nope",
            TaskSpec("x", (32, 32, 3), np.zeros(2, np.float32), np.ones(2, np.float32), 10.0, 10),
            {},
            None,
        )


def test_cyclic_angle_readout_wraps_into_principal_range():
    spec = TaskSpec(
        name="angle_test",
        frame_shape=(32, 32, 3),
        action_low=np.zeros(2, dtype=np.float32),
        action_high=np.ones(2, dtype=np.float32),
        control_hz=10.0,
        max_steps=10,
        label_fields={"pose": 3},
        angle_fields={"pose": (2,)},
    )
    torch.manual_seed(0)
    model = LatentWorldModel(
        spec,
        context_frames=2,
        latent_channels=8,
        ae_width=8,
        d_model=16,
        n_heads=2,
        n_layers=1,
        readout_hidden=16,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    z = torch.randn(4, 8, 4, 4)
    # 故意喂入超出 (-π, π] 的累计转角（如 -10.5 与 +7.1）；线性目标在标准化尺度 O(1)
    raw_angles = torch.tensor([-10.5, -4.0, 0.5, 7.1], dtype=torch.float32)
    target_xy = torch.tensor([[-1.0, -0.5], [-0.3, 0.2], [0.4, 0.7], [1.1, 1.3]], dtype=torch.float32)
    for _ in range(150):
        raw = model.read_raw(z)
        part = raw["labels"]["pose"]
        loss = (
            torch.nn.functional.mse_loss(part["linear"], target_xy)
            + torch.nn.functional.mse_loss(part["sin"], torch.sin(raw_angles)[:, None])
            + torch.nn.functional.mse_loss(part["cos"], torch.cos(raw_angles)[:, None])
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.inference_mode():
        out = model.read_task(z)["pose"]
    assert out.shape == (4, 3) and out.dtype == torch.float32
    angles_out = out[:, 2]
    assert bool(((angles_out >= -np.pi) & (angles_out <= np.pi)).all())
    circ_err = torch.atan2(torch.sin(angles_out - raw_angles), torch.cos(angles_out - raw_angles)).abs()
    assert float(circ_err.max().item()) < 0.05


def test_train_worldmodel_beats_copy_baseline_and_reports_readout(tmp_path):
    cfg = _quick_cfg(
        tmp_path,
        "data.n_demos=16",
        "data.n_replay=16",
        "data.n_random_walk=16",
        "worldmodel.latent_channels=24",
        "worldmodel.ae_width=24",
        "worldmodel.d_model=64",
        "worldmodel.steps=320",
        "worldmodel.eval_every=160",
        "worldmodel.log_every=80",
        "worldmodel.snapshots=[160]",
        "worldmodel.batch=16",
        "worldmodel.lr=3e-3",
        "worldmodel.warmup=15",
        "worldmodel.high_progress_prob=0.0",
    )
    with Workspace(cfg.workspace.root) as ws:
        build_dataset(ws, cfg)
        art = train_worldmodel(ws, cfg, "wm-toy")
        assert art.kind == "worldmodel" and art.backend == "latent" and art.task == "toy"
        # 快照也被独立登记
        snap = get_artifact(ws, "wm-toy-step160", kind="worldmodel")
        assert snap.params["steps"] == 160

        assert art.run_id is not None
        report = json.loads((ws.root / "runs" / art.run_id / "val_report.json").read_text(encoding="utf-8"))
        # FR-W1：一步预测误差严格优于复制上一帧基线
        assert report["val_1step_mse"] < report["val_copy_mse"]
        assert report["val_1step_better_than_copy"] is True
        assert report["val_recon_psnr"] > 20.0
        # FR-W2：真实画面验证集上的判定头误差报告完整且已收敛
        readout = report["readout"]
        assert readout["n_progress_frames"] > 0
        assert readout["progress_mae"] is not None and readout["progress_mae"] < 0.22
        assert 0.0 <= readout["success_agreement"] <= 1.0
        assert readout["label_mae"]["agent_pos"] is not None and readout["label_mae"]["agent_pos"] < 0.20

        # 保留名 real 与重名都会被拒绝
        with pytest.raises(ConflictError, match="real"):
            train_worldmodel(ws, cfg, "real")
        with pytest.raises(ConflictError, match="已被占用"):
            train_worldmodel(ws, cfg, "wm-toy")


def test_worldmodel_cpu_resume_is_bitwise_identical(tmp_path):
    """FR-M3：CPU 上中断后续训与连续训练的权重和验证指标逐位一致。"""
    cfg_a = load_config(
        QUICK,
        [
            f'workspace.root="{tmp_path / "ws_a"}"',
            "worldmodel.steps=20",
            "worldmodel.eval_every=10",
            "worldmodel.log_every=5",
        ],
    )
    cfg_b = load_config(
        QUICK,
        [
            f'workspace.root="{tmp_path / "ws_b"}"',
            "worldmodel.steps=20",
            "worldmodel.eval_every=10",
            "worldmodel.log_every=5",
        ],
    )

    with Workspace(cfg_a.workspace.root) as wsa:
        build_dataset(wsa, cfg_a)
        art_a = train_worldmodel(wsa, cfg_a, "wm-cont")
        state_a = torch.load(checkpoint_path(wsa, art_a), map_location="cpu", weights_only=True)
        assert art_a.run_id is not None
        metrics_a = read_metrics(wsa.root / "runs" / art_a.run_id)

    class _Interrupt(BaseException):
        pass

    with Workspace(cfg_b.workspace.root) as wsb:
        build_dataset(wsb, cfg_b)

        def stop_at_10(step: int) -> None:
            if step == 10:
                raise _Interrupt()

        with pytest.raises(_Interrupt):
            train_worldmodel(wsb, cfg_b, "wm-cont", on_step=stop_at_10)
        run_id = wsb.db.execute("SELECT id FROM runs WHERE kind = 'train_wm'").fetchone()["id"]
        art_b = train_worldmodel(wsb, cfg_b, "", resume=run_id)
        state_b = torch.load(checkpoint_path(wsb, art_b), map_location="cpu", weights_only=True)
        metrics_b = read_metrics(wsb.root / "runs" / run_id)

    assert set(state_a) == set(state_b)
    for k in state_a:
        assert torch.equal(state_a[k], state_b[k]), f"参数 {k} 在续训后不一致"

    # 除了计时指标 steps_per_sec 外，所有损失与验证指标完全相等
    def filt(ms):
        return [(m["step"], m["name"], round(m["value"], 7)) for m in ms if m["name"] != "steps_per_sec"]

    assert filt(metrics_a) == filt(metrics_b)


def test_cli_train_worldmodel_eval_bench_and_delete(tmp_path, capsys):
    base = [
        "--config",
        str(QUICK),
        "--set",
        f'workspace.root="{tmp_path / "ws"}"',
        "--set",
        "worldmodel.steps=15",
        "--set",
        "worldmodel.eval_every=15",
    ]
    assert main(["data", "build", *base]) == 0
    assert main(["data", "suite", *base]) == 0
    assert main(["policy", "add", "--name", "seek", "--backend", "toy_seek", *base]) == 0
    capsys.readouterr()

    assert main(["train", "worldmodel", "--name", "wm-cli", *base]) == 0
    out = capsys.readouterr().out
    assert "已训练并登记世界模型 wm-cli" in out and "一步 MSE" in out

    assert main(["eval", "run", "--policy", "seek", "--sim", "wm-cli", *base]) == 0
    assert "seek @ wm-cli" in capsys.readouterr().out

    assert main(["eval", "leaderboard", "--sim", "wm-cli", *base]) == 0
    assert "仿真器 wm-cli" in capsys.readouterr().out

    assert main(["bench", "--sim", "wm-cli", "--steps", "5", "--warmup", "1", *base]) == 0
    bench_out = capsys.readouterr().out
    for stage in ("encode", "predict", "decode", "read_task", "encode_png"):
        assert stage in bench_out

    # 删除世界模型时一并清理以它为 sim 的评测记录
    with Workspace(tmp_path / "ws") as ws:
        removed = delete_artifact(ws, "wm-cli")
        assert removed == 1
        assert ws.db.execute("SELECT COUNT(*) FROM evals WHERE sim = 'wm-cli'").fetchone()[0] == 0

    # 任务不匹配的世界模型被 eval 拒绝
    cfg = _quick_cfg(tmp_path)
    with Workspace(cfg.workspace.root) as ws:
        register_artifact(ws, task="pusht", name="wm-pusht", kind="worldmodel", backend="latent", params={})
        with pytest.raises(Exception, match="属于任务 pusht"):
            service.run_eval(ws, cfg, "seek", sim="wm-pusht")


def test_diffusion_worldmodel_training_with_noise_success_head_and_cpu_resume(tmp_path):
    """FR-W5 + v0.4：diffusion 后端支持隐状态噪声注入、独立成功判定头、CPU 逐位续训与无缝评测。"""
    common = [
        'worldmodel.backend="diffusion"',
        "worldmodel.diffusion_steps=8",
        "worldmodel.sample_steps=3",
        "worldmodel.latent_noise_std=0.05",
        "worldmodel.use_success_head=true",
        "worldmodel.steps=12",
        "worldmodel.eval_every=6",
        "worldmodel.log_every=6",
    ]
    cfg_a = load_config(QUICK, [f'workspace.root="{tmp_path / "ws_da"}"', *common])
    cfg_b = load_config(QUICK, [f'workspace.root="{tmp_path / "ws_db"}"', *common])

    with Workspace(cfg_a.workspace.root) as wsa:
        build_dataset(wsa, cfg_a)
        art_a = train_worldmodel(wsa, cfg_a, "wm-diff-toy")
        assert art_a.backend == "diffusion" and art_a.params["use_success_head"] is True
        assert art_a.run_id is not None
        report = json.loads(
            (wsa.root / "runs" / art_a.run_id / "val_report.json").read_text(encoding="utf-8")
        )
        assert report["readout"]["success_source"] == "success_head"
        state_a = torch.load(checkpoint_path(wsa, art_a), map_location="cpu", weights_only=True)

        # 验证 NeuralSim 与共享评测器可直接加载 diffusion 产物
        loaded = build_worldmodel(
            art_a.backend, get_task("toy").spec, art_a.params, checkpoint_path(wsa, art_a)
        )
        out = loaded.read_task(torch.zeros(2, art_a.params["latent_channels"], 4, 4))
        assert "success_prob" in out and out["success_prob"].shape == (2,)

    class _Interrupt(BaseException):
        pass

    with Workspace(cfg_b.workspace.root) as wsb:
        build_dataset(wsb, cfg_b)

        def stop_at_6(step: int) -> None:
            if step == 6:
                raise _Interrupt()

        with pytest.raises(_Interrupt):
            train_worldmodel(wsb, cfg_b, "wm-diff-toy", on_step=stop_at_6)
        run_id = wsb.db.execute("SELECT id FROM runs WHERE kind = 'train_wm'").fetchone()["id"]
        art_b = train_worldmodel(wsb, cfg_b, "", resume=run_id)
        state_b = torch.load(checkpoint_path(wsb, art_b), map_location="cpu", weights_only=True)

    assert set(state_a) == set(state_b)
    for k in state_a:
        assert torch.equal(state_a[k], state_b[k]), f"diffusion 参数 {k} 在续训后不一致"


def test_latent_bound_and_dynamics_readout_gradient(tmp_path):
    """V5-W1：latent_bound 约束隐状态范围，且 dynamics_readout_weight > 0 时 readout 梯度反传给动力学。"""
    spec = get_task("toy").spec
    torch.manual_seed(0)
    model = LatentWorldModel(
        spec,
        context_frames=2,
        latent_channels=8,
        ae_width=8,
        d_model=16,
        n_heads=2,
        n_layers=1,
        readout_hidden=16,
        latent_bound=4.0,
    )
    # 即使喂入超大隐状态，输出也严格落在 (-4, 4) 内
    huge_z = torch.full((2, 2, 8, 8, 8), 50.0, dtype=torch.float32)
    acts = torch.zeros((2, 2, spec.action_dim), dtype=torch.float32)
    out_z = model.predict(huge_z, acts)
    assert float(out_z.abs().max().item()) <= 4.0

    # 仅保留 dynamics_readout_weight，其余损失置零，验证动力学参数仍收到非零梯度
    cfg = _quick_cfg(
        tmp_path,
        "worldmodel.recon_weight=0.0",
        "worldmodel.latent_weight=0.0",
        "worldmodel.pixel_weight=0.0",
        "worldmodel.readout_weight=1.0",
        "worldmodel.dynamics_readout_weight=1.0",
    )
    with Workspace(cfg.workspace.root) as ws:
        ds = build_dataset(ws, cfg)
        from roboarena.data.frames import FrameStore

        store = FrameStore.from_dataset_entries(ds.dir, ds.entries("train"))
        batch = store.worldmodel_batch(np.random.default_rng(0), 4, 2, 2)
    # 仅测试 dynamics 收到梯度（先把 readout 零梯度确认后反传）
    model.zero_grad()
    losses = compute_batch_losses(model, batch, cfg.worldmodel, torch.device("cpu"))
    losses["loss"].backward()
    dyn_grad_norm = sum(
        float(p.grad.abs().sum().item()) for p in model.dynamics.parameters() if p.grad is not None
    )
    assert dyn_grad_norm > 0.0


def test_two_stage_latent_and_flow_diffusion_training(tmp_path):
    """V5-W1 + V5-W2：两阶段预编码训练、课程展开、EMA 与 Rectified Flow 扩散端到端走通。"""
    cfg_lat = _quick_cfg(
        tmp_path,
        "worldmodel.two_stage=true",
        "worldmodel.stage1_steps=4",
        "worldmodel.steps=10",
        "worldmodel.eval_every=5",
        "worldmodel.log_every=5",
        "worldmodel.rollout_schedule=[2,4]",
        "worldmodel.scheduled_sampling_max=0.3",
        "worldmodel.dynamics_readout_weight=0.5",
        "worldmodel.latent_bound=4.0",
        "worldmodel.ema=0.95",
        "worldmodel.use_success_head=true",
    )
    with Workspace(cfg_lat.workspace.root) as ws:
        build_dataset(ws, cfg_lat)
        art_lat = train_worldmodel(ws, cfg_lat, "wm-lat-v2")
        assert art_lat.params["latent_bound"] == 4.0

        cfg_flow = load_config(
            QUICK,
            [
                f'workspace.root="{tmp_path / "ws"}"',
                'worldmodel.backend="diffusion"',
                'worldmodel.diffusion_init="flow"',
                "worldmodel.two_stage=true",
                "worldmodel.stage1_steps=4",
                "worldmodel.steps=10",
                "worldmodel.eval_every=5",
                "worldmodel.log_every=5",
                "worldmodel.diffusion_steps=8",
                "worldmodel.sample_steps=3",
                "worldmodel.latent_bound=4.0",
                "worldmodel.ema=0.95",
            ],
        )
        art_flow = train_worldmodel(ws, cfg_flow, "wm-flow-v2")
        assert art_flow.backend == "diffusion" and art_flow.params["diffusion_init"] == "flow"
        loaded = build_worldmodel(
            art_flow.backend, get_task("toy").spec, art_flow.params, checkpoint_path(ws, art_flow)
        )
        assert loaded.context_frames == cfg_flow.worldmodel.context_frames


def test_hybrid_worldmodel_training_openloop_drift_and_replay(tmp_path):
    """V5-W3 + V5-E1 + V5-E2：hybrid 后端两阶段训练、长开环漂移/状态误差与并排回放漂移分。"""
    # 无 label_fields 的任务拒绝构造 hybrid
    no_label_spec = TaskSpec(
        "nolabel", (32, 32, 3), np.zeros(2, np.float32), np.ones(2, np.float32), 10.0, 10
    )
    with pytest.raises(ConfigError, match="label_fields"):
        HybridWorldModel(no_label_spec)

    # 含角度字段的任务验证 SO(2) 旋转更新单位圆不变性
    ang_spec = TaskSpec(
        "ang_hybrid",
        (32, 32, 3),
        np.zeros(2, np.float32),
        np.ones(2, np.float32),
        10.0,
        10,
        label_fields={"pose": 3},
        angle_fields={"pose": (2,)},
    )
    h_ang = HybridWorldModel(
        ang_spec, context_frames=2, ae_width=8, appearance_dim=16, state_hidden=32, state_layers=1
    )
    h_ang.eval()
    z_in = h_ang.encode(torch.zeros((2, 2, 32, 32, 3), dtype=torch.uint8))
    z_out = h_ang.predict(z_in, torch.zeros((2, 2, 2), dtype=torch.float32))
    s_out, _ = h_ang.split_latent(z_out)
    # 角度分量 (sin, cos) 模长严格等于 1
    sin_c = s_out[:, 2]
    cos_c = s_out[:, 3]
    assert torch.allclose(sin_c**2 + cos_c**2, torch.ones(2), atol=1e-5)

    cfg = _quick_cfg(
        tmp_path,
        'worldmodel.backend="hybrid"',
        "worldmodel.stage1_steps=8",
        "worldmodel.steps=20",
        "worldmodel.eval_every=10",
        "worldmodel.log_every=5",
        "worldmodel.rollout_schedule=[2,4]",
        "worldmodel.appearance_dim=32",
        "worldmodel.state_hidden=64",
        "worldmodel.state_layers=2",
        "worldmodel.use_success_head=true",
        "worldmodel.ema=0.95",
    )
    with Workspace(cfg.workspace.root) as ws:
        build_dataset(ws, cfg)
        service.create_suite(ws, cfg)
        register_artifact(ws, task="toy", name="seek", kind="policy", backend="toy_seek", params={})
        art = train_worldmodel(ws, cfg, "wm-hybrid-toy")
        assert art.backend == "hybrid"

        ol = run_openloop(ws, cfg, "wm-hybrid-toy", horizon=6, n_episodes=4, force=True)
        assert len(ol.curve) == 6
        assert all(p.cycle_drift is not None and p.cycle_drift >= 0.0 for p in ol.curve)
        assert all(p.state_mae is not None and p.state_mae >= 0.0 for p in ol.curve)

        rep = replay_episode(ws, cfg, "seek", "wm-hybrid-toy", init_index=0, max_steps=6)
        assert rep.neural_drift is not None
        assert len(rep.neural_drift) == len(rep.real_frames)
        assert rep.neural_drift[0] == 0.0
