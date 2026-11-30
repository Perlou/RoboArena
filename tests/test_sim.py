"""共享仿真器契约测试（FR-W3、FR-W4、架构第 12 节）：RealSim 与 NeuralSim 跑同一组断言。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from roboarena.eval.runner import evaluate
from roboarena.policies import build_policy
from roboarena.sim import NeuralSim
from roboarena.tasks import get_task
from roboarena.worldmodel.diffusion import DiffusionWorldModel
from roboarena.worldmodel.hybrid import HybridWorldModel
from roboarena.worldmodel.latent import LatentWorldModel


@pytest.fixture(params=["real", "neural", "diffusion", "diffusion_flow", "hybrid"])
def sim_pair(request):
    task = get_task("toy")
    if request.param == "real":
        sim = task.make_real_sim()
    elif request.param == "neural":
        torch.manual_seed(0)
        model = LatentWorldModel(
            task.spec,
            context_frames=2,
            latent_channels=8,
            ae_width=16,
            d_model=32,
            n_heads=2,
            n_layers=2,
            readout_hidden=32,
            latent_bound=4.0,
        )
        model.eval()
        sim = NeuralSim(task, model, name="wm-unit", device=torch.device("cpu"), record_timings=True)
    elif request.param == "diffusion":
        torch.manual_seed(0)
        model = DiffusionWorldModel(
            task.spec,
            context_frames=2,
            latent_channels=8,
            ae_width=16,
            d_model=32,
            n_heads=2,
            n_layers=2,
            readout_hidden=32,
            use_success_head=True,
            diffusion_steps=8,
            sample_steps=3,
            diffusion_init="fixed_noise",
            latent_bound=4.0,
        )
        model.eval()
        sim = NeuralSim(task, model, name="wm-diff-unit", device=torch.device("cpu"), record_timings=True)
    elif request.param == "diffusion_flow":
        torch.manual_seed(0)
        model = DiffusionWorldModel(
            task.spec,
            context_frames=2,
            latent_channels=8,
            ae_width=16,
            d_model=32,
            n_heads=2,
            n_layers=2,
            readout_hidden=32,
            use_success_head=True,
            diffusion_steps=8,
            sample_steps=3,
            diffusion_init="flow",
            latent_bound=4.0,
        )
        model.eval()
        sim = NeuralSim(task, model, name="wm-flow-unit", device=torch.device("cpu"), record_timings=True)
    else:
        torch.manual_seed(0)
        model = HybridWorldModel(
            task.spec,
            context_frames=2,
            ae_width=16,
            appearance_dim=32,
            state_hidden=64,
            state_layers=2,
            readout_hidden=32,
            use_success_head=True,
        )
        model.eval()
        sim = NeuralSim(task, model, name="wm-hybrid-unit", device=torch.device("cpu"), record_timings=True)
    yield task, sim
    sim.close()


def _rand_actions(spec, rng, n):
    return rng.uniform(spec.action_low, spec.action_high, size=(n, spec.action_dim)).astype(np.float32)


def _check_step_result(res, spec, n):
    assert res.frames.shape == (n, *spec.frame_shape) and res.frames.dtype == np.uint8
    assert res.progress.shape == (n,) and res.progress.dtype == np.float32
    assert bool(((res.progress >= 0.0) & (res.progress <= 1.0)).all())
    assert res.success.shape == (n,) and res.success.dtype == bool
    assert set(res.labels) == set(spec.label_fields)
    for k, dim in spec.label_fields.items():
        assert res.labels[k].shape == (n, dim) and res.labels[k].dtype == np.float32


def test_simulator_contract_shapes_and_reset_resize(sim_pair):
    task, sim = sim_pair
    spec = task.spec
    inits = task.sample_inits(3, seed=11)
    first = sim.reset(inits)
    _check_step_result(first, spec, 3)

    step1 = sim.step(_rand_actions(spec, np.random.default_rng(1), 3))
    _check_step_result(step1, spec, 3)

    # 重置为不同批大小
    small = sim.reset(inits[1:2])
    _check_step_result(small, spec, 1)
    assert np.array_equal(small.frames[0], first.frames[1])
    _check_step_result(sim.step(_rand_actions(spec, np.random.default_rng(2), 1)), spec, 1)

    with pytest.raises(ValueError, match="形状"):
        sim.step(np.zeros((4, spec.action_dim), dtype=np.float32))


def test_simulator_determinism_and_batch_equals_sequential(sim_pair):
    """FR-W3：同一仿真器重复展开确定；批量并行展开与逐个展开数值一致。"""
    task, sim = sim_pair
    spec, n, steps = task.spec, 4, 5
    inits = task.sample_inits(n, seed=13)
    actions = [_rand_actions(spec, np.random.default_rng(t), n) for t in range(steps)]

    def rollout(indices):
        first = sim.reset([inits[i] for i in indices])
        frames, progress = [first.frames], [first.progress]
        labels = {k: [first.labels[k]] for k in spec.label_fields}
        for a in actions:
            res = sim.step(a[indices])
            frames.append(res.frames)
            progress.append(res.progress)
            for k in spec.label_fields:
                labels[k].append(res.labels[k])
        return np.stack(frames), np.stack(progress), {k: np.stack(v) for k, v in labels.items()}

    f_all, p_all, l_all = rollout(list(range(n)))
    f_again, p_again, l_again = rollout(list(range(n)))
    assert np.array_equal(f_all, f_again)
    assert np.array_equal(p_all, p_again)
    for k in spec.label_fields:
        assert np.array_equal(l_all[k], l_again[k])

    for i in range(n):
        f_one, p_one, l_one = rollout([i])
        # 第 0 步完全一致；后续步骤允许 uint8 舍入边界 ±1 与浮点误差 1e-4
        assert np.array_equal(f_one[0, 0], f_all[0, i])
        assert int(np.max(np.abs(f_one[:, 0].astype(np.int16) - f_all[:, i].astype(np.int16)))) <= 1
        assert np.allclose(p_one[:, 0], p_all[:, i], atol=1e-4)
        for k in spec.label_fields:
            assert np.allclose(l_one[k][:, 0], l_all[k][:, i], atol=1e-4)


def test_neural_sim_step0_matches_real_sim_and_runs_shared_evaluator():
    """FR-W4：第 0 帧与真实仿真器逐像素相同，评测循环不区分仿真器类型。"""
    task = get_task("toy")
    inits = task.sample_inits(4, seed=21)
    torch.manual_seed(0)
    model = LatentWorldModel(
        task.spec,
        context_frames=2,
        latent_channels=8,
        ae_width=16,
        d_model=32,
        n_heads=2,
        n_layers=2,
        readout_hidden=32,
    )
    model.eval()
    real = task.make_real_sim()
    neural = NeuralSim(task, model, name="wm-eq", device=torch.device("cpu"), record_timings=True)
    try:
        r0 = real.reset(inits)
        n0 = neural.reset(inits)
        assert np.array_equal(n0.frames, r0.frames)
        assert "encode" in neural.last_timings_ms

        policy = build_policy("random", task.spec, {"chunk": 2}, None, "random")
        res = evaluate(policy, neural, inits, max_steps=6, n_exec=2, rng=np.random.default_rng(0))
        assert len(res) == 4
        assert {"predict", "decode", "read_task"} <= set(neural.last_timings_ms)
    finally:
        real.close()
        neural.close()


def test_neural_sim_drift_tracking_and_reencode_projection():
    """V5-S1：NeuralSim 支持循环一致性漂移分监测与周期性流形重投影，且保持批量独立。"""
    task = get_task("toy")
    inits = task.sample_inits(3, seed=31)
    torch.manual_seed(0)
    model = LatentWorldModel(
        task.spec,
        context_frames=2,
        latent_channels=8,
        ae_width=16,
        d_model=32,
        n_heads=2,
        n_layers=2,
        readout_hidden=32,
        latent_bound=4.0,
    )
    model.eval()
    sim = NeuralSim(
        task,
        model,
        name="wm-drift",
        device=torch.device("cpu"),
        track_drift=True,
        reencode_every=2,
    )
    try:
        sim.reset(inits)
        assert sim.last_drift is not None and np.all(sim.last_drift == 0.0)
        acts = [_rand_actions(task.spec, np.random.default_rng(t), 3) for t in range(4)]
        drifts = []
        for a in acts:
            sim.step(a)
            assert sim.last_drift is not None
            assert sim.last_drift.shape == (3,)
            assert bool(np.isfinite(sim.last_drift).all() and (sim.last_drift >= 0.0).all())
            drifts.append(sim.last_drift.copy())
        # 逐个跑第 1 个样本，漂移分应与批量结果一致
        sim.reset([inits[1]])
        for t, a in enumerate(acts):
            sim.step(a[1:2])
            assert sim.last_drift is not None
            assert np.allclose(sim.last_drift[0], drifts[t][1], atol=1e-4)
    finally:
        sim.close()
