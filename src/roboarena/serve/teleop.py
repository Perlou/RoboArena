"""遥操作 WebSocket 通道（FR-S3、FR-A4、FR-A5、架构 9.3 节）。

M5a 阶段先接通真实仿真器（worldmodel="real"）以及握手鉴权、在线会话并发限制、
服务端定频步进、PNG 二进制帧编码与指标埋点；M3 补齐神经仿真器与并排对照。
"""

from __future__ import annotations

import asyncio
import json
import secrets
import threading
import time
from typing import Any

import cv2
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from roboarena.config import Config
from roboarena.core.errors import RoboArenaError
from roboarena.core.log import get_logger
from roboarena.core.seeding import derive_seed
from roboarena.serve.auth import authenticate_websocket
from roboarena.serve.metrics import ServiceMetrics
from roboarena.store.suites import load_suite
from roboarena.store.workspace import Workspace
from roboarena.tasks import get_task
from roboarena.tasks.api import InitState, Simulator, Task

log = get_logger(__name__)

CHANNEL_NEURAL = 0
CHANNEL_REAL = 1


def encode_png(frame: np.ndarray) -> bytes:
    """把 [H, W, 3] RGB uint8 画面编成 PNG 字节流。"""
    bgr = frame[:, :, ::-1]
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise RoboArenaError("PNG 编码失败")
    return encoded.tobytes()


class SessionTracker:
    """进程内统计在线遥操作会话数，超限时拒绝新连接（FR-A4）。"""

    def __init__(self, limit: int, metrics: ServiceMetrics) -> None:
        self.limit = limit
        self._metrics = metrics
        self._lock = threading.Lock()
        self._active = 0

    def acquire(self) -> bool:
        with self._lock:
            if self._active >= self.limit:
                return False
            self._active += 1
            self._metrics.teleop_sessions.set(self._active)
            return True

    def release(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)
            self._metrics.teleop_sessions.set(self._active)


def _select_init(
    ws_root: Any, cfg: Config, task: Task, *, suite_name: str | None, init_index: int | None
) -> InitState:
    if init_index is not None:
        target_suite = suite_name or cfg.eval.suite
        with Workspace(ws_root) as ws:
            suite = load_suite(ws, task.spec.name, target_suite)
        if not 0 <= init_index < len(suite.inits):
            raise RoboArenaError(f"初始状态下标 {init_index} 超出范围（0 到 {len(suite.inits) - 1}）")
        return task.decode_init(suite.inits[init_index])
    seed = derive_seed(cfg.seed, f"teleop:{secrets.token_hex(4)}")
    return task.sample_inits(1, seed)[0]


def _step_locked(sim: Simulator, lock: threading.Lock, action: np.ndarray) -> tuple[float, np.ndarray, float]:
    t0 = time.perf_counter()
    with lock:
        res = sim.step(action[None])
    return float(res.progress[0]), res.frames[0], (time.perf_counter() - t0) * 1000.0


def _reset_locked(sim: Simulator, lock: threading.Lock, init: InitState) -> tuple[float, np.ndarray, float]:
    t0 = time.perf_counter()
    with lock:
        res = sim.reset([init])
    return float(res.progress[0]), res.frames[0], (time.perf_counter() - t0) * 1000.0


async def handle_teleop(websocket: WebSocket) -> None:
    """处理 /ws/teleop 连接：先做握手鉴权与并发检查，通过后再 accept。"""
    state = websocket.app.state.roboarena
    cfg: Config = state.cfg
    metrics: ServiceMetrics = state.metrics
    tracker: SessionTracker = state.teleop_tracker

    raw_protocols = websocket.headers.get("sec-websocket-protocol", "")
    subprotocols = [p.strip() for p in raw_protocols.split(",") if p.strip()]
    principal, chosen_proto, code = authenticate_websocket(
        state.workspace_root,
        cfg.serve.auth,
        authorization=websocket.headers.get("authorization"),
        subprotocols=subprotocols,
        required_role="write",
    )
    if principal is None:
        # 握手阶段拒绝：不 accept，不建立会话（FR-A5）
        await websocket.close(code=4401 if code == 401 else 4403)
        return

    if not tracker.acquire():
        await websocket.close(code=4429, reason="遥操作同时在线会话数已达上限")
        return

    await websocket.accept(subprotocol=chosen_proto)
    session_id = secrets.token_hex(8)
    sim: Simulator | None = None
    ticker: asyncio.Task[None] | None = None
    send_lock = asyncio.Lock()

    try:
        log.info("遥操作会话建立", extra={"session": session_id, "principal": principal.name})
        task = get_task(cfg.task.name)
        spec = task.spec
        action_dim = len(spec.action_low)
        latest_action = ((spec.action_low + spec.action_high) * 0.5).astype(np.float32)
        latest_seq = 0
        step_index = 0
        current_init: InitState | None = None
        sim_lock = threading.Lock()
        started = False

        async def emit_frame(
            result_step: int, seq: int, progress: float, frame: np.ndarray, model_ms: float
        ) -> None:
            t_enc0 = time.perf_counter()
            png = await asyncio.to_thread(encode_png, frame)
            encode_ms = (time.perf_counter() - t_enc0) * 1000.0
            total_ms = model_ms + encode_ms
            metrics.inference_seconds.labels(stage="encode_png", backend="real").observe(encode_ms / 1000.0)
            metrics.teleop_frame_seconds.observe(total_ms / 1000.0)
            header = {
                "type": "frame",
                "seq": seq,
                "step": result_step,
                "progress": round(progress, 5),
                "real_progress": round(progress, 5),
                "ms": {
                    "model": round(model_ms, 3),
                    "encode": round(encode_ms, 3),
                    "total": round(total_ms, 3),
                },
            }
            async with send_lock:
                await websocket.send_text(json.dumps(header, ensure_ascii=False))
                await websocket.send_bytes(bytes([CHANNEL_REAL]) + png)

        async def tick_loop() -> None:
            nonlocal step_index
            period = 1.0 / max(spec.control_hz, 1.0)
            while True:
                await asyncio.sleep(period)
                if sim is None:
                    break
                action_snap = latest_action.copy()
                seq_snap = latest_seq
                progress, frame, model_ms = await asyncio.to_thread(_step_locked, sim, sim_lock, action_snap)
                metrics.inference_seconds.labels(stage="sim_step", backend="real").observe(model_ms / 1000.0)
                step_index += 1
                await emit_frame(step_index, seq_snap, progress, frame, model_ms)

        while True:
            raw_msg = await websocket.receive_text()
            try:
                msg: dict[str, Any] = json.loads(raw_msg)
            except json.JSONDecodeError:
                async with send_lock:
                    await websocket.send_text(
                        json.dumps({"type": "error", "message": "消息不是合法 JSON"}, ensure_ascii=False)
                    )
                continue

            msg_type = msg.get("type")
            if msg_type == "start":
                if started:
                    async with send_lock:
                        await websocket.send_text(
                            json.dumps(
                                {"type": "error", "message": "会话已经启动，请发 reset 重置"},
                                ensure_ascii=False,
                            )
                        )
                    continue
                worldmodel = str(msg.get("worldmodel") or "real")
                if worldmodel != "real":
                    async with send_lock:
                        await websocket.send_text(
                            json.dumps(
                                {
                                    "type": "error",
                                    "message": "神经仿真器在 M3 加入；当前支持 worldmodel='real'",
                                },
                                ensure_ascii=False,
                            )
                        )
                    continue
                init_val = msg.get("init")
                suite_val = msg.get("suite")
                try:
                    current_init = _select_init(
                        state.workspace_root,
                        cfg,
                        task,
                        suite_name=str(suite_val) if suite_val is not None else None,
                        init_index=int(init_val) if init_val is not None else None,
                    )
                except (RoboArenaError, ValueError) as exc:
                    async with send_lock:
                        await websocket.send_text(
                            json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False)
                        )
                    continue
                sim = task.make_real_sim()
                t0 = time.perf_counter()
                first = await asyncio.to_thread(sim.reset, [current_init])
                reset_ms = (time.perf_counter() - t0) * 1000.0
                started = True
                step_index = 0
                ready = {
                    "type": "ready",
                    "session": session_id,
                    "hz": spec.control_hz,
                    "frame": [spec.frame_shape[0], spec.frame_shape[1]],
                    "action_low": [float(x) for x in spec.action_low],
                    "action_high": [float(x) for x in spec.action_high],
                }
                async with send_lock:
                    await websocket.send_text(json.dumps(ready, ensure_ascii=False))
                await emit_frame(0, 0, float(first.progress[0]), first.frames[0], reset_ms)
                ticker = asyncio.create_task(tick_loop())

            elif msg_type == "action":
                if not started:
                    async with send_lock:
                        await websocket.send_text(
                            json.dumps(
                                {"type": "error", "message": "请先发送 start 启动会话"}, ensure_ascii=False
                            )
                        )
                    continue
                raw_action = msg.get("a")
                if not isinstance(raw_action, list) or len(raw_action) != action_dim:
                    async with send_lock:
                        await websocket.send_text(
                            json.dumps(
                                {"type": "error", "message": f"动作应为长度 {action_dim} 的数值列表"},
                                ensure_ascii=False,
                            )
                        )
                    continue
                arr = np.asarray(raw_action, dtype=np.float32)
                latest_action = np.clip(arr, spec.action_low, spec.action_high)
                if "seq" in msg:
                    latest_seq = int(msg["seq"])

            elif msg_type == "reset":
                if not started or sim is None or current_init is None:
                    async with send_lock:
                        await websocket.send_text(
                            json.dumps({"type": "error", "message": "会话尚未启动"}, ensure_ascii=False)
                        )
                    continue

                progress, frame, reset_ms = await asyncio.to_thread(
                    _reset_locked, sim, sim_lock, current_init
                )
                step_index = 0
                await emit_frame(0, latest_seq, progress, frame, reset_ms)

            else:
                async with send_lock:
                    await websocket.send_text(
                        json.dumps(
                            {"type": "error", "message": f"未知的控制消息类型：{msg_type!r}"},
                            ensure_ascii=False,
                        )
                    )
    except WebSocketDisconnect:
        pass
    finally:
        if ticker is not None:
            ticker.cancel()
            try:
                await ticker
            except asyncio.CancelledError:
                pass
        if sim is not None:
            sim.close()
        tracker.release()
        log.info("遥操作会话结束", extra={"session": session_id})
