"""M5a 在线服务测试：令牌、后台任务队列、查询接口、鉴权、限流、可观测性、对话接口、遥操作与延迟基准。"""

from __future__ import annotations

import io
import json
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from roboarena.config import load_config
from roboarena.core.errors import ConfigError, ConflictError, NotFoundError
from roboarena.core.log import setup_logging
from roboarena.eval import service as eval_service
from roboarena.llm.api import ToolCall
from roboarena.llm.gateway import Gateway
from roboarena.llm.scripted import ScriptedModel
from roboarena.serve.app import create_app
from roboarena.serve.bench import benchmark_latency
from roboarena.store.jobs import create_job, get_job, job_counts, mark_stale_jobs, next_queued_job, update_job
from roboarena.store.registry import register_artifact
from roboarena.store.tokens import create_token, list_tokens, revoke_token, verify_token
from roboarena.store.workspace import Workspace

from .conftest import QUICK

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_cfg(tmp_path, *extra_overrides: str):
    return load_config(QUICK, [f'workspace.root="{tmp_path / "ws"}"', *extra_overrides])


def _seed_workspace(cfg):
    """在玩具工作区里建好评测集和两个策略（seek 与 random），其中 random 先跑一次评测。"""
    with Workspace(cfg.workspace.root) as ws:
        eval_service.create_suite(ws, cfg)
        register_artifact(ws, task="toy", name="seek", kind="policy", backend="toy_seek", params={})
        register_artifact(ws, task="toy", name="random", kind="policy", backend="random", params={"chunk": 2})
        outcome = eval_service.run_eval(ws, cfg, "random")
    return outcome


# ---- 令牌与任务存储单元测试 ----


def test_tokens_store_only_hash_and_revoke_immediately(ws):
    rec, raw = create_token(ws, "reader-1", "read")
    assert rec.role == "read" and rec.revoked_at is None
    row = ws.db.execute("SELECT hash FROM tokens WHERE id = ?", (rec.id,)).fetchone()
    assert row["hash"] != raw and raw not in row["hash"]
    assert verify_token(ws, raw) == rec
    assert verify_token(ws, raw + "x") is None
    assert verify_token(ws, "") is None

    with pytest.raises(ConflictError):
        create_token(ws, "reader-1", "write")

    revoked = revoke_token(ws, "reader-1")
    assert revoked.revoked_at is not None
    assert verify_token(ws, raw) is None
    assert list_tokens(ws, include_revoked=False) == []
    assert len(list_tokens(ws, include_revoked=True)) == 1
    with pytest.raises(ConflictError):
        revoke_token(ws, "reader-1")
    with pytest.raises(NotFoundError):
        revoke_token(ws, "ghost")


def test_jobs_store_fifo_and_stale_recovery(ws):
    j1 = create_job(ws, "eval", {"policy": "seek"}, trace_id="trace-a")
    j2 = create_job(ws, "eval", {"policy": "random"}, trace_id="trace-b")
    assert next_queued_job(ws) == j1
    assert job_counts(ws) == {"queued": 2, "running": 0}

    update_job(ws, j1.id, status="running", progress=0.5)
    assert next_queued_job(ws) == j2
    assert job_counts(ws) == {"queued": 1, "running": 1}

    assert mark_stale_jobs(ws) == 1
    assert get_job(ws, j1.id).status == "interrupted"
    assert get_job(ws, j2.id).status == "queued"
    assert job_counts(ws) == {"queued": 1, "running": 0}


# ---- FR-A3：非回环监听必须启用鉴权 ----


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "::"])
def test_non_loopback_without_auth_refuses_to_start(tmp_path, host):
    cfg = _make_cfg(tmp_path, f'serve.host="{host}"', 'serve.auth="off"')
    with pytest.raises(ConfigError, match="必须启用鉴权"):
        create_app(cfg)


def test_non_loopback_with_auth_is_allowed(tmp_path):
    cfg = _make_cfg(tmp_path, 'serve.host="0.0.0.0"', 'serve.auth="on"')
    app = create_app(cfg)
    assert app is not None


# ---- FR-S1 / FR-S2：查询接口、后台任务与重启恢复 ----


def test_rest_queries_and_background_eval_job(tmp_path):
    cfg = _make_cfg(tmp_path)
    seeded = _seed_workspace(cfg)

    # 预先塞一条遗留的 running 任务，验证服务启动时自动标为 interrupted（FR-S2）
    with Workspace(cfg.workspace.root) as ws:
        stale = create_job(ws, "eval", {"policy": "random"})
        update_job(ws, stale.id, status="running", progress=0.25)

    app = create_app(cfg)
    with TestClient(app) as client:
        assert client.get("/api/health/live").json() == {"status": "ok"}
        ready = client.get("/api/health/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "ready" and ready.json()["worker_alive"] is True

        # OpenAPI 文档可正常生成
        schema = client.get("/openapi.json").json()
        assert "/api/leaderboard" in schema["paths"] and "/api/chat" in schema["paths"]

        # 遗留任务被标为 interrupted
        stale_out = client.get(f"/api/jobs/{stale.id}").json()
        assert stale_out["status"] == "interrupted" and stale_out["error"]

        # 查询任务、策略、评测集、排行榜、运行记录、逐回合结果
        tasks = client.get("/api/tasks").json()
        assert any(t["name"] == "toy" for t in tasks)
        arts = client.get("/api/artifacts", params={"task": "toy", "kind": "policy"}).json()
        assert {a["name"] for a in arts} == {"seek", "random"}
        suites = client.get("/api/suites", params={"task": "toy"}).json()
        assert len(suites) == 1 and suites[0]["name"] == "main" and suites[0]["n_inits"] == 16

        board = client.get("/api/leaderboard", params={"suite": "main", "sim": "real"}).json()
        assert [r["policy"] for r in board["rows"]] == ["random"]

        episodes = client.get(f"/api/evals/{seeded.eval_id}/episodes").json()
        assert episodes["policy"] == "random" and len(episodes["episodes"]) == 16

        runs = client.get("/api/runs", params={"kind": "eval"}).json()
        assert len(runs) == 1
        detail = client.get(f"/api/runs/{runs[0]['id']}").json()
        assert detail["id"] == runs[0]["id"] and detail["metrics"][0]["name"] == "success_rate"

        # 未知世界模型或尚无评测记录的世界模型均返回 404
        assert client.get("/api/agreement", params={"worldmodel": "ghost"}).status_code == 404
        assert client.get("/api/openloop", params={"worldmodel": "ghost"}).status_code == 404
        with Workspace(cfg.workspace.root) as ws:
            register_artifact(ws, task="toy", name="wm-stub", kind="worldmodel", backend="latent", params={})
        assert client.get("/api/agreement", params={"worldmodel": "wm-stub"}).status_code == 404

        # 提交后台评测任务（seek 应 16/16 成功）并等待完成
        submit = client.post("/api/jobs", json={"policy": "seek"}, headers={"X-Request-ID": "req-eval-01"})
        assert submit.status_code == 202
        job_id = submit.json()["id"]
        assert submit.json()["trace_id"] == "req-eval-01"

        deadline = time.monotonic() + 10.0
        final = submit.json()
        while time.monotonic() < deadline and final["status"] in ("queued", "running"):
            time.sleep(0.05)
            final = client.get(f"/api/jobs/{job_id}").json()
        assert final["status"] == "done" and final["progress"] == 1.0
        assert final["payload"]["result"]["successes"] == 16

        # 排行榜现已包含 seek 且排第一
        board2 = client.get("/api/leaderboard").json()
        assert [r["policy"] for r in board2["rows"]] == ["seek", "random"]
        assert board2["rows"][0]["rate"] == 1.0


# ---- FR-A1/A2/A4 + FR-O1/O2/O3/O4：鉴权、限流、结构化日志、追踪编号、指标、令牌不进日志 ----


def test_auth_roles_revocation_rate_limit_and_observability(tmp_path):
    now_t = [100.0]
    cfg = _make_cfg(tmp_path, 'serve.auth="on"', "serve.jobs_rate_limit=2", "serve.jobs_rate_window_s=60")
    _seed_workspace(cfg)
    with Workspace(cfg.workspace.root) as ws:
        _, read_tok = create_token(ws, "reader", "read")
        _, write_tok = create_token(ws, "writer", "write")

    buf = io.StringIO()
    setup_logging("INFO", stream=buf)

    app = create_app(cfg, clock=lambda: now_t[0])
    with TestClient(app) as client:
        # live 始终免鉴权；ready 与 metrics 需要只读令牌
        assert client.get("/api/health/live").status_code == 200
        assert client.get("/api/health/ready").status_code == 401
        assert client.get("/metrics").status_code == 401
        assert client.get("/api/tasks").status_code == 401

        read_h = {"Authorization": f"Bearer {read_tok}"}
        write_h = {"Authorization": f"Bearer {write_tok}"}

        r_ready = client.get("/api/health/ready", headers={**read_h, "X-Request-ID": "trace-ready-1"})
        assert r_ready.status_code == 200
        assert r_ready.headers["X-Request-ID"] == "trace-ready-1"

        # 只读令牌提交任务返回 403
        assert client.post("/api/jobs", json={"policy": "seek"}, headers=read_h).status_code == 403

        # 可写令牌提交 2 次成功，第 3 次触发限流 429；推进时间窗后恢复
        r1 = client.post(
            "/api/jobs", json={"policy": "seek"}, headers={**write_h, "X-Request-ID": "job-tr-1"}
        )
        r2 = client.post("/api/jobs", json={"policy": "random"}, headers=write_h)
        r3 = client.post("/api/jobs", json={"policy": "seek"}, headers=write_h)
        assert (r1.status_code, r2.status_code, r3.status_code) == (202, 202, 429)
        now_t[0] += 61.0
        r4 = client.post("/api/jobs", json={"policy": "seek"}, headers=write_h)
        assert r4.status_code == 202

        # 等待队列排空以便检查后台任务的 trace_id 日志
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if client.get(f"/api/jobs/{r4.json()['id']}", headers=read_h).json()["status"] == "done":
                break
            time.sleep(0.05)

        # Prometheus 指标端点
        metrics_resp = client.get("/metrics", headers=read_h)
        assert metrics_resp.status_code == 200
        body = metrics_resp.text
        assert "roboarena_http_requests_total" in body
        assert "roboarena_http_request_seconds" in body
        assert "roboarena_jobs_total" in body
        assert "roboarena_jobs_queued" in body
        assert "roboarena_teleop_sessions" in body

        # 吊销令牌后立刻失效
        with Workspace(cfg.workspace.root) as ws:
            revoke_token(ws, "reader")
        assert client.get("/api/tasks", headers=read_h).status_code == 401

    # 校验结构化 JSON 日志、trace_id 透传到后台任务，以及任何令牌明文都未出现在日志里（FR-O4）
    raw_logs = buf.getvalue()
    assert read_tok not in raw_logs and write_tok not in raw_logs
    entries = [json.loads(line) for line in raw_logs.splitlines() if line.strip()]
    assert any(e.get("trace_id") == "trace-ready-1" for e in entries)
    assert any(e.get("trace_id") == "job-tr-1" and "后台任务" in e.get("msg", "") for e in entries)


# ---- 对话接口与令牌角色权限映射（FR-G3 + FR-A2） ----


def test_chat_api_enforces_token_role_and_supports_resume(tmp_path):
    cfg = _make_cfg(tmp_path, 'serve.auth="on"')
    _seed_workspace(cfg)
    with Workspace(cfg.workspace.root) as ws:
        _, read_tok = create_token(ws, "chat-r", "read")
        _, write_tok = create_token(ws, "chat-w", "write")

    # 脚本按请求顺序执行
    script = iter(
        [
            # 1) 只读令牌调 list_policies（放行）+ remove_policy（拒绝，即使 confirm=true）
            ToolCall("c1", "list_policies", {}),
            ToolCall("c2", "remove_policy", {"name": "random"}),
            "共有 2 个策略，删除操作没有权限。",
            # 2) 接着上次对话再聊一轮
            "刚才已经查过了，共 2 个策略。",
            # 3) 可写令牌不带 confirm 调 remove_policy → declined
            ToolCall("c3", "remove_policy", {"name": "random"}),
            "需要你确认后才能删除。",
            # 4) 可写令牌带 confirm=true 调 remove_policy → ok
            ToolCall("c4", "remove_policy", {"name": "random"}),
            "已删除策略 random。",
        ]
    )

    def make_gw(c, _ws):
        return Gateway(c.llm, models={"qwen7b": ScriptedModel("qwen7b", lambda _m, _t: next(script))})

    app = create_app(cfg, gateway_factory=make_gw)
    read_h = {"Authorization": f"Bearer {read_tok}"}
    write_h = {"Authorization": f"Bearer {write_tok}"}

    with TestClient(app) as client:
        # 1) 只读令牌即使传 confirm=true，remove_policy 仍被拒绝（denied）
        t1 = client.post(
            "/api/chat", json={"message": "列出策略并删掉 random", "confirm": True}, headers=read_h
        )
        assert t1.status_code == 200
        d1 = t1.json()
        assert d1["role"] == "read"
        assert [(e["name"], e["status"]) for e in d1["events"]] == [
            ("list_policies", "ok"),
            ("remove_policy", "denied"),
        ]
        # 策略未被删除
        assert {a["name"] for a in client.get("/api/artifacts", headers=read_h).json()} == {"seek", "random"}

        # 2) 接着聊同一 session
        t2 = client.post(
            "/api/chat", json={"message": "再说一遍", "session_id": d1["session_id"]}, headers=read_h
        )
        assert t2.status_code == 200 and t2.json()["session_id"] == d1["session_id"]
        hist = client.get(f"/api/chat/{d1['session_id']}", headers=read_h).json()
        assert hist["turns"] == 2 and len(hist["history"]) == 2

        # 3) 可写令牌未带 confirm → declined，仍不删除
        t3 = client.post("/api/chat", json={"message": "删掉 random"}, headers=write_h)
        assert t3.status_code == 200
        assert t3.json()["events"][0]["status"] == "declined"
        assert {a["name"] for a in client.get("/api/artifacts", headers=write_h).json()} == {"seek", "random"}

        # 4) 可写令牌带 confirm=true → ok & approved=True，实际删除
        t4 = client.post("/api/chat", json={"message": "确认删掉 random", "confirm": True}, headers=write_h)
        assert t4.status_code == 200
        assert t4.json()["events"][0]["status"] == "ok" and t4.json()["events"][0]["approved"] is True
        assert {a["name"] for a in client.get("/api/artifacts", headers=write_h).json()} == {"seek"}


# ---- FR-S3 / FR-A4 / FR-A5：遥操作 WebSocket 鉴权、会话上限与画面帧 ----


def test_teleop_websocket_auth_stepping_and_session_limit(tmp_path):
    cfg = _make_cfg(tmp_path, 'serve.auth="on"', "serve.max_teleop_sessions=1")
    _seed_workspace(cfg)
    with Workspace(cfg.workspace.root) as ws:
        _, read_tok = create_token(ws, "ws-r", "read")
        _, write_tok = create_token(ws, "ws-w", "write")

    app = create_app(cfg)
    with TestClient(app) as client:
        # 无令牌与只读令牌在握手阶段被拒绝（FR-A5）
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/teleop"):
                pass
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/teleop", subprotocols=[f"bearer.{read_tok}"]):
                pass

        # 可写令牌通过子协议连接成功
        with client.websocket_connect("/ws/teleop", subprotocols=[f"bearer.{write_tok}"]) as sock:
            # 超过并发上限（max_teleop_sessions=1）的新连接被拒绝（FR-A4）
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect("/ws/teleop", subprotocols=[f"bearer.{write_tok}"]):
                    pass

            # 请求不存在的世界模型 → 清晰中文报错
            sock.send_text(json.dumps({"type": "start", "worldmodel": "wm-future"}))
            err = json.loads(sock.receive_text())
            assert err["type"] == "error" and "世界模型" in err["message"]

            # 启动真实仿真器
            sock.send_text(json.dumps({"type": "start", "worldmodel": "real", "init": 0}))
            ready = json.loads(sock.receive_text())
            assert ready["type"] == "ready" and ready["frame"] == [32, 32] and ready["hz"] == 10.0

            # 首帧（文本头 + 二进制通道号 + PNG）
            f0 = json.loads(sock.receive_text())
            b0 = sock.receive_bytes()
            assert f0["type"] == "frame" and f0["step"] == 0
            assert b0[0] == 1 and b0[1:9] == PNG_MAGIC

            # 发送动作并等待服务端按 10 Hz 节拍推送下一帧
            sock.send_text(json.dumps({"type": "action", "a": [0.9, 0.9], "seq": 7}))
            f1 = json.loads(sock.receive_text())
            b1 = sock.receive_bytes()
            assert f1["type"] == "frame" and f1["step"] >= 1
            assert b1[0] == 1 and b1[1:9] == PNG_MAGIC

            # 重置
            sock.send_text(json.dumps({"type": "reset"}))
            seen_reset = False
            for _ in range(5):
                msg = json.loads(sock.receive_text())
                _ = sock.receive_bytes()
                if msg.get("step") == 0:
                    seen_reset = True
                    break
            assert seen_reset

        # 断开后指标归零，可以再次建立连接
        with client.websocket_connect("/ws/teleop", subprotocols=[f"bearer.{write_tok}"]):
            pass


# ---- FR-S4：延迟基准 ----


def test_benchmark_latency_measures_stages_and_policy(tmp_path):
    cfg = _make_cfg(tmp_path)
    _seed_workspace(cfg)
    with Workspace(cfg.workspace.root) as ws:
        res = benchmark_latency(ws, cfg, steps=20, warmup=3)
        assert res.task == "toy" and res.sim == "real" and res.policy is None
        assert [s.stage for s in res.stages] == ["sim_step", "encode_png"]
        assert res.total.p50_ms > 0 and res.achieved_hz > 0

        res_pol = benchmark_latency(ws, cfg, policy_name="seek", steps=10, warmup=2)
        assert [s.stage for s in res_pol.stages] == ["policy_act", "sim_step", "encode_png"]
        assert res_pol.policy == "seek"


# ---- 审计回归测试：查询参数校验、WebSocket 畸形动作容错、同会话并发保护 ----


def test_query_params_reject_injection_and_malformed_ws_actions_do_not_crash(tmp_path):
    cfg = _make_cfg(tmp_path)
    _seed_workspace(cfg)
    app = create_app(cfg)
    with TestClient(app) as client:
        assert client.get("/api/leaderboard", params={"suite": 'main"\n[serve]'}).status_code == 422
        assert client.get("/api/artifacts", params={"task": "../etc"}).status_code == 422

        with client.websocket_connect("/ws/teleop") as sock:
            sock.send_text(json.dumps({"type": "start", "worldmodel": "real", "init": 0}))
            _ = sock.receive_text()  # ready
            _ = sock.receive_text()  # frame 0 header
            _ = sock.receive_bytes()  # frame 0 png

            sock.send_text(json.dumps({"type": "action", "a": ["bad", 0.5], "seq": 1}))
            # 读取期间可能穿插定时帧，直到收到 error
            got_err = False
            for _ in range(5):
                msg = json.loads(sock.receive_text())
                if msg.get("type") == "frame":
                    _ = sock.receive_bytes()
                    continue
                if msg.get("type") == "error" and "合法数值" in msg["message"]:
                    got_err = True
                    break
            assert got_err


def test_concurrent_chat_on_same_session_returns_409(tmp_path):
    import threading

    cfg = _make_cfg(tmp_path)
    _seed_workspace(cfg)
    entered = threading.Event()
    release = threading.Event()
    calls = [0]

    def slow_reply(_messages, _tools):
        calls[0] += 1
        if calls[0] == 2:
            entered.set()
            release.wait(timeout=5.0)
        return "好的。"

    def make_gw(c, _ws):
        return Gateway(c.llm, models={"qwen7b": ScriptedModel("qwen7b", slow_reply)})

    app = create_app(cfg, gateway_factory=make_gw)
    with TestClient(app) as client:
        first = client.post("/api/chat", json={"message": "第一句"})
        assert first.status_code == 200
        sid = first.json()["session_id"]

        statuses: list[int] = []

        def run_second():
            statuses.append(
                client.post("/api/chat", json={"message": "第二句", "session_id": sid}).status_code
            )

        t = threading.Thread(target=run_second)
        t.start()
        assert entered.wait(timeout=5.0)
        conflict = client.post("/api/chat", json={"message": "并发冲突", "session_id": sid})
        assert conflict.status_code == 409
        release.set()
        t.join(timeout=5.0)
        assert statuses == [200]


# ---- M3 神经仿真器集成：后台评测任务、并排对照遥操作、分环节延迟基准 ----


def test_neural_worldmodel_in_jobs_teleop_compare_real_and_bench(tmp_path):
    from roboarena.data.dataset import build_dataset
    from roboarena.worldmodel.train import train_worldmodel

    cfg = _make_cfg(
        tmp_path,
        "worldmodel.steps=10",
        "worldmodel.eval_every=10",
        "worldmodel.log_every=5",
    )
    _seed_workspace(cfg)
    with Workspace(cfg.workspace.root) as ws:
        build_dataset(ws, cfg)
        train_worldmodel(ws, cfg, "wm-srv")

        # 延迟基准输出 encode / predict / decode / read_task / sim_step / encode_png
        bench = benchmark_latency(ws, cfg, sim="wm-srv", steps=6, warmup=1)
        assert bench.sim == "wm-srv" and bench.achieved_hz > 0
        assert [s.stage for s in bench.stages] == [
            "encode",
            "predict",
            "decode",
            "read_task",
            "sim_step",
            "encode_png",
        ]

    app = create_app(cfg)
    with TestClient(app) as client:
        # 1) POST /api/jobs 提交神经仿真器评测任务并跑完
        sub = client.post("/api/jobs", json={"policy": "seek", "sim": "wm-srv", "suite": "main"})
        assert sub.status_code == 202
        job_id = sub.json()["id"]

        deadline = time.monotonic() + 20.0
        final = {}
        while time.monotonic() < deadline:
            final = client.get(f"/api/jobs/{job_id}").json()
            if final["status"] in ("done", "failed"):
                break
            time.sleep(0.05)
        assert final["status"] == "done" and final["payload"]["result"]["sim"] == "wm-srv"

        board = client.get("/api/leaderboard", params={"suite": "main", "sim": "wm-srv"})
        assert board.status_code == 200 and len(board.json()["rows"]) == 1

        # 也给 seek 跑一次 real 评测，随后验证 /api/agreement 与 /api/openloop 返回完整 200 数据
        sub_r = client.post("/api/jobs", json={"policy": "seek", "sim": "real", "suite": "main"})
        assert sub_r.status_code == 202
        r_job = sub_r.json()["id"]
        while time.monotonic() < deadline:
            st = client.get(f"/api/jobs/{r_job}").json()["status"]
            if st in ("done", "failed"):
                break
            time.sleep(0.05)

        agr = client.get("/api/agreement", params={"worldmodel": "wm-srv", "suite": "main"})
        assert agr.status_code == 200
        agr_data = agr.json()
        assert agr_data["worldmodel"] == "wm-srv" and agr_data["n_policies"] >= 1
        assert len(agr_data["points"]) == agr_data["n_policies"]

        ol = client.get("/api/openloop", params={"worldmodel": "wm-srv", "horizon": 5, "n_episodes": 4})
        assert ol.status_code == 200
        ol_data = ol.json()
        assert ol_data["worldmodel"] == "wm-srv" and len(ol_data["curve"]) == ol_data["horizon"]

        # v0.4：多模型对比接口（/api/compare_worldmodels）与单回合真实 vs 神经并排回放（/api/replay）
        cmp_resp = client.get("/api/compare_worldmodels", params={"suite": "main"})
        assert cmp_resp.status_code == 200
        cmp_data = cmp_resp.json()
        assert len(cmp_data["rows"]) == 1 and cmp_data["rows"][0]["worldmodel"] == "wm-srv"
        assert cmp_data["rows"][0]["n_policies"] >= 1
        assert cmp_data["rows"][0]["trusted_horizon"] is not None

        rep_resp = client.get(
            "/api/replay",
            params={
                "policy": "seek",
                "worldmodel": "wm-srv",
                "suite": "main",
                "init_index": 0,
                "max_steps": 6,
            },
        )
        assert rep_resp.status_code == 200
        rep_data = rep_resp.json()
        assert rep_data["policy"] == "seek" and rep_data["worldmodel"] == "wm-srv"
        assert len(rep_data["real_frames_b64"]) >= 2
        assert rep_data["neural_frames_b64"] is not None
        assert len(rep_data["neural_frames_b64"]) == len(rep_data["real_frames_b64"])
        assert len(rep_data["real_progress"]) == len(rep_data["real_frames_b64"])

        # v0.4：世界模型 LRU 缓存命中（两次构造共享同一只读权重对象）
        import torch

        from roboarena.sim import NeuralSim, build_simulator, clear_worldmodel_cache
        from roboarena.tasks import get_task

        clear_worldmodel_cache()
        with Workspace(cfg.workspace.root) as ws_cache:
            task_obj = get_task("toy")
            s1 = build_simulator(ws_cache, task_obj, "wm-srv", device=torch.device("cpu"))
            s2 = build_simulator(ws_cache, task_obj, "wm-srv", device=torch.device("cpu"))
            assert isinstance(s1, NeuralSim) and isinstance(s2, NeuralSim)
            assert s1.model is s2.model
            s1.close()
            s2.close()
            clear_worldmodel_cache()
            s3 = build_simulator(ws_cache, task_obj, "wm-srv", device=torch.device("cpu"))
            assert isinstance(s3, NeuralSim) and s3.model is not s1.model
            s3.close()

        # 2) WebSocket 遥操作：神经仿真器 + compare_real=true 并排双通道（通道 0 神经、通道 1 真实）
        with client.websocket_connect("/ws/teleop") as sock:
            sock.send_text(
                json.dumps({"type": "start", "worldmodel": "wm-srv", "compare_real": True, "init": 0})
            )
            ready = json.loads(sock.receive_text())
            assert ready["type"] == "ready" and ready["frame"] == [32, 32]

            # 第 0 步：文本头 + 通道 0 PNG + 通道 1 PNG
            f0 = json.loads(sock.receive_text())
            b0_neural = sock.receive_bytes()
            b0_real = sock.receive_bytes()
            assert f0["type"] == "frame" and f0["step"] == 0 and f0["real_progress"] is not None
            assert b0_neural[0] == 0 and b0_neural[1:9] == PNG_MAGIC
            assert b0_real[0] == 1 and b0_real[1:9] == PNG_MAGIC

            # 发送动作，等一帧步进
            sock.send_text(json.dumps({"type": "action", "a": [0.8, 0.8], "seq": 3}))
            f1 = json.loads(sock.receive_text())
            b1_neural = sock.receive_bytes()
            b1_real = sock.receive_bytes()
            assert f1["type"] == "frame" and f1["step"] >= 1 and f1["real_progress"] is not None
            assert b1_neural[0] == 0 and b1_neural[1:9] == PNG_MAGIC
            assert b1_real[0] == 1 and b1_real[1:9] == PNG_MAGIC

        # 3) Prometheus 指标包含 latent 后端的分环节耗时
        metrics_text = client.get("/metrics").text
        assert 'stage="predict"' in metrics_text and 'backend="latent"' in metrics_text
        assert 'stage="decode"' in metrics_text and 'stage="read_task"' in metrics_text


def test_spa_static_hosting_and_openapi_export(tmp_path, monkeypatch):
    from roboarena.serve.openapi import export_openapi

    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><div id='root'>RoboArena SPA</div>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")
    monkeypatch.setenv("ROBOARENA_WEB_DIR", str(dist))

    cfg = _make_cfg(tmp_path)
    app = create_app(cfg)
    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200 and "RoboArena SPA" in r_root.text
        r_asset = client.get("/assets/app.js")
        assert r_asset.status_code == 200 and "console.log" in r_asset.text
        r_spa = client.get("/agreement")
        assert r_spa.status_code == 200 and "RoboArena SPA" in r_spa.text
        assert client.get("/api/does-not-exist").status_code == 404

    schema_text = export_openapi(tmp_path / "openapi.json")
    data = json.loads(schema_text)
    assert "/api/agreement" in data["paths"] and "/api/openloop" in data["paths"]
    assert "/api/compare_worldmodels" in data["paths"] and "/api/replay" in data["paths"]
