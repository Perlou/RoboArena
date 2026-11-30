"""FastAPI 服务入口（FR-S1、FR-S2、FR-S4、FR-A2–A5、FR-O1–O4、对话接口）。

服务层不包含任何评测或统计逻辑，只负责鉴权、限流、调度与序列化。
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import secrets
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, WebSocket, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from roboarena import __version__
from roboarena.agent.chat import open_chat
from roboarena.agent.tools import EXTENDED_TOOLS
from roboarena.config import Config, with_overrides
from roboarena.core.device import get_device
from roboarena.core.errors import ConflictError, ModelError, NotFoundError, RoboArenaError
from roboarena.core.log import get_logger, trace_id_var
from roboarena.eval import agreement as eval_agreement
from roboarena.eval import openloop as eval_openloop
from roboarena.eval import replay as eval_replay
from roboarena.eval import service as eval_service
from roboarena.llm.gateway import Gateway
from roboarena.serve.auth import (
    Principal,
    SlidingWindowLimiter,
    check_auth_policy,
    require_read,
    require_write,
)
from roboarena.serve.metrics import PROMETHEUS_CONTENT_TYPE, ServiceMetrics
from roboarena.serve.schemas import (
    AgreementOut,
    ArtifactOut,
    ChatRequestIn,
    ChatSessionOut,
    ChatTurnOut,
    CreateEvalJobIn,
    EpisodeOut,
    EpisodeReplayOut,
    EvalEpisodesOut,
    JobOut,
    LeaderboardOut,
    LeaderboardRowOut,
    LiveOut,
    MetricPointOut,
    OpenLoopOut,
    ReadyOut,
    RunDetailOut,
    RunSummaryOut,
    SuiteOut,
    TaskOut,
    ToolEventOut,
    VerdictOut,
    WorldModelCompareOut,
    WorldModelCompareRowOut,
)
from roboarena.serve.teleop import SessionTracker, encode_png, handle_teleop
from roboarena.serve.worker import JobWorker
from roboarena.store import evals as eval_store
from roboarena.store.jobs import JobRecord, create_job, get_job, list_jobs
from roboarena.store.registry import get_artifact, list_artifacts
from roboarena.store.runs import read_metrics
from roboarena.store.suites import list_suites
from roboarena.store.workspace import Workspace
from roboarena.tasks import get_task, list_tasks

log = get_logger(__name__)

_TRACE_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_NAME_QUERY = r"^[A-Za-z0-9][A-Za-z0-9._:-]*$"
GatewayFactory = Callable[[Config, Workspace], Gateway]
ReadPrincipal = Annotated[Principal, Depends(require_read)]
WritePrincipal = Annotated[Principal, Depends(require_write)]


@dataclass
class AppState:
    cfg: Config
    workspace_root: Path
    metrics: ServiceMetrics
    worker: JobWorker
    jobs_limiter: SlidingWindowLimiter
    teleop_tracker: SessionTracker
    gateway_factory: GatewayFactory
    chat_lock: threading.Lock = field(default_factory=threading.Lock)
    active_chats: set[str] = field(default_factory=set)


def _default_gateway(cfg: Config, ws: Workspace) -> Gateway:
    return Gateway(cfg.llm, cache_dir=ws.root / "cache" / "llm")


def _job_to_out(job: JobRecord) -> JobOut:
    return JobOut(
        id=job.id,
        kind=job.kind,
        payload=job.payload,
        status=job.status,
        progress=job.progress,
        error=job.error,
        trace_id=job.trace_id,
        token_id=job.token_id,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


def _route_label(request: Request) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    return str(path) if path else "unmatched"


def _resolve_trace_id(header: str | None) -> str:
    if header and _TRACE_RE.fullmatch(header.strip()):
        return header.strip()
    return secrets.token_hex(8)


def create_app(
    cfg: Config,
    *,
    gateway_factory: GatewayFactory | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """构造 FastAPI 应用。监听非回环地址而未启用鉴权时立即拒绝启动（FR-A3）。"""
    check_auth_policy(cfg.serve.host, cfg.serve.auth)
    workspace_root = Path(cfg.workspace.root).resolve()
    # 提前初始化/校验工作区数据库
    with Workspace(workspace_root):
        pass

    metrics = ServiceMetrics()
    worker = JobWorker(workspace_root, cfg, metrics)
    jobs_limiter = SlidingWindowLimiter(cfg.serve.jobs_rate_limit, cfg.serve.jobs_rate_window_s, clock=clock)
    teleop_tracker = SessionTracker(cfg.serve.max_teleop_sessions, metrics)
    state = AppState(
        cfg=cfg,
        workspace_root=workspace_root,
        metrics=metrics,
        worker=worker,
        jobs_limiter=jobs_limiter,
        teleop_tracker=teleop_tracker,
        gateway_factory=gateway_factory or _default_gateway,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        worker.start()
        try:
            yield
        finally:
            worker.stop()

    app = FastAPI(
        title="RoboArena",
        version=__version__,
        description="机器人策略评测平台与大模型应用层接口",
        lifespan=lifespan,
    )
    app.state.roboarena = state

    # ---- 中间件：追踪编号、结构化请求日志、Prometheus 指标（不记录任何令牌或请求头） ----

    @app.middleware("http")
    async def observability_middleware(request: Request, call_next: Callable[..., Any]) -> Response:
        trace_id = _resolve_trace_id(request.headers.get("x-request-id"))
        token = trace_id_var.set(trace_id)
        t0 = time.perf_counter()
        status_code = 500
        try:
            response: Response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = trace_id
            return response
        finally:
            elapsed = time.perf_counter() - t0
            route = _route_label(request)
            metrics.http_requests_total.labels(
                method=request.method, route=route, status=str(status_code)
            ).inc()
            metrics.http_request_seconds.labels(method=request.method, route=route).observe(elapsed)
            log.info(
                "HTTP 请求",
                extra={
                    "method": request.method,
                    "route": route,
                    "status": status_code,
                    "latency_ms": round(elapsed * 1000.0, 2),
                },
            )
            trace_id_var.reset(token)

    # ---- 统一异常映射 ----

    @app.exception_handler(NotFoundError)
    async def _not_found(_request: Request, exc: NotFoundError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": str(exc)})

    @app.exception_handler(ConflictError)
    async def _conflict(_request: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_409_CONFLICT, content={"detail": str(exc)})

    @app.exception_handler(ModelError)
    async def _model_error(_request: Request, exc: ModelError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_502_BAD_GATEWAY, content={"detail": str(exc)})

    @app.exception_handler(RoboArenaError)
    async def _domain_error(_request: Request, exc: RoboArenaError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    # ---- 健康检查与指标 ----

    @app.get("/api/health/live", response_model=LiveOut, tags=["health"])
    def health_live() -> LiveOut:
        """存活检查：始终免鉴权（供容器探针使用）。"""
        return LiveOut(status="ok")

    @app.get("/api/health/ready", response_model=ReadyOut, tags=["health"])
    def health_ready(_principal: ReadPrincipal) -> JSONResponse:
        """就绪检查：校验数据库可达且后台任务执行器存活。"""
        db_ok = False
        try:
            with Workspace(state.workspace_root) as ws:
                ws.db.execute("SELECT 1").fetchone()
            db_ok = True
        except Exception:
            db_ok = False
        alive = state.worker.is_alive
        ready = db_ok and alive
        body = ReadyOut(
            status="ready" if ready else "not_ready",
            version=__version__,
            device=str(get_device()),
            db_ok=db_ok,
            worker_alive=alive,
        )
        return JSONResponse(
            status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
            content=body.model_dump(),
        )

    @app.get("/metrics", tags=["observability"])
    def prometheus_metrics(_principal: ReadPrincipal) -> Response:
        """Prometheus 文本格式指标端点（FR-O3）。"""
        with Workspace(state.workspace_root) as ws:
            payload = state.metrics.render(ws)
        return Response(content=payload, media_type=PROMETHEUS_CONTENT_TYPE)

    # ---- 平台查询接口（FR-S1） ----

    @app.get("/api/tasks", response_model=list[TaskOut], tags=["platform"])
    def api_tasks(_principal: ReadPrincipal) -> list[TaskOut]:
        out: list[TaskOut] = []
        for name in list_tasks():
            try:
                spec = get_task(name).spec
            except ImportError:
                continue
            out.append(TaskOut(**spec.to_dict()))
        return out

    @app.get("/api/artifacts", response_model=list[ArtifactOut], tags=["platform"])
    def api_artifacts(
        _principal: ReadPrincipal,
        task: Annotated[str | None, Query(pattern=_NAME_QUERY)] = None,
        kind: Annotated[str | None, Query(pattern="^(policy|worldmodel)$")] = None,
    ) -> list[ArtifactOut]:
        with Workspace(state.workspace_root) as ws:
            items = list_artifacts(ws, task=task, kind=kind)
        return [
            ArtifactOut(
                id=a.id,
                task=a.task,
                name=a.name,
                kind="worldmodel" if a.kind == "worldmodel" else "policy",
                backend=a.backend,
                sha256=a.sha256,
                run_id=a.run_id,
                params=a.params,
                created_at=a.created_at,
            )
            for a in items
        ]

    @app.get("/api/suites", response_model=list[SuiteOut], tags=["platform"])
    def api_suites(
        _principal: ReadPrincipal,
        task: Annotated[str | None, Query(pattern=_NAME_QUERY)] = None,
    ) -> list[SuiteOut]:
        with Workspace(state.workspace_root) as ws:
            rows = list_suites(ws, task=task)
        return [SuiteOut(**r) for r in rows]

    @app.get("/api/leaderboard", response_model=LeaderboardOut, tags=["platform"])
    def api_leaderboard(
        _principal: ReadPrincipal,
        suite: Annotated[str | None, Query(pattern=_NAME_QUERY)] = None,
        sim: Annotated[str, Query(pattern=_NAME_QUERY)] = eval_service.REAL,
        task: Annotated[str | None, Query(pattern=_NAME_QUERY)] = None,
    ) -> LeaderboardOut:
        overrides: list[str] = []
        if task:
            overrides.append(f"task.name={json.dumps(task)}")
        if suite:
            overrides.append(f"eval.suite={json.dumps(suite)}")
        eff = with_overrides(state.cfg, overrides) if overrides else state.cfg
        with Workspace(state.workspace_root) as ws:
            board = eval_service.leaderboard(ws, eff, sim=sim)
        return LeaderboardOut(
            task=eff.task.name,
            suite=eff.eval.suite,
            sim=sim,
            rows=[
                LeaderboardRowOut(
                    rank=i + 1,
                    policy=r.policy,
                    n=r.n,
                    successes=r.successes,
                    rate=r.rate,
                    ci_low=r.ci_low,
                    ci_high=r.ci_high,
                    mean_max_progress=r.mean_max_progress,
                )
                for i, r in enumerate(board)
            ],
        )

    @app.get("/api/agreement", response_model=AgreementOut, tags=["platform"])
    async def api_agreement(
        _principal: ReadPrincipal,
        worldmodel: Annotated[str, Query(pattern=_NAME_QUERY)],
        suite: Annotated[str | None, Query(pattern=_NAME_QUERY)] = None,
        task: Annotated[str | None, Query(pattern=_NAME_QUERY)] = None,
        max_steps: Annotated[int | None, Query(ge=1)] = None,
    ) -> AgreementOut:
        overrides: list[str] = []
        if task:
            overrides.append(f"task.name={json.dumps(task)}")
        if suite:
            overrides.append(f"eval.suite={json.dumps(suite)}")
        eff = with_overrides(state.cfg, overrides) if overrides else state.cfg

        def _compute() -> AgreementOut:
            with Workspace(state.workspace_root) as ws:
                report = eval_agreement.compute_agreement(ws, eff, worldmodel, max_steps=max_steps)
            return AgreementOut(**report.to_dict())

        return await asyncio.to_thread(_compute)

    @app.get("/api/compare_worldmodels", response_model=WorldModelCompareOut, tags=["platform"])
    async def api_compare_worldmodels(
        _principal: ReadPrincipal,
        suite: Annotated[str | None, Query(pattern=_NAME_QUERY)] = None,
        task: Annotated[str | None, Query(pattern=_NAME_QUERY)] = None,
        max_steps: Annotated[int | None, Query(ge=1)] = None,
    ) -> WorldModelCompareOut:
        overrides: list[str] = []
        if task:
            overrides.append(f"task.name={json.dumps(task)}")
        if suite:
            overrides.append(f"eval.suite={json.dumps(suite)}")
        eff = with_overrides(state.cfg, overrides) if overrides else state.cfg

        def _compare() -> WorldModelCompareOut:
            with Workspace(state.workspace_root) as ws:
                task_name, suite_name, steps_used, rows = eval_agreement.compare_worldmodels(
                    ws, eff, max_steps=max_steps
                )
            return WorldModelCompareOut(
                task=task_name,
                suite=suite_name,
                max_steps=steps_used,
                rows=[WorldModelCompareRowOut(**r.to_dict()) for r in rows],
            )

        return await asyncio.to_thread(_compare)

    @app.get("/api/openloop", response_model=OpenLoopOut, tags=["platform"])
    async def api_openloop(
        _principal: ReadPrincipal,
        worldmodel: Annotated[str, Query(pattern=_NAME_QUERY)],
        task: Annotated[str | None, Query(pattern=_NAME_QUERY)] = None,
        horizon: Annotated[int, Query(ge=1, le=300)] = 50,
        n_episodes: Annotated[int, Query(ge=1, le=200)] = 32,
    ) -> OpenLoopOut:
        eff = with_overrides(state.cfg, [f"task.name={json.dumps(task)}"]) if task else state.cfg

        def _run() -> OpenLoopOut:
            with Workspace(state.workspace_root) as ws:
                report = eval_openloop.run_openloop(
                    ws, eff, worldmodel, horizon=horizon, n_episodes=n_episodes
                )
            return OpenLoopOut(**report.to_dict())

        return await asyncio.to_thread(_run)

    @app.get("/api/replay", response_model=EpisodeReplayOut, tags=["platform"])
    async def api_replay(
        _principal: ReadPrincipal,
        policy: Annotated[str, Query(pattern=_NAME_QUERY)],
        worldmodel: Annotated[str, Query(pattern=_NAME_QUERY)] = eval_service.REAL,
        suite: Annotated[str | None, Query(pattern=_NAME_QUERY)] = None,
        task: Annotated[str | None, Query(pattern=_NAME_QUERY)] = None,
        init_index: Annotated[int, Query(ge=0)] = 0,
        max_steps: Annotated[int, Query(ge=1, le=150)] = 40,
    ) -> EpisodeReplayOut:
        """在指定初始状态上运行单回合真实 vs 神经并排回放，返回逐帧 PNG（FR-U5）。"""
        overrides: list[str] = []
        if task:
            overrides.append(f"task.name={json.dumps(task)}")
        if suite:
            overrides.append(f"eval.suite={json.dumps(suite)}")
        eff = with_overrides(state.cfg, overrides) if overrides else state.cfg

        def _replay() -> EpisodeReplayOut:
            with Workspace(state.workspace_root) as ws:
                rep = eval_replay.replay_episode(
                    ws,
                    eff,
                    policy,
                    worldmodel,
                    init_index=init_index,
                    max_steps=max_steps,
                )
            real_b64 = [base64.b64encode(encode_png(fr)).decode("ascii") for fr in rep.real_frames]
            neural_b64 = (
                [base64.b64encode(encode_png(fr)).decode("ascii") for fr in rep.neural_frames]
                if rep.neural_frames is not None
                else None
            )
            return EpisodeReplayOut(
                task=rep.task,
                suite=rep.suite,
                policy=rep.policy,
                worldmodel=rep.worldmodel,
                init_index=rep.init_index,
                max_steps=rep.max_steps,
                real_success=rep.real_success,
                real_steps=rep.real_steps,
                real_max_progress=rep.real_max_progress,
                real_frames_b64=real_b64,
                real_progress=rep.real_progress,
                neural_success=rep.neural_success,
                neural_steps=rep.neural_steps,
                neural_max_progress=rep.neural_max_progress,
                neural_frames_b64=neural_b64,
                neural_progress=rep.neural_progress,
                neural_drift=rep.neural_drift,
            )

        return await asyncio.to_thread(_replay)

    @app.get("/api/runs", response_model=list[RunSummaryOut], tags=["platform"])
    def api_runs(
        _principal: ReadPrincipal,
        kind: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 20,
    ) -> list[RunSummaryOut]:
        with Workspace(state.workspace_root) as ws:
            rows = ws.db.execute(
                "SELECT id, kind, status, git_rev, git_dirty, dataset_fp, seed, started_at, finished_at"
                " FROM runs WHERE (?1 IS NULL OR kind = ?1)"
                " ORDER BY started_at DESC, id DESC LIMIT ?2",
                (kind, limit),
            ).fetchall()
        return [
            RunSummaryOut(
                id=r["id"],
                kind=r["kind"],
                status=r["status"],
                git_rev=r["git_rev"],
                git_dirty=None if r["git_dirty"] is None else bool(r["git_dirty"]),
                dataset_fp=r["dataset_fp"],
                seed=r["seed"],
                started_at=r["started_at"],
                finished_at=r["finished_at"],
            )
            for r in rows
        ]

    @app.get("/api/runs/{run_id}", response_model=RunDetailOut, tags=["platform"])
    def api_run_detail(run_id: str, _principal: ReadPrincipal) -> RunDetailOut:
        with Workspace(state.workspace_root) as ws:
            row = ws.db.execute(
                "SELECT id, kind, status, config_json, git_rev, git_dirty, dataset_fp, seed, started_at, finished_at"
                " FROM runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"没有编号为 {run_id} 的运行")
            run_dir = ws.root / "runs" / row["id"]
            meta_path = run_dir / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            metrics_points = [MetricPointOut(**m) for m in read_metrics(run_dir)]
        return RunDetailOut(
            id=row["id"],
            kind=row["kind"],
            status=row["status"],
            git_rev=row["git_rev"],
            git_dirty=None if row["git_dirty"] is None else bool(row["git_dirty"]),
            dataset_fp=row["dataset_fp"],
            seed=row["seed"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            config=json.loads(row["config_json"]),
            meta=meta,
            metrics=metrics_points,
        )

    @app.get("/api/evals/{eval_id}/episodes", response_model=EvalEpisodesOut, tags=["platform"])
    def api_eval_episodes(eval_id: int, _principal: ReadPrincipal) -> EvalEpisodesOut:
        with Workspace(state.workspace_root) as ws:
            ev = eval_store.get_eval(ws, eval_id)
            if ev is None:
                raise NotFoundError(f"没有编号为 {eval_id} 的评测记录")
            rows = eval_store.episodes_of(ws, eval_id)
        return EvalEpisodesOut(
            eval_id=ev["id"],
            task=ev["task"],
            policy=ev["policy"],
            sim=ev["sim"],
            suite=ev["suite"],
            max_steps=ev["max_steps"],
            n_exec=ev["n_exec"],
            seed=ev["seed"],
            run_id=ev["run_id"],
            status=ev["status"],
            episodes=[
                EpisodeOut(
                    init_index=r["init_index"],
                    success=bool(r["success"]),
                    max_progress=float(r["max_progress"]),
                    steps=int(r["steps"]),
                )
                for r in rows
            ],
        )

    # ---- 后台任务队列（FR-S2、FR-A4） ----

    @app.post("/api/jobs", response_model=JobOut, status_code=status.HTTP_202_ACCEPTED, tags=["jobs"])
    def api_submit_job(body: CreateEvalJobIn, principal: WritePrincipal) -> JobOut:
        if not state.jobs_limiter.allow(principal.rate_key):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="提交任务过于频繁，请稍后再试",
            )
        # 入队前做轻量合法性校验，避免明显无效的参数进队列
        task_name = body.task or state.cfg.task.name
        get_task(task_name)
        with Workspace(state.workspace_root) as ws:
            art = get_artifact(ws, body.policy, kind="policy")
            if art.task != task_name:
                raise RoboArenaError(f"策略 {body.policy} 属于任务 {art.task}，不是 {task_name}")
            if body.sim != eval_service.REAL:
                wm = get_artifact(ws, body.sim, kind="worldmodel")
                if wm.task != task_name:
                    raise RoboArenaError(f"世界模型 {body.sim} 属于任务 {wm.task}，不是 {task_name}")
            job = create_job(
                ws,
                body.kind,
                {
                    "policy": body.policy,
                    "sim": body.sim,
                    "suite": body.suite or state.cfg.eval.suite,
                    "task": task_name,
                    "max_steps": body.max_steps,
                    "n_exec": body.n_exec,
                    "seed": body.seed,
                    "force": body.force,
                },
                trace_id=trace_id_var.get(),
                token_id=principal.token_id,
            )
            state.metrics.refresh_jobs(ws)
        state.worker.notify()
        return _job_to_out(job)

    @app.get("/api/jobs", response_model=list[JobOut], tags=["jobs"])
    def api_list_jobs(
        _principal: ReadPrincipal,
        job_status: Annotated[str | None, Query(alias="status")] = None,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> list[JobOut]:
        with Workspace(state.workspace_root) as ws:
            jobs = list_jobs(ws, status=job_status, limit=limit)
        return [_job_to_out(j) for j in jobs]

    @app.get("/api/jobs/{job_id}", response_model=JobOut, tags=["jobs"])
    def api_get_job(job_id: int, _principal: ReadPrincipal) -> JobOut:
        with Workspace(state.workspace_root) as ws:
            job = get_job(ws, job_id)
        return _job_to_out(job)

    # ---- 对话接口（Agent + 令牌角色权限映射） ----

    @app.post("/api/chat", response_model=ChatTurnOut, tags=["agent"])
    async def api_chat(body: ChatRequestIn, principal: ReadPrincipal) -> ChatTurnOut:
        """与平台 Agent 对话。只读令牌仅能调用只读工具；需确认工具须同时具备可写令牌与 confirm=true。"""

        def _run_chat() -> ChatTurnOut:
            allow_confirm = body.confirm and principal.role == "write"
            confirm_fn = (lambda _tool, _args: True) if allow_confirm else None
            sid = body.session_id
            if sid is not None:
                with state.chat_lock:
                    if sid in state.active_chats:
                        raise ConflictError(f"对话 {sid} 正在处理上一轮请求，请稍后再试")
                    state.active_chats.add(sid)
            try:
                with Workspace(state.workspace_root) as ws:
                    gateway = state.gateway_factory(state.cfg, ws)
                    try:
                        with open_chat(
                            ws, state.cfg, gateway, resume=sid, model=body.model, tools=EXTENDED_TOOLS
                        ) as chat:
                            turn = chat.say(body.message, role=principal.role, confirm=confirm_fn)
                            return ChatTurnOut(
                                session_id=chat.run.id,
                                model=chat.model,
                                role=principal.role,
                                answer=turn.answer,
                                stopped=turn.stopped,
                                steps=turn.steps,
                                retried=turn.retried,
                                tokens_in=turn.tokens_in,
                                tokens_out=turn.tokens_out,
                                latency_ms=round(turn.latency_ms, 3),
                                verdict=VerdictOut(
                                    ok=turn.verdict.ok,
                                    mentions=len(turn.verdict.mentions),
                                    unsupported=[m.text for m in turn.verdict.unsupported],
                                ),
                                events=[
                                    ToolEventOut(
                                        call_id=e.call_id,
                                        name=e.name,
                                        args=e.args,
                                        access=e.access,
                                        status=e.status,
                                        approved=e.approved,
                                        observation=e.observation,
                                    )
                                    for e in turn.events
                                ],
                            )
                    finally:
                        gateway.close()
            finally:
                if sid is not None:
                    with state.chat_lock:
                        state.active_chats.discard(sid)

        return await asyncio.to_thread(_run_chat)

    @app.get("/api/chat/{session_id}", response_model=ChatSessionOut, tags=["agent"])
    def api_chat_session(session_id: str, _principal: ReadPrincipal) -> ChatSessionOut:
        with Workspace(state.workspace_root) as ws:
            row = ws.db.execute(
                "SELECT id, kind, status, started_at, finished_at FROM runs WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise NotFoundError(f"没有编号为 {session_id} 的对话")
            if row["kind"] != "chat":
                raise RoboArenaError(f"运行 {session_id} 不是一次对话（类型是 {row['kind']}）")
            run_dir = ws.root / "runs" / row["id"]
            meta_path = run_dir / "meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
            turns_path = run_dir / "turns.jsonl"
            history = (
                [json.loads(line) for line in turns_path.read_text(encoding="utf-8").splitlines() if line]
                if turns_path.exists()
                else []
            )
        return ChatSessionOut(
            session_id=row["id"],
            status=row["status"],
            model=meta.get("model"),
            turns=int(meta.get("turns", len(history))),
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            history=history,
        )

    # ---- 遥操作 WebSocket 通道（FR-S3、FR-A4、FR-A5） ----

    @app.websocket("/ws/teleop")
    async def ws_teleop(websocket: WebSocket) -> None:
        await handle_teleop(websocket)

    # ---- 托管前端构建产物（web/dist/，单进程单端口，架构 9.4 节） ----
    dist_dir = _resolve_web_dist()
    if dist_dir is not None:
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")
        index_html = dist_dir / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> Response:
            if full_path.startswith(("api/", "ws/", "metrics")) or full_path in ("api", "ws", "metrics"):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="接口不存在")
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and dist_dir in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(index_html)

    return app


def _resolve_web_dist() -> Path | None:
    if env := os.environ.get("ROBOARENA_WEB_DIR"):
        p = Path(env).resolve()
        return p if (p / "index.html").is_file() else None
    for candidate in (
        Path.cwd() / "web" / "dist",
        Path(__file__).resolve().parents[3] / "web" / "dist",
    ):
        if (candidate / "index.html").is_file():
            return candidate.resolve()
    return None


def run_server(cfg: Config) -> None:
    """用 uvicorn 启动服务。"""
    import uvicorn

    app = create_app(cfg)
    uvicorn.run(app, host=cfg.serve.host, port=cfg.serve.port, log_config=None)
