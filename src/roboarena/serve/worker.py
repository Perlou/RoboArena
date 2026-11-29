"""后台任务执行器（FR-S2、FR-O2、架构 9.2 节）。

单个后台线程从 jobs 表按提交顺序串行取任务执行：单机单加速器下并行评测只会互相争抢。
启动时把上次遗留的 running 任务标为 interrupted；执行任务时把 trace_id 恢复到日志上下文。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from roboarena.config import Config, with_overrides
from roboarena.core.errors import RoboArenaError
from roboarena.core.log import get_logger, trace_id_var
from roboarena.eval import service as eval_service
from roboarena.serve.metrics import ServiceMetrics
from roboarena.store.jobs import JobRecord, mark_stale_jobs, next_queued_job, update_job
from roboarena.store.runs import mark_stale_runs
from roboarena.store.workspace import Workspace

log = get_logger(__name__)


class JobWorker:
    def __init__(self, workspace_root: Path, cfg: Config, metrics: ServiceMetrics) -> None:
        self._workspace_root = workspace_root
        self._cfg = cfg
        self._metrics = metrics
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_alive:
            return
        with Workspace(self._workspace_root) as ws:
            stale_jobs = mark_stale_jobs(ws)
            stale_runs = mark_stale_runs(ws)
            self._metrics.refresh_jobs(ws)
        if stale_jobs or stale_runs:
            log.warning(
                "启动时清理了遗留的运行中记录",
                extra={"interrupted_jobs": stale_jobs, "interrupted_runs": stale_runs},
            )
        self._stop.clear()
        self._wake.set()
        self._thread = threading.Thread(target=self._loop, name="roboarena-job-worker", daemon=True)
        self._thread.start()

    def notify(self) -> None:
        self._wake.set()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            job = self._pick_next()
            if job is None:
                self._wake.wait(timeout=0.5)
                self._wake.clear()
                continue
            self._execute(job)

    def _pick_next(self) -> JobRecord | None:
        with Workspace(self._workspace_root) as ws:
            job = next_queued_job(ws)
            if job is None:
                return None
            return update_job(ws, job.id, status="running", progress=0.0)

    def _execute(self, job: JobRecord) -> None:
        token = trace_id_var.set(job.trace_id)
        try:
            log.info("开始执行后台任务", extra={"job_id": job.id, "kind": job.kind})
            if job.kind == "eval":
                self._run_eval_job(job)
            else:
                raise RoboArenaError(f"不支持的任务类型：{job.kind}")
        except Exception as exc:
            log.error("后台任务执行失败", extra={"job_id": job.id, "kind": job.kind, "error": str(exc)})
            with Workspace(self._workspace_root) as ws:
                update_job(ws, job.id, status="failed", error=str(exc))
                self._metrics.refresh_jobs(ws)
            self._metrics.jobs_total.labels(kind=job.kind, result="failed").inc()
        else:
            log.info("后台任务执行完成", extra={"job_id": job.id, "kind": job.kind})
            self._metrics.jobs_total.labels(kind=job.kind, result="done").inc()
        finally:
            trace_id_var.reset(token)

    def _run_eval_job(self, job: JobRecord) -> None:
        payload = dict(job.payload)
        overrides: list[str] = []
        if payload.get("task"):
            overrides.append(f"task.name={json.dumps(str(payload['task']))}")
        if payload.get("suite"):
            overrides.append(f"eval.suite={json.dumps(str(payload['suite']))}")
        if payload.get("max_steps") is not None:
            overrides.append(f"eval.max_steps={int(payload['max_steps'])}")
        if payload.get("n_exec") is not None:
            overrides.append(f"eval.n_exec={int(payload['n_exec'])}")
        if payload.get("seed") is not None:
            overrides.append(f"eval.seed={int(payload['seed'])}")
        cfg = with_overrides(self._cfg, overrides) if overrides else self._cfg

        def report_progress(fraction: float) -> None:
            with Workspace(self._workspace_root) as pws:
                update_job(pws, job.id, progress=fraction)

        with Workspace(self._workspace_root) as ws:
            outcome = eval_service.run_eval(
                ws,
                cfg,
                str(payload["policy"]),
                str(payload.get("sim") or eval_service.REAL),
                force=bool(payload.get("force", False)),
                on_progress=report_progress,
            )
            payload["result"] = {
                "eval_id": outcome.eval_id,
                "policy": outcome.policy,
                "sim": outcome.sim,
                "n": outcome.n,
                "successes": outcome.successes,
                "skipped": outcome.skipped,
            }
            update_job(ws, job.id, status="done", progress=1.0, payload=payload)
            self._metrics.refresh_jobs(ws)
