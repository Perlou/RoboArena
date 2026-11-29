"""服务提交的后台任务存储（FR-S2）。状态流转：queued → running → done / failed / interrupted。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from roboarena.core.errors import NotFoundError, RoboArenaError
from roboarena.store.db import now
from roboarena.store.workspace import Workspace

JobStatus = Literal["queued", "running", "done", "failed", "interrupted"]
JOB_STATUSES: tuple[JobStatus, ...] = ("queued", "running", "done", "failed", "interrupted")


@dataclass(frozen=True)
class JobRecord:
    id: int
    kind: str
    payload: dict[str, Any]
    status: JobStatus
    progress: float
    error: str | None
    trace_id: str | None
    token_id: int | None
    created_at: str
    updated_at: str


def _from_row(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        id=row["id"],
        kind=row["kind"],
        payload=json.loads(row["payload_json"]),
        status=row["status"],
        progress=float(row["progress"]),
        error=row["error"],
        trace_id=row["trace_id"],
        token_id=row["token_id"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def create_job(
    ws: Workspace,
    kind: str,
    payload: Mapping[str, Any],
    *,
    trace_id: str | None = None,
    token_id: int | None = None,
) -> JobRecord:
    """把一条待执行任务写入队列。"""
    ts = now()
    cur = ws.db.execute(
        "INSERT INTO jobs (kind, payload_json, status, progress, error, trace_id, token_id, created_at, updated_at)"
        " VALUES (?, ?, 'queued', 0.0, NULL, ?, ?, ?, ?)",
        (kind, json.dumps(dict(payload), ensure_ascii=False), trace_id, token_id, ts, ts),
    )
    ws.db.commit()
    assert cur.lastrowid is not None
    return get_job(ws, cur.lastrowid)


def get_job(ws: Workspace, job_id: int) -> JobRecord:
    row = ws.db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"没有编号为 {job_id} 的任务")
    return _from_row(row)


def list_jobs(ws: Workspace, *, status: str | None = None, limit: int = 50) -> list[JobRecord]:
    if status is not None and status not in JOB_STATUSES:
        raise RoboArenaError(f"未知的任务状态：{status!r}")
    rows = ws.db.execute(
        "SELECT * FROM jobs WHERE (?1 IS NULL OR status = ?1) ORDER BY id DESC LIMIT ?2",
        (status, max(1, min(limit, 200))),
    ).fetchall()
    return [_from_row(r) for r in rows]


def next_queued_job(ws: Workspace) -> JobRecord | None:
    """按提交顺序取最早一条排队中的任务。"""
    row = ws.db.execute("SELECT * FROM jobs WHERE status = 'queued' ORDER BY id ASC LIMIT 1").fetchone()
    return _from_row(row) if row is not None else None


def update_job(
    ws: Workspace,
    job_id: int,
    *,
    status: JobStatus | None = None,
    progress: float | None = None,
    error: str | None = None,
    payload: Mapping[str, Any] | None = None,
) -> JobRecord:
    """更新任务的状态、进度、错误信息或负载。"""
    sets: list[str] = ["updated_at = ?"]
    params: list[Any] = [now()]
    if status is not None:
        sets.append("status = ?")
        params.append(status)
    if progress is not None:
        sets.append("progress = ?")
        params.append(max(0.0, min(1.0, float(progress))))
    if error is not None:
        sets.append("error = ?")
        params.append(error)
    if payload is not None:
        sets.append("payload_json = ?")
        params.append(json.dumps(dict(payload), ensure_ascii=False))
    params.append(job_id)
    cur = ws.db.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", params)
    ws.db.commit()
    if cur.rowcount == 0:
        raise NotFoundError(f"没有编号为 {job_id} 的任务")
    return get_job(ws, job_id)


def mark_stale_jobs(ws: Workspace) -> int:
    """服务启动时把上次遗留的 running 任务标为 interrupted（FR-S2）。"""
    cur = ws.db.execute(
        "UPDATE jobs SET status = 'interrupted', error = ?, updated_at = ? WHERE status = 'running'",
        ("服务重启，上次运行中的任务已中断", now()),
    )
    ws.db.commit()
    return cur.rowcount


def job_counts(ws: Workspace) -> dict[str, int]:
    """统计排队中与运行中的任务数量，供指标端点使用。"""
    rows = ws.db.execute(
        "SELECT status, COUNT(*) AS n FROM jobs WHERE status IN ('queued', 'running') GROUP BY status"
    ).fetchall()
    counts = {"queued": 0, "running": 0}
    for row in rows:
        counts[row["status"]] = int(row["n"])
    return counts
