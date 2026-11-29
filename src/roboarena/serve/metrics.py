"""Prometheus 指标（FR-O3，架构 9.6 节）。每个应用实例持有独立注册表，测试之间互不干扰。"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from roboarena.store.jobs import job_counts
from roboarena.store.workspace import Workspace

PROMETHEUS_CONTENT_TYPE = CONTENT_TYPE_LATEST


class ServiceMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.http_requests_total = Counter(
            "roboarena_http_requests_total",
            "HTTP 请求总数",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.http_request_seconds = Histogram(
            "roboarena_http_request_seconds",
            "HTTP 请求耗时（秒）",
            ["method", "route"],
            registry=self.registry,
        )
        self.inference_seconds = Histogram(
            "roboarena_inference_seconds",
            "推理与仿真各环节耗时（秒）",
            ["stage", "backend"],
            registry=self.registry,
        )
        self.teleop_frame_seconds = Histogram(
            "roboarena_teleop_frame_seconds",
            "遥操作单帧端到端处理耗时（秒）",
            registry=self.registry,
        )
        self.teleop_sessions = Gauge(
            "roboarena_teleop_sessions",
            "当前在线遥操作会话数",
            registry=self.registry,
        )
        self.jobs_queued = Gauge(
            "roboarena_jobs_queued",
            "当前排队中的任务数",
            registry=self.registry,
        )
        self.jobs_running = Gauge(
            "roboarena_jobs_running",
            "当前运行中的任务数",
            registry=self.registry,
        )
        self.jobs_total = Counter(
            "roboarena_jobs_total",
            "已结束的后台任务总数",
            ["kind", "result"],
            registry=self.registry,
        )

    def refresh_jobs(self, ws: Workspace) -> None:
        counts = job_counts(ws)
        self.jobs_queued.set(counts["queued"])
        self.jobs_running.set(counts["running"])

    def render(self, ws: Workspace) -> bytes:
        self.refresh_jobs(ws)
        return generate_latest(self.registry)
