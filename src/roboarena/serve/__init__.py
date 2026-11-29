"""在线服务包：FastAPI 应用、鉴权、指标、后台任务队列、遥操作与延迟基准。"""

from roboarena.serve.app import create_app, run_server
from roboarena.serve.bench import BenchResult, StageStats, benchmark_latency

__all__ = ["BenchResult", "StageStats", "benchmark_latency", "create_app", "run_server"]
