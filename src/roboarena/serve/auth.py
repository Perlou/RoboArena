"""鉴权、监听安全检查与进程内限流（FR-A2、FR-A3、FR-A4、FR-A5）。

令牌明文从不进入日志、报错信息或响应。
"""

from __future__ import annotations

import ipaddress
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Request, status

from roboarena.core.errors import ConfigError
from roboarena.store.tokens import TokenRole, verify_token
from roboarena.store.workspace import Workspace

WS_TOKEN_PREFIX = "bearer."


@dataclass(frozen=True)
class Principal:
    token_id: int | None
    name: str
    role: TokenRole

    @property
    def rate_key(self) -> str:
        return f"token:{self.token_id}" if self.token_id is not None else "anonymous"


def is_loopback(host: str) -> bool:
    """判断监听地址是否为本机回环地址。"""
    cleaned = host.strip().lower().strip("[]")
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def check_auth_policy(host: str, auth: str) -> None:
    """FR-A3：监听非回环地址而未启用鉴权时，拒绝启动服务。"""
    if auth == "off" and not is_loopback(host):
        raise ConfigError(f'服务监听非回环地址 {host!r} 时必须启用鉴权（--auth on 或 serve.auth = "on"）')


def _extract_bearer(header: str | None) -> str | None:
    if not header:
        return None
    parts = header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def authenticate_bearer(workspace_root: Path, auth_mode: str, authorization: str | None) -> Principal:
    """校验 HTTP 请求的 Bearer 令牌；auth_mode='off' 时返回本机匿名可写身份。"""
    if auth_mode == "off":
        return Principal(token_id=None, name="anonymous", role="write")
    raw = _extract_bearer(authorization)
    if raw is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少或格式错误的 API 令牌",
            headers={"WWW-Authenticate": "Bearer"},
        )
    with Workspace(workspace_root) as ws:
        record = verify_token(ws, raw)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效或已吊销的 API 令牌",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return Principal(token_id=record.id, name=record.name, role=record.role)


def authenticate_websocket(
    workspace_root: Path,
    auth_mode: str,
    *,
    authorization: str | None,
    subprotocols: Sequence[str],
    required_role: Literal["read", "write"] = "write",
) -> tuple[Principal | None, str | None, int]:
    """WebSocket 握手阶段鉴权（FR-A5）。

    返回（身份, 需要回传的子协议名, 状态码 200 / 401 / 403）。
    浏览器端把令牌放在 Sec-WebSocket-Protocol 的 bearer.<令牌> 中，不放进 URL 查询串。
    """
    chosen_subprotocol: str | None = None
    raw: str | None = None
    for proto in subprotocols:
        cleaned = proto.strip()
        if cleaned.startswith(WS_TOKEN_PREFIX) and len(cleaned) > len(WS_TOKEN_PREFIX):
            raw = cleaned[len(WS_TOKEN_PREFIX) :]
            chosen_subprotocol = cleaned
            break
    if raw is None:
        raw = _extract_bearer(authorization)

    if auth_mode == "off":
        return Principal(token_id=None, name="anonymous", role="write"), chosen_subprotocol, 200
    if raw is None:
        return None, None, 401
    with Workspace(workspace_root) as ws:
        record = verify_token(ws, raw)
    if record is None:
        return None, None, 401
    if required_role == "write" and record.role != "write":
        return None, None, 403
    return Principal(token_id=record.id, name=record.name, role=record.role), chosen_subprotocol, 200


def require_read(request: Request) -> Principal:
    """只读或可写令牌均可访问。"""
    state = request.app.state.roboarena
    return authenticate_bearer(
        state.workspace_root, state.cfg.serve.auth, request.headers.get("authorization")
    )


def require_write(request: Request) -> Principal:
    """仅可写令牌可访问；只读令牌返回 403。"""
    principal = require_read(request)
    if principal.role != "write":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="当前令牌只有只读权限，需要可写令牌",
        )
    return principal


class SlidingWindowLimiter:
    """进程内滑动窗口限流（FR-A4）。单进程部署下进程内计数即准确。"""

    def __init__(
        self,
        limit: int,
        window_s: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = limit
        self.window_s = window_s
        self._clock = clock
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        now_t = self._clock()
        cutoff = now_t - self.window_s
        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                return False
            bucket.append(now_t)
            return True
