"""API 令牌存储（FR-A1）：数据库只保存令牌的 SHA-256 哈希，明文仅在签发时返回一次。"""

from __future__ import annotations

import re
import secrets
import sqlite3
from dataclasses import dataclass
from typing import Literal

from roboarena.core.errors import ConflictError, NotFoundError, RoboArenaError
from roboarena.core.hashing import sha256_text
from roboarena.store.db import now
from roboarena.store.workspace import Workspace

TokenRole = Literal["read", "write"]
TOKEN_ROLES: tuple[TokenRole, ...] = ("read", "write")
TOKEN_PREFIX = "ra_"
_TOKEN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


@dataclass(frozen=True)
class TokenRecord:
    id: int
    name: str
    role: TokenRole
    created_at: str
    revoked_at: str | None


def _from_row(row: sqlite3.Row) -> TokenRecord:
    return TokenRecord(
        id=row["id"],
        name=row["name"],
        role=row["role"],
        created_at=row["created_at"],
        revoked_at=row["revoked_at"],
    )


def hash_token(raw: str) -> str:
    """高熵随机令牌的 SHA-256 十六进制摘要。"""
    return sha256_text(raw)


def create_token(ws: Workspace, name: str, role: str) -> tuple[TokenRecord, str]:
    """签发一个新令牌，返回（记录，明文）。明文不落库，之后无法再找回。"""
    cleaned = name.strip()
    if not _TOKEN_NAME.fullmatch(cleaned):
        raise RoboArenaError(f"令牌名称不合法（仅允许字母、数字、. _ -，且不能以符号开头）：{name!r}")
    if role not in TOKEN_ROLES:
        raise RoboArenaError(f"令牌角色应为 {'、'.join(TOKEN_ROLES)} 之一，实际是 {role!r}")
    if ws.db.execute("SELECT 1 FROM tokens WHERE name = ?", (cleaned,)).fetchone():
        raise ConflictError(f"已有名为 {cleaned} 的令牌")
    raw = TOKEN_PREFIX + secrets.token_urlsafe(32)
    digest = hash_token(raw)
    created = now()
    cur = ws.db.execute(
        "INSERT INTO tokens (name, hash, role, created_at) VALUES (?, ?, ?, ?)",
        (cleaned, digest, role, created),
    )
    ws.db.commit()
    assert cur.lastrowid is not None
    row = ws.db.execute("SELECT * FROM tokens WHERE id = ?", (cur.lastrowid,)).fetchone()
    assert row is not None
    return _from_row(row), raw


def list_tokens(ws: Workspace, *, include_revoked: bool = True) -> list[TokenRecord]:
    """列出已签发的令牌（不含明文与哈希）。"""
    if include_revoked:
        rows = ws.db.execute("SELECT * FROM tokens ORDER BY id").fetchall()
    else:
        rows = ws.db.execute("SELECT * FROM tokens WHERE revoked_at IS NULL ORDER BY id").fetchall()
    return [_from_row(r) for r in rows]


def revoke_token(ws: Workspace, name: str) -> TokenRecord:
    """吊销指定名称的令牌；吊销后立刻失效。"""
    row = ws.db.execute("SELECT * FROM tokens WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise NotFoundError(f"没有名为 {name} 的令牌")
    if row["revoked_at"] is not None:
        raise ConflictError(f"令牌 {name} 已经吊销")
    revoked = now()
    ws.db.execute("UPDATE tokens SET revoked_at = ? WHERE id = ?", (revoked, row["id"]))
    ws.db.commit()
    updated = ws.db.execute("SELECT * FROM tokens WHERE id = ?", (row["id"],)).fetchone()
    assert updated is not None
    return _from_row(updated)


def verify_token(ws: Workspace, raw: str) -> TokenRecord | None:
    """校验明文令牌；无效或已吊销返回 None。"""
    if not raw:
        return None
    row = ws.db.execute(
        "SELECT * FROM tokens WHERE hash = ? AND revoked_at IS NULL",
        (hash_token(raw),),
    ).fetchone()
    return _from_row(row) if row is not None else None
