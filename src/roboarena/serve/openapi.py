"""导出后端 FastAPI 的 OpenAPI 规范（FR-U7）：供前端生成 TypeScript 类型及 CI 比对。"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from roboarena.config import Config, with_overrides
from roboarena.serve.app import create_app


def export_openapi(dest: Path | None = None) -> str:
    """在临时工作区构造 FastAPI 应用并序列化其确定性 OpenAPI JSON。"""
    with tempfile.TemporaryDirectory(prefix="roboarena-openapi-") as tmp:
        cfg = with_overrides(Config(), [f'workspace.root="{tmp}"'])
        app = create_app(cfg)
        schema = app.openapi()
    text = json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
    return text


def main() -> int:
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    text = export_openapi(dest)
    if dest is None:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
