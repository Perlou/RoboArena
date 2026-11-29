"""合并 LoRA 适配器、量化并导入本机 Ollama 推理服务（FR-F4，docs/ARCHITECTURE.md 16.5 节）。

同时导出未量化（F16，对应 C4）与量化（如 Q4_K_M，对应 C5）两个版本到同一个本机推理服务，
使 C1–C5 在同一台机器、同一个服务、同一套 llm/chatml.py 渲染与解析下公平对比。
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from roboarena.config import OLLAMA_URL, Config
from roboarena.core.errors import NotFoundError, RoboArenaError
from roboarena.core.hashing import combine_digests, sha256_file
from roboarena.core.log import get_logger
from roboarena.store.workspace import Workspace

log = get_logger(__name__)


@dataclass(frozen=True)
class ExportOutcome:
    run_id: str
    base_model: str
    merged_dir: Path
    merged_bytes: int
    safetensors_sha256: str
    f16_model: str
    quantized_model: str
    quantize: str
    ollama_sizes: dict[str, str]
    config_snippet: str


def _import_merge_libs() -> tuple[Any, Any, Any]:
    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RoboArenaError("导出微调模型需要可选依赖组 tune：请运行 uv sync --extra tune") from exc
    return AutoModelForCausalLM, AutoTokenizer, PeftModel


def render_modelfile() -> str:
    """生成放在合并权重目录内的 Modelfile（FROM . 避免 macOS 路径穿越检查）。"""
    return 'FROM .\nPARAMETER stop "<|im_end|>"\nPARAMETER stop "<|endoftext|>"\n'


def render_config_snippet(
    f16_alias: str, f16_model: str, q_alias: str, q_model: str, base_url: str = OLLAMA_URL
) -> str:
    return (
        f"[llm.models.{f16_alias}]\n"
        'backend = "ollama"\n'
        f'base_url = "{base_url}"\n'
        f'model = "{f16_model}"\n'
        "num_ctx = 8192\n\n"
        f"[llm.models.{q_alias}]\n"
        'backend = "ollama"\n'
        f'base_url = "{base_url}"\n'
        f'model = "{q_model}"\n'
        "num_ctx = 8192\n"
    )


def _dir_stats(directory: Path) -> tuple[int, str]:
    files = sorted(p for p in directory.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in files)
    st_files = [p for p in files if p.suffix == ".safetensors"]
    targets = st_files or files
    digest = combine_digests([sha256_file(p) for p in targets])
    return total_bytes, digest


def _run_ollama(args: list[str], *, cwd: Path | None = None) -> str:
    proc = subprocess.run(["ollama", *args], cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        msg = detail[-1] if detail else f"退出码 {proc.returncode}"
        raise RoboArenaError(f"执行 ollama {' '.join(args)} 失败：{msg}")
    return proc.stdout


def _ollama_sizes() -> dict[str, str]:
    out = _run_ollama(["list"])
    sizes: dict[str, str] = {}
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 4:
            sizes[parts[0]] = f"{parts[2]} {parts[3]}"
    return sizes


def export_lora(
    ws: Workspace,
    cfg: Config,
    run_id: str,
    *,
    name: str | None = None,
    quantize: str | None = None,
    register_ollama: bool = True,
    force: bool = False,
) -> ExportOutcome:
    """把某次 LoRA 训练运行的适配器与基座合并，生成 Modelfile，并导入本机 Ollama。"""
    run_dir = ws.root / "runs" / run_id
    adapter_dir = run_dir / "adapter"
    meta_path = run_dir / "meta.json"
    if not adapter_dir.is_dir() or not meta_path.is_file():
        raise NotFoundError(f"运行 {run_id} 没有找到微调适配器目录：{adapter_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    base_model_id = str(meta["base_model"])

    merged_dir = run_dir / "merged"
    if merged_dir.exists() and force:
        shutil.rmtree(merged_dir)
    if not merged_dir.exists():
        auto_model_cls, auto_tok_cls, peft_model_cls = _import_merge_libs()
        # 在 CPU 上以 float16 合并，既省内存又直接兼容 Ollama 的 safetensors → GGUF 转换
        base = auto_model_cls.from_pretrained(base_model_id, dtype=torch.float16)
        merged = peft_model_cls.from_pretrained(base, adapter_dir).merge_and_unload()
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(merged_dir, safe_serialization=True)
        # transformers 5.x 把 rope_theta 移进了 rope_parameters，但 Ollama 的 GGUF 转换器只读顶层 rope_theta
        cfg_path = merged_dir / "config.json"
        if cfg_path.is_file():
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            rope = cfg_data.get("rope_parameters")
            if "rope_theta" not in cfg_data and isinstance(rope, dict) and "rope_theta" in rope:
                cfg_data["rope_theta"] = rope["rope_theta"]
                cfg_path.write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")
        tokenizer = auto_tok_cls.from_pretrained(adapter_dir)
        tokenizer.save_pretrained(merged_dir)

    merged_bytes, st_sha = _dir_stats(merged_dir)
    modelfile = merged_dir / "Modelfile"
    modelfile.write_text(render_modelfile(), encoding="utf-8")

    prefix = name or cfg.tune.export_name
    q_level = quantize if quantize is not None else cfg.tune.quantize
    q_tag = q_level.lower().replace("_", "-")
    f16_model = f"{prefix}:f16"
    q_model = f"{prefix}:{q_tag}" if q_level else ""

    sizes: dict[str, str] = {}
    if register_ollama:
        resolved = merged_dir.resolve()
        _run_ollama(["create", f16_model, "-f", "Modelfile"], cwd=resolved)
        if q_level:
            _run_ollama(["create", q_model, "-f", "Modelfile", "--quantize", q_level], cwd=resolved)
        all_sizes = _ollama_sizes()
        for tag in (f16_model, q_model):
            if tag and tag in all_sizes:
                sizes[tag] = all_sizes[tag]

    alias = prefix.replace(".", "")
    snippet = render_config_snippet(f"{alias}-f16", f16_model, f"{alias}-q4", q_model or f16_model)
    outcome = ExportOutcome(
        run_id=run_id,
        base_model=base_model_id,
        merged_dir=merged_dir,
        merged_bytes=merged_bytes,
        safetensors_sha256=st_sha,
        f16_model=f16_model,
        quantized_model=q_model,
        quantize=q_level,
        ollama_sizes=sizes,
        config_snippet=snippet,
    )
    record = {**asdict(outcome), "merged_dir": str(merged_dir)}
    (run_dir / "export.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    log.info(
        "微调模型导出完成",
        extra={
            "run_id": run_id,
            "merged_mb": round(merged_bytes / (1024 * 1024), 1),
            "f16_model": f16_model,
            "quantized_model": q_model,
        },
    )
    return outcome
