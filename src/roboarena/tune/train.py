"""LoRA 微调（FR-F2，docs/ARCHITECTURE.md 16.5 节）。

使用项目自己的训练循环（不依赖 Trainer），沿用运行记录、指标曲线与余弦学习率日程。
提示渲染直接调用 llm/chatml.py，保证训练与推理逐字一致；交叉熵损失只计算在助手输出 token 上。
transformers 与 peft 只在函数内导入，未安装可选依赖组 tune 时其余命令不受影响。
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from roboarena.agent.tools import tool_specs
from roboarena.aieval.run import SYSTEM_PROMPT
from roboarena.config import Config
from roboarena.core.device import get_device
from roboarena.core.errors import RoboArenaError
from roboarena.core.log import get_logger
from roboarena.core.seeding import derive_seed, make_rng
from roboarena.llm import chatml
from roboarena.llm.api import Message, ToolSpec
from roboarena.store.runs import start_run
from roboarena.store.workspace import Workspace
from roboarena.tune.corpus import Corpus, load_corpus

log = get_logger(__name__)

# Qwen2 / LLaMA 架构标准的注意力与前馈投影层
DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass(frozen=True)
class EncodedSample:
    input_ids: list[int]
    labels: list[int]  # 提示部分全为 -100，仅助手目标输出计损失


@dataclass(frozen=True)
class TrainOutcome:
    run_id: str
    adapter_dir: Path
    corpus_fp: str
    base_model: str
    steps: int
    final_train_loss: float
    final_val_loss: float
    elapsed_s: float


def _import_tune_libs() -> tuple[Any, Any, Any, Any]:
    try:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RoboArenaError("微调需要可选依赖组 tune：请运行 uv sync --extra tune") from exc
    return AutoModelForCausalLM, AutoTokenizer, LoraConfig, get_peft_model


def format_target(tool_call: Mapping[str, Any]) -> str:
    """把标准工具调用渲染成助手续写目标，与 llm/chatml.py 的解析格式逐字对齐。"""
    body = json.dumps(
        {"name": tool_call["name"], "arguments": tool_call["arguments"]},
        ensure_ascii=False,
    )
    return f"<tool_call>\n{body}\n</tool_call><|im_end|>\n"


def encode_sample(
    sample: Mapping[str, Any],
    tokenizer: Any,
    specs: Sequence[ToolSpec],
    *,
    max_seq_len: int,
    system_prompt: str = SYSTEM_PROMPT,
) -> EncodedSample:
    """把单条语料样本编码为 (input_ids, labels)，仅对助手输出计损失（提示部分为 -100）。"""
    prompt = chatml.render([Message("system", system_prompt), Message("user", sample["user"])], specs)
    target = format_target(sample["tool_call"])
    prompt_ids: list[int] = list(tokenizer.encode(prompt, add_special_tokens=False))
    target_ids: list[int] = list(tokenizer.encode(target, add_special_tokens=False))
    if not target_ids:
        raise ValueError(f"样本 {sample.get('id', '?')} 的助手输出编码为空")
    total = len(prompt_ids) + len(target_ids)
    if total > max_seq_len:
        keep_prompt = max(0, max_seq_len - len(target_ids))
        prompt_ids = prompt_ids[-keep_prompt:] if keep_prompt else []
        target_ids = target_ids[:max_seq_len]
    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return EncodedSample(input_ids=input_ids, labels=labels)


def _lr_at(step: int, base: float, warmup: int, total: int) -> float:
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))


def _collate(
    batch: Sequence[EncodedSample], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(s.input_ids) for s in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(batch), width), dtype=torch.long, device=device)
    labels = torch.full((len(batch), width), -100, dtype=torch.long, device=device)
    for row, sample in enumerate(batch):
        length = len(sample.input_ids)
        ids[row, :length] = torch.tensor(sample.input_ids, dtype=torch.long, device=device)
        mask[row, :length] = 1
        labels[row, :length] = torch.tensor(sample.labels, dtype=torch.long, device=device)
    return ids, mask, labels


def _assistant_loss(model: Any, ids: torch.Tensor, mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """只对 labels != -100 的助手位置算 lm_head 与交叉熵，避免为上千个提示 token 分配全词表 logits。"""
    causal = getattr(getattr(model, "base_model", model), "model", model)
    backbone = getattr(causal, "model", None)
    lm_head = getattr(causal, "lm_head", None)
    if backbone is None or lm_head is None:
        return model(input_ids=ids, attention_mask=mask, labels=labels).loss
    hidden = backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    shift_hidden = hidden[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    logits = lm_head(shift_hidden[valid]).float()
    return torch.nn.functional.cross_entropy(logits, shift_labels[valid])


def _empty_device_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _resolve_targets(model: torch.nn.Module) -> list[str]:
    linear_suffixes = {
        name.rsplit(".", 1)[-1]
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    }
    found = [t for t in DEFAULT_LORA_TARGETS if t in linear_suffixes]
    if not found:
        raise RoboArenaError("模型中找不到可用的 LoRA 目标线性层")
    return found


def train_lora_on_model(
    ws: Workspace,
    cfg: Config,
    corpus: Corpus,
    base_model: Any,
    tokenizer: Any,
    *,
    base_model_id: str,
) -> TrainOutcome:
    """在已加载的基座模型与分词器上执行 LoRA 微调。测试可传入随机初始化的极小模型。"""
    _, _, lora_config_cls, get_peft_model = _import_tune_libs()
    tc = cfg.tune
    specs = tool_specs()
    device = get_device()
    train_raw = corpus.entries("train")
    val_raw = corpus.entries("val")
    if not train_raw:
        raise RoboArenaError("语料的训练部分为空")

    train_encoded = [encode_sample(s, tokenizer, specs, max_seq_len=tc.max_seq_len) for s in train_raw]
    val_encoded = [encode_sample(s, tokenizer, specs, max_seq_len=tc.max_seq_len) for s in val_raw]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    torch.manual_seed(derive_seed(cfg.seed, f"tune:lora:{tc.corpus}") % (2**31))
    if device.type in ("mps", "cuda"):
        base_model.config.use_cache = False
        if hasattr(base_model, "activation_checkpointing_enable"):
            base_model.activation_checkpointing_enable()
        elif hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    targets = _resolve_targets(base_model)
    lora_cfg = lora_config_cls(
        r=tc.lora_r,
        lora_alpha=tc.lora_alpha,
        lora_dropout=tc.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=tc.lr, weight_decay=tc.weight_decay)
    rng = make_rng(cfg.seed, f"tune:batches:{tc.corpus}")

    # 固定验证集子集（按派生种子顺序取前 val_samples 条）
    val_rng = make_rng(cfg.seed, f"tune:val:{tc.corpus}")
    if val_encoded:
        val_order = val_rng.permutation(len(val_encoded))[: min(tc.val_samples, len(val_encoded))]
        val_subset = [val_encoded[int(i)] for i in val_order]
    else:
        val_subset = []

    @torch.no_grad()
    def eval_val_loss() -> float:
        if not val_subset:
            return float("nan")
        model.eval()
        losses: list[float] = []
        for start in range(0, len(val_subset), tc.batch):
            ids, mask, labels = _collate(val_subset[start : start + tc.batch], pad_id, device)
            loss = _assistant_loss(model, ids, mask, labels)
            losses.append(float(loss.detach().float().item()))
        _empty_device_cache(device)
        model.train()
        return float(np.mean(losses))

    with start_run(
        ws,
        "tune",
        config=cfg.to_dict(),
        config_toml=cfg.to_toml(),
        seed=cfg.seed,
        dataset_fp=corpus.fingerprint,
        device=str(device),
    ) as run:
        run.update_meta(
            stage="train",
            corpus=corpus.manifest["name"],
            corpus_fp=corpus.fingerprint,
            base_model=base_model_id,
            lora_r=tc.lora_r,
            lora_alpha=tc.lora_alpha,
            targets=targets,
            trainable_params=n_trainable,
            total_params=n_total,
            train_samples=len(train_encoded),
            val_samples=len(val_encoded),
            max_prompt_tokens=max(len(s.input_ids) for s in train_encoded),
        )
        t0 = time.perf_counter()
        init_val = eval_val_loss()
        if not math.isnan(init_val):
            run.log_metric(0, "val_loss", init_val)

        model.train()
        last_loss = float("nan")
        last_val = init_val
        order: np.ndarray = rng.permutation(len(train_encoded))
        cursor = 0

        def next_batch() -> list[EncodedSample]:
            nonlocal order, cursor
            chosen: list[EncodedSample] = []
            while len(chosen) < tc.batch:
                if cursor >= len(order):
                    order = rng.permutation(len(train_encoded))
                    cursor = 0
                chosen.append(train_encoded[int(order[cursor])])
                cursor += 1
            return chosen

        for step in range(1, tc.steps + 1):
            lr = _lr_at(step - 1, tc.lr, tc.warmup, tc.steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for _ in range(tc.grad_accum):
                ids, mask, labels = _collate(next_batch(), pad_id, device)
                loss = _assistant_loss(model, ids, mask, labels) / tc.grad_accum
                if not torch.isfinite(loss):
                    raise RoboArenaError(f"第 {step} 步出现非有限损失：{loss.item()}")
                loss.backward()
                accum_loss += float(loss.detach().float().item())
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            _empty_device_cache(device)
            last_loss = accum_loss

            if step % tc.log_every == 0 or step == tc.steps:
                sps = step / max(time.perf_counter() - t0, 1e-6)
                run.log_metric(step, "loss", last_loss)
                run.log_metric(step, "lr", lr)
                run.log_metric(step, "steps_per_sec", sps)
                log.info(
                    "LoRA 训练进度",
                    extra={"step": step, "total": tc.steps, "loss": round(last_loss, 4), "lr": round(lr, 6)},
                )
            if step % tc.eval_every == 0 or step == tc.steps:
                last_val = eval_val_loss()
                if not math.isnan(last_val):
                    run.log_metric(step, "val_loss", last_val)
                    log.info("LoRA 验证损失", extra={"step": step, "val_loss": round(last_val, 4)})

        elapsed_s = time.perf_counter() - t0
        adapter_dir = run.dir / "adapter"
        adapter_dir.mkdir(exist_ok=True)
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        run.update_meta(
            adapter_dir=str(adapter_dir),
            final_train_loss=round(last_loss, 6),
            final_val_loss=None if math.isnan(last_val) else round(last_val, 6),
            elapsed_s=round(elapsed_s, 2),
        )
        log.info(
            "LoRA 微调完成",
            extra={
                "run_id": run.id,
                "steps": tc.steps,
                "loss": round(last_loss, 4),
                "val_loss": None if math.isnan(last_val) else round(last_val, 4),
                "elapsed_s": round(elapsed_s, 1),
            },
        )
    return TrainOutcome(
        run_id=run.id,
        adapter_dir=adapter_dir,
        corpus_fp=corpus.fingerprint,
        base_model=base_model_id,
        steps=tc.steps,
        final_train_loss=last_loss,
        final_val_loss=last_val,
        elapsed_s=elapsed_s,
    )


def train_lora(
    ws: Workspace,
    cfg: Config,
    *,
    corpus_name: str | None = None,
    base_model_id: str | None = None,
) -> TrainOutcome:
    """加载语料与基座模型，执行 LoRA 微调并将适配器保存在运行目录里。"""
    auto_model_cls, auto_tok_cls, _, _ = _import_tune_libs()
    corpus = load_corpus(ws, corpus_name or cfg.tune.corpus)
    model_id = base_model_id or cfg.tune.base_model
    device = get_device()
    dtype = torch.bfloat16 if device.type in ("mps", "cuda") else torch.float32
    tokenizer = auto_tok_cls.from_pretrained(model_id)
    base_model = auto_model_cls.from_pretrained(model_id, dtype=dtype)
    return train_lora_on_model(ws, cfg, corpus, base_model, tokenizer, base_model_id=model_id)
