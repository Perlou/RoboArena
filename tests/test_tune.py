"""领域小模型（A3）：语料防泄漏、改写校验、少样本抽取、极小随机模型 LoRA 过拟合、导出与 Modelfile。

测试在 CPU 上运行，不联网、不下载权重、不依赖本机推理服务（docs/ARCHITECTURE.md 第 12 节）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from roboarena.agent.tools import tool_specs
from roboarena.aieval import fixture
from roboarena.aieval.cases import FAMILIES, toolcall_cases
from roboarena.aieval.run import run_toolcall
from roboarena.config import LLMConfig, LLMModelConfig, with_overrides
from roboarena.llm.api import ToolCall
from roboarena.llm.gateway import Gateway
from roboarena.llm.scripted import ScriptedModel
from roboarena.tune.corpus import (
    CORPUS_DATASETS,
    CORPUS_NEW_NAMES,
    CORPUS_POLICIES,
    CORPUS_SUITES,
    build_corpus,
    check_no_leakage,
    fewshot_examples,
    load_corpus,
    normalize_text,
    verify_paraphrase,
)
from roboarena.tune.export import export_lora, render_config_snippet, render_modelfile
from roboarena.tune.train import encode_sample, format_target, train_lora_on_model


def test_corpus_name_pools_are_disjoint_from_fixture():
    assert not set(CORPUS_POLICIES) & set(fixture.POLICIES)
    assert not set(CORPUS_SUITES) & set(fixture.SUITES)
    assert not set(CORPUS_DATASETS) & set(fixture.DATASETS)
    assert not set(CORPUS_NEW_NAMES) & {
        "nova",
        "orbit",
        "pilot",
        "ridge",
        "sable",
        "tango",
        "umbra",
        "vega",
        "wren",
        "zephyr",
    }


def test_paraphrase_verifier_accepts_faithful_and_rejects_bad():
    compare_fam = next(f for f in FAMILIES if f.name == "compare")
    slots = {"a": "bc", "b": "dp", "suite": "main"}
    seen = {normalize_text("比较 bc 和 dp 在评测集 main 上的表现")}
    forbidden = {normalize_text("拿 bc 跟 dp 比一比，看 main 上的结果")}

    assert (
        verify_paraphrase(
            "帮我对比 main 评测集里 bc 与 dp 的成功率",
            compare_fam,
            slots,
            seen_norm=seen,
            forbidden_norm=forbidden,
        )
        is None
    )
    assert (
        verify_paraphrase(
            "比较 bc 和 dp 在评测集 main 上的表现",
            compare_fam,
            slots,
            seen_norm=seen,
            forbidden_norm=forbidden,
        )
        == "与已有指令重复"
    )
    assert (
        verify_paraphrase(
            "拿 bc 跟 dp 比一比，看 main 上的结果",
            compare_fam,
            slots,
            seen_norm=seen,
            forbidden_norm=forbidden,
        )
        == "与留出或人工编写用例重合"
    )
    assert "丢失槽位" in (
        verify_paraphrase("帮我比较 bc 和 dp", compare_fam, slots, seen_norm=seen, forbidden_norm=forbidden)
        or ""
    )
    assert "固定工作区专有名称" in (
        verify_paraphrase(
            "比较 bc 和 dp 在 main 以及 bench 上",
            compare_fam,
            slots,
            seen_norm=seen,
            forbidden_norm=forbidden,
        )
        or ""
    )
    train_fam = next(f for f in FAMILIES if f.name == "train_policy")
    train_slots = {
        "name": "alpha",
        "backend": "bc",
        "backend_zh": "行为克隆",
        "section": "policy",
        "steps": 400,
        "lr": "4e-4",
        "batch": 24,
    }
    assert (
        verify_paraphrase(
            "请用行为克隆帮我训一个名叫 alpha 的策略，跑 400 步、每批 24 条",
            train_fam,
            train_slots,
            seen_norm=set(),
            forbidden_norm=set(),
        )
        is None
    )


def test_build_corpus_splits_by_group_and_passes_leakage_checks(ws, cfg, tmp_path):
    cfg = with_overrides(
        cfg,
        [
            'tune.corpus="unit"',
            "tune.per_template=2",
            "tune.paraphrases=1",
            'tune.teacher="teacher"',
            "tune.val_frac=0.25",
            'llm.models.teacher.model="fake-teacher"',
        ],
    )

    def fake_teacher(messages, tools):
        # 复述原句并在前面加礼貌前缀：一定保住所有槽位且不与原句重复
        seed_line = messages[-1].content.splitlines()[-1]
        return f"麻烦帮我处理一下：{seed_line}\n这条故意丢掉全部槽位"

    llm = LLMConfig(default="teacher", models={"teacher": LLMModelConfig(model="fake-teacher")})
    gateway = Gateway(
        llm, cache_dir=tmp_path / "cache", models={"teacher": ScriptedModel("teacher", fake_teacher)}
    )

    corpus = build_corpus(ws, cfg, gateway)
    assert check_no_leakage(corpus, toolcall_cases()) == []
    assert corpus.manifest["paraphrase_stats"]["kept"] > 0
    assert (corpus.dir / "REPORT.md").is_file()
    assert load_corpus(ws, "unit").fingerprint == corpus.fingerprint

    # 按组切分：同一组的种子指令和改写绝不跨 split
    train_groups = {s["group"] for s in corpus.entries("train")}
    val_groups = {s["group"] for s in corpus.entries("val")}
    assert train_groups and val_groups and not (train_groups & val_groups)

    # 少样本示例只从 train 抽取且可复现
    ex1 = fewshot_examples(corpus, 6, seed=0)
    ex2 = fewshot_examples(corpus, 6, seed=0)
    assert ex1 == ex2 and len(ex1) == 6
    train_users = {s["user"] for s in corpus.entries("train")}
    assert all(u in train_users for u, _ in ex1)


def test_run_toolcall_fewshot_changes_setup_and_sends_examples(ws, cfg, tmp_path):
    cases = toolcall_cases()[:3]
    examples = [("列出所有策略", ToolCall("ex_0", "list_policies", {}))]
    gold = [c.gold_calls[0] for c in cases if c.gold_calls]
    llm = LLMConfig(default="m", models={"m": LLMModelConfig(model="m")})
    model = ScriptedModel("m", gold * 2)
    gateway = Gateway(llm, cache_dir=tmp_path / "c", models={"m": model})

    o0 = run_toolcall(ws, cfg, gateway, "m", cases, seed=0)
    o1 = run_toolcall(ws, cfg, gateway, "m", cases, seed=0, examples=examples)
    assert o0.eval_id != o1.eval_id and o0.matched == 3 and o1.matched == 3
    # 少样本请求里包含 system + 1 对示例（user/assistant）+ 当前 user = 4 条消息
    assert [m.role for m in model.requests[3].messages] == ["system", "user", "assistant", "user"]


class _ByteTokenizer:
    """极简字节级分词器，只用于不下载权重的 LoRA 过拟合单元测试。"""

    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b + 2 for b in text.encode("utf-8")]

    def save_pretrained(self, directory: Path) -> None:
        (Path(directory) / "tokenizer_config.json").write_text('{"kind": "byte"}\n', encoding="utf-8")


def test_encode_sample_masks_prompt_and_only_trains_assistant_tokens():
    tok = _ByteTokenizer()
    sample = {"id": "s0", "user": "列一下策略", "tool_call": {"name": "list_policies", "arguments": {}}}
    encoded = encode_sample(sample, tok, tool_specs(), max_seq_len=8192)
    target_ids = tok.encode(format_target(sample["tool_call"]), add_special_tokens=False)
    prompt_len = len(encoded.input_ids) - len(target_ids)
    assert prompt_len > 0
    assert encoded.labels[:prompt_len] == [-100] * prompt_len
    assert encoded.labels[prompt_len:] == target_ids


def test_lora_overfits_tiny_random_model_and_exports(ws, cfg, tmp_path):
    """用随机初始化的极小 Qwen2 模型验证：LoRA 训练可过拟合、只改适配器、导出可合并并写 Modelfile。"""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    cfg = with_overrides(
        cfg,
        [
            'tune.corpus="tiny"',
            "tune.per_template=1",
            "tune.paraphrases=0",
            'tune.teacher=""',
            "tune.val_frac=0.0",
            "tune.lora_r=16",
            "tune.lora_alpha=32",
            "tune.lora_dropout=0.0",
            "tune.max_seq_len=96",
            "tune.steps=60",
            "tune.batch=2",
            "tune.grad_accum=1",
            "tune.lr=5e-2",
            "tune.warmup=3",
            "tune.log_every=10",
            "tune.eval_every=60",
        ],
    )
    corpus = build_corpus(ws, cfg)
    # 截短到 2 条样本，验证在小批上迅速过拟合
    tiny_samples = corpus.samples[:2]
    tiny_manifest = {**corpus.manifest, "splits": {"train": [0, 1], "val": []}}
    from roboarena.tune.corpus import Corpus

    tiny_corpus = Corpus(corpus.dir, tiny_manifest, tiny_samples)

    qcfg = Qwen2Config(
        vocab_size=260,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        initializer_range=0.5,  # 冻结的随机 lm_head 需有足够范数，经 RMSNorm 后才能拉开 logits
    )
    torch.manual_seed(0)
    base_dir = tmp_path / "tiny-base"
    base_model = Qwen2ForCausalLM(qcfg)
    base_model.save_pretrained(base_dir, safe_serialization=True)
    tok = _ByteTokenizer()
    tok.save_pretrained(base_dir)

    outcome = train_lora_on_model(ws, cfg, tiny_corpus, base_model, tok, base_model_id=str(base_dir))
    assert outcome.adapter_dir.is_dir() and (outcome.adapter_dir / "adapter_config.json").is_file()
    metrics = [
        json.loads(line)
        for line in (ws.root / "runs" / outcome.run_id / "metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    losses = [m["value"] for m in metrics if m["name"] == "loss"]
    assert len(losses) >= 2 and losses[-1] < losses[0] * 0.5

    # 验证 Modelfile 与配置片段渲染，并跳过 ollama 调用测试权重合并
    assert "FROM ." in render_modelfile() and "<|im_end|>" in render_modelfile()
    snippet = render_config_snippet("m-f16", "m:f16", "m-q4", "m:q4")
    assert "[llm.models.m-f16]" in snippet and "[llm.models.m-q4]" in snippet

    # export_lora 默认调用 AutoTokenizer.from_pretrained，这里用 monkeypatch 避免读假字节分词器
    import transformers

    orig_tok = transformers.AutoTokenizer.from_pretrained

    class _PatchedTok:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            return tok

    transformers.AutoTokenizer.from_pretrained = _PatchedTok.from_pretrained  # type: ignore[method-assign]
    try:
        exported = export_lora(ws, cfg, outcome.run_id, register_ollama=False)
    finally:
        transformers.AutoTokenizer.from_pretrained = orig_tok  # type: ignore[method-assign]

    assert (
        exported.merged_dir.is_dir() and exported.merged_bytes > 0 and len(exported.safetensors_sha256) == 64
    )
    merged_cfg = json.loads((exported.merged_dir / "config.json").read_text(encoding="utf-8"))
    assert "rope_theta" in merged_cfg  # Ollama GGUF 转换器依赖顶层 rope_theta
    assert (exported.merged_dir / "Modelfile").is_file()
    assert (ws.root / "runs" / outcome.run_id / "export.json").is_file()
