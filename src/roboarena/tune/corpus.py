"""微调语料构建（FR-F1，docs/PLAN.md 1.1 节，docs/ARCHITECTURE.md 16.5 节）。

    workspace/corpora/<名称>/
        samples.jsonl    每行一条：id、family、group、source、user、tool_call、split、digest
        manifest.json    清单：指纹、切分、来源统计、改写校验统计、名称隔离校验
        REPORT.md        语料报告

防泄漏规则：
1. 只使用 FAMILIES 里 seen 部分的模板；heldout 模板、整族留出的族（leaderboard_top、remove_policy）与 handwritten 不进语料。
2. 语料里的策略名、评测集名、数据集名、新策略名与固定工作区（aieval/fixture.py）完全不重合，防止模型背名称。
3. 同一条种子指令与它的全部教师改写同属一个 group，按组切分到 train / val。
4. 教师模型的每条改写须经过槽位保真校验与防泄漏校验后才保留。
"""

from __future__ import annotations

import json
import math
import re
import shutil
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from roboarena.agent.tools import TOOLS, normalized_args
from roboarena.aieval import fixture
from roboarena.aieval.cases import FAMILIES, Case, Family, toolcall_cases
from roboarena.config import Config
from roboarena.core.errors import ConflictError, IntegrityError, NotFoundError, ToolError
from roboarena.core.hashing import canonical_json, combine_digests, sha256_text
from roboarena.core.log import get_logger
from roboarena.core.seeding import make_rng
from roboarena.llm.api import Message, ToolCall
from roboarena.llm.gateway import Gateway
from roboarena.store.runs import start_run
from roboarena.store.workspace import Workspace

log = get_logger(__name__)

# 与 aieval/fixture.py 及 cases.py 完全不重合的名称池（PLAN 1.1 防泄漏规则第 3 条）
CORPUS_POLICIES: tuple[str, ...] = (
    "bc",
    "bc-step5000",
    "bc-step10000",
    "bc-demos50",
    "bc-noise0.02",
    "dp",
    "dp-step5000",
    "act-base",
    "act-v2",
    "baseline",
)
CORPUS_SUITES: tuple[str, ...] = ("main", "dev", "val", "stress")
CORPUS_DATASETS: tuple[str, ...] = ("main", "full", "raw", "clean")
CORPUS_NEW_NAMES: tuple[str, ...] = (
    "alpha",
    "bravo",
    "cobalt",
    "delta",
    "echo",
    "falcon",
    "granite",
    "helix",
    "iris",
    "jade",
)

_KINDS = {"data": "数据", "train_policy": "训练", "eval": "评测"}
_SECTIONS = {
    "policy": "策略训练",
    "eval": "评测",
    "data": "数据采集",
    "diffusion": "扩散策略",
    "zoo": "策略库",
}
_STEPS = (200, 400, 600, 1200, 1800, 2500, 4000, 6000)
_LRS = ("5e-3", "2e-3", "8e-4", "4e-4", "6e-5")
_BATCHES = (8, 24, 48, 96, 192)
_LIMITS = (2, 4, 6, 10, 12, 25)
_BACKENDS = {"bc": "行为克隆", "diffusion": "扩散策略"}

# 固定工作区专有名称：改写里也不允许意外引入
_FORBIDDEN_NAMES: frozenset[str] = (
    frozenset(fixture.POLICIES) | frozenset(fixture.SUITES) | frozenset(fixture.DATASETS)
)
_PUNCT_WS = re.compile(r"[\s，。！？、；：“”‘’\"'（）()【】\[\]:：,.!?;；\-—_]+")
_LIST_PREFIX = re.compile(r"^\s*(?:[-*•]\s*|\d+\s*[.、)）]\s*)")
_FLOAT_RE = re.compile(r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")

PARAPHRASE_PROMPT = (
    "你负责为机器人策略评测平台改写中文用户指令。\n"
    "要求：\n"
    "1. 只改写句式和口吻，意思与原句完全一致，不要增删条件或要求。\n"
    "2. 原句中出现的所有英文名称、运行编号、配置键、数字（步数、学习率、批大小、条数等）必须原样保留。\n"
    "3. 每行输出一条改写，不要编号，不要解释，不要输出 JSON 或标签。"
)


@dataclass(frozen=True)
class Corpus:
    dir: Path
    manifest: dict[str, Any]
    samples: tuple[dict[str, Any], ...]

    @property
    def fingerprint(self) -> str:
        return self.manifest["fingerprint"]

    def entries(self, split: str | None = None) -> list[dict[str, Any]]:
        if split is None:
            return list(self.samples)
        return [self.samples[i] for i in self.manifest["splits"][split]]


def corpus_dir(ws: Workspace, name: str) -> Path:
    return ws.root / "corpora" / name


def normalize_text(text: str) -> str:
    """文本规范化：去空白与常见标点、转小写，用于防泄漏比对与去重。"""
    return _PUNCT_WS.sub("", text.strip().lower())


def _pick(rng: np.random.Generator, options: Sequence[Any]) -> Any:
    return options[int(rng.integers(len(options)))]


def _corpus_run_id(rng: np.random.Generator) -> str:
    """形状与真实运行编号相同、月份错开（202610）的编号，避免与评测集重号。"""
    kind = _pick(rng, tuple(_KINDS))
    day, hour, minute, second = (int(rng.integers(n)) for n in (28, 24, 60, 60))
    tail = "".join(f"{int(b):02x}" for b in rng.integers(256, size=4))
    return f"202610{day + 1:02d}-{hour:02d}{minute:02d}{second:02d}-{kind}-{tail}"


def _sample_corpus_slots(family: Family, rng: np.random.Generator) -> dict[str, Any]:
    """用语料专用名称池抽取槽位，与 fixture 名称完全隔离。"""
    match family.name:
        case "list_policies" | "leaderboard_default":
            return {}
        case "leaderboard":
            return {"suite": _pick(rng, CORPUS_SUITES)}
        case "compare":
            i, j = rng.choice(len(CORPUS_POLICIES), size=2, replace=False)
            return {
                "a": CORPUS_POLICIES[int(i)],
                "b": CORPUS_POLICIES[int(j)],
                "suite": _pick(rng, CORPUS_SUITES),
            }
        case "list_runs":
            kind = _pick(rng, tuple(_KINDS))
            return {"kind": kind, "kind_zh": _KINDS[kind], "n": int(_pick(rng, _LIMITS))}
        case "get_run":
            return {"run_id": _corpus_run_id(rng)}
        case "dataset_info":
            return {"name": _pick(rng, CORPUS_DATASETS)}
        case "describe_config":
            section = _pick(rng, tuple(_SECTIONS))
            return {"section": section, "section_zh": _SECTIONS[section]}
        case "check_overrides" | "train_policy":
            backend = _pick(rng, tuple(_BACKENDS))
            return {
                "name": _pick(rng, CORPUS_NEW_NAMES),
                "backend": backend,
                "backend_zh": _BACKENDS[backend],
                "section": "policy" if backend == "bc" else "diffusion",
                "steps": int(_pick(rng, _STEPS)),
                "lr": _pick(rng, _LRS),
                "batch": int(_pick(rng, _BATCHES)),
            }
        case "run_eval":
            return {"policy": _pick(rng, CORPUS_POLICIES), "suite": _pick(rng, CORPUS_SUITES)}
    raise ValueError(f"语料不支持的用例族：{family.name}")


def _number_present(text: str, expected: float) -> bool:
    for m in _FLOAT_RE.finditer(text):
        try:
            val = float(m.group(0))
        except ValueError:
            continue
        if math.isclose(val, expected, rel_tol=1e-6, abs_tol=1e-12):
            return True
    return False


def _forbidden_name_found(text: str) -> str | None:
    lower = text.lower()
    for name in _FORBIDDEN_NAMES:
        if re.search(rf"(?<![a-z0-9_.-]){re.escape(name.lower())}(?![a-z0-9_.-])", lower):
            return name
    return None


def verify_paraphrase(
    text: str,
    family: Family,
    slots: dict[str, Any],
    *,
    seen_norm: set[str],
    forbidden_norm: set[str],
) -> str | None:
    """校验教师模型改写的一条指令。通过返回 None，不通过返回原因字符串。"""
    cleaned = text.strip()
    if len(cleaned) < 4 or len(cleaned) > 180:
        return "长度不在允许范围内"
    if any(tok in cleaned for tok in ("<tool_call>", "</tool_call>", "{", "}", "\n")):
        return "包含非法格式字符"
    norm = normalize_text(cleaned)
    if not norm or norm in seen_norm:
        return "与已有指令重复"
    if norm in forbidden_norm:
        return "与留出或人工编写用例重合"
    if (bad := _forbidden_name_found(cleaned)) is not None:
        return f"引入了固定工作区专有名称 {bad}"

    # 槽位保真：所有在原模板里起作用的字面标识与数值都必须完整保留
    for key in ("policy", "a", "b", "suite", "run_id"):
        if key in slots and str(slots[key]) not in cleaned:
            return f"丢失槽位 {key}={slots[key]}"
    if "section" in slots and family.name != "train_policy" and str(slots["section"]) not in cleaned:
        return f"丢失槽位 section={slots['section']}"
    if family.name == "dataset_info" and str(slots["name"]) not in cleaned:
        return f"丢失槽位 name={slots['name']}"
    if family.name == "train_policy":
        if str(slots["name"]) not in cleaned:
            return f"丢失槽位 name={slots['name']}"
        if slots["backend"] not in cleaned.lower() and slots["backend_zh"] not in cleaned:
            return f"丢失算法 {slots['backend_zh']}"
    if family.name == "list_runs":
        if slots["kind"] not in cleaned.lower() and slots["kind_zh"] not in cleaned:
            return f"丢失运行类型 {slots['kind_zh']}"
    for num_key in ("n", "steps", "batch"):
        if num_key in slots and (family.name != "check_overrides" or num_key != "batch"):
            if not _number_present(cleaned, float(slots[num_key])):
                return f"丢失数值 {num_key}={slots[num_key]}"
    if family.name == "check_overrides":
        if not _number_present(cleaned, float(slots["lr"])):
            return f"丢失数值 lr={slots['lr']}"
    return None


def _request_paraphrases(gateway: Gateway, model: str, seed_text: str, count: int, seed: int) -> list[str]:
    messages = [
        Message("system", PARAPHRASE_PROMPT),
        Message("user", f"请把下面这句话改写成 {count} 种不同说法，每行一条：\n{seed_text}"),
    ]
    done = gateway.complete(messages, (), model=model, temperature=0.0, max_tokens=256, seed=seed)
    lines = []
    for raw in done.text.splitlines():
        line = _LIST_PREFIX.sub("", raw).strip().strip("「」\"'")
        if line:
            lines.append(line)
    return lines[: count + 2]


def _sample_digest(item: dict[str, Any]) -> str:
    return sha256_text(
        canonical_json(
            {
                "family": item["family"],
                "group": item["group"],
                "source": item["source"],
                "user": item["user"],
                "tool_call": item["tool_call"],
            }
        )
    )


def _split_groups_by_family(
    entries: Sequence[dict[str, Any]], val_frac: float, rng: np.random.Generator
) -> dict[str, str]:
    """按族分层、按组切分到 train / val，保证每个可见族在验证集里都有代表且绝不拆组。"""
    by_family: dict[str, list[str]] = {}
    for entry in entries:
        by_family.setdefault(entry["family"], []).append(entry["group"])
    assignment: dict[str, str] = {}
    for _family, groups in sorted(by_family.items()):
        unique = sorted(set(groups))
        order = rng.permutation(len(unique))
        n_val = max(1, round(len(unique) * val_frac)) if len(unique) >= 2 and val_frac > 0 else 0
        for rank, idx in enumerate(order):
            assignment[unique[int(idx)]] = "val" if rank < n_val else "train"
    return assignment


def build_corpus(
    ws: Workspace,
    cfg: Config,
    gateway: Gateway | None = None,
    *,
    force: bool = False,
) -> Corpus:
    """按配置构建微调语料，保存 samples.jsonl、manifest.json 与 REPORT.md。"""
    tc = cfg.tune
    out = corpus_dir(ws, tc.corpus)
    if out.exists():
        if not force:
            raise ConflictError(f"语料 {tc.corpus} 已存在；要重建请加 --force")
        shutil.rmtree(out)

    eval_cases = toolcall_cases()
    forbidden_norm = {normalize_text(c.turns[0]) for c in eval_cases if c.bucket != "seen"}
    seen_families = [f for f in FAMILIES if f.seen]
    use_teacher = bool(tc.teacher and tc.paraphrases > 0 and gateway is not None)
    if tc.teacher and tc.paraphrases > 0 and gateway is None:
        raise ValueError("启用教师模型改写时需要传入 gateway")

    out.mkdir(parents=True)
    with start_run(ws, "tune", config=cfg.to_dict(), config_toml=cfg.to_toml(), seed=cfg.seed) as run:
        run.update_meta(stage="corpus", corpus=tc.corpus, teacher=tc.teacher if use_teacher else "")
        prev_calls = gateway.calls_path if gateway is not None else None
        if gateway is not None:
            gateway.calls_path = run.dir / "llm_calls.jsonl"

        samples: list[dict[str, Any]] = []
        seen_norm: set[str] = set()
        para_attempted = para_kept = 0
        reject_reasons: Counter[str] = Counter()
        try:
            for family in seen_families:
                for t_idx, template in enumerate(family.seen):
                    rng = make_rng(cfg.seed, f"tune:corpus:{tc.corpus}:{family.name}:t{t_idx}")
                    made_in_tpl = 0
                    for attempt in range(tc.per_template * 10):
                        if made_in_tpl >= tc.per_template:
                            break
                        slots = _sample_corpus_slots(family, rng)
                        seed_text = template.format(**slots)
                        norm = normalize_text(seed_text)
                        if norm in seen_norm or norm in forbidden_norm:
                            continue
                        raw_args = family.args(slots)
                        # 程序校验标准工具调用本身合法
                        try:
                            normalized_args(TOOLS[family.tool], raw_args)
                        except ToolError as exc:
                            raise IntegrityError(f"语料标准答案不合法：{family.name} {exc}") from exc
                        group = f"{family.name}/t{t_idx}/s{made_in_tpl}"
                        gold_dict = {"name": family.tool, "arguments": raw_args}
                        seen_norm.add(norm)
                        samples.append(
                            {
                                "id": f"{group}/0",
                                "family": family.name,
                                "group": group,
                                "source": "template",
                                "user": seed_text,
                                "tool_call": gold_dict,
                            }
                        )
                        made_in_tpl += 1
                        if use_teacher and gateway is not None:
                            candidates = _request_paraphrases(
                                gateway, tc.teacher, seed_text, tc.paraphrases, seed=cfg.seed + attempt
                            )
                            kept_here = 0
                            for cand in candidates:
                                if kept_here >= tc.paraphrases:
                                    break
                                para_attempted += 1
                                err = verify_paraphrase(
                                    cand, family, slots, seen_norm=seen_norm, forbidden_norm=forbidden_norm
                                )
                                if err is not None:
                                    reject_reasons[err] += 1
                                    continue
                                seen_norm.add(normalize_text(cand))
                                kept_here += 1
                                para_kept += 1
                                samples.append(
                                    {
                                        "id": f"{group}/p{kept_here}",
                                        "family": family.name,
                                        "group": group,
                                        "source": "paraphrase",
                                        "user": cand.strip(),
                                        "tool_call": gold_dict,
                                    }
                                )
        finally:
            if gateway is not None:
                gateway.calls_path = prev_calls

        assignment = _split_groups_by_family(
            samples, tc.val_frac, make_rng(cfg.seed, f"tune:corpus:{tc.corpus}:split")
        )
        digests: list[str] = []
        for item in samples:
            item["split"] = assignment[item["group"]]
            item["digest"] = _sample_digest(item)
            digests.append(item["digest"])
        splits = {
            split: [i for i, item in enumerate(samples) if item["split"] == split]
            for split in ("train", "val")
        }
        manifest = {
            "name": tc.corpus,
            "fingerprint": combine_digests(digests),
            "run_id": run.id,
            "teacher": tc.teacher if use_teacher else "",
            "n_samples": len(samples),
            "n_groups": len(assignment),
            "splits": splits,
            "by_family": dict(sorted(Counter(s["family"] for s in samples).items())),
            "by_source": dict(sorted(Counter(s["source"] for s in samples).items())),
            "paraphrase_stats": {
                "attempted": para_attempted,
                "kept": para_kept,
                "rejected": para_attempted - para_kept,
                "reasons": dict(reject_reasons.most_common()),
            },
        }
        corpus = Corpus(out, manifest, tuple(samples))
        problems = check_no_leakage(corpus, eval_cases)
        if problems:
            shutil.rmtree(out)
            raise IntegrityError("语料防泄漏校验未通过：\n  " + "\n  ".join(problems[:20]))

        (out / "samples.jsonl").write_text(
            "\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n", encoding="utf-8"
        )
        (out / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        (out / "REPORT.md").write_text(render_corpus_report(corpus), encoding="utf-8")
        run.update_meta(corpus_fp=corpus.fingerprint, n_samples=len(samples), n_groups=len(assignment))
        log.info(
            "微调语料构建完成",
            extra={
                "corpus": tc.corpus,
                "n_samples": len(samples),
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "fingerprint": corpus.fingerprint[:12],
            },
        )
    return corpus


def load_corpus(ws: Workspace, name: str) -> Corpus:
    root = corpus_dir(ws, name)
    manifest_path = root / "manifest.json"
    samples_path = root / "samples.jsonl"
    if not manifest_path.exists() or not samples_path.exists():
        raise NotFoundError(f"找不到名为 {name} 的微调语料，先运行 roboarena tune corpus")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = tuple(
        json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line
    )
    return Corpus(root, manifest, samples)


def check_no_leakage(corpus: Corpus, eval_cases: Sequence[Case] | None = None) -> list[str]:
    """核对全部防泄漏规则（docs/PLAN.md 1.1 节）。返回问题列表，空表示通过。"""
    cases = list(eval_cases) if eval_cases is not None else toolcall_cases()
    problems: list[str] = []

    train_groups = {s["group"] for s in corpus.entries("train")}
    val_groups = {s["group"] for s in corpus.entries("val")}
    if overlap := train_groups & val_groups:
        problems.append(f"train 与 val 共有 {len(overlap)} 个组被拆开：{sorted(overlap)[:5]}")

    heldout_norm = {normalize_text(c.turns[0]): c.id for c in cases if c.bucket != "seen"}
    whole_heldout_families = {f.name for f in FAMILIES if not f.seen}
    whole_heldout_tools = {
        f.tool for f in FAMILIES if not f.seen and not any(x.seen and x.tool == f.tool for x in FAMILIES)
    }

    for item in corpus.samples:
        norm = normalize_text(item["user"])
        if norm in heldout_norm:
            problems.append(f"{item['id']} 与评测用例 {heldout_norm[norm]} 文本重合")
        if item["family"] in whole_heldout_families:
            problems.append(f"{item['id']} 属于整族留出的族 {item['family']}")
        call = item["tool_call"]
        if call["name"] in whole_heldout_tools:
            problems.append(f"{item['id']} 使用了留出工具 {call['name']}")
        args = call["arguments"]
        for key in ("policy", "a", "b", "name"):
            if key in args and args[key] in fixture.POLICIES:
                problems.append(f"{item['id']} 参数 {key}={args[key]} 与固定工作区策略名重合")
        if args.get("suite") in fixture.SUITES:
            problems.append(f"{item['id']} 参数 suite={args['suite']} 与固定工作区评测集名重合")
        if call["name"] == "dataset_info" and args.get("name") in fixture.DATASETS:
            problems.append(f"{item['id']} 参数 name={args['name']} 与固定工作区数据集名重合")

    digests = [_sample_digest(s) for s in corpus.samples]
    if combine_digests(digests) != corpus.fingerprint:
        problems.append("语料指纹与样本内容不一致")
    return problems


def fewshot_examples(corpus: Corpus, k: int, *, seed: int = 0) -> list[tuple[str, ToolCall]]:
    """从语料的训练部分确定性抽取 k 条少样本示例（PLAN 1.1），轮询各族覆盖多参数工具。"""
    if k <= 0:
        return []
    train = corpus.entries("train")
    if not train:
        raise ValueError("语料的训练部分为空，无法抽取少样本示例")
    # 优先覆盖带多参数或易错的工具族
    priority = (
        "train_policy",
        "check_overrides",
        "compare",
        "run_eval",
        "list_runs",
        "dataset_info",
        "leaderboard",
        "get_run",
        "describe_config",
        "list_policies",
        "leaderboard_default",
    )
    by_family: dict[str, list[dict[str, Any]]] = {}
    for item in train:
        by_family.setdefault(item["family"], []).append(item)
    rng = make_rng(seed, f"tune:fewshot:{corpus.fingerprint[:12]}")
    pools: dict[str, list[dict[str, Any]]] = {}
    for fam, items in by_family.items():
        order = rng.permutation(len(items))
        pools[fam] = [items[int(i)] for i in order]
    ordered_fams = [f for f in priority if f in pools] + sorted(f for f in pools if f not in priority)
    chosen: list[tuple[str, ToolCall]] = []
    round_idx = 0
    while len(chosen) < k:
        added = False
        for fam in ordered_fams:
            if round_idx < len(pools[fam]):
                item = pools[fam][round_idx]
                call = ToolCall(
                    f"ex_{len(chosen)}", item["tool_call"]["name"], item["tool_call"]["arguments"]
                )
                chosen.append((item["user"], call))
                added = True
                if len(chosen) >= k:
                    break
        if not added:
            break
        round_idx += 1
    return chosen


def render_corpus_report(corpus: Corpus) -> str:
    m = corpus.manifest
    ps = m["paraphrase_stats"]
    lines = [
        f"# 微调语料报告：{m['name']}",
        "",
        f"- 指纹：`{m['fingerprint']}`",
        f"- 运行：`{m['run_id']}`",
        f"- 教师模型：`{m['teacher'] or '（无，纯模板）'}`",
        f"- 总样本数：{m['n_samples']}（共 {m['n_groups']} 组；训练 {len(m['splits']['train'])}、验证 {len(m['splits']['val'])}）",
        f"- 来源分布：{', '.join(f'{k}={v}' for k, v in m['by_source'].items())}",
        f"- 改写校验：尝试 {ps['attempted']}，保留 {ps['kept']}，拒绝 {ps['rejected']}",
        "",
        "## 按用例族分布",
        "",
        "| 用例族 | 样本数 |",
        "| --- | --- |",
    ]
    for fam, count in m["by_family"].items():
        lines.append(f"| {fam} | {count} |")
    if ps["reasons"]:
        lines += ["", "## 改写拒绝原因", "", "| 原因 | 条数 |", "| --- | --- |"]
        for reason, count in ps["reasons"].items():
            lines.append(f"| {reason} | {count} |")
    return "\n".join(lines) + "\n"
