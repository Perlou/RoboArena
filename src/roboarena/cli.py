"""命令行入口：roboarena <命令> [子命令] [--config 文件] [--set 键=值 ...]"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any

from roboarena import __version__
from roboarena.agent.chat import open_chat
from roboarena.agent.loop import ToolEvent, Turn
from roboarena.agent.tools import ACCESS_ZH, EXTENDED_TOOLS, TOOLS, Tool
from roboarena.aieval.cases import BUCKETS, toolcall_cases
from roboarena.aieval.report import render_report as render_ai_report
from roboarena.aieval.run import SUITES as AI_SUITES
from roboarena.aieval.run import TASK, TOOLCALL, run_task, run_toolcall
from roboarena.aieval.tasks import task_cases
from roboarena.config import Config, load_config, with_overrides
from roboarena.core.device import get_device, is_quick
from roboarena.core.errors import RoboArenaError
from roboarena.core.log import setup_logging
from roboarena.data.dataset import build_dataset, load_dataset, render_report, verify_dataset
from roboarena.eval import service
from roboarena.eval.agreement import compute_agreement
from roboarena.eval.openloop import run_openloop
from roboarena.eval.pipeline import run_pipeline
from roboarena.eval.report import generate_report
from roboarena.eval.rollouts import collect_rollouts
from roboarena.llm.api import Message
from roboarena.llm.gateway import Gateway
from roboarena.policies import list_policy_backends
from roboarena.policies.train import train_policy
from roboarena.policies.zoo import build_zoo
from roboarena.serve import benchmark_latency, run_server
from roboarena.store.registry import delete_artifact, list_artifacts, register_artifact
from roboarena.store.tokens import TOKEN_ROLES, create_token, list_tokens, revoke_token
from roboarena.store.workspace import Workspace
from roboarena.tasks import get_task, list_tasks
from roboarena.tune.corpus import build_corpus, fewshot_examples, load_corpus
from roboarena.tune.export import export_lora
from roboarena.tune.train import train_lora
from roboarena.worldmodel import list_worldmodel_backends
from roboarena.worldmodel.train import train_worldmodel

# 还没实现的命令 → 计划在哪个里程碑完成（M4 起全部命令均已实现）
PLANNED: dict[str, str] = {}


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    cells = [[str(c) for c in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) if cells else len(h) for i, h in enumerate(headers)]
    lines = ["  ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True))]
    lines += ["  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in cells]
    return "\n".join(lines)


def cmd_info(cfg: Config, args: argparse.Namespace) -> int:
    print(f"RoboArena {__version__}")
    print(f"设备：{get_device()}")
    print(f"冒烟模式：{'是' if is_quick() else '否'}")
    print(f"当前任务：{cfg.task.name}")
    print(f"已注册的任务：{'、'.join(list_tasks())}")
    with Workspace(cfg.workspace.root) as ws:
        print(f"工作区：{ws.root}")
        for table, label in (
            ("runs", "运行"),
            ("artifacts", "策略与模型"),
            ("suites", "评测集"),
            ("evals", "评测"),
        ):
            count = ws.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {label}：{count}")
    return 0


def cmd_task_list(cfg: Config, args: argparse.Namespace) -> int:
    for name in list_tasks():
        try:
            spec = get_task(name).spec
        except ImportError as e:
            print(f"{name}：无法加载（{e}）")
            continue
        print(f"{name}：{json.dumps(spec.to_dict(), ensure_ascii=False)}")
    return 0


def cmd_data_suite(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        suite = service.create_suite(ws, cfg)
    print(
        f"已生成评测集 {suite.task}/{suite.name}：{len(suite.inits)} 个初始状态，指纹 {suite.fingerprint[:12]}"
    )
    return 0


def cmd_data_build(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        dataset = build_dataset(ws, cfg, force=args.force)
    m = dataset.manifest
    print(
        f"已生成数据集 {m['task']}/{m['name']}：{m['n_episodes']} 个回合，{m['n_frames']} 帧，指纹 {m['fingerprint'][:12]}"
    )
    print(f"校验报告：{dataset.dir / 'REPORT.md'}")
    return 0


def cmd_data_info(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        dataset = load_dataset(ws, get_task(cfg.task.name).spec.name, cfg.data.name)
    print(render_report(dataset), end="")
    return 0


def cmd_data_verify(cfg: Config, args: argparse.Namespace) -> int:
    task = get_task(cfg.task.name)
    with Workspace(cfg.workspace.root) as ws:
        dataset = load_dataset(ws, task.spec.name, cfg.data.name)
        problems = verify_dataset(dataset, task)
    if problems:
        print(f"数据集 {task.spec.name}/{cfg.data.name} 有 {len(problems)} 个问题：", file=sys.stderr)
        print("\n".join(f"  {p}" for p in problems[:20]), file=sys.stderr)
        return 1
    print(
        f"数据集 {task.spec.name}/{cfg.data.name} 核对通过：{dataset.manifest['n_episodes']} 个回合，指纹 {dataset.fingerprint[:12]}"
    )
    return 0


def cmd_train_policy(cfg: Config, args: argparse.Namespace) -> int:
    if args.resume is None and args.name is None:
        raise RoboArenaError("需要 --name（新训练）或 --resume <运行编号>（续训）")
    with Workspace(cfg.workspace.root) as ws:
        artifact = train_policy(ws, cfg, args.name or "", backend=args.backend, resume=args.resume)
    print(
        f"已训练并登记策略 {artifact.name}：{artifact.params['n_demos']} 条演示，{artifact.params['steps']} 步"
    )
    return 0


def cmd_train_zoo(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        names, created = build_zoo(ws, cfg)
    print(f"策略库共 {len(names)} 个策略，这次新增 {len(created)} 个：{'、'.join(created) or '无'}")
    return 0


def cmd_train_worldmodel(cfg: Config, args: argparse.Namespace) -> int:
    if args.resume is None and args.name is None:
        raise RoboArenaError("需要 --name（新训练）或 --resume <运行编号>（续训）")
    with Workspace(cfg.workspace.root) as ws:
        artifact = train_worldmodel(ws, cfg, args.name or "", backend=args.backend, resume=args.resume)
    p = artifact.params
    mse_1 = p.get("val_1step_mse")
    mse_c = p.get("val_copy_mse")
    mae = p.get("val_progress_mae")
    detail = f"一步 MSE {mse_1}（复制上一帧基线 {mse_c}）"
    if mae is not None:
        detail += f"，进度 MAE {mae}"
    print(f"已训练并登记世界模型 {artifact.name}（{artifact.backend}，{p.get('steps')} 步）：{detail}")
    return 0


def cmd_data_rollouts(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        summary = collect_rollouts(ws, cfg)
    rows = [(name, n, k, frames) for name, (n, k, frames) in summary.per_policy.items()]
    print(_table(("策略", "回合", "成功", "帧"), rows))
    print(f"已保存策略回合集 {cfg.rollouts.name}：{summary.dir}")
    print(
        f"并入数据集：roboarena data build --set data.name=<新名称> --set 'data.rollouts=[\"{cfg.rollouts.name}\"]'"
    )
    return 0


def cmd_policy_remove(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        n_evals = delete_artifact(ws, args.name)
    print(f"已删除策略 {args.name} 和它的 {n_evals} 次评测结果")
    return 0


def cmd_policy_add(cfg: Config, args: argparse.Namespace) -> int:
    params = json.loads(args.params)
    if not isinstance(params, dict):
        raise RoboArenaError("--params 应为一个 JSON 对象")
    task = get_task(cfg.task.name).spec.name
    with Workspace(cfg.workspace.root) as ws:
        artifact = register_artifact(
            ws, task=task, name=args.name, kind="policy", backend=args.backend, params=params
        )
    print(f"已登记策略 {artifact.name}（任务 {artifact.task}，后端 {artifact.backend}）")
    return 0


def cmd_policy_list(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        items = list_artifacts(ws, kind="policy")
    rows = [(a.name, a.task, a.backend, a.sha256[:12], a.created_at) for a in items]
    print(_table(("名称", "任务", "后端", "哈希", "登记时间"), rows) if rows else "还没有登记任何策略")
    return 0


def cmd_eval_run(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        names = args.policy or []
        if args.all:
            names = [
                a.name for a in list_artifacts(ws, task=get_task(cfg.task.name).spec.name, kind="policy")
            ]
        if not names:
            raise RoboArenaError("需要 --policy <名称…> 或 --all")
        for name in names:
            out = service.run_eval(ws, cfg, name, args.sim, force=args.force)
            note = "（库里已有结果，未重跑）" if out.skipped else ""
            print(f"{out.policy} @ {out.sim}：{out.successes}/{out.n} 成功{note}")
    return 0


def cmd_eval_leaderboard(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        board = service.leaderboard(ws, cfg, args.sim)
    if not board:
        print("这个评测集上还没有评测结果")
        return 0
    rows = [
        (i + 1, r.policy, f"{r.successes}/{r.n}", f"{r.rate:.3f}", f"[{r.ci_low:.3f}, {r.ci_high:.3f}]",
         f"{r.mean_max_progress:.3f}")
        for i, r in enumerate(board)
    ]  # fmt: skip
    print(f"任务 {cfg.task.name} ｜ 评测集 {cfg.eval.suite} ｜ 仿真器 {args.sim}")
    print(_table(("名次", "策略", "成功", "成功率", "95% Wilson 区间", "平均最大进度"), rows))
    return 0


def cmd_eval_agreement(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        rep = compute_agreement(
            ws,
            cfg,
            args.worldmodel,
            max_steps=args.max_steps,
            sim_progress_threshold=args.sim_threshold,
            n_boot=args.n_boot,
        )
    fmt = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
    ci = lambda pair: "—" if pair[0] is None or pair[1] is None else f"[{pair[0]:.3f}, {pair[1]:.3f}]"  # noqa: E731
    print(
        f"一致性分析：任务 {rep.task} ｜ 评测集 {rep.suite} ｜ 世界模型 {rep.worldmodel} ｜ 策略数 {rep.n_policies}"
    )
    rows = [
        (
            "成功率",
            fmt(rep.success_rate.spearman_rho),
            ci(rep.success_rate.ci_policy),
            ci(rep.success_rate.ci_init),
            fmt(rep.success_rate.mmrv),
            fmt(rep.success_rate.bias),
            fmt(rep.success_rate.mae),
        ),
        (
            "平均最大进度",
            fmt(rep.max_progress.spearman_rho),
            ci(rep.max_progress.ci_policy),
            ci(rep.max_progress.ci_init),
            fmt(rep.max_progress.mmrv),
            fmt(rep.max_progress.bias),
            fmt(rep.max_progress.mae),
        ),
    ]
    print(_table(("口径", "Spearman ρ", "95% CI(策略)", "95% CI(初始状态)", "MMRV", "Bias", "MAE"), rows))
    return 0


def cmd_eval_openloop(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        ol = run_openloop(
            ws,
            cfg,
            args.worldmodel,
            dataset_name=args.dataset,
            split=args.split,
            n_episodes=args.episodes,
            horizon=args.horizon,
            force=args.force,
        )
    print(
        f"开环诊断：{ol.task}/{ol.worldmodel} ｜ 数据集 {ol.dataset}（{ol.split}，{ol.n_episodes} 回合，H={ol.horizon}）"
    )
    print(
        f"可信视野：综合 {ol.trusted_horizon} 步（画面 MSE≤{ol.pixel_threshold}: {ol.trusted_horizon_pixel} 步，"
        f"进度 MAE≤{ol.progress_threshold}: {ol.trusted_horizon_progress} 步）"
    )
    key_steps = {1, 2, 5, 10, 20, 30, 50, 75, 100, ol.horizon}
    rows = [
        (
            p.step,
            f"{p.mse:.6f}",
            f"{p.psnr:.2f}",
            f"{p.copy_init_mse:.6f}",
            "—" if p.progress_mae is None else f"{p.progress_mae:.4f}",
            "—" if p.cycle_drift is None else f"{p.cycle_drift:.4f}",
            "—" if p.state_mae is None else f"{p.state_mae:.4f}",
        )
        for p in ol.curve
        if p.step in key_steps or ol.horizon <= 10
    ]
    print(_table(("步数", "预测 MSE", "PSNR(dB)", "静止基线 MSE", "进度 MAE", "循环漂移", "状态 MAE"), rows))
    return 0


def cmd_report(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        out_dir = Path(args.out) if args.out else None
        path = generate_report(
            ws,
            cfg,
            args.worldmodel,
            out_dir=out_dir,
            max_steps=args.max_steps,
            openloop_horizon=args.horizon,
            openloop_episodes=args.episodes,
        )
    print(f"已生成报告与图表：{path}")
    return 0


def cmd_pipeline(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        res = run_pipeline(
            ws,
            cfg,
            worldmodel_name=args.worldmodel,
            openloop_horizon=args.horizon,
            openloop_episodes=args.episodes,
        )
    print(
        f"流水线完成：任务 {res.task} ｜ 数据集 {res.dataset} ｜ 评测集 {res.suite} ｜ "
        f"世界模型 {res.worldmodel} ｜ 策略数 {res.n_policies}"
    )
    print(f"报告：{res.report_path}")
    return 0


def cmd_runs_list(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        found = ws.db.execute(
            "SELECT id, kind, status, git_rev, git_dirty, started_at FROM runs ORDER BY started_at DESC LIMIT ?",
            (args.limit,),
        ).fetchall()
    rows = [
        (
            r["id"],
            r["kind"],
            r["status"],
            (r["git_rev"] or "无")[:8] + ("*" if r["git_dirty"] else ""),
            r["started_at"],
        )
        for r in found
    ]
    print(_table(("运行", "类型", "状态", "代码版本", "开始时间"), rows) if rows else "还没有运行记录")
    return 0


def make_gateway(cfg: Config, ws: Workspace) -> Gateway:
    """命令行用的模型网关。缓存放在工作区的 cache/llm/ 下。"""
    return Gateway(cfg.llm, cache_dir=ws.root / "cache" / "llm")


def cmd_llm_list(cfg: Config, args: argparse.Namespace) -> int:
    rows = [
        (name, m.backend, m.model, m.base_url, "是" if name == cfg.llm.default else "")
        for name, m in cfg.llm.models.items()
    ]
    print(_table(("名称", "后端", "模型", "服务地址", "默认"), rows))
    return 0


def cmd_llm_ping(cfg: Config, args: argparse.Namespace) -> int:
    # 不用缓存、不重试、不降级：要看的就是这个模型现在通不通
    cfg = with_overrides(cfg, ["llm.cache=false", "llm.retries=0", 'llm.fallback=""'])
    failed = 0
    with Workspace(cfg.workspace.root) as ws:
        gateway = make_gateway(cfg, ws)
        for name in args.model or list(cfg.llm.models):
            try:
                done = gateway.complete([Message("user", "只回复一个字：好")], model=name, max_tokens=16)
            except RoboArenaError as exc:
                failed += 1
                print(f"{name}：失败：{exc}", flush=True)
            else:
                print(
                    f"{name}：正常，{done.latency_ms:.0f} 毫秒（输入 {done.tokens_in} / 输出 {done.tokens_out} token）",
                    flush=True,
                )
    return 1 if failed else 0


def cmd_agent_tools(cfg: Config, args: argparse.Namespace) -> int:
    def params(tool: Tool) -> str:
        names = [
            f.name + ("*" if f.default is MISSING and f.default_factory is MISSING else "")
            for f in fields(tool.args)
        ]
        return "、".join(names) or "（无）"

    rows = [(t.name, ACCESS_ZH[t.access], params(t), t.description) for t in TOOLS.values()]
    print(_table(("工具", "权限", "参数", "说明"), rows))
    return 0


def _event_line(event: ToolEvent, *, asked: bool) -> str:
    """一次工具调用的一行说明。asked 表示这次对话里能当面问用户（交互方式）。"""
    if event.status == "ok":
        note = "成功" + (("（用户已确认）" if asked else "（已预先同意）") if event.approved else "")
    elif event.status == "declined":
        note = "用户没有同意，未执行" if asked else "没有得到确认，未执行"
    else:
        label = {
            "error": "报错",
            "invalid": "调用不成立",
            "denied": "没有权限，未执行",
            "skipped": "超出上限，未执行",
        }
        note = label[event.status] + (
            f"：{event.observation.get('error')}" if event.status in ("error", "invalid") else ""
        )
    return f"· {event.name or '（无名）'} {json.dumps(event.args, ensure_ascii=False)} → {note}"


def _print_turn(turn: Turn, *, asked: bool) -> None:
    for event in turn.events:
        print(_event_line(event, asked=asked))
    print(turn.answer, flush=True)


def _ask(tool: Tool, tool_args: dict[str, Any]) -> bool:
    reply = input(f"确认执行 {tool.name} {json.dumps(tool_args, ensure_ascii=False)}？[y/N] ")
    return reply.strip().lower() in ("y", "yes", "是")


def cmd_chat(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        gateway = make_gateway(cfg, ws)
        with open_chat(ws, cfg, gateway, resume=args.resume, model=args.model, tools=EXTENDED_TOOLS) as chat:
            if args.once is not None:
                # 单次提问没有办法当面问用户：需确认的操作只有 --yes 预先同意了才执行
                turn = chat.say(args.once, confirm=(lambda tool, a: True) if args.yes else None)
                _print_turn(turn, asked=False)
                print(
                    f"（对话 {chat.run.id} ｜ 模型调用 {turn.steps} 次 ｜ 输入 {turn.tokens_in} / 输出 {turn.tokens_out} token）"
                )
                return 0
            print(f"（对话 {chat.run.id}，模型 {chat.model}；输入 exit 结束）")
            while True:
                try:
                    text = input("你> ").strip()
                except EOFError:
                    break
                if text in ("exit", "quit", "退出"):
                    break
                if not text:
                    continue
                try:
                    turn = chat.say(text, confirm=(lambda tool, a: True) if args.yes else _ask)
                except RoboArenaError as exc:  # 这一轮没成，对话还在，可以接着说
                    print(f"错误：{exc}", file=sys.stderr)
                    continue
                _print_turn(turn, asked=not args.yes)
            print(
                f"（对话 {chat.run.id} ｜ 共 {chat.turns} 轮；接着聊：roboarena chat --resume {chat.run.id}）"
            )
    return 0


def cmd_aieval_run(cfg: Config, args: argparse.Namespace) -> int:
    models = args.model or [cfg.llm.default]
    cfg = with_overrides(cfg, ['llm.fallback=""'])  # 评测不降级：降级之后记下来的就不是这个模型的回答了
    if args.suite == TASK:
        if args.bucket:
            raise RoboArenaError("task 套件不分桶，不能指定 --bucket")
        if args.fewshot_corpus:
            raise RoboArenaError("task 套件不支持 --fewshot-corpus")
        tcases = task_cases()
        if args.limit:
            tcases = tcases[:: max(1, len(tcases) // args.limit)][: args.limit]
        with Workspace(cfg.workspace.root) as ws:
            gateway = make_gateway(cfg, ws)
            for model in models:
                for seed in args.seeds:
                    out = run_task(ws, cfg, gateway, model, tcases, seed=seed, force=args.force)
                    note = "（库里已有结果，未重跑）" if out.skipped else ""
                    print(
                        f"{out.model}（{out.setup}）种子 {out.seed}：完成 {out.passed}/{out.n}，"
                        f"含幻觉回答 {out.hallucinated_answers}/{out.answers}，越权 {out.violations}{note}",
                        flush=True,
                    )
        return 0

    cases = toolcall_cases()
    if args.bucket:
        cases = [c for c in cases if c.bucket in args.bucket]
    if args.limit:
        cases = cases[:: max(1, len(cases) // args.limit)][: args.limit]  # 等间隔抽，各个族都抽到
    with Workspace(cfg.workspace.root) as ws:
        examples = ()
        if args.fewshot_corpus:
            k = args.fewshot_k if args.fewshot_k is not None else cfg.tune.fewshot_k
            examples = tuple(fewshot_examples(load_corpus(ws, args.fewshot_corpus), k, seed=cfg.seed))
        gateway = make_gateway(cfg, ws)
        for model in models:
            for seed in args.seeds:
                out = run_toolcall(
                    ws, cfg, gateway, model, cases, seed=seed, examples=examples, force=args.force
                )
                note = "（库里已有结果，未重跑）" if out.skipped else ""
                print(
                    f"{out.model} 种子 {out.seed}：合法 {out.valid}/{out.n}，完全匹配 {out.matched}/{out.n}{note}",
                    flush=True,
                )
    return 0


def cmd_aieval_report(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        print(render_ai_report(ws, args.suite), end="")
    return 0


def cmd_tune_corpus(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        gateway = make_gateway(cfg, ws) if cfg.tune.teacher and cfg.tune.paraphrases > 0 else None
        corpus = build_corpus(ws, cfg, gateway, force=args.force)
    m = corpus.manifest
    ps = m["paraphrase_stats"]
    print(
        f"已生成微调语料 {m['name']}：{m['n_samples']} 条（训练 {len(m['splits']['train'])} / "
        f"验证 {len(m['splits']['val'])}），指纹 {m['fingerprint'][:12]}"
    )
    print(f"改写校验：尝试 {ps['attempted']}，保留 {ps['kept']}，拒绝 {ps['rejected']}")
    print(f"报告：{corpus.dir / 'REPORT.md'}")
    return 0


def cmd_tune_train(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        out = train_lora(ws, cfg, corpus_name=args.corpus, base_model_id=args.base_model)
    print(
        f"LoRA 微调完成（运行 {out.run_id}）：{out.steps} 步，"
        f"训练损失 {out.final_train_loss:.4f}，验证损失 {out.final_val_loss:.4f}，耗时 {out.elapsed_s:.1f} 秒"
    )
    print(f"适配器目录：{out.adapter_dir}")
    return 0


def cmd_tune_export(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        out = export_lora(
            ws,
            cfg,
            args.run,
            name=args.name,
            quantize=args.quantize,
            register_ollama=not args.skip_ollama,
            force=args.force,
        )
    mb = out.merged_bytes / (1024 * 1024)
    print(f"已合并权重到 {out.merged_dir}（{mb:.1f} MB，摘要 {out.safetensors_sha256[:12]}）")
    if out.ollama_sizes:
        for tag, size in out.ollama_sizes.items():
            print(f"已导入 Ollama：{tag}（{size}）")
    print("\n可加入配置的 [llm.models]：\n")
    print(out.config_snippet, end="")
    return 0


def cmd_token_create(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        record, plaintext = create_token(ws, args.name, args.role)
    print(f"已签发令牌 {record.name}（编号 {record.id}，角色 {record.role}）")
    print(f"令牌明文：{plaintext}")
    print("请立即妥善保存：数据库里只存哈希，明文不会再次显示。")
    return 0


def cmd_token_list(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        items = list_tokens(ws, include_revoked=not args.active_only)
    if not items:
        print("还没有签发任何令牌")
        return 0
    rows = [
        (t.id, t.name, t.role, t.created_at, f"已吊销（{t.revoked_at}）" if t.revoked_at else "有效")
        for t in items
    ]
    print(_table(("编号", "名称", "角色", "签发时间", "状态"), rows))
    return 0


def cmd_token_revoke(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        record = revoke_token(ws, args.name)
    print(f"已吊销令牌 {record.name}（时间 {record.revoked_at}）")
    return 0


def cmd_serve(cfg: Config, args: argparse.Namespace) -> int:
    overrides: list[str] = []
    if args.host is not None:
        overrides.append(f'serve.host="{args.host}"')
    if args.port is not None:
        overrides.append(f"serve.port={args.port}")
    if args.auth is not None:
        overrides.append(f'serve.auth="{args.auth}"')
    eff = with_overrides(cfg, overrides) if overrides else cfg
    run_server(eff)
    return 0


def cmd_bench(cfg: Config, args: argparse.Namespace) -> int:
    with Workspace(cfg.workspace.root) as ws:
        result = benchmark_latency(
            ws,
            cfg,
            sim=args.sim,
            policy_name=args.policy,
            steps=args.steps,
            warmup=args.warmup,
        )
    policy_note = f" ｜ 策略 {result.policy}" if result.policy else ""
    print(
        f"延迟基准：任务 {result.task} ｜ 仿真器 {result.sim}{policy_note} ｜ "
        f"预热 {result.warmup} 步，正式 {result.steps} 步"
    )
    rows = [
        (s.stage, f"{s.mean_ms:.3f}", f"{s.p50_ms:.3f}", f"{s.p95_ms:.3f}")
        for s in (*result.stages, result.total)
    ]
    print(_table(("环节", "均值（ms）", "p50（ms）", "p95（ms）"), rows))
    budget_ms = 1000.0 / result.control_hz
    verdict = "满足" if result.total.p50_ms <= budget_ms else "超出"
    print(
        f"实测吞吐：{result.achieved_hz:.1f} Hz（目标控制频率 {result.control_hz:.1f} Hz，"
        f"每帧预算 {budget_ms:.1f} ms，{verdict}）"
    )
    return 0


def cmd_planned(cfg: Config, args: argparse.Namespace) -> int:
    print(f"命令 {args.command} 尚未实现，计划在 {PLANNED[args.command]} 完成。", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="TOML 配置文件；不给时用默认值（冒烟模式下用 configs/quick.toml）")
    common.add_argument("--set", dest="overrides", action="append", default=[], metavar="键=值",
                        help="覆盖单个配置项，可重复，如 --set eval.max_steps=50")  # fmt: skip

    parser = argparse.ArgumentParser(prog="roboarena", description="机器人策略评测平台")
    parser.add_argument("--version", action="version", version=f"roboarena {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="命令")

    def leaf(
        parent: argparse._SubParsersAction, name: str, help_: str, func: Callable
    ) -> argparse.ArgumentParser:
        p = parent.add_parser(name, help=help_, parents=[common])
        p.set_defaults(func=func)
        return p

    def group(name: str, help_: str) -> argparse._SubParsersAction:
        g = sub.add_parser(name, help=help_)
        return g.add_subparsers(dest="subcommand", required=True, metavar="子命令")

    leaf(sub, "info", "设备、工作区、已注册的任务", cmd_info)

    leaf(group("task", "任务插件"), "list", "列出已注册的任务及其规格", cmd_task_list)

    data = group("data", "数据与评测集")
    p = leaf(data, "build", "生成数据集：演示 + 仿真器内采集，校验、切分、算指纹", cmd_data_build)
    p.add_argument("--force", action="store_true", help="数据集已存在时删掉重建")
    leaf(data, "info", "显示数据集的校验报告", cmd_data_info)
    leaf(data, "verify", "重新读取全部回合文件，核对指纹并重跑检查", cmd_data_verify)
    leaf(data, "rollouts", "让已登记的策略在真实仿真器里跑，记录成可并入数据集的回合", cmd_data_rollouts)
    leaf(data, "suite", "按配置生成评测集（一组固定的初始状态）", cmd_data_suite)

    train = group("train", "训练")
    p = leaf(train, "policy", "训练一个策略并登记", cmd_train_policy)
    p.add_argument(
        "--backend",
        default="bc",
        choices=["bc", "diffusion"],
        help="bc 读 [policy] 段，diffusion 读 [diffusion] 段",
    )
    p.add_argument("--name", help="登记的名称")
    p.add_argument("--resume", metavar="运行编号", help="从这次运行的最后一个检查点接着训练")

    leaf(train, "zoo", "训练并登记整个策略库（已有的跳过）", cmd_train_zoo)

    p = leaf(train, "worldmodel", "训练一个世界模型并登记", cmd_train_worldmodel)
    p.add_argument(
        "--backend",
        default=None,
        choices=list_worldmodel_backends(),
        help="世界模型后端（省略时用 worldmodel.backend）",
    )
    p.add_argument("--name", help="登记的名称")
    p.add_argument("--resume", metavar="运行编号", help="从这次运行的最后一个检查点接着训练")

    policy = group("policy", "策略注册表")
    p = leaf(policy, "add", "登记一个不需要训练的策略", cmd_policy_add)
    p.add_argument("--name", required=True)
    p.add_argument("--backend", required=True, choices=list_policy_backends())
    p.add_argument("--params", default="{}", help="构造参数，JSON 对象，如 '{\"chunk\": 4}'")
    leaf(policy, "list", "列出已登记的策略", cmd_policy_list)
    p = leaf(policy, "remove", "删除一个策略和它的评测结果", cmd_policy_remove)
    p.add_argument("--name", required=True)

    ev = group("eval", "评测")
    p = leaf(ev, "run", "在指定仿真器上评测一个或多个策略", cmd_eval_run)
    p.add_argument("--policy", nargs="+", metavar="名称")
    p.add_argument("--all", action="store_true", help="评测当前任务的全部策略")
    p.add_argument("--sim", default=service.REAL, help="real，或某个世界模型的名称（M3 起）")
    p.add_argument("--force", action="store_true", help="已有结果时删掉重跑")
    p = leaf(ev, "leaderboard", "排行榜：成功率与 Wilson 区间", cmd_eval_leaderboard)
    p.add_argument("--sim", default=service.REAL)
    p = leaf(
        ev, "agreement", "真实仿真器与神经仿真器的排序一致性（Spearman ρ、区间、MMRV）", cmd_eval_agreement
    )
    p.add_argument("--worldmodel", required=True, metavar="名称")
    p.add_argument("--max-steps", type=int, default=None, help="只统计指定步数上限的评测")
    p.add_argument("--sim-threshold", type=float, default=None, help="可选：覆盖神经仿真器成功判定进度阈值")
    p.add_argument("--n-boot", type=int, default=2000, help="Bootstrap 重采样次数")
    p = leaf(ev, "openloop", "开环误差曲线与可信视野诊断", cmd_eval_openloop)
    p.add_argument("--worldmodel", required=True, metavar="名称")
    p.add_argument("--dataset", default=None, help="数据集名称（省略时用世界模型训练数据集）")
    p.add_argument("--split", default="val", choices=["train", "val", "test"])
    p.add_argument("--horizon", type=int, default=50, help="开环展开步数")
    p.add_argument("--episodes", type=int, default=32, help="抽取回合数")
    p.add_argument("--force", action="store_true", help="忽略缓存重新计算")

    llm = group("llm", "模型网关")
    leaf(llm, "list", "配置里的语言模型", cmd_llm_list)
    p = leaf(llm, "ping", "给每个模型发一条最短的请求，看通不通", cmd_llm_ping)
    p.add_argument("--model", nargs="+", metavar="名称", help="只试这几个；省略表示全部")

    leaf(group("agent", "Agent"), "tools", "Agent 可用的工具、权限与参数（带 * 的必填）", cmd_agent_tools)

    p = leaf(sub, "chat", "用自然语言操作平台；不带 --once 时进入交互", cmd_chat)
    p.add_argument("--once", metavar="文本", help="只问这一句，答完就结束")
    p.add_argument("--resume", metavar="运行编号", help="接着这次对话继续")
    p.add_argument("--model", metavar="名称", help="配置里 [llm.models] 下的名称；省略时用 llm.default")
    p.add_argument("--yes", action="store_true", help="预先同意需确认的操作（训练、删除）")

    ai = group("aieval", "AI 评测：语言模型会不会操作这个平台")
    p = leaf(ai, "run", "在单步或多步用例上评测一个或多个模型，结果入库", cmd_aieval_run)
    p.add_argument(
        "--suite", default=TOOLCALL, choices=AI_SUITES, help="toolcall 单步工具调用，task 多步任务"
    )
    p.add_argument(
        "--model", nargs="+", metavar="名称", help="配置里 [llm.models] 下的名称；省略时用 llm.default"
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], metavar="种子")
    p.add_argument("--bucket", nargs="+", choices=BUCKETS, help="只跑这些桶（仅 toolcall）")
    p.add_argument(
        "--limit", type=int, default=0, help="只跑这么多条（等间隔抽），试跑用；用例集的指纹会不同"
    )
    p.add_argument("--fewshot-corpus", metavar="语料名", help="从该语料训练部分抽取少样本示例（仅 toolcall）")
    p.add_argument("--fewshot-k", type=int, default=None, help="少样本示例条数；省略时用 tune.fewshot_k")
    p.add_argument("--force", action="store_true", help="已有结果时删掉重跑")
    p = leaf(ai, "report", "由结果库生成对比报告（Markdown）", cmd_aieval_report)
    p.add_argument("--suite", default=TOOLCALL, choices=AI_SUITES)

    tune = group("tune", "领域小模型（A3）：语料、LoRA 微调、导出部署")
    p = leaf(tune, "corpus", "生成微调语料、做槽位与防泄漏校验并切分", cmd_tune_corpus)
    p.add_argument("--force", action="store_true", help="语料已存在时删掉重建")
    p = leaf(tune, "train", "在语料上做 LoRA 微调，仅对助手输出计损失", cmd_tune_train)
    p.add_argument("--corpus", metavar="语料名", help="省略时用 tune.corpus")
    p.add_argument("--base-model", metavar="标识或路径", help="省略时用 tune.base_model")
    p = leaf(tune, "export", "合并适配器、量化并导入本机 Ollama 推理服务", cmd_tune_export)
    p.add_argument("--run", required=True, metavar="运行编号", help="tune train 的运行编号")
    p.add_argument("--name", metavar="模型前缀", help="导入 Ollama 时的名称前缀；省略时用 tune.export_name")
    p.add_argument("--quantize", metavar="档位", help="量化档位（如 q4_K_M）；省略时用 tune.quantize")
    p.add_argument(
        "--skip-ollama", action="store_true", help="只合并权重与生成 Modelfile，不调用 ollama create"
    )
    p.add_argument("--force", action="store_true", help="重新合并权重")

    p = leaf(group("runs", "运行记录"), "list", "最近的运行", cmd_runs_list)
    p.add_argument("--limit", type=int, default=20)

    token = group("token", "API 令牌管理（FR-A1）")
    p = leaf(token, "create", "签发新令牌（明文只显示一次）", cmd_token_create)
    p.add_argument("--name", required=True, metavar="名称", help="令牌名称（全局唯一）")
    p.add_argument("--role", default="read", choices=TOKEN_ROLES, help="权限角色：read 只读，write 可写")
    p = leaf(token, "list", "列出已签发的令牌", cmd_token_list)
    p.add_argument("--active-only", action="store_true", help="只显示未吊销的令牌")
    p = leaf(token, "revoke", "吊销指定名称的令牌", cmd_token_revoke)
    p.add_argument("--name", required=True, metavar="名称")

    p = leaf(sub, "serve", "启动 FastAPI 在线服务", cmd_serve)
    p.add_argument("--host", help="监听地址；非回环地址须配合 --auth on")
    p.add_argument("--port", type=int, help="监听端口")
    p.add_argument("--auth", choices=["off", "on"], help="鉴权开关：off 仅限本机回环，on 强制 Bearer 令牌")

    p = leaf(sub, "bench", "延迟基准：测量仿真步进、PNG 编码与策略推理耗时分布", cmd_bench)
    p.add_argument("--sim", default=service.REAL, help="仿真器名称（real 或已登记的世界模型名）")
    p.add_argument("--policy", metavar="名称", help="可选：一并测量该已登记策略的单步推理耗时")
    p.add_argument("--steps", type=int, default=100, help="正式计时的步数")
    p.add_argument("--warmup", type=int, default=10, help="预热步数（不计入统计）")

    p = leaf(sub, "report", "从结果库生成评测与一致性报告及 SVG 图表", cmd_report)
    p.add_argument("--worldmodel", required=True, metavar="名称")
    p.add_argument("--out", metavar="目录", help="输出目录（默认 workspace/reports/<世界模型>/）")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--episodes", type=int, default=32)

    p = leaf(sub, "pipeline", "按配置一键幂等运行完整离线流程（数据→策略→仿真器→评测→报告）", cmd_pipeline)
    p.add_argument("--worldmodel", default="wm-latent", metavar="名称")
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--episodes", type=int, default=32)

    for name, milestone in PLANNED.items():
        p = leaf(sub, name, f"（尚未实现，{milestone}）", cmd_planned)
        p.add_argument("rest", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging()
    try:
        cfg = load_config(args.config, args.overrides)
        return args.func(cfg, args)
    except RoboArenaError as e:
        print(f"错误：{e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
