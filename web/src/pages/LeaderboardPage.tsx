import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  fetchArtifacts,
  fetchJobs,
  fetchLeaderboard,
  fetchSuites,
  isAbortError,
  submitEvalJob,
  type ArtifactOut,
  type JobOut,
  type LeaderboardOut,
  type SuiteOut,
  type TaskOut,
} from "../api/client";
import { IntervalBarChart } from "../components/IntervalBarChart";
import { ReplayModal } from "../components/ReplayModal";
import { formatNum } from "../components/chartMath";

interface Props {
  tasks: TaskOut[];
  onAuthError: (msg: string) => void;
}

/** 排行榜页：展示 KPI 概览、渐变置信区间条形图、带奖牌与内联数据条的策略明细、并排回放与后台任务队列。 */
export function LeaderboardPage({ tasks, onAuthError }: Props) {
  const [task, setTask] = useState<string>(tasks[0]?.name ?? "pusht");
  const [suites, setSuites] = useState<SuiteOut[]>([]);
  const [suite, setSuite] = useState<string>("main");
  const [policies, setPolicies] = useState<ArtifactOut[]>([]);
  const [worldmodels, setWorldmodels] = useState<ArtifactOut[]>([]);
  const [sim, setSim] = useState<string>("real");
  const [board, setBoard] = useState<LeaderboardOut | null>(null);
  const [loadingBoard, setLoadingBoard] = useState<boolean>(false);
  const [jobs, setJobs] = useState<JobOut[]>([]);
  const [selectedPolicy, setSelectedPolicy] = useState<string>("");
  const [replayPolicy, setReplayPolicy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleErr = useCallback(
    (e: unknown) => {
      if (isAbortError(e)) return;
      if (e instanceof ApiError && e.authRequired) {
        onAuthError(e.message);
      }
      setError(e instanceof Error ? e.message : String(e));
    },
    [onAuthError]
  );

  useEffect(() => {
    if (tasks.length > 0 && !tasks.some((t) => t.name === task)) {
      setTask(tasks[0].name);
    }
  }, [tasks, task]);

  useEffect(() => {
    const ctrl = new AbortController();
    Promise.all([
      fetchSuites(task, ctrl.signal),
      fetchArtifacts(task, "policy", ctrl.signal),
      fetchArtifacts(task, "worldmodel", ctrl.signal),
    ])
      .then(([ss, ps, wms]) => {
        setSuites(ss);
        if (ss.length > 0 && !ss.some((s) => s.name === suite)) {
          setSuite(ss[0].name);
        }
        setPolicies(ps);
        setSelectedPolicy((prev) => (prev && ps.some((p) => p.name === prev) ? prev : (ps[0]?.name ?? "")));
        setWorldmodels(wms);
        if (sim !== "real" && !wms.some((w) => w.name === sim)) {
          setSim("real");
        }
      })
      .catch(handleErr);
    return () => ctrl.abort();
  }, [task, suite, sim, handleErr]);

  const reloadBoard = useCallback(
    (signal?: AbortSignal) => {
      if (!suite) return;
      setError(null);
      setLoadingBoard(true);
      fetchLeaderboard({ task, suite, sim }, signal)
        .then(setBoard)
        .catch(handleErr)
        .finally(() => {
          if (!signal?.aborted) {
            setLoadingBoard(false);
          }
        });
    },
    [task, suite, sim, handleErr]
  );

  const reloadJobs = useCallback(() => {
    fetchJobs(15)
      .then(setJobs)
      .catch(() => {
        // 忽略轮询偶发报错
      });
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    reloadBoard(ctrl.signal);
    reloadJobs();
    return () => ctrl.abort();
  }, [reloadBoard, reloadJobs]);

  useEffect(() => {
    const active = jobs.some((j) => j.status === "queued" || j.status === "running");
    if (!active) return;
    const timer = window.setInterval(() => {
      reloadJobs();
      reloadBoard();
    }, 1500);
    return () => window.clearInterval(timer);
  }, [jobs, reloadJobs, reloadBoard]);

  const handleSubmit = async () => {
    if (!selectedPolicy) return;
    setSubmitting(true);
    setError(null);
    try {
      await submitEvalJob({ kind: "eval", policy: selectedPolicy, sim, suite, task, force: false });
      reloadJobs();
    } catch (e) {
      handleErr(e);
    } finally {
      setSubmitting(false);
    }
  };

  const topRow = board?.rows[0] ?? null;
  const maxProg = board?.rows.reduce((acc, r) => Math.max(acc, r.mean_max_progress), 0) ?? 0;

  return (
    <div className="page-stack">
      <section className="card controls-card controls-row">
        <label>
          任务环境
          <select value={task} onChange={(e) => setTask(e.target.value)}>
            {tasks.map((t) => (
              <option key={t.name} value={t.name}>
                {t.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          评测集
          <select value={suite} onChange={(e) => setSuite(e.target.value)}>
            {suites.map((s) => (
              <option key={s.id} value={s.name}>
                {s.name}（{s.n_inits} 初始状态）
              </option>
            ))}
          </select>
        </label>
        <label>
          仿真器
          <select value={sim} onChange={(e) => setSim(e.target.value)}>
            <option value="real">real（真实仿真器）</option>
            {worldmodels.map((w) => (
              <option key={w.id} value={w.name}>
                {w.name}（{w.backend}）
              </option>
            ))}
          </select>
        </label>
        <button className="btn-secondary" onClick={() => reloadBoard()}>
          刷新数据
        </button>
      </section>

      {error && <div className="banner-error">{error}</div>}

      {board && board.rows.length > 0 && (
        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">榜首策略</div>
            <div className="kpi-value">{topRow?.policy ?? "—"}</div>
            <div className="kpi-sub">仿真器：{sim} ｜ 任务：{task}</div>
          </div>
          <div className="kpi-card kpi-emerald">
            <div className="kpi-label">最高成功率</div>
            <div className="kpi-value">{topRow ? `${(topRow.rate * 100).toFixed(1)}%` : "—"}</div>
            <div className="kpi-sub">
              {topRow ? `${topRow.successes}/${topRow.n} · CI [${formatNum(topRow.ci_low)}, ${formatNum(topRow.ci_high)}]` : "—"}
            </div>
          </div>
          <div className="kpi-card kpi-amber">
            <div className="kpi-label">最高平均最大进度</div>
            <div className="kpi-value">{formatNum(maxProg)}</div>
            <div className="kpi-sub">连续任务推进度（0–1）</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">已评测策略数</div>
            <div className="kpi-value">{board.rows.length}</div>
            <div className="kpi-sub">已登记世界模型：{worldmodels.length} 个</div>
          </div>
        </section>
      )}

      <section className="card">
        <IntervalBarChart rows={board?.rows ?? []} simLabel={sim} />
      </section>

      <section className="card">
        <div className="card-head-row">
          <h3>排行榜明细</h3>
          <span className="muted">点击任意策略「回合回放」实时对比真实与神经仿真</span>
        </div>
        {loadingBoard && !board ? (
          <p className="muted">正在加载排行榜数据…</p>
        ) : board && board.rows.length > 0 ? (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>名次</th>
                  <th>策略</th>
                  <th>成功 / 总回合</th>
                  <th>成功率</th>
                  <th>95% Wilson 区间</th>
                  <th>平均最大进度</th>
                  <th>操作</th>
                </tr>
              </thead>
              <tbody>
                {board.rows.map((r) => (
                  <tr key={r.policy}>
                    <td>
                      <span className={`rank-badge ${r.rank <= 3 ? `rank-${r.rank}` : ""}`}>{r.rank}</span>
                    </td>
                    <td>
                      <code>{r.policy}</code>
                    </td>
                    <td>
                      {r.successes} / {r.n}
                    </td>
                    <td>
                      <div className="metric-bar-cell">
                        <div className="mini-bar-track">
                          <div className="mini-bar-fill" style={{ width: `${Math.min(100, r.rate * 100)}%` }} />
                        </div>
                        <span>{formatNum(r.rate)}</span>
                      </div>
                    </td>
                    <td className="muted">
                      [{formatNum(r.ci_low)}, {formatNum(r.ci_high)}]
                    </td>
                    <td>
                      <div className="metric-bar-cell">
                        <div className="mini-bar-track">
                          <div
                            className="mini-bar-fill emerald"
                            style={{ width: `${Math.min(100, r.mean_max_progress * 100)}%` }}
                          />
                        </div>
                        <span>{formatNum(r.mean_max_progress)}</span>
                      </div>
                    </td>
                    <td>
                      <button className="btn-secondary btn-sm" onClick={() => setReplayPolicy(r.policy)}>
                        回合回放
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="muted">当前组合下还没有评测记录。</p>
        )}
      </section>

      <section className="card">
        <h3>提交后台评测任务</h3>
        <div className="controls-row">
          <label>
            策略
            <select value={selectedPolicy} onChange={(e) => setSelectedPolicy(e.target.value)}>
              {policies.map((p) => (
                <option key={p.id} value={p.name}>
                  {p.name}（{p.backend}）
                </option>
              ))}
            </select>
          </label>
          <button className="btn-primary" disabled={submitting || !selectedPolicy} onClick={handleSubmit}>
            {submitting ? "提交中..." : `在 ${sim} 上评测`}
          </button>
        </div>
        {jobs.length > 0 && (
          <div className="table-wrap" style={{ marginTop: 14 }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>任务 ID</th>
                  <th>策略</th>
                  <th>仿真器</th>
                  <th>状态</th>
                  <th>进度</th>
                  <th>错误</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((j) => (
                  <tr key={j.id}>
                    <td>#{j.id}</td>
                    <td>
                      <code>{String(j.payload.policy ?? "—")}</code>
                    </td>
                    <td>
                      <code>{String(j.payload.sim ?? "real")}</code>
                    </td>
                    <td>
                      <span className={`pill pill-${j.status}`}>{j.status}</span>
                    </td>
                    <td>{(j.progress * 100).toFixed(0)}%</td>
                    <td className="muted">{j.error ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {replayPolicy && (
        <ReplayModal
          task={task}
          suite={suite}
          policy={replayPolicy}
          worldmodels={worldmodels}
          initialWorldmodel={sim}
          onClose={() => setReplayPolicy(null)}
        />
      )}
    </div>
  );
}
