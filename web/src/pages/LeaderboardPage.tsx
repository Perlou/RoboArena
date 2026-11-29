import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  fetchArtifacts,
  fetchJobs,
  fetchLeaderboard,
  fetchSuites,
  submitEvalJob,
  type ArtifactOut,
  type JobOut,
  type LeaderboardOut,
  type SuiteOut,
  type TaskOut,
} from "../api/client";
import { IntervalBarChart } from "../components/IntervalBarChart";
import { formatNum } from "../components/chartMath";

interface Props {
  tasks: TaskOut[];
  onAuthError: (msg: string) => void;
}

/** 排行榜页（FR-U1、FR-U6）：查看真实/神经仿真器排行榜并提交后台评测任务。 */
export function LeaderboardPage({ tasks, onAuthError }: Props) {
  const [task, setTask] = useState<string>(tasks[0]?.name ?? "pusht");
  const [suites, setSuites] = useState<SuiteOut[]>([]);
  const [suite, setSuite] = useState<string>("main");
  const [policies, setPolicies] = useState<ArtifactOut[]>([]);
  const [worldmodels, setWorldmodels] = useState<ArtifactOut[]>([]);
  const [sim, setSim] = useState<string>("real");
  const [board, setBoard] = useState<LeaderboardOut | null>(null);
  const [jobs, setJobs] = useState<JobOut[]>([]);
  const [selectedPolicy, setSelectedPolicy] = useState<string>("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleErr = useCallback(
    (e: unknown) => {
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
    let alive = true;
    Promise.all([fetchSuites(task), fetchArtifacts(task, "policy"), fetchArtifacts(task, "worldmodel")])
      .then(([ss, ps, wms]) => {
        if (!alive) return;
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
    return () => {
      alive = false;
    };
  }, [task, suite, sim, handleErr]);

  const reloadBoard = useCallback(() => {
    if (!suite) return;
    setError(null);
    fetchLeaderboard({ task, suite, sim })
      .then(setBoard)
      .catch(handleErr);
  }, [task, suite, sim, handleErr]);

  const reloadJobs = useCallback(() => {
    fetchJobs(15)
      .then(setJobs)
      .catch(() => {
        // 忽略轮询偶发报错
      });
  }, []);

  useEffect(() => {
    reloadBoard();
    reloadJobs();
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

  return (
    <div className="page-stack">
      <section className="card controls-row">
        <label>
          任务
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
        <button className="btn-secondary" onClick={reloadBoard}>
          刷新
        </button>
      </section>

      {error && <div className="banner-error">{error}</div>}

      <section className="card">
        <IntervalBarChart rows={board?.rows ?? []} simLabel={sim} />
      </section>

      <section className="card">
        <h3>排行榜明细</h3>
        {board && board.rows.length > 0 ? (
          <table className="data-table">
            <thead>
              <tr>
                <th>名次</th>
                <th>策略</th>
                <th>成功 / 总回合</th>
                <th>成功率</th>
                <th>95% Wilson 区间</th>
                <th>平均最大进度</th>
              </tr>
            </thead>
            <tbody>
              {board.rows.map((r) => (
                <tr key={r.policy}>
                  <td>{r.rank}</td>
                  <td>
                    <code>{r.policy}</code>
                  </td>
                  <td>
                    {r.successes} / {r.n}
                  </td>
                  <td>{formatNum(r.rate)}</td>
                  <td>
                    [{formatNum(r.ci_low)}, {formatNum(r.ci_high)}]
                  </td>
                  <td>{formatNum(r.mean_max_progress)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="muted">当前组合下还没有评测记录。</p>
        )}
      </section>

      <section className="card">
        <h3>提交后台评测任务（FR-U6）</h3>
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
          <table className="data-table" style={{ marginTop: 12 }}>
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
        )}
      </section>
    </div>
  );
}
