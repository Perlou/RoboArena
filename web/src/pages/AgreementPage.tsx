import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  fetchAgreement,
  fetchArtifacts,
  fetchCompareWorldModels,
  fetchOpenLoop,
  fetchSuites,
  isAbortError,
  type AgreementOut,
  type ArtifactOut,
  type OpenLoopOut,
  type SuiteOut,
  type TaskOut,
  type WorldModelCompareOut,
} from "../api/client";
import { AgreementScatterChart } from "../components/AgreementScatterChart";
import { OpenLoopLineChart } from "../components/OpenLoopLineChart";
import { formatCi, formatNum, pickDefaultWorldModel } from "../components/chartMath";

interface Props {
  tasks: TaskOut[];
  onAuthError: (msg: string) => void;
}

/** 一致性与开环诊断页（FR-U2 + v0.4 多模型消融对比表）：真实对神经散点图、秩相关与区间、MMRV、开环误差曲线。 */
export function AgreementPage({ tasks, onAuthError }: Props) {
  const [task, setTask] = useState<string>(tasks[0]?.name ?? "pusht");
  const [suites, setSuites] = useState<SuiteOut[]>([]);
  const [suite, setSuite] = useState<string>("main");
  const [worldmodels, setWorldmodels] = useState<ArtifactOut[]>([]);
  const [wm, setWm] = useState<string>("");
  const [maxSteps, setMaxSteps] = useState<string>("20");
  const [metric, setMetric] = useState<"max_progress" | "success_rate">("max_progress");
  const [olMode, setOlMode] = useState<"mse" | "progress_mae" | "cycle_drift">("mse");
  const [olHorizon, setOlHorizon] = useState<number>(50);
  const [agreement, setAgreement] = useState<AgreementOut | null>(null);
  const [openloop, setOpenloop] = useState<OpenLoopOut | null>(null);
  const [compare, setCompare] = useState<WorldModelCompareOut | null>(null);
  const [loadingAgr, setLoadingAgr] = useState<boolean>(false);
  const [loadingOl, setLoadingOl] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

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
    const ctrl = new AbortController();
    Promise.all([fetchSuites(task, ctrl.signal), fetchArtifacts(task, "worldmodel", ctrl.signal)])
      .then(([ss, wms]) => {
        setSuites(ss);
        if (ss.length > 0 && !ss.some((s) => s.name === suite)) {
          setSuite(ss[0].name);
        }
        setWorldmodels(wms);
        setWm((prev) => (prev && wms.some((w) => w.name === prev) ? prev : pickDefaultWorldModel(wms)));
      })
      .catch(handleErr);
    return () => ctrl.abort();
  }, [task, suite, handleErr]);

  // 多模型消融对比表
  useEffect(() => {
    if (!suite) return;
    const ctrl = new AbortController();
    const ms = maxSteps ? Number(maxSteps) : undefined;
    fetchCompareWorldModels({ task, suite, max_steps: ms }, ctrl.signal)
      .then(setCompare)
      .catch((e) => {
        if (!isAbortError(e)) {
          setCompare(null);
        }
      });
    return () => ctrl.abort();
  }, [task, suite, maxSteps]);

  // 选中世界模型的一致性与开环曲线（AbortController 防竞态）
  useEffect(() => {
    if (!wm || !suite) return;
    const ctrl = new AbortController();
    setError(null);
    setLoadingAgr(true);
    setLoadingOl(true);
    const ms = maxSteps ? Number(maxSteps) : undefined;

    fetchAgreement({ worldmodel: wm, task, suite, max_steps: ms }, ctrl.signal)
      .then(setAgreement)
      .catch((e) => {
        if (isAbortError(e)) return;
        setAgreement(null);
        handleErr(e);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoadingAgr(false);
      });

    fetchOpenLoop({ worldmodel: wm, task, horizon: olHorizon, n_episodes: 32 }, ctrl.signal)
      .then(setOpenloop)
      .catch((e) => {
        if (isAbortError(e)) return;
        setOpenloop(null);
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setLoadingOl(false);
      });

    return () => ctrl.abort();
  }, [wm, task, suite, maxSteps, olHorizon, handleErr]);

  const activeMetric = agreement ? (metric === "success_rate" ? agreement.success_rate : agreement.max_progress) : null;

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
          世界模型
          <select value={wm} onChange={(e) => setWm(e.target.value)}>
            {worldmodels.map((w) => (
              <option key={w.id} value={w.name}>
                {w.name}（{w.backend}）
              </option>
            ))}
          </select>
        </label>
        <label>
          评测集
          <select value={suite} onChange={(e) => setSuite(e.target.value)}>
            {suites.map((s) => (
              <option key={s.id} value={s.name}>
                {s.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          截断步数
          <select value={maxSteps} onChange={(e) => setMaxSteps(e.target.value)}>
            <option value="">默认（完整回合）</option>
            <option value="20">20 步</option>
            <option value="50">50 步</option>
            <option value="100">100 步</option>
            <option value="150">150 步</option>
            <option value="300">300 步</option>
          </select>
        </label>
        <label>
          排序口径
          <select value={metric} onChange={(e) => setMetric(e.target.value as "max_progress" | "success_rate")}>
            <option value="max_progress">平均最大进度</option>
            <option value="success_rate">成功率</option>
          </select>
        </label>
      </section>

      {error && <div className="banner-error">{error}</div>}

      {activeMetric && (
        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">Spearman 秩相关 ρ</div>
            <div className="kpi-value">{formatNum(activeMetric.spearman_rho)}</div>
            <div className="kpi-sub">策略 CI：{formatCi(activeMetric.ci_policy)}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">MMRV（越小越好）</div>
            <div className="kpi-value">{formatNum(activeMetric.mmrv, 4)}</div>
            <div className="kpi-sub">初始状态 CI：{formatCi(activeMetric.ci_init)}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Bias / MAE</div>
            <div className="kpi-value">
              {formatNum(activeMetric.bias)} / {formatNum(activeMetric.mae)}
            </div>
            <div className="kpi-sub">策略数 M = {agreement?.n_policies}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">开环综合可信视野</div>
            <div className="kpi-value">{openloop ? `${openloop.trusted_horizon} 步` : loadingOl ? "计算中…" : "—"}</div>
            <div className="kpi-sub">
              {openloop ? `画面 ${openloop.trusted_horizon_pixel} 步 / 进度 ${openloop.trusted_horizon_progress} 步` : "等待开环诊断"}
            </div>
          </div>
        </section>
      )}

      <div className="two-col">
        <section className="card">
          {loadingAgr ? (
            <p className="muted">正在计算排序一致性…</p>
          ) : agreement ? (
            <AgreementScatterChart agreement={agreement} metric={metric} />
          ) : (
            <p className="muted">当前截断步数下暂无一致性数据。</p>
          )}
        </section>
        <section className="card">
          <div className="card-head-row">
            <h3>开环误差诊断</h3>
            <div className="btn-group">
              <button className={olMode === "mse" ? "btn-primary" : "btn-secondary"} onClick={() => setOlMode("mse")}>
                像素 MSE
              </button>
              <button
                className={olMode === "progress_mae" ? "btn-primary" : "btn-secondary"}
                onClick={() => setOlMode("progress_mae")}
              >
                进度 MAE
              </button>
              <button
                className={olMode === "cycle_drift" ? "btn-primary" : "btn-secondary"}
                onClick={() => setOlMode("cycle_drift")}
              >
                循环漂移
              </button>
              <select
                aria-label="开环视野"
                value={olHorizon}
                onChange={(e) => setOlHorizon(Number(e.target.value))}
                style={{ width: 88 }}
              >
                <option value={50}>50 步</option>
                <option value={100}>100 步</option>
              </select>
            </div>
          </div>
          {loadingOl ? (
            <p className="muted">正在计算开环误差曲线…</p>
          ) : openloop ? (
            <OpenLoopLineChart openloop={openloop} mode={olMode} />
          ) : (
            <p className="muted">暂无开环曲线。</p>
          )}
        </section>
      </div>

      {compare && compare.rows.length > 0 && (
        <section className="card">
          <h3>
            多世界模型消融对比（{compare.suite}，max_steps = {compare.max_steps}，点击行切换详情）
          </h3>
          <table className="data-table">
            <thead>
              <tr>
                <th>世界模型</th>
                <th>后端</th>
                <th>步数 / K</th>
                <th>验证 1-step MSE</th>
                <th>进度 Spearman ρ（95% CI）</th>
                <th>进度 MMRV</th>
                <th>成功率 ρ</th>
                <th>可信视野</th>
              </tr>
            </thead>
            <tbody>
              {compare.rows.map((r) => (
                <tr
                  key={r.worldmodel}
                  className={`clickable-row ${r.worldmodel === wm ? "row-selected" : ""}`}
                  onClick={() => setWm(r.worldmodel)}
                >
                  <td>
                    <code>{r.worldmodel}</code>
                  </td>
                  <td>
                    <span className={`backend-tag ${r.backend}`}>{r.backend}</span>
                  </td>
                  <td>
                    {r.steps ?? "—"} / {r.context_frames ?? "—"}
                  </td>
                  <td>{formatNum(r.val_1step_mse, 6)}</td>
                  <td>
                    {r.n_policies > 0 ? (
                      <>
                        <span
                          className={
                            r.progress_rho !== null ? (r.progress_rho >= 0.4 ? "rho-pos" : r.progress_rho < 0 ? "rho-neg" : "") : ""
                          }
                        >
                          {formatNum(r.progress_rho)}
                        </span>{" "}
                        <span className="muted">{formatCi([r.progress_ci_low, r.progress_ci_high])}</span>
                      </>
                    ) : (
                      "未评测"
                    )}
                  </td>
                  <td>{formatNum(r.progress_mmrv, 4)}</td>
                  <td>
                    <span
                      className={
                        r.success_rho !== null ? (r.success_rho >= 0.4 ? "rho-pos" : r.success_rho < 0 ? "rho-neg" : "") : ""
                      }
                    >
                      {formatNum(r.success_rho)}
                    </span>
                  </td>
                  <td>{r.trusted_horizon !== null ? `${r.trusted_horizon} 步` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
}
