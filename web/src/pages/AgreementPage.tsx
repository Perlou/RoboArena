import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  fetchAgreement,
  fetchArtifacts,
  fetchOpenLoop,
  fetchSuites,
  type AgreementOut,
  type ArtifactOut,
  type OpenLoopOut,
  type SuiteOut,
  type TaskOut,
} from "../api/client";
import { AgreementScatterChart } from "../components/AgreementScatterChart";
import { OpenLoopLineChart } from "../components/OpenLoopLineChart";
import { formatCi, formatNum } from "../components/chartMath";

interface Props {
  tasks: TaskOut[];
  onAuthError: (msg: string) => void;
}

/** 一致性与开环诊断页（FR-U2）：真实对神经散点图、秩相关与区间、MMRV、开环误差曲线与可信视野。 */
export function AgreementPage({ tasks, onAuthError }: Props) {
  const [task, setTask] = useState<string>(tasks[0]?.name ?? "pusht");
  const [suites, setSuites] = useState<SuiteOut[]>([]);
  const [suite, setSuite] = useState<string>("main");
  const [worldmodels, setWorldmodels] = useState<ArtifactOut[]>([]);
  const [wm, setWm] = useState<string>("");
  const [maxSteps, setMaxSteps] = useState<string>("");
  const [metric, setMetric] = useState<"max_progress" | "success_rate">("max_progress");
  const [olMode, setOlMode] = useState<"mse" | "progress_mae">("mse");
  const [agreement, setAgreement] = useState<AgreementOut | null>(null);
  const [openloop, setOpenloop] = useState<OpenLoopOut | null>(null);
  const [error, setError] = useState<string | null>(null);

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
    Promise.all([fetchSuites(task), fetchArtifacts(task, "worldmodel")])
      .then(([ss, wms]) => {
        setSuites(ss);
        if (ss.length > 0 && !ss.some((s) => s.name === suite)) {
          setSuite(ss[0].name);
        }
        setWorldmodels(wms);
        setWm((prev) => (prev && wms.some((w) => w.name === prev) ? prev : (wms[0]?.name ?? "")));
      })
      .catch(handleErr);
  }, [task, suite, handleErr]);

  useEffect(() => {
    if (!wm || !suite) return;
    setError(null);
    const ms = maxSteps ? Number(maxSteps) : undefined;
    fetchAgreement({ worldmodel: wm, task, suite, max_steps: ms })
      .then(setAgreement)
      .catch((e) => {
        setAgreement(null);
        handleErr(e);
      });
    fetchOpenLoop({ worldmodel: wm, task, horizon: 50, n_episodes: 32 })
      .then(setOpenloop)
      .catch(() => {
        setOpenloop(null);
      });
  }, [wm, task, suite, maxSteps, handleErr]);

  const activeMetric = agreement ? (metric === "success_rate" ? agreement.success_rate : agreement.max_progress) : null;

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
            <div className="kpi-value">{openloop ? `${openloop.trusted_horizon} 步` : "—"}</div>
            <div className="kpi-sub">
              {openloop ? `画面 ${openloop.trusted_horizon_pixel} 步 / 进度 ${openloop.trusted_horizon_progress} 步` : "加载中"}
            </div>
          </div>
        </section>
      )}

      <div className="two-col">
        <section className="card">
          {agreement ? <AgreementScatterChart agreement={agreement} metric={metric} /> : <p className="muted">暂无一致性数据。</p>}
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
            </div>
          </div>
          {openloop ? <OpenLoopLineChart openloop={openloop} mode={olMode} /> : <p className="muted">暂无开环曲线。</p>}
        </section>
      </div>
    </div>
  );
}
