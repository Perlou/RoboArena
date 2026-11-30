import { useEffect, useState } from "react";
import {
  fetchReplay,
  isAbortError,
  type ArtifactOut,
  type EpisodeReplayOut,
} from "../api/client";
import { formatNum, pickDefaultWorldModel } from "./chartMath";

interface Props {
  task: string;
  suite: string;
  policy: string;
  worldmodels: ArtifactOut[];
  initialWorldmodel?: string;
  onClose: () => void;
}

/** 单回合真实 vs 神经并排回放弹窗（FR-U5，v0.4）。 */
export function ReplayModal({ task, suite, policy, worldmodels, initialWorldmodel, onClose }: Props) {
  const [wm, setWm] = useState<string>(() => {
    if (initialWorldmodel && initialWorldmodel !== "real") {
      return initialWorldmodel;
    }
    return pickDefaultWorldModel(worldmodels) || "real";
  });
  const [initIndex, setInitIndex] = useState<number>(0);
  const [maxSteps, setMaxSteps] = useState<number>(40);
  const [data, setData] = useState<EpisodeReplayOut | null>(null);
  const [frameIdx, setFrameIdx] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    setLoading(true);
    setError(null);
    setPlaying(false);
    fetchReplay(
      { policy, worldmodel: wm, task, suite, init_index: initIndex, max_steps: maxSteps },
      ctrl.signal
    )
      .then((res) => {
        setData(res);
        setFrameIdx(0);
      })
      .catch((e) => {
        if (isAbortError(e)) return;
        setData(null);
        setError(e instanceof Error ? e.message : String(e));
      })
      .finally(() => {
        if (!ctrl.signal.aborted) {
          setLoading(false);
        }
      });
    return () => ctrl.abort();
  }, [policy, wm, task, suite, initIndex, maxSteps]);

  const totalFrames = data?.real_frames_b64.length ?? 0;

  useEffect(() => {
    if (!playing || totalFrames <= 1) return;
    const timer = window.setInterval(() => {
      setFrameIdx((prev) => {
        if (prev + 1 >= totalFrames) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 100);
    return () => window.clearInterval(timer);
  }, [playing, totalFrames]);

  const realSrc = data?.real_frames_b64[frameIdx]
    ? `data:image/png;base64,${data.real_frames_b64[frameIdx]}`
    : null;
  const neuralSrc = data?.neural_frames_b64?.[frameIdx]
    ? `data:image/png;base64,${data.neural_frames_b64[frameIdx]}`
    : null;

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="回合回放对照">
      <div className="modal-card">
        <div className="card-head-row">
          <h3>
            回合回放：<code>{policy}</code>（{task} / {suite}）
          </h3>
          <button className="btn-secondary" onClick={onClose}>
            关闭
          </button>
        </div>

        <div className="controls-row" style={{ marginBottom: 14 }}>
          <label>
            对照世界模型
            <select value={wm} onChange={(e) => setWm(e.target.value)}>
              <option value="real">仅真实仿真器</option>
              {worldmodels.map((w) => (
                <option key={w.id} value={w.name}>
                  {w.name}（{w.backend}）
                </option>
              ))}
            </select>
          </label>
          <label>
            初始状态下标
            <input
              type="number"
              min={0}
              max={99}
              value={initIndex}
              onChange={(e) => setInitIndex(Math.max(0, Number(e.target.value) || 0))}
              style={{ width: 84 }}
            />
          </label>
          <label>
            展开步数
            <select value={maxSteps} onChange={(e) => setMaxSteps(Number(e.target.value))}>
              <option value={20}>20 步</option>
              <option value={40}>40 步</option>
              <option value={60}>60 步</option>
              <option value={100}>100 步</option>
              <option value={150}>150 步</option>
            </select>
          </label>
        </div>

        {error && <div className="banner-error">{error}</div>}
        {loading && <p className="muted">正在实时展开并编码帧序列…</p>}

        {!loading && data && (
          <>
            <div className="replay-stage">
              <div className="replay-pane">
                <div className="teleop-canvas-label">
                  真实仿真器（real）｜ 进度：{formatNum(data.real_progress[frameIdx])} ｜ 最大：
                  {formatNum(data.real_max_progress)} ｜{" "}
                  <span className={`pill ${data.real_success ? "pill-done" : ""}`}>
                    {data.real_success ? `成功（${data.real_steps} 步）` : "未成功"}
                  </span>
                </div>
                {realSrc && <img src={realSrc} alt="真实仿真器画面" className="replay-img" />}
              </div>

              {neuralSrc && (
                <div className="replay-pane">
                  <div className="teleop-canvas-label">
                    神经仿真器（{data.worldmodel}）｜ 进度：{formatNum(data.neural_progress?.[frameIdx])} ｜ 最大：
                    {formatNum(data.neural_max_progress)}
                    {data.neural_drift?.[frameIdx] != null && (
                      <> ｜ 漂移：{formatNum(data.neural_drift[frameIdx], 4)}</>
                    )}{" "}
                    ｜{" "}
                    <span className={`pill ${data.neural_success ? "pill-done" : ""}`}>
                      {data.neural_success ? `成功（${data.neural_steps} 步）` : "未成功"}
                    </span>
                  </div>
                  <img src={neuralSrc} alt="神经仿真器画面" className="replay-img" />
                </div>
              )}
            </div>

            <div className="replay-controls">
              <button
                className="btn-primary"
                onClick={() => {
                  if (frameIdx >= totalFrames - 1) setFrameIdx(0);
                  setPlaying((p) => !p);
                }}
              >
                {playing ? "暂停" : "播放（10 Hz）"}
              </button>
              <button
                className="btn-secondary"
                disabled={frameIdx <= 0}
                onClick={() => {
                  setPlaying(false);
                  setFrameIdx((i) => Math.max(0, i - 1));
                }}
              >
                上一帧
              </button>
              <button
                className="btn-secondary"
                disabled={frameIdx >= totalFrames - 1}
                onClick={() => {
                  setPlaying(false);
                  setFrameIdx((i) => Math.min(totalFrames - 1, i + 1));
                }}
              >
                下一帧
              </button>
              <input
                type="range"
                min={0}
                max={Math.max(0, totalFrames - 1)}
                value={frameIdx}
                onChange={(e) => {
                  setPlaying(false);
                  setFrameIdx(Number(e.target.value));
                }}
                style={{ flex: 1 }}
                aria-label="回放帧滑块"
              />
              <span className="muted">
                第 {frameIdx} / {Math.max(0, totalFrames - 1)} 步
              </span>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
