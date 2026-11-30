import { useEffect, useMemo, useState } from "react";
import { fetchArtifacts, type ArtifactOut, type TaskOut } from "../api/client";
import { TeleopCanvas } from "../components/TeleopCanvas";
import { useTeleop } from "../components/useTeleop";
import { formatNum, pickDefaultWorldModel } from "../components/chartMath";

interface Props {
  tasks: TaskOut[];
}

/** 多任务遥操作台（支持 2D 鼠标控制与 3D 机械臂 Z 轴滑块/滚轮微调 + 神经与真实双屏并排对照）。 */
export function TeleopPage({ tasks }: Props) {
  const [task, setTask] = useState<string>(tasks[0]?.name ?? "pusht");
  const [worldmodels, setWorldmodels] = useState<ArtifactOut[]>([]);
  const [worldmodel, setWorldmodel] = useState<string>("real");
  const [compareReal, setCompareReal] = useState<boolean>(true);
  const [hoverFollow, setHoverFollow] = useState<boolean>(false);
  const [initIndex, setInitIndex] = useState<string>("0");
  const [lastAction, setLastAction] = useState<number[] | null>(null);
  const [extraAxes, setExtraAxes] = useState<number[]>([]);

  const { state, start, stop, sendAction, reset } = useTeleop();

  useEffect(() => {
    if (tasks.length > 0 && !tasks.some((t) => t.name === task)) {
      setTask(tasks[0].name);
    }
  }, [tasks, task]);

  useEffect(() => {
    const ctrl = new AbortController();
    fetchArtifacts(task, "worldmodel", ctrl.signal)
      .then((wms) => {
        setWorldmodels(wms);
        if (wms.length > 0) {
          setWorldmodel(pickDefaultWorldModel(wms));
        } else {
          setWorldmodel("real");
        }
      })
      .catch(() => {
        setWorldmodels([]);
        setWorldmodel("real");
      });
    return () => ctrl.abort();
  }, [task]);

  // 同步当前任务或会话动作维度，为第 3+ 维（如 3D Z 轴高度）初始化中点值
  const activeTaskSpec = tasks.find((t) => t.name === task);
  const actLow = useMemo(
    () => state.ready?.action_low ?? activeTaskSpec?.action_low ?? [0, 0],
    [state.ready?.action_low, activeTaskSpec?.action_low]
  );
  const actHigh = useMemo(
    () => state.ready?.action_high ?? activeTaskSpec?.action_high ?? [1, 1],
    [state.ready?.action_high, activeTaskSpec?.action_high]
  );
  const extraCount = Math.max(0, actLow.length - 2);

  useEffect(() => {
    if (extraCount === 0) {
      setExtraAxes([]);
      return;
    }
    setExtraAxes((prev) => {
      if (prev.length === extraCount) return prev;
      return Array.from({ length: extraCount }, (_, i) => (actLow[i + 2] + actHigh[i + 2]) * 0.5);
    });
  }, [extraCount, actLow, actHigh]);

  const handleStart = () => {
    const idx = initIndex.trim() === "" ? null : Number(initIndex);
    setLastAction(null);
    start({
      task,
      worldmodel,
      compareReal: worldmodel !== "real" && compareReal,
      initIndex: idx !== null && Number.isFinite(idx) ? idx : null,
    });
  };

  const emitFullAction = (xy: number[], extras: number[]) => {
    const full = extras.length > 0 ? [xy[0], xy[1], ...extras] : [xy[0], xy[1]];
    setLastAction(full);
    sendAction(full);
  };

  const handleCanvasAction = (xy: number[]) => {
    emitFullAction(xy, extraAxes);
  };

  const handleExtraChange = (dimOffset: number, value: number) => {
    const lo = actLow[dimOffset + 2] ?? 0;
    const hi = actHigh[dimOffset + 2] ?? 1;
    const clamped = Math.min(hi, Math.max(lo, value));
    const nextExtras = extraAxes.map((v, i) => (i === dimOffset ? clamped : v));
    setExtraAxes(nextExtras);
    if (state.status === "running") {
      const xy = lastAction ? [lastAction[0], lastAction[1]] : [(actLow[0] + actHigh[0]) * 0.5, (actLow[1] + actHigh[1]) * 0.5];
      emitFullAction(xy, nextExtras);
    }
  };

  const handleWheelDelta = (deltaY: number) => {
    if (extraCount === 0) return;
    const lo = actLow[2] ?? 0;
    const hi = actHigh[2] ?? 1;
    const step = (hi - lo) * 0.06;
    const cur = extraAxes[0] ?? (lo + hi) * 0.5;
    handleExtraChange(0, cur + (deltaY < 0 ? step : -step));
  };

  const handleReset = () => {
    setLastAction(null);
    reset();
  };

  const frameSize: [number, number] = state.ready?.frame ?? [96, 96];
  const isNeural = worldmodel !== "real";

  return (
    <div className="page-stack">
      <section className="card controls-card controls-row">
        <label>
          任务环境
          <select
            value={task}
            onChange={(e) => {
              stop();
              setTask(e.target.value);
            }}
            disabled={state.status === "running"}
          >
            {tasks.map((t) => (
              <option key={t.name} value={t.name}>
                {t.name}（{t.action_low.length}D 动作）
              </option>
            ))}
          </select>
        </label>
        <label>
          仿真器
          <select value={worldmodel} onChange={(e) => setWorldmodel(e.target.value)} disabled={state.status === "running"}>
            <option value="real">real（真实仿真器）</option>
            {worldmodels.map((w) => (
              <option key={w.id} value={w.name}>
                {w.name}（{w.backend}）
              </option>
            ))}
          </select>
        </label>
        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={compareReal}
            disabled={!isNeural || state.status === "running"}
            onChange={(e) => setCompareReal(e.target.checked)}
          />
          并排对照真实仿真器
        </label>
        <label className="checkbox-label">
          <input type="checkbox" checked={hoverFollow} onChange={(e) => setHoverFollow(e.target.checked)} />
          悬停跟随
        </label>
        <label>
          初始状态（留空随机）
          <input
            type="number"
            min={0}
            value={initIndex}
            onChange={(e) => setInitIndex(e.target.value)}
            style={{ width: 92 }}
            disabled={state.status === "running"}
          />
        </label>
        {state.status !== "running" ? (
          <button className="btn-primary" onClick={handleStart}>
            启动会话
          </button>
        ) : (
          <div className="btn-group">
            <button className="btn-secondary" onClick={handleReset}>
              重置回合
            </button>
            <button className="btn-danger" onClick={stop}>
              断开
            </button>
          </div>
        )}
      </section>

      {state.error && <div className="banner-error">{state.error}</div>}

      <section className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">实测帧率 / 目标频率</div>
          <div className="kpi-value">{state.stats ? `${state.stats.fps.toFixed(1)} Hz` : "—"}</div>
          <div className="kpi-sub">目标：{state.ready?.hz ?? 10} Hz ｜ 步数：{state.stats?.step ?? 0}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">单帧延迟（总 / 模型 / 编码）</div>
          <div className="kpi-value">{state.stats ? `${state.stats.msTotal.toFixed(1)} ms` : "—"}</div>
          <div className="kpi-sub">
            {state.stats ? `模型 ${state.stats.msModel.toFixed(1)} ms ｜ PNG ${state.stats.msEncode.toFixed(1)} ms` : "待启动会话"}
          </div>
        </div>
        <div className="kpi-card kpi-emerald">
          <div className="kpi-label">当前进度（{worldmodel}）</div>
          <div className="kpi-value">{state.stats ? formatNum(state.stats.progress) : "—"}</div>
          <div className="kpi-sub">
            {extraCount > 0 ? "画布控 XY，右侧滑块/滚轮控 Z 高度" : hoverFollow ? "移动鼠标直接跟随准星" : "按住并拖动鼠标控制"}
          </div>
        </div>
        <div className="kpi-card kpi-amber">
          <div className="kpi-label">真实仿真器进度（对照）</div>
          <div className="kpi-value">{state.stats ? formatNum(state.stats.realProgress) : "—"}</div>
          <div className="kpi-sub">{isNeural && compareReal ? "同动作双通道实时对照" : "未开启真实对照"}</div>
        </div>
      </section>

      <section className="card teleop-stage">
        {isNeural ? (
          <>
            <TeleopCanvas
              label={`神经仿真器（${worldmodel}）— ${hoverFollow ? "悬停跟随" : "拖拽控制"}`}
              imageUrl={state.neuralUrl}
              frameSize={frameSize}
              actionLow={state.ready?.action_low}
              actionHigh={state.ready?.action_high}
              interactive={state.status === "running"}
              hoverFollow={hoverFollow}
              targetAction={lastAction}
              onAction={handleCanvasAction}
              onWheelDelta={extraCount > 0 ? handleWheelDelta : undefined}
            />
            {compareReal && (
              <TeleopCanvas
                label="真实仿真器（real，同动作对照）"
                imageUrl={state.realUrl}
                frameSize={frameSize}
                actionLow={state.ready?.action_low}
                actionHigh={state.ready?.action_high}
                targetAction={lastAction}
              />
            )}
          </>
        ) : (
          <TeleopCanvas
            label={`真实仿真器（${task} / real）— ${hoverFollow ? "悬停跟随" : "拖拽控制"}`}
            imageUrl={state.realUrl}
            frameSize={frameSize}
            actionLow={state.ready?.action_low}
            actionHigh={state.ready?.action_high}
            interactive={state.status === "running"}
            hoverFollow={hoverFollow}
            targetAction={lastAction}
            onAction={handleCanvasAction}
            onWheelDelta={extraCount > 0 ? handleWheelDelta : undefined}
          />
        )}

        {extraCount > 0 &&
          extraAxes.map((val, idx) => {
            const lo = actLow[idx + 2] ?? 0;
            const hi = actHigh[idx + 2] ?? 1;
            const axisName = idx === 0 ? "Z 轴高度" : `轴 #${idx + 3}`;
            return (
              <div key={idx} className="z-axis-panel">
                <span className="z-axis-title">{axisName}</span>
                <span className="z-axis-val">{val.toFixed(3)}</span>
                <input
                  type="range"
                  className="z-axis-slider"
                  aria-label={axisName}
                  min={lo}
                  max={hi}
                  step={(hi - lo) / 50}
                  value={val}
                  onChange={(e) => handleExtraChange(idx, Number(e.target.value))}
                />
                <span className="z-axis-hint">
                  [{lo.toFixed(2)}, {hi.toFixed(2)}]
                  <br />
                  画布滚轮可微调
                </span>
              </div>
            );
          })}
      </section>
    </div>
  );
}
