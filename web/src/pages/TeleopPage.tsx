import { useEffect, useState } from "react";
import { fetchArtifacts, type ArtifactOut, type TaskOut } from "../api/client";
import { TeleopCanvas } from "../components/TeleopCanvas";
import { useTeleop } from "../components/useTeleop";
import { formatNum, pickDefaultWorldModel } from "../components/chartMath";

interface Props {
  tasks: TaskOut[];
}

/** 遥操作页（FR-U3、FR-U4 + v0.4 十字准星与悬停跟随）：鼠标实时控制推杆，支持神经与真实仿真器并排对照。 */
export function TeleopPage({ tasks }: Props) {
  const defaultTask = tasks[0]?.name ?? "pusht";
  const [worldmodels, setWorldmodels] = useState<ArtifactOut[]>([]);
  const [worldmodel, setWorldmodel] = useState<string>("real");
  const [compareReal, setCompareReal] = useState<boolean>(true);
  const [hoverFollow, setHoverFollow] = useState<boolean>(false);
  const [initIndex, setInitIndex] = useState<string>("0");
  const [lastAction, setLastAction] = useState<number[] | null>(null);

  const { state, start, stop, sendAction, reset } = useTeleop();

  useEffect(() => {
    const ctrl = new AbortController();
    fetchArtifacts(defaultTask, "worldmodel", ctrl.signal)
      .then((wms) => {
        setWorldmodels(wms);
        if (wms.length > 0) {
          setWorldmodel(pickDefaultWorldModel(wms));
        }
      })
      .catch(() => {
        // 令牌未配置时留空，启动时会提示
      });
    return () => ctrl.abort();
  }, [defaultTask]);

  const handleStart = () => {
    const idx = initIndex.trim() === "" ? null : Number(initIndex);
    setLastAction(null);
    start({
      worldmodel,
      compareReal: worldmodel !== "real" && compareReal,
      initIndex: idx !== null && Number.isFinite(idx) ? idx : null,
    });
  };

  const handleAction = (action: number[]) => {
    setLastAction(action);
    sendAction(action);
  };

  const handleReset = () => {
    setLastAction(null);
    reset();
  };

  const frameSize: [number, number] = state.ready?.frame ?? [96, 96];
  const isNeural = worldmodel !== "real";

  return (
    <div className="page-stack">
      <section className="card controls-row">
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
          并排对照真实仿真器（FR-U4）
        </label>
        <label className="checkbox-label">
          <input
            type="checkbox"
            checked={hoverFollow}
            onChange={(e) => setHoverFollow(e.target.checked)}
          />
          悬停跟随（免按住拖动）
        </label>
        <label>
          初始状态下标（留空随机）
          <input
            type="number"
            min={0}
            value={initIndex}
            onChange={(e) => setInitIndex(e.target.value)}
            style={{ width: 90 }}
            disabled={state.status === "running"}
          />
        </label>
        {state.status !== "running" ? (
          <button className="btn-primary" onClick={handleStart}>
            启动会话
          </button>
        ) : (
          <>
            <button className="btn-secondary" onClick={handleReset}>
              重置回合
            </button>
            <button className="btn-danger" onClick={stop}>
              断开
            </button>
          </>
        )}
      </section>

      {state.error && <div className="banner-error">{state.error}</div>}

      <section className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">实测帧率 / 目标</div>
          <div className="kpi-value">{state.stats ? `${state.stats.fps.toFixed(1)} Hz` : "—"}</div>
          <div className="kpi-sub">控制频率：{state.ready?.hz ?? 10} Hz ｜ 步数：{state.stats?.step ?? 0}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">单帧延迟（总 / 模型 / 编码）</div>
          <div className="kpi-value">{state.stats ? `${state.stats.msTotal.toFixed(1)} ms` : "—"}</div>
          <div className="kpi-sub">
            {state.stats ? `模型 ${state.stats.msModel.toFixed(1)} ms ｜ PNG ${state.stats.msEncode.toFixed(1)} ms` : "未开始"}
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">当前进度（{worldmodel}）</div>
          <div className="kpi-value">{state.stats ? formatNum(state.stats.progress) : "—"}</div>
          <div className="kpi-sub">{hoverFollow ? "移动鼠标直接控制目标十字准星" : "按住并拖动鼠标控制推杆"}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">真实仿真器进度（对照）</div>
          <div className="kpi-value">{state.stats ? formatNum(state.stats.realProgress) : "—"}</div>
          <div className="kpi-sub">{isNeural && compareReal ? "同动作并排步进" : "未开启对照"}</div>
        </div>
      </section>

      <section className="card teleop-stage">
        {isNeural ? (
          <>
            <TeleopCanvas
              label={`神经仿真器（${worldmodel}）— ${hoverFollow ? "移动鼠标控制" : "拖动鼠标控制"}`}
              imageUrl={state.neuralUrl}
              frameSize={frameSize}
              actionLow={state.ready?.action_low}
              actionHigh={state.ready?.action_high}
              interactive={state.status === "running"}
              hoverFollow={hoverFollow}
              targetAction={lastAction}
              onAction={handleAction}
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
            label={`真实仿真器（real）— ${hoverFollow ? "移动鼠标控制" : "拖动鼠标控制"}`}
            imageUrl={state.realUrl}
            frameSize={frameSize}
            actionLow={state.ready?.action_low}
            actionHigh={state.ready?.action_high}
            interactive={state.status === "running"}
            hoverFollow={hoverFollow}
            targetAction={lastAction}
            onAction={handleAction}
          />
        )}
      </section>
    </div>
  );
}
