import type { OpenLoopOut } from "../api/client";
import { linearScale } from "./chartMath";

interface Props {
  openloop: OpenLoopOut;
  mode: "mse" | "progress_mae" | "cycle_drift";
}

/** 开环误差与循环漂移折线图（渐变面积填充、柔和虚线网格、阈值与可信视野标签，纯 SVG）。 */
export function OpenLoopLineChart({ openloop, mode }: Props) {
  const width = 560;
  const height = 360;
  const left = 68;
  const right = 24;
  const top = 42;
  const bottom = 52;

  const isMse = mode === "mse";
  const isDrift = mode === "cycle_drift";
  const threshold = isMse ? openloop.pixel_threshold : isDrift ? null : openloop.progress_threshold;
  const trusted = isMse ? openloop.trusted_horizon_pixel : isDrift ? null : openloop.trusted_horizon_progress;
  const maxStep = Math.max(openloop.horizon, 2);

  const vals = openloop.curve.flatMap((p) => {
    if (isMse) return [p.mse, p.copy_init_mse];
    if (isDrift) return p.cycle_drift != null ? [p.cycle_drift] : [];
    return p.progress_mae !== null ? [p.progress_mae] : [];
  });
  const baseFloor = threshold !== null ? threshold * 1.4 : 0.05;
  const yMax = Math.max(baseFloor, ...vals, 0.005) * 1.12;

  const sx = (step: number) => linearScale(step, 1, maxStep, left, width - right);
  const sy = (val: number) => linearScale(val, 0, yMax, height - bottom, top);

  const filtered = openloop.curve.filter((p) => (isMse ? true : isDrift ? p.cycle_drift != null : p.progress_mae !== null));
  const coords = filtered.map((p) => {
    const v = isMse ? p.mse : isDrift ? (p.cycle_drift ?? 0) : (p.progress_mae ?? 0);
    return { x: sx(p.step), y: sy(v) };
  });
  const mainPts = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const areaPath =
    coords.length > 1
      ? `M ${coords[0].x.toFixed(1)},${(height - bottom).toFixed(1)} ` +
        coords.map((c) => `L ${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ") +
        ` L ${coords[coords.length - 1].x.toFixed(1)},${(height - bottom).toFixed(1)} Z`
      : "";

  const basePts = isMse
    ? openloop.curve.map((p) => `${sx(p.step).toFixed(1)},${sy(p.copy_init_mse).toFixed(1)}`).join(" ")
    : "";

  const strokeColor = isDrift ? "#d97706" : "#4f46e5";
  const gradId = isDrift ? "olAreaDrift" : "olAreaPrimary";

  const title = isMse
    ? `开环像素 MSE 曲线（可信视野：${trusted} / ${openloop.horizon} 步）`
    : isDrift
      ? `开环循环一致性漂移分（RMSE，视野 ${openloop.horizon} 步）`
      : `开环进度 MAE 曲线（可信视野：${trusted} / ${openloop.horizon} 步）`;

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="开环误差曲线">
      <defs>
        <linearGradient id={gradId} x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stopColor={strokeColor} stopOpacity="0.22" />
          <stop offset="100%" stopColor={strokeColor} stopOpacity="0.01" />
        </linearGradient>
      </defs>
      <text x={left} y={22} fontSize={13} fontWeight={700} fill="#0f172a">
        {title}
      </text>
      <rect x={left} y={top} width={width - left - right} height={height - top - bottom} rx={6} fill="#fafcff" />
      {[0, 0.25, 0.5, 0.75, 1.0].map((frac) => {
        const val = yMax * frac;
        const y = sy(val);
        return (
          <g key={frac}>
            <line
              x1={left}
              y1={y}
              x2={width - right}
              y2={y}
              stroke={frac === 0 ? "#cbd5e1" : "#eef2f7"}
              strokeDasharray={frac === 0 ? undefined : "3 3"}
              strokeWidth={1}
            />
            <text x={left - 8} y={y + 4} textAnchor="end" fontSize={10} fill="#64748b">
              {val.toFixed(isMse ? 4 : 3)}
            </text>
          </g>
        );
      })}

      {areaPath && <path d={areaPath} fill={`url(#${gradId})`} />}

      {threshold !== null && (
        <line
          x1={left}
          y1={sy(threshold)}
          x2={width - right}
          y2={sy(threshold)}
          stroke="#ef4444"
          strokeDasharray="5 4"
          strokeWidth={1.35}
        />
      )}
      {trusted !== null && trusted > 0 && (
        <line
          x1={sx(trusted)}
          y1={top}
          x2={sx(trusted)}
          y2={height - bottom}
          stroke="#10b981"
          strokeDasharray="4 3"
          strokeWidth={1.6}
        />
      )}

      {isMse && basePts && (
        <polyline fill="none" stroke="#94a3b8" strokeDasharray="4 3" strokeWidth={1.8} points={basePts} />
      )}
      {mainPts && <polyline fill="none" stroke={strokeColor} strokeWidth={2.4} strokeLinejoin="round" points={mainPts} />}

      {[1, Math.round(maxStep * 0.25), Math.round(maxStep * 0.5), Math.round(maxStep * 0.75), maxStep].map(
        (s, idx) => (
          <text key={`${s}-${idx}`} x={sx(s)} y={height - bottom + 17} textAnchor="middle" fontSize={10} fill="#64748b">
            {s}
          </text>
        )
      )}

      <text x={(left + width - right) / 2} y={height - 12} textAnchor="middle" fontSize={11} fontWeight={600} fill="#475569">
        {isDrift
          ? "展开步数 k（橙线：||z_pred - encode(decode(z_pred))|| RMSE，越小越贴近编码器流形）"
          : `展开步数 k（紫蓝：神经仿真器${isMse ? "；灰虚线：静止基线" : ""}；红虚线：阈值 ${threshold}；绿虚线：可信视野 ${trusted}）`}
      </text>
    </svg>
  );
}
