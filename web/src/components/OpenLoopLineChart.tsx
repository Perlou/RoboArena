import type { OpenLoopOut } from "../api/client";
import { linearScale } from "./chartMath";

interface Props {
  openloop: OpenLoopOut;
  mode: "mse" | "progress_mae";
}

/** 开环误差折线图（含静止基线、预注册阈值线与可信视野标记，纯 SVG）。 */
export function OpenLoopLineChart({ openloop, mode }: Props) {
  const width = 560;
  const height = 360;
  const left = 68;
  const right = 24;
  const top = 38;
  const bottom = 52;

  const isMse = mode === "mse";
  const threshold = isMse ? openloop.pixel_threshold : openloop.progress_threshold;
  const trusted = isMse ? openloop.trusted_horizon_pixel : openloop.trusted_horizon_progress;
  const maxStep = Math.max(openloop.horizon, 2);

  const vals = openloop.curve.flatMap((p) =>
    isMse ? [p.mse, p.copy_init_mse] : p.progress_mae !== null ? [p.progress_mae] : []
  );
  const yMax = Math.max(threshold * 1.4, ...vals, 0.005) * 1.1;

  const sx = (step: number) => linearScale(step, 1, maxStep, left, width - right);
  const sy = (val: number) => linearScale(val, 0, yMax, height - bottom, top);

  const mainPts = openloop.curve
    .filter((p) => isMse || p.progress_mae !== null)
    .map((p) => `${sx(p.step).toFixed(1)},${sy(isMse ? p.mse : (p.progress_mae ?? 0)).toFixed(1)}`)
    .join(" ");

  const basePts = isMse
    ? openloop.curve.map((p) => `${sx(p.step).toFixed(1)},${sy(p.copy_init_mse).toFixed(1)}`).join(" ")
    : "";

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="开环误差曲线">
      <text x={left} y={20} fontSize={13} fontWeight={600} fill="#0f172a">
        {isMse ? "开环像素 MSE 曲线" : "开环进度 MAE 曲线"}（可信视野：{trusted} / {openloop.horizon} 步）
      </text>
      {[0, 0.25, 0.5, 0.75, 1.0].map((frac) => {
        const val = yMax * frac;
        const y = sy(val);
        return (
          <g key={frac}>
            <line x1={left} y1={y} x2={width - right} y2={y} stroke="#e2e8f0" strokeWidth={1} />
            <text x={left - 8} y={y + 4} textAnchor="end" fontSize={10} fill="#64748b">
              {val.toFixed(isMse ? 4 : 3)}
            </text>
          </g>
        );
      })}
      <rect x={left} y={top} width={width - left - right} height={height - top - bottom} fill="none" stroke="#94a3b8" />

      <line
        x1={left}
        y1={sy(threshold)}
        x2={width - right}
        y2={sy(threshold)}
        stroke="#ef4444"
        strokeDasharray="5 4"
        strokeWidth={1.3}
      />
      {trusted > 0 && (
        <line
          x1={sx(trusted)}
          y1={top}
          x2={sx(trusted)}
          y2={height - bottom}
          stroke="#10b981"
          strokeDasharray="4 3"
          strokeWidth={1.5}
        />
      )}

      {isMse && basePts && (
        <polyline fill="none" stroke="#94a3b8" strokeDasharray="4 3" strokeWidth={1.8} points={basePts} />
      )}
      {mainPts && <polyline fill="none" stroke="#2563eb" strokeWidth={2.2} points={mainPts} />}

      {[1, Math.round(maxStep * 0.25), Math.round(maxStep * 0.5), Math.round(maxStep * 0.75), maxStep].map(
        (s, idx) => (
          <text key={`${s}-${idx}`} x={sx(s)} y={height - bottom + 16} textAnchor="middle" fontSize={10} fill="#64748b">
            {s}
          </text>
        )
      )}

      <text x={(left + width - right) / 2} y={height - 12} textAnchor="middle" fontSize={11} fill="#334155">
        展开步数 k（蓝：神经仿真器{isMse ? "；灰虚线：静止基线" : ""}；红虚线：阈值 {threshold}；绿虚线：可信视野 {trusted}）
      </text>
    </svg>
  );
}
