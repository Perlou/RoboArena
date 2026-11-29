import type { LeaderboardRowOut } from "../api/client";
import { linearScale } from "./chartMath";

interface Props {
  rows: LeaderboardRowOut[];
  simLabel: string;
}

/** 带 95% Wilson 置信区间的水平条形图（纯 SVG）。 */
export function IntervalBarChart({ rows, simLabel }: Props) {
  if (rows.length === 0) {
    return <p className="muted">暂无可绘制的排行榜数据。</p>;
  }
  const rowH = 30;
  const left = 136;
  const right = 54;
  const top = 36;
  const bottom = 32;
  const width = 660;
  const height = top + bottom + rows.length * rowH;
  const sx = (v: number) => linearScale(v, 0, 1, left, width - right);

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label={`排行榜条形图 ${simLabel}`}>
      <text x={left} y={20} fontSize={13} fontWeight={600} fill="#0f172a">
        成功率与 95% Wilson 区间（仿真器：{simLabel}）
      </text>
      {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((t) => {
        const x = sx(t);
        return (
          <g key={t}>
            <line x1={x} y1={top} x2={x} y2={height - bottom} stroke="#e2e8f0" strokeWidth={1} />
            <text x={x} y={height - bottom + 16} textAnchor="middle" fontSize={10} fill="#64748b">
              {t.toFixed(1)}
            </text>
          </g>
        );
      })}
      {rows.map((r, i) => {
        const y = top + i * rowH;
        const barW = Math.max(2, sx(r.rate) - left);
        return (
          <g key={r.policy}>
            <text x={left - 8} y={y + 18} textAnchor="end" fontSize={11} fill="#1e293b">
              {r.policy}
            </text>
            <rect x={left} y={y + 6} width={barW} height={14} rx={3} fill="#2563eb" opacity={0.85} />
            <line x1={sx(r.ci_low)} y1={y + 13} x2={sx(r.ci_high)} y2={y + 13} stroke="#0f172a" strokeWidth={1.6} />
            <line x1={sx(r.ci_low)} y1={y + 9} x2={sx(r.ci_low)} y2={y + 17} stroke="#0f172a" strokeWidth={1.4} />
            <line x1={sx(r.ci_high)} y1={y + 9} x2={sx(r.ci_high)} y2={y + 17} stroke="#0f172a" strokeWidth={1.4} />
            <text x={sx(r.ci_high) + 6} y={y + 17} fontSize={10} fill="#475569">
              {r.rate.toFixed(3)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
