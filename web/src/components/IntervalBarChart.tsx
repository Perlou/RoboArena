import type { LeaderboardRowOut } from "../api/client";
import { linearScale } from "./chartMath";

interface Props {
  rows: LeaderboardRowOut[];
  simLabel: string;
}

/** 带 95% Wilson 置信区间的渐变水平条形图（纯 SVG）。 */
export function IntervalBarChart({ rows, simLabel }: Props) {
  if (rows.length === 0) {
    return <p className="muted">暂无可绘制的排行榜数据。</p>;
  }
  const rowH = 30;
  const left = 144;
  const right = 60;
  const top = 42;
  const bottom = 32;
  const width = 680;
  const height = top + bottom + rows.length * rowH;
  const sx = (v: number) => linearScale(v, 0, 1, left, width - right);

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label={`排行榜条形图 ${simLabel}`}>
      <defs>
        <linearGradient id="barGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stopColor="#4f46e5" />
          <stop offset="100%" stopColor="#0ea5e9" />
        </linearGradient>
      </defs>
      <text x={left} y={22} fontSize={13} fontWeight={700} fill="#0f172a">
        成功率与 95% Wilson 区间（仿真器：{simLabel}）
      </text>
      {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((t) => {
        const x = sx(t);
        return (
          <g key={t}>
            <line
              x1={x}
              y1={top}
              x2={x}
              y2={height - bottom}
              stroke={t === 0 ? "#cbd5e1" : "#eef2f7"}
              strokeDasharray={t === 0 ? undefined : "3 3"}
              strokeWidth={1}
            />
            <text x={x} y={height - bottom + 17} textAnchor="middle" fontSize={10} fill="#64748b">
              {t.toFixed(1)}
            </text>
          </g>
        );
      })}
      {rows.map((r, i) => {
        const y = top + i * rowH;
        const barW = Math.max(3, sx(r.rate) - left);
        return (
          <g key={r.policy}>
            <text x={left - 10} y={y + 18} textAnchor="end" fontSize={11} fontWeight={i < 3 ? 700 : 500} fill="#1e293b">
              {r.policy}
            </text>
            <rect x={left} y={y + 6} width={width - left - right} height={15} rx={5} fill="#f8fafc" />
            <rect x={left} y={y + 6} width={barW} height={15} rx={5} fill="url(#barGrad)" opacity={0.92} />
            <line x1={sx(r.ci_low)} y1={y + 13.5} x2={sx(r.ci_high)} y2={y + 13.5} stroke="#0f172a" strokeWidth={1.6} />
            <line x1={sx(r.ci_low)} y1={y + 9.5} x2={sx(r.ci_low)} y2={y + 17.5} stroke="#0f172a" strokeWidth={1.5} />
            <line x1={sx(r.ci_high)} y1={y + 9.5} x2={sx(r.ci_high)} y2={y + 17.5} stroke="#0f172a" strokeWidth={1.5} />
            <text x={sx(r.ci_high) + 8} y={y + 17.5} fontSize={10.5} fontWeight={600} fill="#334155">
              {r.rate.toFixed(3)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
