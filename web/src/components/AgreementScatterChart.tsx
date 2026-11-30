import { useState } from "react";
import type { AgreementOut } from "../api/client";
import { linearScale } from "./chartMath";

interface Props {
  agreement: AgreementOut;
  metric: "max_progress" | "success_rate";
}

/** 真实 vs 神经仿真器散点图（带 95% Wilson 误差线、理想对角参考线与柔和网格，纯 SVG）。 */
export function AgreementScatterChart({ agreement, metric }: Props) {
  const [hovered, setHovered] = useState<string | null>(null);
  const width = 540;
  const height = 400;
  const left = 64;
  const right = 26;
  const top = 40;
  const bottom = 52;

  const isSr = metric === "success_rate";
  const sx = (v: number) => linearScale(v, 0, 1, left, width - right);
  const sy = (v: number) => linearScale(v, 0, 1, height - bottom, top);

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart-svg" role="img" aria-label="一致性散点图">
      <text x={left} y={22} fontSize={13} fontWeight={700} fill="#0f172a">
        {isSr ? "成功率对比" : "平均最大进度对比"}（real vs {agreement.worldmodel}，M={agreement.n_policies}）
      </text>
      <rect x={left} y={top} width={width - left - right} height={height - top - bottom} rx={6} fill="#fafcff" />
      {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((t) => (
        <g key={t}>
          <line
            x1={left}
            y1={sy(t)}
            x2={width - right}
            y2={sy(t)}
            stroke={t === 0 ? "#cbd5e1" : "#eef2f7"}
            strokeDasharray={t === 0 ? undefined : "3 3"}
            strokeWidth={1}
          />
          <line
            x1={sx(t)}
            y1={top}
            x2={sx(t)}
            y2={height - bottom}
            stroke={t === 0 ? "#cbd5e1" : "#eef2f7"}
            strokeDasharray={t === 0 ? undefined : "3 3"}
            strokeWidth={1}
          />
          <text x={left - 8} y={sy(t) + 4} textAnchor="end" fontSize={10} fill="#64748b">
            {t.toFixed(1)}
          </text>
          <text x={sx(t)} y={height - bottom + 17} textAnchor="middle" fontSize={10} fill="#64748b">
            {t.toFixed(1)}
          </text>
        </g>
      ))}
      <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke="#94a3b8" strokeDasharray="5 4" strokeWidth={1.3} />

      <text x={(left + width - right) / 2} y={height - 12} textAnchor="middle" fontSize={11} fontWeight={600} fill="#475569">
        真实仿真器（real）{isSr ? "成功率" : "平均最大进度"}
      </text>
      <text
        x={18}
        y={(top + height - bottom) / 2}
        transform={`rotate(-90 18 ${(top + height - bottom) / 2})`}
        textAnchor="middle"
        fontSize={11}
        fontWeight={600}
        fill="#475569"
      >
        神经仿真器（{agreement.worldmodel}）{isSr ? "成功率" : "平均最大进度"}
      </text>

      {agreement.points.map((pt) => {
        const xv = isSr ? pt.real_rate : pt.real_max_progress;
        const yv = isSr ? pt.sim_rate : pt.sim_max_progress;
        const cx = sx(xv);
        const cy = sy(yv);
        const active = hovered === pt.policy;
        return (
          <g
            key={pt.policy}
            onMouseEnter={() => setHovered(pt.policy)}
            onMouseLeave={() => setHovered(null)}
            style={{ cursor: "pointer" }}
          >
            {isSr && (
              <>
                <line x1={sx(pt.real_ci_low)} y1={cy} x2={sx(pt.real_ci_high)} y2={cy} stroke="#a5b4fc" strokeWidth={1.6} />
                <line x1={cx} y1={sy(pt.sim_ci_low)} x2={cx} y2={sy(pt.sim_ci_high)} stroke="#a5b4fc" strokeWidth={1.6} />
              </>
            )}
            <circle
              cx={cx}
              cy={cy}
              r={active ? 6.5 : 5}
              fill={active ? "#f43f5e" : "#4f46e5"}
              stroke="#ffffff"
              strokeWidth={1.6}
            />
            <text
              x={cx + 7}
              y={cy - 5}
              fontSize={active ? 11 : 9.5}
              fontWeight={active ? 700 : 500}
              fill={active ? "#0f172a" : "#334155"}
            >
              {pt.policy}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
