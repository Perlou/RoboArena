/**
 * 图表坐标变换、遥操作鼠标映射、默认模型选择、二进制帧解析与帧率统计（纯函数，带 Vitest 单元测试）。
 */

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function linearScale(
  value: number,
  domainMin: number,
  domainMax: number,
  rangeMin: number,
  rangeMax: number
): number {
  if (domainMax === domainMin) {
    return (rangeMin + rangeMax) / 2;
  }
  const t = clamp((value - domainMin) / (domainMax - domainMin), 0, 1);
  return rangeMin + t * (rangeMax - rangeMin);
}

export interface RectLike {
  left: number;
  top: number;
  width: number;
  height: number;
}

/** 将画布上的鼠标坐标按任务的 [actionLow, actionHigh] 线性映射为动作向量。 */
export function canvasPointToAction(
  clientX: number,
  clientY: number,
  rect: RectLike,
  actionLow: readonly number[],
  actionHigh: readonly number[]
): number[] {
  const nx = rect.width > 0 ? clamp((clientX - rect.left) / rect.width, 0, 1) : 0.5;
  const ny = rect.height > 0 ? clamp((clientY - rect.top) / rect.height, 0, 1) : 0.5;
  return actionLow.map((lo, idx) => {
    const hi = actionHigh[idx] ?? lo;
    const norm = idx === 0 ? nx : idx === 1 ? ny : 0.5;
    return lo + norm * (hi - lo);
  });
}

/** 将动作向量映射回画布像素坐标，用于绘制目标十字准星（v0.4）。 */
export function actionToCanvasPoint(
  action: readonly number[],
  width: number,
  height: number,
  actionLow: readonly number[],
  actionHigh: readonly number[]
): { x: number; y: number } {
  const x = linearScale(action[0] ?? 0, actionLow[0] ?? 0, actionHigh[0] ?? 1, 0, width);
  const y = linearScale(action[1] ?? 0, actionLow[1] ?? 0, actionHigh[1] ?? 1, 0, height);
  return { x, y };
}

/** 从世界模型列表中挑选默认展示项：优先非训练中途快照（不含 -step）的最新模型（v0.4）。 */
export function pickDefaultWorldModel(items: readonly { name: string }[]): string {
  if (items.length === 0) {
    return "";
  }
  const nonSnapshots = items.filter((w) => !/-step\d+$/i.test(w.name));
  if (nonSnapshots.length > 0) {
    // 优先正式基线 wm-latent 或最新登记的非快照模型
    const preferred = nonSnapshots.find((w) => w.name === "wm-latent") ?? nonSnapshots[nonSnapshots.length - 1];
    return preferred.name;
  }
  return items[items.length - 1].name;
}

/** 解析后端遥操作二进制帧：第 0 字节为通道号（0 神经，1 真实），后续为 PNG 字节流。 */
export function parseBinaryFrame(buffer: ArrayBuffer): { channel: number; pngBytes: Uint8Array } | null {
  if (buffer.byteLength < 2) {
    return null;
  }
  const view = new Uint8Array(buffer);
  return {
    channel: view[0],
    pngBytes: view.slice(1),
  };
}

/** 由最近若干帧到达的时间戳（毫秒）计算实测帧率（Hz）。 */
export function computeFps(timestampsMs: readonly number[]): number {
  if (timestampsMs.length < 2) {
    return 0;
  }
  const span = timestampsMs[timestampsMs.length - 1] - timestampsMs[0];
  if (span <= 0) {
    return 0;
  }
  return ((timestampsMs.length - 1) * 1000) / span;
}

export function formatNum(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || Number.isNaN(v)) {
    return "—";
  }
  return v.toFixed(digits);
}

export function formatCi(pair: readonly (number | null)[] | undefined, digits = 3): string {
  if (!pair || pair.length < 2 || pair[0] === null || pair[1] === null) {
    return "—";
  }
  return `[${pair[0].toFixed(digits)}, ${pair[1].toFixed(digits)}]`;
}
