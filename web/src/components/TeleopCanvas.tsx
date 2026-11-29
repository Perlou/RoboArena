import { useEffect, useRef } from "react";
import { canvasPointToAction } from "./chartMath";

interface Props {
  label: string;
  imageUrl: string | null;
  frameSize: [number, number];
  actionLow?: readonly number[];
  actionHigh?: readonly number[];
  interactive?: boolean;
  onAction?: (action: number[]) => void;
}

/** 像素画布（关闭平滑以保留像素感，架构 9.3/9.4 节）。 */
export function TeleopCanvas({
  label,
  imageUrl,
  frameSize,
  actionLow,
  actionHigh,
  interactive = false,
  onAction,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !imageUrl) {
      return;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return;
    }
    const img = new Image();
    img.onload = () => {
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    };
    img.src = imageUrl;
  }, [imageUrl]);

  const emitPoint = (clientX: number, clientY: number) => {
    if (!interactive || !onAction || !actionLow || !actionHigh || !canvasRef.current) {
      return;
    }
    const rect = canvasRef.current.getBoundingClientRect();
    onAction(canvasPointToAction(clientX, clientY, rect, actionLow, actionHigh));
  };

  return (
    <div className="teleop-canvas-box">
      <div className="teleop-canvas-label">{label}</div>
      <canvas
        ref={canvasRef}
        width={frameSize[1] * 3}
        height={frameSize[0] * 3}
        className={`teleop-canvas ${interactive ? "interactive" : ""}`}
        onPointerDown={(e) => {
          draggingRef.current = true;
          emitPoint(e.clientX, e.clientY);
        }}
        onPointerMove={(e) => {
          if (draggingRef.current || e.buttons > 0) {
            emitPoint(e.clientX, e.clientY);
          }
        }}
        onPointerUp={() => {
          draggingRef.current = false;
        }}
        onPointerLeave={() => {
          draggingRef.current = false;
        }}
      />
      {!imageUrl && <div className="canvas-placeholder">点击「启动会话」开始遥操作</div>}
    </div>
  );
}
