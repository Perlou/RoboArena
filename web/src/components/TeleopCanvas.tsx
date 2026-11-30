import { useEffect, useRef } from "react";
import { actionToCanvasPoint, canvasPointToAction } from "./chartMath";

interface Props {
  label: string;
  imageUrl: string | null;
  frameSize: [number, number];
  actionLow?: readonly number[];
  actionHigh?: readonly number[];
  interactive?: boolean;
  hoverFollow?: boolean;
  targetAction?: readonly number[] | null;
  onAction?: (action: number[]) => void;
  onWheelDelta?: (deltaY: number) => void;
}

/** 像素画布（关闭平滑以保留像素感，支持目标动作十字准星叠加、悬停跟随与滚轮微调高度）。 */
export function TeleopCanvas({
  label,
  imageUrl,
  frameSize,
  actionLow,
  actionHigh,
  interactive = false,
  hoverFollow = false,
  targetAction = null,
  onAction,
  onWheelDelta,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const drawFrame = () => {
    const canvas = canvasRef.current;
    const img = imgRef.current;
    if (!canvas || !img) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    if (targetAction && actionLow && actionHigh) {
      const pt = actionToCanvasPoint(targetAction, canvas.width, canvas.height, actionLow, actionHigh);
      ctx.save();
      ctx.strokeStyle = "rgba(37, 99, 235, 0.92)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 9, 0, Math.PI * 2);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(pt.x - 14, pt.y);
      ctx.lineTo(pt.x + 14, pt.y);
      ctx.moveTo(pt.x, pt.y - 14);
      ctx.lineTo(pt.x, pt.y + 14);
      ctx.stroke();
      ctx.restore();
    }
  };

  useEffect(() => {
    if (!imageUrl) {
      imgRef.current = null;
      return;
    }
    const img = new Image();
    img.onload = () => {
      imgRef.current = img;
      drawFrame();
    };
    img.src = imageUrl;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [imageUrl]);

  useEffect(() => {
    drawFrame();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [targetAction, frameSize[0], frameSize[1]]);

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
          if (hoverFollow || draggingRef.current || e.buttons > 0) {
            emitPoint(e.clientX, e.clientY);
          }
        }}
        onPointerUp={() => {
          draggingRef.current = false;
        }}
        onPointerLeave={() => {
          draggingRef.current = false;
        }}
        onWheel={(e) => {
          if (interactive && onWheelDelta) {
            e.preventDefault();
            onWheelDelta(e.deltaY);
          }
        }}
      />
      {!imageUrl && <div className="canvas-placeholder">点击「启动会话」开始遥操作</div>}
    </div>
  );
}
