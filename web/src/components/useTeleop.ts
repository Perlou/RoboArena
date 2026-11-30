import { useCallback, useEffect, useRef, useState } from "react";
import { getStoredToken } from "../api/client";
import { computeFps, parseBinaryFrame } from "./chartMath";

export interface TeleopReady {
  session: string;
  task?: string;
  hz: number;
  frame: [number, number];
  action_low: number[];
  action_high: number[];
}

export interface TeleopFrameStats {
  seq: number;
  step: number;
  progress: number;
  realProgress: number | null;
  msModel: number;
  msEncode: number;
  msTotal: number;
  fps: number;
}

export interface TeleopState {
  status: "idle" | "connecting" | "running" | "error";
  error: string | null;
  ready: TeleopReady | null;
  stats: TeleopFrameStats | null;
  neuralUrl: string | null;
  realUrl: string | null;
}

export function buildTeleopWsUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/teleop`;
}

export function buildTeleopSubprotocols(token: string): string[] | undefined {
  const clean = token.trim();
  return clean ? [`bearer.${clean}`] : undefined;
}

/** 管理 /ws/teleop 的连接、鉴权子协议、双通道 PNG 解码与延迟统计（FR-U3、FR-U4）。 */
export function useTeleop() {
  const [state, setState] = useState<TeleopState>({
    status: "idle",
    error: null,
    ready: null,
    stats: null,
    neuralUrl: null,
    realUrl: null,
  });

  const wsRef = useRef<WebSocket | null>(null);
  const seqRef = useRef(0);
  const timestampsRef = useRef<number[]>([]);
  const urlsRef = useRef<{ neural: string | null; real: string | null }>({ neural: null, real: null });

  const revokeUrl = (key: "neural" | "real") => {
    const old = urlsRef.current[key];
    if (old) {
      URL.revokeObjectURL(old);
      urlsRef.current[key] = null;
    }
  };

  const stop = useCallback(() => {
    const ws = wsRef.current;
    wsRef.current = null;
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      ws.close();
    }
    timestampsRef.current = [];
    setState((prev) => ({ ...prev, status: "idle" }));
  }, []);

  useEffect(() => {
    return () => {
      stop();
      revokeUrl("neural");
      revokeUrl("real");
    };
  }, [stop]);

  const start = useCallback(
    (opts: { worldmodel: string; compareReal: boolean; initIndex: number | null; suite?: string; task?: string }) => {
      stop();
      revokeUrl("neural");
      revokeUrl("real");
      seqRef.current = 0;
      timestampsRef.current = [];
      setState({ status: "connecting", error: null, ready: null, stats: null, neuralUrl: null, realUrl: null });

      const token = getStoredToken();
      const protocols = buildTeleopSubprotocols(token);
      const ws = protocols ? new WebSocket(buildTeleopWsUrl(), protocols) : new WebSocket(buildTeleopWsUrl());
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onopen = () => {
        ws.send(
          JSON.stringify({
            type: "start",
            task: opts.task,
            worldmodel: opts.worldmodel,
            compare_real: opts.compareReal,
            init: opts.initIndex,
            suite: opts.suite,
          })
        );
      };

      ws.onmessage = (ev) => {
        if (typeof ev.data === "string") {
          const msg = JSON.parse(ev.data) as Record<string, unknown>;
          if (msg.type === "ready") {
            setState((prev) => ({
              ...prev,
              status: "running",
              error: null,
              ready: {
                session: String(msg.session ?? ""),
                task: msg.task ? String(msg.task) : undefined,
                hz: Number(msg.hz ?? 10),
                frame: (msg.frame as [number, number]) ?? [96, 96],
                action_low: (msg.action_low as number[]) ?? [0, 0],
                action_high: (msg.action_high as number[]) ?? [1, 1],
              },
            }));
          } else if (msg.type === "frame") {
            const now = performance.now();
            const ts = timestampsRef.current;
            ts.push(now);
            if (ts.length > 20) {
              ts.shift();
            }
            const ms = (msg.ms as Record<string, number> | undefined) ?? {};
            setState((prev) => ({
              ...prev,
              stats: {
                seq: Number(msg.seq ?? 0),
                step: Number(msg.step ?? 0),
                progress: Number(msg.progress ?? 0),
                realProgress: msg.real_progress === null || msg.real_progress === undefined ? null : Number(msg.real_progress),
                msModel: Number(ms.model ?? 0),
                msEncode: Number(ms.encode ?? 0),
                msTotal: Number(ms.total ?? 0),
                fps: computeFps(ts),
              },
            }));
          } else if (msg.type === "error") {
            setState((prev) => ({ ...prev, status: "error", error: String(msg.message ?? "遥操作报错") }));
          }
          return;
        }

        if (ev.data instanceof ArrayBuffer) {
          const parsed = parseBinaryFrame(ev.data);
          if (!parsed) {
            return;
          }
          const copy = new Uint8Array(parsed.pngBytes.byteLength);
          copy.set(parsed.pngBytes);
          const url = URL.createObjectURL(new Blob([copy], { type: "image/png" }));
          if (parsed.channel === 0) {
            revokeUrl("neural");
            urlsRef.current.neural = url;
            setState((prev) => ({ ...prev, neuralUrl: url }));
          } else if (parsed.channel === 1) {
            revokeUrl("real");
            urlsRef.current.real = url;
            setState((prev) => ({ ...prev, realUrl: url }));
          }
        }
      };

      ws.onerror = () => {
        setState((prev) => ({ ...prev, status: "error", error: "WebSocket 连接失败，请检查服务状态或令牌权限（需可写角色）" }));
      };

      ws.onclose = (ev) => {
        if (wsRef.current !== ws) {
          return;
        }
        wsRef.current = null;
        if (ev.code === 4401 || ev.code === 4403) {
          setState((prev) => ({ ...prev, status: "error", error: "遥操作需要可写（write）API 令牌，请在顶部填入后重试" }));
        } else if (ev.code === 4429) {
          setState((prev) => ({ ...prev, status: "error", error: "同时在线的遥操作会话数已达上限（HTTP 429）" }));
        } else {
          setState((prev) => (prev.status === "error" ? prev : { ...prev, status: "idle" }));
        }
      };
    },
    [stop]
  );

  const sendAction = useCallback((action: number[]) => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return;
    }
    seqRef.current += 1;
    ws.send(JSON.stringify({ type: "action", a: action, seq: seqRef.current }));
  }, []);

  const reset = useCallback(() => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return;
    }
    ws.send(JSON.stringify({ type: "reset" }));
  }, []);

  return { state, start, stop, sendAction, reset };
}
