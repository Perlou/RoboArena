/**
 * 后端 API 封装（FR-U7、FR-U9）：全部接口类型直接取自 OpenAPI 生成的 schema.d.ts，不手写接口结构。
 */

import type { components } from "./schema";

export type TaskOut = components["schemas"]["TaskOut"];
export type ArtifactOut = components["schemas"]["ArtifactOut"];
export type SuiteOut = components["schemas"]["SuiteOut"];
export type LeaderboardOut = components["schemas"]["LeaderboardOut"];
export type LeaderboardRowOut = components["schemas"]["LeaderboardRowOut"];
export type AgreementOut = components["schemas"]["AgreementOut"];
export type PolicyPointOut = components["schemas"]["PolicyPointOut"];
export type MetricAgreementOut = components["schemas"]["MetricAgreementOut"];
export type OpenLoopOut = components["schemas"]["OpenLoopOut"];
export type OpenLoopPointOut = components["schemas"]["OpenLoopPointOut"];
export type WorldModelCompareRowOut = components["schemas"]["WorldModelCompareRowOut"];
export type WorldModelCompareOut = components["schemas"]["WorldModelCompareOut"];
export type EpisodeReplayOut = components["schemas"]["EpisodeReplayOut"];
export type JobOut = components["schemas"]["JobOut"];
export type CreateEvalJobIn = components["schemas"]["CreateEvalJobIn"];
export type ReadyOut = components["schemas"]["ReadyOut"];
export type ChatRequestIn = components["schemas"]["ChatRequestIn"];
export type ChatTurnOut = components["schemas"]["ChatTurnOut"];
export type ChatSessionOut = components["schemas"]["ChatSessionOut"];
export type ToolEventOut = components["schemas"]["ToolEventOut"];
export type VerdictOut = components["schemas"]["VerdictOut"];

const TOKEN_KEY = "roboarena_api_token";

export function getStoredToken(): string {
  try {
    return window.localStorage.getItem(TOKEN_KEY) ?? "";
  } catch {
    return "";
  }
}

export function setStoredToken(token: string): void {
  try {
    const clean = token.trim();
    if (clean) {
      window.localStorage.setItem(TOKEN_KEY, clean);
    } else {
      window.localStorage.removeItem(TOKEN_KEY);
    }
  } catch {
    // 隐私模式等场景忽略持久化错误
  }
}

export class ApiError extends Error {
  status: number;
  authRequired: boolean;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.authRequired = status === 401 || status === 403;
  }
}

export function isAbortError(err: unknown): boolean {
  return err instanceof DOMException
    ? err.name === "AbortError"
    : err instanceof Error && err.name === "AbortError";
}

export async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const token = getStoredToken();
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const resp = await fetch(path, { ...init, headers });
  if (!resp.ok) {
    let detail = `请求失败（HTTP ${resp.status}）`;
    try {
      const body = (await resp.json()) as { detail?: unknown };
      if (typeof body.detail === "string" && body.detail) {
        detail = body.detail;
      }
    } catch {
      // 保持默认错误信息
    }
    throw new ApiError(resp.status, detail);
  }
  return (await resp.json()) as T;
}

function query(params: Record<string, string | number | undefined>): string {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== "") {
      qs.set(k, String(v));
    }
  }
  const s = qs.toString();
  return s ? `?${s}` : "";
}

export const fetchReady = (signal?: AbortSignal) => apiFetch<ReadyOut>("/api/health/ready", { signal });
export const fetchTasks = (signal?: AbortSignal) => apiFetch<TaskOut[]>("/api/tasks", { signal });
export const fetchArtifacts = (task?: string, kind?: "policy" | "worldmodel", signal?: AbortSignal) =>
  apiFetch<ArtifactOut[]>(`/api/artifacts${query({ task, kind })}`, { signal });
export const fetchSuites = (task?: string, signal?: AbortSignal) =>
  apiFetch<SuiteOut[]>(`/api/suites${query({ task })}`, { signal });
export const fetchLeaderboard = (
  params: { task?: string; suite?: string; sim?: string },
  signal?: AbortSignal
) => apiFetch<LeaderboardOut>(`/api/leaderboard${query(params)}`, { signal });
export const fetchAgreement = (
  params: { worldmodel: string; task?: string; suite?: string; max_steps?: number },
  signal?: AbortSignal
) => apiFetch<AgreementOut>(`/api/agreement${query(params)}`, { signal });
export const fetchCompareWorldModels = (
  params: { task?: string; suite?: string; max_steps?: number },
  signal?: AbortSignal
) => apiFetch<WorldModelCompareOut>(`/api/compare_worldmodels${query(params)}`, { signal });
export const fetchOpenLoop = (
  params: { worldmodel: string; task?: string; horizon?: number; n_episodes?: number },
  signal?: AbortSignal
) => apiFetch<OpenLoopOut>(`/api/openloop${query(params)}`, { signal });
export const fetchReplay = (
  params: { policy: string; worldmodel?: string; task?: string; suite?: string; init_index?: number; max_steps?: number },
  signal?: AbortSignal
) => apiFetch<EpisodeReplayOut>(`/api/replay${query(params)}`, { signal });
export const fetchJobs = (limit = 20, signal?: AbortSignal) =>
  apiFetch<JobOut[]>(`/api/jobs${query({ limit })}`, { signal });
export const submitEvalJob = (body: CreateEvalJobIn) =>
  apiFetch<JobOut>("/api/jobs", { method: "POST", body: JSON.stringify(body) });
export const sendChat = (body: ChatRequestIn, signal?: AbortSignal) =>
  apiFetch<ChatTurnOut>("/api/chat", { method: "POST", body: JSON.stringify(body), signal });
export const fetchChatSession = (sessionId: string, signal?: AbortSignal) =>
  apiFetch<ChatSessionOut>(`/api/chat/${encodeURIComponent(sessionId)}`, { signal });
