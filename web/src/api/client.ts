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
export type JobOut = components["schemas"]["JobOut"];
export type CreateEvalJobIn = components["schemas"]["CreateEvalJobIn"];
export type ReadyOut = components["schemas"]["ReadyOut"];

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

export const fetchReady = () => apiFetch<ReadyOut>("/api/health/ready");
export const fetchTasks = () => apiFetch<TaskOut[]>("/api/tasks");
export const fetchArtifacts = (task?: string, kind?: "policy" | "worldmodel") =>
  apiFetch<ArtifactOut[]>(`/api/artifacts${query({ task, kind })}`);
export const fetchSuites = (task?: string) => apiFetch<SuiteOut[]>(`/api/suites${query({ task })}`);
export const fetchLeaderboard = (params: { task?: string; suite?: string; sim?: string }) =>
  apiFetch<LeaderboardOut>(`/api/leaderboard${query(params)}`);
export const fetchAgreement = (params: {
  worldmodel: string;
  task?: string;
  suite?: string;
  max_steps?: number;
}) => apiFetch<AgreementOut>(`/api/agreement${query(params)}`);
export const fetchOpenLoop = (params: {
  worldmodel: string;
  task?: string;
  horizon?: number;
  n_episodes?: number;
}) => apiFetch<OpenLoopOut>(`/api/openloop${query(params)}`);
export const fetchJobs = (limit = 20) => apiFetch<JobOut[]>(`/api/jobs${query({ limit })}`);
export const submitEvalJob = (body: CreateEvalJobIn) =>
  apiFetch<JobOut>("/api/jobs", { method: "POST", body: JSON.stringify(body) });
