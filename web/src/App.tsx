import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  fetchReady,
  fetchTasks,
  getStoredToken,
  setStoredToken,
  type ReadyOut,
  type TaskOut,
} from "./api/client";
import { AgreementPage } from "./pages/AgreementPage";
import { ChatPage } from "./pages/ChatPage";
import { LeaderboardPage } from "./pages/LeaderboardPage";
import { TeleopPage } from "./pages/TeleopPage";

type Tab = "leaderboard" | "agreement" | "teleop" | "chat";

function BrandIcon() {
  return (
    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
      <rect x="4" y="8" width="16" height="11" rx="3" />
      <path d="M12 4v4" />
      <circle cx="12" cy="3" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="9.2" cy="13.5" r="1.2" fill="currentColor" stroke="none" />
      <circle cx="14.8" cy="13.5" r="1.2" fill="currentColor" stroke="none" />
      <path d="M9 16.5h6" />
    </svg>
  );
}

function TabIcon({ kind }: { kind: Tab }) {
  if (kind === "leaderboard") {
    return (
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M4 20h16" />
        <rect x="6" y="11" width="3" height="9" rx="1" />
        <rect x="10.5" y="5" width="3" height="15" rx="1" />
        <rect x="15" y="8" width="3" height="12" rx="1" />
      </svg>
    );
  }
  if (kind === "agreement") {
    return (
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M3 3v18h18" />
        <path d="M7 15l4-4 3 3 5-6" />
      </svg>
    );
  }
  if (kind === "teleop") {
    return (
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <circle cx="12" cy="12" r="9" />
        <circle cx="12" cy="12" r="2.5" />
        <path d="M12 3v3M12 18v3M3 12h3M18 12h3" />
      </svg>
    );
  }
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M21 12a8 8 0 0 1-11.7 7.1L4 20l1-4.8A8 8 0 1 1 21 12z" />
    </svg>
  );
}

export function App() {
  const [tab, setTab] = useState<Tab>("leaderboard");
  const [tasks, setTasks] = useState<TaskOut[]>([]);
  const [ready, setReady] = useState<ReadyOut | null>(null);
  const [tokenInput, setTokenInput] = useState<string>(() => getStoredToken());
  const [tokenOpen, setTokenOpen] = useState<boolean>(false);
  const [authNotice, setAuthNotice] = useState<string | null>(null);
  const [reloadNonce, setReloadNonce] = useState(0);

  const handleAuthError = useCallback((msg: string) => {
    setAuthNotice(msg);
    setTokenOpen(true);
  }, []);

  const loadMeta = useCallback(() => {
    setAuthNotice(null);
    Promise.all([fetchReady(), fetchTasks()])
      .then(([r, ts]) => {
        setReady(r);
        setTasks(ts);
      })
      .catch((e) => {
        if (e instanceof ApiError && e.authRequired) {
          handleAuthError("服务已开启 API 令牌鉴权，请点击右上角「鉴权令牌」填入有效令牌（通过 roboarena token create 签发）后保存。");
        } else {
          setAuthNotice(e instanceof Error ? e.message : "无法连接到 RoboArena 后端服务");
        }
      });
  }, [handleAuthError]);

  useEffect(() => {
    loadMeta();
  }, [loadMeta, reloadNonce]);

  const handleSaveToken = () => {
    setStoredToken(tokenInput);
    setTokenOpen(false);
    setReloadNonce((n) => n + 1);
  };

  const handleClearToken = () => {
    setTokenInput("");
    setStoredToken("");
    setTokenOpen(false);
    setReloadNonce((n) => n + 1);
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <BrandIcon />
          </div>
          <div className="brand-text">
            <span className="brand-title">RoboArena</span>
            <span className="brand-sub">机器人策略神经仿真评测平台</span>
          </div>
          {ready && (
            <span className="status-badge">
              <span className={`status-dot ${ready.status === "ready" ? "" : "warn"}`} />
              {ready.status === "ready" ? "就绪" : "未就绪"} · {ready.device} · v{ready.version}
            </span>
          )}
        </div>

        <nav className="nav-tabs" aria-label="主导航">
          <button className={tab === "leaderboard" ? "tab active" : "tab"} onClick={() => setTab("leaderboard")}>
            <TabIcon kind="leaderboard" />
            排行榜
          </button>
          <button className={tab === "agreement" ? "tab active" : "tab"} onClick={() => setTab("agreement")}>
            <TabIcon kind="agreement" />
            一致性与诊断
          </button>
          <button className={tab === "teleop" ? "tab active" : "tab"} onClick={() => setTab("teleop")}>
            <TabIcon kind="teleop" />
            遥操作
          </button>
          <button className={tab === "chat" ? "tab active" : "tab"} onClick={() => setTab("chat")}>
            <TabIcon kind="chat" />
            智能助手
          </button>
        </nav>

        <div className="topbar-right">
          <button
            className={`token-trigger ${tokenInput ? "has-token" : ""}`}
            onClick={() => setTokenOpen((v) => !v)}
            aria-expanded={tokenOpen}
          >
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <rect x="4" y="11" width="16" height="10" rx="2" />
              <path d="M8 11V7a4 4 0 0 1 8 0v4" />
            </svg>
            {tokenInput ? "令牌已配置" : "鉴权令牌"}
          </button>
          {tokenOpen && (
            <div className="token-popover">
              <div className="token-popover-title">API 访问令牌（鉴权开启时必填）</div>
              <div className="token-bar">
                <input
                  type="password"
                  placeholder="输入 ra_... 令牌"
                  aria-label="API 令牌"
                  value={tokenInput}
                  onChange={(e) => setTokenInput(e.target.value)}
                />
              </div>
              <div className="btn-group" style={{ justifyContent: "flex-end" }}>
                {tokenInput && (
                  <button className="btn-secondary btn-sm" onClick={handleClearToken}>
                    清除
                  </button>
                )}
                <button className="btn-primary btn-sm" onClick={handleSaveToken}>
                  保存并刷新
                </button>
              </div>
            </div>
          )}
        </div>
      </header>

      {authNotice && (
        <div className="banner-auth" role="alert">
          {authNotice}
        </div>
      )}

      <main className="main-content" key={reloadNonce}>
        {tab === "leaderboard" && <LeaderboardPage tasks={tasks} onAuthError={handleAuthError} />}
        {tab === "agreement" && <AgreementPage tasks={tasks} onAuthError={handleAuthError} />}
        {tab === "teleop" && <TeleopPage tasks={tasks} />}
        {tab === "chat" && <ChatPage onAuthError={handleAuthError} />}
      </main>
    </div>
  );
}
