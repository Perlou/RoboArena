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

export function App() {
  const [tab, setTab] = useState<Tab>("leaderboard");
  const [tasks, setTasks] = useState<TaskOut[]>([]);
  const [ready, setReady] = useState<ReadyOut | null>(null);
  const [tokenInput, setTokenInput] = useState<string>(() => getStoredToken());
  const [authNotice, setAuthNotice] = useState<string | null>(null);
  const [reloadNonce, setReloadNonce] = useState(0);

  const loadMeta = useCallback(() => {
    setAuthNotice(null);
    Promise.all([fetchReady(), fetchTasks()])
      .then(([r, ts]) => {
        setReady(r);
        setTasks(ts);
      })
      .catch((e) => {
        if (e instanceof ApiError && e.authRequired) {
          setAuthNotice("服务已开启 API 令牌鉴权，请在下方填入有效令牌（通过 roboarena token create 签发）后点击保存。");
        } else {
          setAuthNotice(e instanceof Error ? e.message : "无法连接到 RoboArena 后端服务");
        }
      });
  }, []);

  useEffect(() => {
    loadMeta();
  }, [loadMeta, reloadNonce]);

  const handleSaveToken = () => {
    setStoredToken(tokenInput);
    setReloadNonce((n) => n + 1);
  };

  const handleClearToken = () => {
    setTokenInput("");
    setStoredToken("");
    setReloadNonce((n) => n + 1);
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-title">RoboArena</span>
          <span className="brand-sub">机器人策略神经仿真评测平台</span>
          {ready && (
            <span className="status-badge">
              {ready.status === "ready" ? "就绪" : "未就绪"} · {ready.device} · v{ready.version}
            </span>
          )}
        </div>
        <nav className="nav-tabs" aria-label="主导航">
          <button className={tab === "leaderboard" ? "tab active" : "tab"} onClick={() => setTab("leaderboard")}>
            排行榜
          </button>
          <button className={tab === "agreement" ? "tab active" : "tab"} onClick={() => setTab("agreement")}>
            一致性与诊断
          </button>
          <button className={tab === "teleop" ? "tab active" : "tab"} onClick={() => setTab("teleop")}>
            遥操作
          </button>
          <button className={tab === "chat" ? "tab active" : "tab"} onClick={() => setTab("chat")}>
            智能助手
          </button>
        </nav>
        <div className="token-bar">
          <input
            type="password"
            placeholder="API 令牌（鉴权开启时必填）"
            aria-label="API 令牌"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
          />
          <button className="btn-secondary" onClick={handleSaveToken}>
            保存令牌
          </button>
          {tokenInput && (
            <button className="btn-secondary" onClick={handleClearToken}>
              清除
            </button>
          )}
        </div>
      </header>

      {authNotice && (
        <div className="banner-auth" role="alert">
          {authNotice}
        </div>
      )}

      <main className="main-content" key={reloadNonce}>
        {tab === "leaderboard" && <LeaderboardPage tasks={tasks} onAuthError={setAuthNotice} />}
        {tab === "agreement" && <AgreementPage tasks={tasks} onAuthError={setAuthNotice} />}
        {tab === "teleop" && <TeleopPage tasks={tasks} />}
        {tab === "chat" && <ChatPage onAuthError={setAuthNotice} />}
      </main>
    </div>
  );
}
