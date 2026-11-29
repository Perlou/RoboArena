import { useState } from "react";
import { ApiError, sendChat, type ChatTurnOut } from "../api/client";

interface Props {
  onAuthError: (msg: string) => void;
}

interface ChatItem {
  id: number;
  user: string;
  turn?: ChatTurnOut;
  error?: string;
}

const EXAMPLES = [
  "列出当前已登记的世界模型及一步预测误差",
  "查看主评测集上的策略排行榜前 5 名",
  "查询 wm-latent 在 20 步上的排序一致性",
  "查看数据集的概况与切分回合数",
];

/** 平台智能助手页（v0.4）：对接 POST /api/chat，展示工具调用轨迹与数字归因校验徽章。 */
export function ChatPage({ onAuthError }: Props) {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [items, setItems] = useState<ChatItem[]>([]);
  const [input, setInput] = useState<string>("");
  const [confirm, setConfirm] = useState<boolean>(false);
  const [sending, setSending] = useState<boolean>(false);

  const submitMessage = async (text: string) => {
    const clean = text.trim();
    if (!clean || sending) return;
    const itemId = Date.now();
    setInput("");
    setSending(true);
    setItems((prev) => [...prev, { id: itemId, user: clean }]);
    try {
      const turn = await sendChat({
        message: clean,
        session_id: sessionId,
        confirm,
      });
      setSessionId(turn.session_id);
      setItems((prev) => prev.map((it) => (it.id === itemId ? { ...it, turn } : it)));
    } catch (e) {
      if (e instanceof ApiError && e.authRequired) {
        onAuthError(e.message);
      }
      const msg = e instanceof Error ? e.message : String(e);
      setItems((prev) => prev.map((it) => (it.id === itemId ? { ...it, error: msg } : it)));
    } finally {
      setSending(false);
    }
  };

  const resetSession = () => {
    setSessionId(null);
    setItems([]);
  };

  return (
    <div className="page-stack">
      <section className="card controls-row" style={{ justifyContent: "space-between" }}>
        <div>
          <h3 style={{ marginBottom: 4 }}>平台智能助手（权限分级 + 数字归因校验）</h3>
          <div className="muted">
            {sessionId ? `当前会话：${sessionId}` : "尚未开启会话（支持查询策略、世界模型、一致性与开环诊断）"}
          </div>
        </div>
        <div className="controls-row">
          <label className="checkbox-label">
            <input type="checkbox" checked={confirm} onChange={(e) => setConfirm(e.target.checked)} />
            预授权高危确认操作（仅可写令牌生效）
          </label>
          <button className="btn-secondary" onClick={resetSession} disabled={sending}>
            新建对话
          </button>
        </div>
      </section>

      <section className="card chat-examples">
        <span className="muted">快捷提问：</span>
        {EXAMPLES.map((ex) => (
          <button key={ex} className="btn-secondary chip-btn" disabled={sending} onClick={() => submitMessage(ex)}>
            {ex}
          </button>
        ))}
      </section>

      <section className="card chat-history">
        {items.length === 0 ? (
          <p className="muted">
            输入问题或点击上方快捷提问开始对话。后台需要本地 Ollama（或配置的大模型接口）在线。
          </p>
        ) : (
          items.map((item) => (
            <div key={item.id} className="chat-turn">
              <div className="chat-bubble chat-user">
                <div className="chat-role">你</div>
                <div>{item.user}</div>
              </div>

              {!item.turn && !item.error && <div className="muted">助手正在思考并调用工具…</div>}

              {item.error && <div className="banner-error">{item.error}</div>}

              {item.turn && (
                <div className="chat-bubble chat-assistant">
                  <div className="chat-meta-row">
                    <span className="chat-role">助手（{item.turn.model}）</span>
                    <span className={`pill ${item.turn.verdict.ok ? "pill-done" : "pill-failed"}`}>
                      {item.turn.verdict.ok
                        ? `数字校验通过（${item.turn.verdict.mentions} 处）`
                        : `发现未证实数字：${item.turn.verdict.unsupported.join("、")}`}
                    </span>
                    <span className="muted">
                      {item.turn.steps} 步 ｜ {item.turn.tokens_in}/{item.turn.tokens_out} tok ｜{" "}
                      {item.turn.latency_ms.toFixed(0)} ms
                    </span>
                  </div>

                  {item.turn.events.length > 0 && (
                    <div className="tool-events">
                      {item.turn.events.map((ev) => (
                        <details key={ev.call_id} className="tool-event-item">
                          <summary>
                            <code>{ev.name}</code>
                            <span className={`pill ${ev.status === "ok" ? "pill-done" : "pill-failed"}`}>
                              {ev.status}
                            </span>
                            <span className="muted">{JSON.stringify(ev.args)}</span>
                          </summary>
                          <pre className="tool-obs">{JSON.stringify(ev.observation, null, 2)}</pre>
                        </details>
                      ))}
                    </div>
                  )}

                  <div className="chat-answer">{item.turn.answer}</div>
                </div>
              )}
            </div>
          ))
        )}
      </section>

      <section className="card">
        <form
          className="chat-input-row"
          onSubmit={(e) => {
            e.preventDefault();
            void submitMessage(input);
          }}
        >
          <input
            type="text"
            className="chat-input"
            placeholder="例如：对比 wm-latent 与 wm-diff 的排序一致性，或查看排行榜前三名…"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={sending}
          />
          <button type="submit" className="btn-primary" disabled={sending || !input.trim()}>
            {sending ? "发送中…" : "发送"}
          </button>
        </form>
      </section>
    </div>
  );
}
