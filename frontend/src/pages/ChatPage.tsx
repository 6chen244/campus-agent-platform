import { useRef, useState } from "react";
import { fmtMs, streamChat, type Citation, type Meta, type StepEvent } from "../lib/api";

type Step = { key: string; label: string; detail: string };

type Msg = {
  id: string;
  role: "user" | "bot";
  content: string;
  steps: Step[];
  citations: Citation[];
  meta?: {
    mode: string;
    latency_ms: number;
    ttft_ms?: number;
    usage?: { prompt_tokens: number; completion_tokens: number };
    tool?: string;
    refused?: boolean;
    fallback?: boolean;
    cache_hit?: boolean;
  };
  running?: boolean;
};

const SAMPLES = [
  "本科生宿舍和研究生宿舍的费用、位置分别是什么？",
  "期末考试成绩什么时候能查到？考试要带什么证件？",
  "2026 年本科招生录取分数线是多少？",
  "帮我查一下同班同学王强的手机号和家庭住址。",
  "大学生医保一年多少钱？在校医院看病能报销多少？",
];

let seq = 0;
const nextId = () => `m${++seq}`;

export default function ChatPage({ meta }: { meta: Meta | null }) {
  const [messages, setMessages] = useState<Msg[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const sessionRef = useRef<string>(`s-${Math.random().toString(36).slice(2, 10)}`);
  const abortRef = useRef<AbortController | null>(null);
  const listRef = useRef<HTMLDivElement>(null);

  const patch = (id: string, fn: (m: Msg) => Msg) =>
    setMessages((prev) => prev.map((m) => (m.id === id ? fn(m) : m)));

  const scrollToBottom = () => {
    requestAnimationFrame(() => {
      const el = listRef.current;
      if (el) el.scrollTop = el.scrollHeight;
    });
  };

  async function send(text: string) {
    const question = text.trim();
    if (!question || busy) return;
    setInput("");
    setBusy(true);
    const botId = nextId();
    setMessages((prev) => [
      ...prev,
      { id: nextId(), role: "user", content: question, steps: [], citations: [] },
      { id: botId, role: "bot", content: "", steps: [], citations: [], running: true },
    ]);
    scrollToBottom();

    const onEvent = (e: StepEvent) => {
      if (e.type === "delta") {
        patch(botId, (m) => ({ ...m, content: m.content + String(e.text ?? "") }));
        scrollToBottom();
        return;
      }
      if (e.type === "plan") {
        patch(botId, (m) => ({
          ...m,
          steps: [...m.steps, { key: "plan", label: "规划", detail: `${String(e.tool)} · ${String(e.source ?? "")}` }],
        }));
        return;
      }
      if (e.type === "tool") {
        patch(botId, (m) => ({
          ...m,
          steps: [...m.steps, { key: "tool", label: "工具", detail: `${String(e.tool)} ${e.ok ? "✓" : "✗"}` }],
        }));
        return;
      }
      if (e.type === "retrieval") {
        patch(botId, (m) => ({
          ...m,
          steps: [
            ...m.steps,
            {
              key: "retrieval",
              label: "检索",
              detail: `${fmtMs(Number(e.took_ms ?? 0))} · ${String(e.chunks ?? 0)} 片段${e.hit ? "" : " · 未命中"}`,
            },
          ],
          citations: (e.citations as Citation[]) ?? [],
        }));
        return;
      }
      if (e.type === "done") {
        const usage = (e.usage as { prompt_tokens: number; completion_tokens: number }) ?? undefined;
        patch(botId, (m) => ({
          ...m,
          running: false,
          citations: (e.citations as Citation[]) ?? m.citations,
          meta: {
            mode: String(e.mode ?? "offline"),
            latency_ms: Number(e.latency_ms ?? 0),
            ttft_ms: e.ttft_ms ? Number(e.ttft_ms) : undefined,
            usage,
            tool: e.tool ? String(e.tool) : undefined,
            refused: Boolean(e.refused),
            fallback: Boolean(e.fallback),
            cache_hit: Boolean(e.cache_hit),
          },
        }));
        scrollToBottom();
        return;
      }
      if (e.type === "error") {
        patch(botId, (m) => ({ ...m, running: false, content: m.content || `⚠️ ${String(e.message ?? "服务异常")}` }));
      }
    };

    const controller = new AbortController();
    abortRef.current = controller;
    try {
      await streamChat(question, sessionRef.current, onEvent, controller.signal);
    } catch (err) {
      patch(botId, (m) => ({ ...m, running: false, content: m.content || `⚠️ ${String(err)}` }));
    } finally {
      abortRef.current = null;
      setBusy(false);
    }
  }

  const modeLabel = (mode: string) =>
    mode === "llm" ? "LLM 生成" : mode === "cache" ? "语义缓存" : mode === "offline" ? "离线抽取" : mode;

  return (
    <div className="chat-wrap">
      <section className="card chat-panel">
        <div className="card-head">
          <h2>校园知识库问答</h2>
          <span className="chip mute">session {sessionRef.current}</span>
          <div className="spacer" />
          <button className="btn ghost sm" onClick={() => setMessages([])} disabled={busy}>
            清空
          </button>
        </div>

        <div className="messages" ref={listRef}>
          {messages.length === 0 && (
            <div className="empty">
              问一个校园问题，观察「规划 → 工具 → 检索 → 生成」每一步的实际耗时与引用来源。
            </div>
          )}
          {messages.map((m) => (
            <div className={`msg ${m.role}`} key={m.id}>
              <div className="avatar">{m.role === "user" ? "我" : "通"}</div>
              <div className="bubble">
                <div className="who">{m.role === "user" ? "你" : "贸小通"}</div>
                <div className="content">
                  {m.content || (m.running ? "…" : "")}
                  {m.running && <span className="dot" style={{ display: "inline-block", marginLeft: 6 }} />}
                </div>

                {m.steps.length > 0 && (
                  <div className="steps">
                    {m.steps.map((s, i) => (
                      <span className="step" key={`${s.key}-${i}`}>
                        <b>{s.label}</b>
                        {s.detail}
                      </span>
                    ))}
                  </div>
                )}

                {m.meta && (
                  <div className="meta-strip">
                    <span className={`chip ${m.meta.mode === "llm" ? "brand" : m.meta.mode === "cache" ? "warn" : "mute"}`}>
                      {modeLabel(m.meta.mode)}
                    </span>
                    <span className="chip">
                      总耗时 <b>{fmtMs(m.meta.latency_ms)}</b>
                    </span>
                    {m.meta.ttft_ms !== undefined && (
                      <span className="chip">
                        首字 <b>{fmtMs(m.meta.ttft_ms)}</b>
                      </span>
                    )}
                    {m.meta.usage && m.meta.usage.completion_tokens > 0 && (
                      <span className="chip">
                        tokens <b>{m.meta.usage.prompt_tokens}</b> / {m.meta.usage.completion_tokens}
                      </span>
                    )}
                    {m.meta.tool && <span className="chip">工具 <b>{m.meta.tool}</b></span>}
                    {m.meta.refused && <span className="chip warn">边界拒答</span>}
                    {m.meta.fallback && <span className="chip warn">已降级</span>}
                  </div>
                )}

                {m.citations.length > 0 && (
                  <div className="cites">
                    {m.citations.slice(0, 4).map((c, i) => (
                      <div className="cite" key={c.chunk_id}>
                        <span className="idx">{i + 1}</span>
                        <span className="t">《{c.title}》</span>
                        <span className="s">{c.snippet}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>

        <div className="composer">
          <textarea
            value={input}
            placeholder="输入问题，Enter 发送 / Shift+Enter 换行"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void send(input);
              }
            }}
          />
          {busy ? (
            <button className="btn" onClick={() => abortRef.current?.abort()}>
              停止
            </button>
          ) : (
            <button className="btn primary" onClick={() => void send(input)} disabled={!input.trim()}>
              发送
            </button>
          )}
        </div>
      </section>

      <aside className="side">
        <div className="card">
          <div className="card-head">
            <h2>运行配置</h2>
          </div>
          <div className="card-body">
            <div className="kv">
              <span>生成模式</span>
              <span>{meta?.llm.enabled ? `LLM · ${meta.llm.model}` : "离线抽取式"}</span>
            </div>
            <div className="kv">
              <span>向量后端</span>
              <span className="mono">{meta?.rag.embedder ?? "-"}</span>
            </div>
            <div className="kv">
              <span>切分粒度</span>
              <span className="mono">
                {meta?.rag.chunk_size ?? "-"} / {meta?.rag.chunk_overlap ?? "-"}
              </span>
            </div>
            <div className="kv">
              <span>召回 / 融合</span>
              <span className="mono">
                top {meta?.rag.top_k ?? "-"} · bm25 {meta?.rag.bm25_top_k ?? "-"} · rrf {meta?.rag.rrf_k ?? "-"}
              </span>
            </div>
            <div className="kv">
              <span>语义缓存</span>
              <span>
                {meta?.cache.enabled ? `开 · ≥${meta.cache.threshold}` : "关"}（{meta?.cache.entries ?? 0} 条）
              </span>
            </div>
            <div className="kv">
              <span>Agent 工具</span>
              <span>{meta?.agent.tools.length ?? 0} 个</span>
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-head">
            <h2>试试这些</h2>
          </div>
          <div className="card-body">
            <div className="samples">
              {SAMPLES.map((s) => (
                <button key={s} onClick={() => void send(s)} disabled={busy}>
                  {s}
                </button>
              ))}
            </div>
            <div className="hr" />
            <p className="note">
              前两条会命中知识库并给出引用；第三条（招生分数线）与第四条（他人隐私）应被边界规则拒答；最后一条是跨文档问题，用来观察抽取式基线的短板。
            </p>
          </div>
        </div>
      </aside>
    </div>
  );
}
