import { useEffect, useState } from "react";
import ChatPage from "./pages/ChatPage";
import KnowledgePage from "./pages/KnowledgePage";
import EvalPage from "./pages/EvalPage";
import { fetchMeta, type Meta } from "./lib/api";

const TABS = [
  { key: "chat", label: "对话" },
  { key: "kb", label: "知识库" },
  { key: "eval", label: "评测与指标" },
] as const;

type TabKey = (typeof TABS)[number]["key"];

function readTab(): TabKey {
  const raw = (window.location.hash || "#chat").replace("#", "");
  return (TABS.find((t) => t.key === raw)?.key ?? "chat") as TabKey;
}

export default function App() {
  const [tab, setTab] = useState<TabKey>(readTab);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const onHash = () => setTab(readTab());
    window.addEventListener("hashchange", onHash);
    fetchMeta().then(setMeta).catch((e) => setError(String(e)));
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">CA</div>
          <div>
            Campus Agent Platform
            <small>FastAPI · 混合检索 RAG · 工具调用 Agent · 评测闭环</small>
          </div>
        </div>
        <nav className="nav">
          {TABS.map((t) => (
            <a key={t.key} href={`#${t.key}`} className={tab === t.key ? "active" : ""}>
              {t.label}
            </a>
          ))}
        </nav>
        <div className="topbar-right">
          {error && <span className="chip warn">接口未连通</span>}
          {meta && (
            <>
              <span className={`chip ${meta.llm.enabled ? "brand" : "ok"}`}>
                <i className="dot" />
                {meta.llm.enabled ? `LLM · ${meta.llm.model}` : "离线抽取式引擎"}
              </span>
              <span className="chip">
                向量 <b>{meta.rag.embedder}</b>
              </span>
              <span className="chip">
                索引 <b>{meta.rag.index.chunks}</b> chunks
              </span>
            </>
          )}
        </div>
      </header>

      <main className="main">
        {tab === "chat" && <ChatPage meta={meta} />}
        {tab === "kb" && <KnowledgePage />}
        {tab === "eval" && <EvalPage meta={meta} />}
      </main>
    </div>
  );
}
