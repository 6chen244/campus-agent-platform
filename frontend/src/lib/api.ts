export type Citation = {
  doc_id: string;
  chunk_id: string;
  title: string;
  category: string;
  snippet: string;
  score: number;
};

export type StepEvent = {
  type: "plan" | "tool" | "retrieval" | "delta" | "done" | "error";
  [key: string]: unknown;
};

export type DoneEvent = {
  type: "done";
  mode: string;
  cache_hit?: boolean;
  refused?: boolean;
  fallback?: boolean;
  latency_ms: number;
  ttft_ms?: number;
  usage?: { prompt_tokens: number; completion_tokens: number };
  citations?: Citation[];
  tool?: string;
  agent_steps?: number;
  error?: string | null;
};

export type Meta = {
  mode: string;
  llm: { enabled: boolean; base_url: string | null; model: string | null };
  rag: {
    embedder: string;
    chunk_size: number;
    chunk_overlap: number;
    top_k: number;
    bm25_top_k: number;
    rrf_k: number;
    index: { ready: boolean; chunks: number; docs: number; dim: number; build_ms: number };
  };
  agent: { max_steps: number; tools: string[] };
  cache: { enabled: boolean; threshold: number; entries: number };
};

export type KbStats = {
  index: { ready: boolean; chunks: number; docs: number; embedder: string; dim: number; build_ms: number };
  documents: { id: string; category: string; title: string; bullets: number }[];
  doc_count: number;
  bullet_count: number;
  categories: string[];
  chunk_size: number;
  chunk_overlap: number;
};

export type EvalCaseResult = {
  case_id: string;
  category: string;
  boundary: boolean;
  passed: boolean;
  score: number;
  hits: string[];
  missed: string[];
  turns: number;
  mode: string;
  tool: string;
  latency_ms: number;
  answer: string;
  expected: string;
};

export type EvalRun = {
  run_id: number;
  name: string;
  mode: string;
  judge: string;
  total: number;
  passed: number;
  pass_rate: number;
  avg_score: number;
  duration_ms: number;
  by_category: { category: string; total: number; passed: number; pass_rate: number }[];
  detail: EvalCaseResult[];
};

export type Metrics = {
  window_hours: number;
  requests: number;
  success_rate: number;
  p95_latency_ms: number;
  avg_latency_ms: number;
  avg_ttft_ms: number;
  tokens_in: number;
  tokens_out: number;
  avg_cost_cny: number;
  total_cost_cny: number;
  cache_hit_rate: number;
  fallback_rate: number;
  refusal_rate: number;
  retrieval_hit_rate: number;
  mode: string;
  embedder: string;
  cache_entries: number;
  eval_history: {
    id: number;
    ts: number;
    name: string;
    total: number;
    passed: number;
    pass_rate: number;
    avg_score: number;
    mode: string;
  }[];
  last_eval_detail: EvalCaseResult[];
  metric_definitions: Record<string, string>;
};

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status} ${text.slice(0, 200)}`);
  }
  return (await res.json()) as T;
}

export const fetchMeta = () => fetch("/api/meta").then((r) => json<Meta>(r));
export const fetchMetrics = () => fetch("/api/metrics/summary?window_hours=720").then((r) => json<Metrics>(r));
export const fetchKbStats = () => fetch("/api/kb/stats").then((r) => json<KbStats>(r));
export const fetchEvalCases = () => fetch("/api/eval/cases?limit=100").then((r) => json<{ count: number; cases: unknown[] }>(r));

export const runEval = (name: string, limit = 30) =>
  fetch("/api/eval/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, limit, use_cache: false }),
  }).then((r) => json<EvalRun>(r));

export const reindex = () =>
  fetch("/api/kb/reindex", { method: "POST" }).then((r) => json<{ ok: boolean; docs: number; chunks: number; build_ms: number }>(r));

export async function uploadDoc(file: File) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/kb/upload", { method: "POST", body: form });
  return json<{ ok: boolean; docs: number; chunks: number }>(res);
}

/** 读取 SSE 流，逐个事件回调。 */
export async function streamChat(
  message: string,
  sessionId: string,
  onEvent: (e: StepEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, session_id: sessionId, use_cache: true }),
    signal,
  });
  if (!res.ok || !res.body) {
    throw new Error(`对话失败：${res.status}`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let cut = buf.indexOf("\n\n");
    while (cut >= 0) {
      const block = buf.slice(0, cut);
      buf = buf.slice(cut + 2);
      for (const line of block.split("\n")) {
        if (line.startsWith("data: ")) {
          try {
            onEvent(JSON.parse(line.slice(6)) as StepEvent);
          } catch {
            /* 忽略半包 */
          }
        }
      }
      cut = buf.indexOf("\n\n");
    }
  }
}

export const fmtMs = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)}s` : `${Math.round(ms)}ms`);
export const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
