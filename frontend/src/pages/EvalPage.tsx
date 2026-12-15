import { useEffect, useState } from "react";
import { fetchMetrics, fmtMs, pct, runEval, type EvalRun, type Meta, type Metrics } from "../lib/api";

function Trend({ points }: { points: { ts: number; pass_rate: number; avg_score: number; name: string }[] }) {
  if (points.length === 0) return <div className="empty">还没有评测记录，点右上角「运行评测」</div>;
  const w = 620;
  const h = 170;
  const padL = 34;
  const padR = 12;
  const padT = 14;
  const padB = 26;
  const n = points.length;
  const x = (i: number) => padL + (n === 1 ? (w - padL - padR) / 2 : ((w - padL - padR) * i) / (n - 1));
  const y = (v: number) => padT + (1 - v) * (h - padT - padB);
  const path = points.map((p, i) => `${i === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(p.pass_rate).toFixed(1)}`).join(" ");
  const area = `${path} L${x(n - 1).toFixed(1)},${h - padB} L${x(0).toFixed(1)},${h - padB} Z`;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%" height={h} role="img" aria-label="通过率趋势">
      {[0, 0.25, 0.5, 0.75, 1].map((g) => (
        <g key={g}>
          <line x1={padL} x2={w - padR} y1={y(g)} y2={y(g)} stroke="#eef2f7" strokeWidth={1} />
          <text x={padL - 8} y={y(g) + 3.5} textAnchor="end" fontSize={9.5} fill="#8492a3">
            {Math.round(g * 100)}%
          </text>
        </g>
      ))}
      <path d={area} fill="rgba(47,111,237,0.10)" />
      <path d={path} fill="none" stroke="#2f6fed" strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
      {points.map((p, i) => (
        <g key={i}>
          <circle cx={x(i)} cy={y(p.pass_rate)} r={3.5} fill="#fff" stroke="#2f6fed" strokeWidth={2} />
          <text x={x(i)} y={y(p.pass_rate) - 8} textAnchor="middle" fontSize={9.5} fill="#4d5a6a">
            {Math.round(p.pass_rate * 100)}%
          </text>
        </g>
      ))}
    </svg>
  );
}

export default function EvalPage({ meta }: { meta: Meta | null }) {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [run, setRun] = useState<EvalRun | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const load = () => fetchMetrics().then(setMetrics).catch((e) => setErr(String(e)));

  useEffect(() => {
    void load();
  }, []);

  async function doRun() {
    setBusy(true);
    setErr(null);
    try {
      const r = await runEval(`前端触发 · ${new Date().toLocaleTimeString("zh-CN", { hour12: false })}`, 30);
      setRun(r);
      await load();
    } catch (e) {
      setErr(String(e));
    } finally {
      setBusy(false);
    }
  }

  const detail = run?.detail ?? metrics?.last_eval_detail ?? [];
  const failed = detail.filter((d) => !d.passed);
  const lastRate = run?.pass_rate ?? (metrics?.eval_history.length ? metrics.eval_history[metrics.eval_history.length - 1].pass_rate : null);

  return (
    <>
      <div className="page-head">
        <h1>评测与指标</h1>
        <p>同一份 30 条用例既可作离线回归，也可作线上口径参考；指标定义写进接口返回值，避免「成功率」口径不一致</p>
        <div style={{ marginLeft: "auto" }} className="row">
          <span className={`chip ${meta?.llm.enabled ? "brand" : "ok"}`}>{meta?.llm.enabled ? "LLM 模式" : "离线抽取式基线"}</span>
          <button className="btn primary" onClick={() => void doRun()} disabled={busy}>
            {busy ? "评测中…" : "运行 30 用例评测"}
          </button>
        </div>
      </div>

      {err && <div className="chip warn" style={{ marginBottom: 12 }}>{err}</div>}

      <div className="grid k4" style={{ marginBottom: 14 }}>
        <div className="card stat">
          <div className="label">最近一次通过率</div>
          <div className="value num" style={{ color: "var(--ok)" }}>
            {lastRate === null ? "-" : pct(lastRate)}
          </div>
          <div className="foot">
            {run ? `${run.passed}/${run.total} 用例 · 均分 ${run.avg_score}` : "来自历史评测记录"}
          </div>
        </div>
        <div className="card stat">
          <div className="label">任务成功率（近 30 天）</div>
          <div className="value num">{metrics ? pct(metrics.success_rate) : "-"}</div>
          <div className="foot">{metrics?.requests ?? 0} 次对话请求</div>
        </div>
        <div className="card stat">
          <div className="label">P95 延迟</div>
          <div className="value num">{metrics ? fmtMs(metrics.p95_latency_ms) : "-"}</div>
          <div className="foot">
            均值 {metrics ? fmtMs(metrics.avg_latency_ms) : "-"} · 首字 {metrics ? fmtMs(metrics.avg_ttft_ms) : "-"}
          </div>
        </div>
        <div className="card stat">
          <div className="label">单次成本</div>
          <div className="value num">
            ¥{metrics ? metrics.avg_cost_cny.toFixed(5) : "-"}
          </div>
          <div className="foot">
            缓存命中 {metrics ? pct(metrics.cache_hit_rate) : "-"} · 检索命中 {metrics ? pct(metrics.retrieval_hit_rate) : "-"}
          </div>
        </div>
      </div>

      <div className="grid k2">
        <div className="card">
          <div className="card-head">
            <h2>通过率趋势</h2>
            <div className="spacer" />
            <span className="chip mute">最近 {Math.min(6, metrics?.eval_history.length ?? 0)} 次</span>
          </div>
          <div className="card-body">
            <Trend points={(metrics?.eval_history ?? []).slice(-6)} />
            <p className="note">
              每次改 Prompt、切分参数、检索权重或换向量后端，都跑一遍同一份用例集再对比——没有这条曲线，优化就只是感觉。
            </p>
          </div>
        </div>

        <div className="card">
          <div className="card-head">
            <h2>分类通过率</h2>
            <div className="spacer" />
            <span className="chip mute">{run ? run.name : "最近一次"}</span>
          </div>
          <div className="card-body">
            {(run?.by_category ?? []).length === 0 && <div className="empty">运行一次评测后显示</div>}
            {(run?.by_category ?? []).map((c) => (
              <div key={c.category} style={{ marginBottom: 9 }}>
                <div className="spread" style={{ fontSize: 12.5, marginBottom: 3 }}>
                  <span>{c.category}</span>
                  <span className="num" style={{ color: c.passed === c.total ? "var(--ok)" : "var(--bad)" }}>
                    {c.passed}/{c.total}
                  </span>
                </div>
                <div className={`bar ${c.passed === c.total ? "" : "bad"}`}>
                  <i style={{ width: `${(c.passed / c.total) * 100}%` }} />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="card" style={{ marginTop: 14 }}>
        <div className="card-head">
          <h2>用例明细</h2>
          <div className="spacer" />
          <span className="chip mute">
            {detail.length} 条 · 失败 {failed.length}
          </span>
        </div>
        <div className="card-body" style={{ padding: 0, maxHeight: 520, overflowY: "auto" }}>
          <table>
            <thead>
              <tr>
                <th>用例</th>
                <th>分类</th>
                <th>结果</th>
                <th className="num">得分</th>
                <th className="num">耗时</th>
                <th>未命中</th>
                <th>回答摘要</th>
              </tr>
            </thead>
            <tbody>
              {detail.map((d) => (
                <tr key={d.case_id}>
                  <td className="mono">{d.case_id}</td>
                  <td>
                    <span className="tag mute">{d.category}</span>
                  </td>
                  <td>
                    <span className={`tag ${d.passed ? "ok" : "bad"}`}>{d.passed ? "通过" : "未通过"}</span>
                  </td>
                  <td className="num">{d.score}</td>
                  <td className="num">{fmtMs(d.latency_ms)}</td>
                  <td style={{ color: "var(--bad)", fontSize: 11.5 }}>{d.missed.join(" / ") || "—"}</td>
                  <td style={{ color: "var(--text-3)", fontSize: 11.5, maxWidth: 320 }}>{d.answer.replace(/\n/g, " ").slice(0, 110)}</td>
                </tr>
              ))}
              {detail.length === 0 && (
                <tr>
                  <td colSpan={7}>
                    <div className="empty">暂无评测数据</div>
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card" style={{ marginTop: 14 }}>
        <div className="card-head">
          <h2>指标口径</h2>
        </div>
        <div className="card-body">
          {Object.entries(metrics?.metric_definitions ?? {}).map(([k, v]) => (
            <div className="kv" key={k}>
              <span className="mono" style={{ fontSize: 11.5 }}>
                {k}
              </span>
              <span style={{ color: "var(--text-2)", textAlign: "right", maxWidth: 620, fontSize: 12 }}>{v}</span>
            </div>
          ))}
          <div className="hr" />
          <p className="note">
            当前生成模式为 <b>{metrics?.mode ?? meta?.mode ?? "-"}</b>，向量后端 <span className="mono">{metrics?.embedder ?? "-"}</span>。
            离线抽取式是**无密钥可跑的基线**，用来证明链路与评测闭环成立；接入 LLM 后同一套用例可直接对比通过率，两者数字不混用。
          </p>
        </div>
      </div>
    </>
  );
}
