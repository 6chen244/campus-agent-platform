import { useEffect, useMemo, useRef, useState } from "react";
import { fetchKbStats, reindex, uploadDoc, fmtMs, type KbStats } from "../lib/api";

type Chunk = { chunk_id: string; doc_id: string; title: string; category: string; ord: number; text: string };

export default function KnowledgePage() {
  const [stats, setStats] = useState<KbStats | null>(null);
  const [chunks, setChunks] = useState<Chunk[]>([]);
  const [msg, setMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const load = async () => {
    const [s, c] = await Promise.all([
      fetchKbStats(),
      fetch("/api/kb/chunks?limit=4").then((r) => r.json() as Promise<{ chunks: Chunk[] }>),
    ]);
    setStats(s);
    setChunks(c.chunks ?? []);
  };

  useEffect(() => {
    void load();
  }, []);

  const byCategory = useMemo(() => {
    const map = new Map<string, number>();
    (stats?.documents ?? []).forEach((d) => map.set(d.category, (map.get(d.category) ?? 0) + 1));
    return [...map.entries()].sort((a, b) => b[1] - a[1]);
  }, [stats]);

  const maxCat = Math.max(1, ...byCategory.map(([, n]) => n));

  async function doReindex() {
    setBusy(true);
    setMsg(null);
    try {
      const r = await reindex();
      await load();
      setMsg(`索引已重建：${r.docs} 篇文档 / ${r.chunks} 个 chunk，耗时 ${fmtMs(r.build_ms)}（语义缓存已清空）`);
    } catch (e) {
      setMsg(`重建失败：${String(e)}`);
    } finally {
      setBusy(false);
    }
  }

  async function doUpload(file: File | undefined) {
    if (!file) return;
    setBusy(true);
    setMsg(null);
    try {
      const r = await uploadDoc(file);
      await load();
      setMsg(`已入库 ${file.name}：文档总数 ${r.docs}，chunk ${r.chunks}`);
    } catch (e) {
      setMsg(`上传失败：${String(e)}`);
    } finally {
      setBusy(false);
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  return (
    <>
      <div className="page-head">
        <h1>知识库</h1>
        <p>29 篇文档 / 89 条条款从案例三的 Prompt 内联知识迁移而来，按 500/80 切分后向量化入索引</p>
      </div>

      <div className="grid k4" style={{ marginBottom: 14 }}>
        <div className="card stat">
          <div className="label">文档</div>
          <div className="value num">{stats?.doc_count ?? "-"}</div>
          <div className="foot">{stats?.categories.length ?? 0} 个分类</div>
        </div>
        <div className="card stat">
          <div className="label">知识条款</div>
          <div className="value num">{stats?.bullet_count ?? "-"}</div>
          <div className="foot">迁移前内联在 5227 字 Prompt 中</div>
        </div>
        <div className="card stat">
          <div className="label">索引 chunk</div>
          <div className="value num">{stats?.index.chunks ?? "-"}</div>
          <div className="foot">
            切分 {stats?.chunk_size ?? "-"}/{stats?.chunk_overlap ?? "-"} · 建索引 {stats ? fmtMs(stats.index.build_ms) : "-"}
          </div>
        </div>
        <div className="card stat">
          <div className="label">向量维度</div>
          <div className="value num">{stats?.index.dim ?? "-"}</div>
          <div className="foot mono">{stats?.index.embedder ?? "-"}</div>
        </div>
      </div>

      <div className="grid k2">
        <div className="card">
          <div className="card-head">
            <h2>分类分布</h2>
            <div className="spacer" />
            <span className="chip mute">按文档数</span>
          </div>
          <div className="card-body">
            {byCategory.map(([cat, n]) => (
              <div key={cat} style={{ marginBottom: 10 }}>
                <div className="spread" style={{ fontSize: 12.5, marginBottom: 4 }}>
                  <span>{cat}</span>
                  <span className="num" style={{ color: "var(--text-3)" }}>
                    {n}
                  </span>
                </div>
                <div className="bar">
                  <i style={{ width: `${(n / maxCat) * 100}%` }} />
                </div>
              </div>
            ))}
            {byCategory.length === 0 && <div className="empty">暂无数据</div>}
          </div>
        </div>

        <div className="card">
          <div className="card-head">
            <h2>文档维护</h2>
          </div>
          <div className="card-body">
            <p className="note" style={{ marginTop: 0 }}>
              上传 UTF-8 的 txt / md，每行会被视为一条知识条款，追加进索引并清空语义缓存（避免旧答案的引用失效）。
              PDF 解析需要额外依赖，当前未启用。
            </p>
            <div className="row" style={{ marginTop: 12 }}>
              <input ref={fileRef} type="file" accept=".txt,.md,.markdown" onChange={(e) => void doUpload(e.target.files?.[0])} disabled={busy} />
              <button className="btn" onClick={() => void doReindex()} disabled={busy}>
                重建索引
              </button>
            </div>
            {msg && (
              <div className="chip" style={{ marginTop: 12, whiteSpace: "normal", height: "auto", padding: "6px 10px", lineHeight: 1.5 }}>
                {msg}
              </div>
            )}
            <div className="hr" />
            <p className="note">
              重建索引会重新向量化全部文档。切换 <span className="mono">EMBEDDING_BACKEND</span> 或修改切分参数后必须重建，
              否则查询向量与索引维度不一致时检索会直接返回空（此时代码会打 warning，而不是静默给出错误答案）。
            </p>
          </div>
        </div>
      </div>

      <div className="card" style={{ marginTop: 14 }}>
        <div className="card-head">
          <h2>文档清单</h2>
          <div className="spacer" />
          <span className="chip mute">共 {stats?.doc_count ?? 0} 篇</span>
        </div>
        <div className="card-body" style={{ padding: 0, maxHeight: 340, overflowY: "auto" }}>
          <table>
            <thead>
              <tr>
                <th>标题</th>
                <th>分类</th>
                <th className="num">条款数</th>
                <th>doc_id</th>
              </tr>
            </thead>
            <tbody>
              {(stats?.documents ?? []).map((d) => (
                <tr key={d.id}>
                  <td>{d.title}</td>
                  <td>
                    <span className="tag mute">{d.category}</span>
                  </td>
                  <td className="num">{d.bullets}</td>
                  <td className="mono" style={{ color: "var(--text-3)" }}>
                    {d.id}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card" style={{ marginTop: 14 }}>
        <div className="card-head">
          <h2>切分结果预览</h2>
          <div className="spacer" />
          <span className="chip mute">前 {chunks.length} 个 chunk</span>
        </div>
        <div className="card-body">
          {chunks.map((c) => (
            <div key={c.chunk_id} style={{ marginBottom: 12 }}>
              <div className="row" style={{ marginBottom: 4 }}>
                <span className="tag ok">{c.chunk_id}</span>
                <b style={{ fontSize: 12.5 }}>《{c.title}》</b>
                <span className="chip mute" style={{ fontSize: 11 }}>
                  {c.text.length} 字
                </span>
              </div>
              <pre
                className="mono"
                style={{
                  margin: 0,
                  padding: "10px 12px",
                  background: "#f7f9fc",
                  border: "1px solid var(--line)",
                  borderRadius: 9,
                  fontSize: 12,
                  lineHeight: 1.65,
                  whiteSpace: "pre-wrap",
                  color: "var(--text-2)",
                  maxHeight: 160,
                  overflow: "auto",
                }}
              >
                {c.text}
              </pre>
            </div>
          ))}
          {chunks.length === 0 && <div className="empty">索引为空，请先重建索引</div>}
        </div>
      </div>
    </>
  );
}
