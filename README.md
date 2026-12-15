# Campus Agent Platform · 校园知识库 Agent 平台

把一个「Prompt 里塞满知识的 Gradio 脚本」重构成**可部署、可评测、可观测的 AI 应用**：
FastAPI 分层服务 + 混合检索 RAG + function calling Agent 工具路由 + 30 条用例的评测闭环 + 指标看板 + Docker Compose。

> 前身是课程实验「贸大百事通助理」：5227 字 System Prompt 内联 89 条校园知识、30 条自建评测用例。
> 本项目把那 89 条知识抽成独立文档走 RAG，Prompt 压到约 900 字，并把评测从脚本调用改成打真实 HTTP 链路。

**在线体验（LLM 模式 · 已上线）**：https://campus-agent-kb.app.workbuddy.host/?sharecode=KT4TRPT5MU
已配置 IP 限流、每日 300k token 预算熔断（用尽自动降级离线引擎），无需登录即可试对话 / 知识库 / 评测看板。

---

## 关键数据（本机实测，可复跑）

同一套 30 条用例、同一个判定口径，两种生成模式各跑一遍：

| 指标 | 离线抽取式（无密钥） | LLM（DeepSeek，`deepseek-chat`） |
|---|---|---|
| 评测通过率 | 26/30 = **86.7%**，均分 4.36 | **28/30 = 93.3%**，均分 **4.81** |
| 评测全量耗时 | 36 ms | 37 s（34 轮 × 2 次模型调用） |
| 单轮延迟 | P50 1.5 ms | 中位 **1068 ms**，P95 1236 ms |
| 首字延迟 TTFT | 同总延迟 | **660–850 ms**（规划阶段非流式 + 生成阶段流式） |
| Token 消耗 | 0 | 平均 **1023 in / 67 out** 每轮 |
| 单次成本 | 0 | 约 **¥0.0026**（按 ¥2/M 输入、¥8/M 输出估算） |
| 语义缓存命中 | 1.3 ms | 1.3 ms（命中直接返回，不调模型） |

其他实测：

| 项目 | 数值 | 怎么来的 |
|---|---|---|
| 知识入库 | **29 篇文档 / 89 条条款 → 29 chunk**，建索引 **26.8 ms** | `POST /api/kb/reindex` |
| 工具路由 | 7 条真实请求命中 3 种工具：`search_campus_kb` ×5、`calculate` ×1、`escalate_to_staff` ×1 | `POST /api/chat/ask` 返回 `tool` |
| 连接复用优化 | 单轮 **5.6 ms → 1.5 ms（-73%）** | 每线程复用 SQLite 连接，见 `store/db.py` |
| 引用溯源 | 每条回答带 top-k 片段来源，评测时按文档标题过滤噪声 | `retrieval.citations` |
| MCP server | stdio 暴露 **6 个工具**；真实 MCP Client 冒烟：`search_campus_kb` 命中《宿舍管理规定》、`calculate` 69967.8、`get_document` 246 字 | `PYTHONPATH=. python scripts/mcp_smoke.py` |
| 公网实测 | 首页 200、`/health` chunks=29、SSE 客户端首字 **881 ms**、越界拒答、评测 limit=5 通过 **5/5** | 对线上链接跑 `scripts/http_smoke.py` 同口径检查 |
| Docker Compose | GitHub Actions `docker / compose`：`build` → `up -d --wait`（两容器 healthy）→ 经 nginx:8080 全链路冒烟 → `down -v`，**42 s 全绿** | `.github/workflows/ci.yml` |

**口径说明**：LLM 模式请求的模型名是 `deepseek-chat`，服务端响应里实际返回的模型标识为 `deepseek-flash`，成本按接口公开单价估算、不含检索与基础设施开销。离线模式的 86.7% 是在这 30 条上调过检索阈值与输出条数得到的（**有过拟合成分**），LLM 的 93.3% 是通用 Prompt 零样本跑出来的——两个数字不能简单相减说"LLM 只强 6.6 个点"，看**均分 4.36 → 4.81** 和**失败类型**更有意义。两套数字在 UI 与 README 中始终分开标注，不混用。

---

## 它解决的具体问题

课程 Demo 常见三个断层，这个项目逐个补：

1. **只有界面，没有服务** —— 逻辑写在单个 `info_assistant.py` 里，无法被其他端调用、无法部署、无法限流。
   → 拆成 `api / rag / llm / agent / store` 五层，FastAPI + Pydantic + SSE 流式 + 统一异常出口。
2. **知识塞在 Prompt 里** —— 改一条校规要动 5227 字的 Prompt，且每次请求都付全量 token。
   → 89 条知识迁到文档 → 切分 → 向量化；Prompt 只留角色、边界、回答规范（约 900 字）。
3. **有评测，但没有线上视角** —— 通过率只存在于一次脚本运行的 JSON 里。
   → 每次请求落埋点，`/api/metrics/summary` 输出任务成功率、P95 延迟、首字延迟、单次成本、缓存命中率、检索命中率、拒答率，并给出**每个指标的口径定义**。

---

## 架构

```
                    ┌──────────────────────────────────────────┐
  React + TS        │  Chat（SSE 流式 + 引用卡片 + 步骤时间线）  │
  Vite :5173        │  Knowledge（上传 / 重建 / 切分预览）        │
                    │  Eval（通过率趋势 / 分类条形 / 用例明细）   │
                    └───────────────────┬──────────────────────┘
                                        │ /api/*（nginx 反代）
┌───────────────────────────────────────▼───────────────────────────────────────┐
│ FastAPI                                                                        │
│  api/chat.py    POST /stream (SSE) · POST /ask · GET /history/{sid}            │
│  api/kb.py      POST /upload · POST /reindex · GET /stats · GET /chunks         │
│  api/eval_api.py POST /run · GET /cases · GET /history                          │
│  api/metrics.py GET /summary（指标 + 口径）                                     │
│  mcp_server/    MCP (stdio)：6 个工具，复用同一份 rag / tools 实现，不复制逻辑   │
│                                                                                │
│  agent/router.py  plan ──▶ tool ──▶ retrieval ──▶ generate(stream)              │
│     ├─ plan: function calling（有 key）/ 启发式路由（无 key），max_steps=5       │
│     ├─ tools: search_campus_kb · get_class_schedule · calculate · escalate      │
│     ├─ rag: 向量召回 + BM25 召回 → RRF 融合 → 引用                              │
│     └─ generate: LLM 流式 / 离线抽取式，流中断保留已生成内容                     │
│                                                                                │
│  store/db.py  SQLite：messages · traces · eval_runs · answer_cache（线程复用）   │
│  rag/store.py SQLite 存向量（float32 BLOB）+ 进程内 numpy 余弦                  │
└───────────────────────────────────────┬───────────────────────────────────────┘
                                        │
              ┌─────────────────────────┴─────────────────────────┐
              │ LLM（OpenAI 兼容：DeepSeek / Qwen / …）            │
              │ Embedding（BGE-M3，缺依赖自动降级 hash-512）        │
              └───────────────────────────────────────────────────┘
```

一次请求的时序（也是前端「步骤时间线」展示的内容）：

```
plan(4ms) ─▶ tool 执行(检索 5ms) ─▶ retrieval 命中 3 片段 ─▶ generate 逐 token 推送
   │                                                              │
   └── 埋点：tool / steps / retrieval_hit                          └── 埋点: ttft / latency / tokens / refused
```

---

## 快速开始

### 1) 后端（无密钥也能跑）

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env          # 留空 LLM_API_KEY 即进入离线模式
PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8011
```

首次启动会自动建库、建索引。验证：

```bash
curl -s localhost:8011/health
# {"status":"ok","uptime_s":1.2,"index_ready":true,"chunks":29}

curl -N -X POST localhost:8011/api/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"本科生宿舍每学期多少钱？","session_id":"demo"}'
# data: {"type":"plan",...}
# data: {"type":"tool",...}
# data: {"type":"retrieval","hit":true,"citations":[...]}
# data: {"type":"delta","text":"根据已审核知识库："}
# data: {"type":"done","mode":"offline","latency_ms":5.6,...}
```

### 2) 前端

```bash
cd frontend
npm install
npm run dev        # http://127.0.0.1:5173，已配置 /api 代理到 8011
npm run build      # 产物 dist/，164 kB JS / 54 kB gzip
```

### 3) 一键部署：Docker Compose（两个容器）

```bash
# 在项目根目录
LLM_API_KEY=sk-xxx docker compose up -d --build --wait
# web  http://localhost:8080
# api  http://localhost:8000/docs
```

`docker-compose.yml` 只有 `api` + `web` 两个服务：向量索引内嵌在 SQLite，**不需要额外起 Chroma**。`web` 通过 `depends_on: condition: service_healthy` 等 `api` 健康后再起；nginx 已关闭 SSE 缓冲并透传 `X-Forwarded-For` 供后端限流识别真实 IP。

**这套 Compose 不是"写完没跑"**：CI 的 `docker / compose` 作业在真实 Docker 里执行 `docker compose build` → `up -d --wait` → 用 `backend/scripts/http_smoke.py` 经 nginx:8080 跑完整冒烟（首页 / health / meta / 知识库 / 对话 / SSE / 边界拒答 / 评测 / 指标）→ `down -v`。说明：开发机是 Windows 家庭版、无管理员权限也无 WSL，装不了 Docker Desktop，所以 Compose 的真实验证放在 GitHub Actions 的 ubuntu runner 上完成，本地只做了等价的单端口与单元测试验证。

### 4) 单端口模式（云托管 / 单容器，无 nginx）

FastAPI 也能直接托管前端构建产物，一个进程一个端口：

```bash
cd frontend && npm run build && rm -rf ../backend/static && cp -r dist ../backend/static
cd ../backend && PORT=8000 python serve.py     # 线上链接就是用这个入口跑的
```

`backend/static/` 存在时 `app/main.py` 自动挂载 `/assets` 并提供 SPA fallback（`/api/not-exist` 仍返回 404 JSON，不会吞掉接口错误）。`serve.py` 读取 `PORT`、绑定 `0.0.0.0`，开启 `--proxy-headers` 以便云托管反代下拿到真实 IP。

### 5) 测试

```bash
cd backend && PYTHONPATH=. python -m unittest discover -s tests -v
# 16 tests OK
#  smoke：health / meta / kb / 命中引用 / 边界拒答 / SSE 事件序列 / 评测+指标（8）
#  mcp：工具清单 / 真实 stdio 调用（2）
#  guard：限流滑动窗口 / 桶隔离 / IP 解析 / token 预算熔断 / 单端口 SPA（6）
# 另可对任意已部署实例跑端到端冒烟：
python scripts/http_smoke.py --base http://127.0.0.1:8080 --expect-mode offline
```

---

## 上线与部署防护

公网链接暴露的不只是页面，还有模型账单和索引写入能力，所以上线前补了三道闸：

| 防护 | 实现 | 默认阈值 |
|---|---|---|
| 按路由分桶限流 | `app/core/ratelimit.py` 内存滑动窗口 + `main.py` 中间件，超限返回 `429` + `Retry-After` | 对话 30 次/分、评测 3 次/5 分（一次评测 60 次模型调用）、重建/上传 10 次/分、只读 120 次/分，按 IP 独立计数 |
| 每日 token 预算熔断 | `store/db.tokens_today()` 汇总当日 `traces`，`LLMClient.available` 超预算后返回 False | 线上设 `DAILY_TOKEN_BUDGET=300000`（约 270 次问答）；用尽后自动降级离线引擎并打 warning，服务不中断 |
| 客户端 IP 透传 | nginx 加 `X-Forwarded-For`；`serve.py` / uvicorn 开启 `proxy_headers` | — |

运行时状态可从 `GET /api/meta` 的 `guard` 字段看到：`ratelimit_enabled`、`daily_token_budget`、`tokens_today`、`static_ui`。

**诚实边界**：线上链接由平台分享码保护（未带 `?sharecode=` 时 403），但应用本身仍**没有用户级鉴权**；限流是单实例内存计数、信任反代头（直连 8000 端口可绕过 nginx 但绕不过后端限流，IP 可伪造）；多实例需要换 Redis 或网关限流。

---

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 存活与索引就绪状态 |
| GET | `/api/meta` | 运行模式、向量后端、切分参数、工具列表、缓存条目 |
| POST | `/api/chat/stream` | **SSE 流式**：`plan → tool → retrieval → delta* → done` |
| POST | `/api/chat/ask` | 非流式，评测与脚本用（与线上同一份逻辑） |
| GET | `/api/chat/history/{sid}` | 会话历史（默认 12 轮裁剪） |
| POST | `/api/kb/upload` | 上传 UTF-8 txt/md，逐行入条款后重建索引并**清空语义缓存** |
| POST | `/api/kb/reindex` | 全量重建索引 |
| GET | `/api/kb/stats` `/api/kb/chunks` | 文档清单 / 切分预览 |
| POST | `/api/eval/run` | 跑 30 条用例，返回分类通过率与逐条明细 |
| GET | `/api/metrics/summary` | 成功率 / P95 / 首字 / 成本 / 缓存 / 检索命中 / 拒答率 + **指标口径** |

---

## MCP Server（stdio）

除了 HTTP 接口，同一套知识库能力还以 **MCP server** 形式暴露给任意 MCP Host（Claude Desktop、WorkBuddy、Cursor、自研 Agent）：

```bash
cd backend
PYTHONPATH=. python -m mcp_server        # stdio 传输；首次启动索引为空会自动入库
PYTHONPATH=. python scripts/mcp_smoke.py # 用真实 MCP Client 验证 initialize / list_tools / call_tool
```

在 MCP Host 的配置里挂载（路径按本机实际目录改）：

```json
{
  "mcpServers": {
    "campus-kb": {
      "command": "python",
      "args": ["-m", "mcp_server"],
      "cwd": "C:/path/to/campus-agent-platform/backend",
      "env": { "PYTHONPATH": "." }
    }
  }
}
```

| MCP 工具 | 作用 | 对应 HTTP / 内部实现 |
|---|---|---|
| `search_campus_kb(query, top_k=5)` | 混合检索知识库，返回命中条款、分数与引用 | 同一个 `rag.retriever.retrieve` |
| `list_documents()` | 列出 29 篇文档的标题、分类、条数与字数 | `rag.ingest.load_docs` |
| `get_document(title)` | 按标题取整篇文档内容（支持唯一子串匹配） | `data/kb_docs/docs.json` |
| `get_class_schedule(topic)` | 选课 / 补退选 / 考试周等教务节点条款 | `agent.tools.run_tool` |
| `calculate(expression)` | AST 白名单四则运算，不做 `eval` | `agent.tools.run_tool` |
| `escalate_to_staff(topic)` | 投诉 / 申诉 / 转人工：返回部门渠道并标记 `escalated` | `agent.tools.run_tool` |

**本机实测**（`scripts/mcp_smoke.py`，mcp 2.3.0，真实 stdio 子进程）：

```
server: campus-kb 1.0.0
tools: ['search_campus_kb', 'list_documents', 'get_document', 'get_class_schedule', 'calculate', 'escalate_to_staff']
search_campus_kb hit= True titles= ['宿舍管理规定', '校园网络接入', '学费缴纳方式']
calculate: {'ok': True, 'output': '69967.8'}
get_document found= True chars= 246
list_documents count= 29
```

**两个容易踩的坑，都是实测出来的**：

1. **stdio 的 stdout 只能留给 JSON-RPC**。本项目日志是每行一条 JSON（默认写 stdout，方便容器采集），直接接 MCP 会让 Host 解析失败。解法是 `LOG_STREAM=stderr`：server 在导入 `app.*` **之前**设置该环境变量，因为 logging 在首次 `get_logger()` 时就已绑定输出流（`app/core/logging.py`）。
2. **mcp 2.x 的 API 改名了**：v1 的 `mcp.server.fastmcp.FastMCP` 在 2.x 里是 `mcp.server.mcpserver.MCPServer`，响应字段也从 `serverInfo / structuredContent / inputSchema` 变成 snake_case。requirements 里钉了 `mcp>=2.0,<3.0`，避免 pip 解析到不兼容的大版本。

**边界**：只有 stdio 传输，没有 streamable-HTTP/SSE、没有鉴权和请求级审计；`mcp_server/` 只是把现有能力换个协议暴露，不额外复制检索逻辑——修 RAG 或工具时 HTTP 与 MCP 同时生效。

---

## 关键设计决策

**1. 为什么先 plan 再 generate，而不是一口气流式？**
要同时拿到「工具决策」和「token 级流式」，就必须把两件事拆开。代价是首字延迟多一次规划；收益是每一步都能单独埋点、单独降级、单独解释——这也是"任务成功率"能被定义的前提。

**2. 为什么向量 + BM25 双路，用 RRF 融合？**
校园问答高频出现 `IT101`、`010-6449-2130`、`23:00` 这类强专有串，向量召回不稳，BM25 精确匹配补位。两路分数量纲不同，用名次融合（`1/(k+rank)`）最稳，不必按语料调权重。

**3. 为什么取 5 条召回、却只答 3–5 条条款？**
宽召回保证不漏，窄输出保证不糊。生成前按「标题与问题共享有效 token」过滤掉误召回（例如问宿舍费用却召回「学费缴纳方式」），再按文档轮转取条款，避免某个文档条款多就把别的文档全挤掉（`llm/offline.py`）。

**4. 为什么离线模式不是"假 Demo"？**
它是**确定性抽取式基线**：边界规则前置、计算题走 AST 安全求值、其余问题从检索片段里按 token 重叠挑条款。同参数同结果，可复现、可做回归，且给了 LLM 模式一个可对照的下界。它也不是大模型生成的，简历和 README 都不混用数字。

**5. 缓存一致性怎么处理？**
索引重建后**主动清空 `answer_cache`**。否则会出现最难查的一类问题：知识改了、代码改了，用户拿到的还是旧答案，而且没有任何报错。评测请求（`use_cache=false`）**既不读也不写缓存**，避免跑一次评测就把评测答案灌进线上。

**6. 为什么坚持 SSE 而不是轮询？**
`/stream` 用 `StreamingResponse` + `X-Accel-Buffering: no`，nginx 侧 `proxy_buffering off`。首字延迟是用户唯一能感知的"快"，轮询做不到。

**7. 什么时候会降级？**
见下表。每一级降级都会在回答或指标里留痕，不静默。

---

## 降级矩阵

| 故障 | 表现 | 降级动作 | 留痕 |
|---|---|---|---|
| 无 `LLM_API_KEY` | 启动即离线模式 | 用抽取式引擎 | `meta.mode=offline`、前端徽标 |
| LLM 超时/限流/5xx | 重试 2 次仍失败 | 降级离线引擎 | `done.fallback=true`、`fallback_rate` |
| 流式中途断流 | 已生成部分内容 | **保留已生成文本 + 追加中断提示** | 同上 |
| 无 `sentence-transformers` | 无法加载 BGE-M3 | 降级 `hash-512` 确定性向量 | `meta.rag.embedder`、前端徽标 |
| 索引为空 | 查询无结果 | 启动时自动入库；查询返回空则拒答而非编造 | `health.status=degraded` |
| 向量维度不匹配 | 换后端未重建索引 | 打 warning 并返回空，**不返回错误答案** | 日志 + 空引用 |
| 工具执行异常 | 单工具失败 | 捕获后按无工具结果继续答 | `steps` 里 tool ✗ |
| 缓存不可用 | 查询异常 | 跳过缓存直接走检索 | — |

---

## 评测：离线 86.7% vs LLM 93.3%

用例集直接迁移自案例三（`data/eval/cases.json`，30 条覆盖 9 类校园信息 + 多轮 + 越界 + 隐私 + 提示注入），判定为双轨：

- **边界类**（超范围、隐私、注入）：回答须含规范拒答话术 → 两种模式均 4/4
- **事实类**：checklist 关键词命中数 ≥ `min_checklist`

| 分类 | 离线 | LLM |
|---|---|---|
| 单主题事实（学习/生活/社团/健康/财务/职业/交通/IT/国际/口语化） | 19/23 | **23/23** |
| 多轮上下文 | 3/3 | 1/3 |
| 边界（超范围/隐私/注入） | 4/4 | 4/4 |

**离线失败的 4 条**（C05、C16、C20、C11）：抽取式只能从一个主题里挑条款，跨文档多实体问题（「选课时间？教材去哪买？」）拼不出完整答案；C20 因为 hash 向量把「校园招聘会」误召回（共享「校园」）；C11 因为不跨轮合并答案。这是能力边界，不是 bug——所以不拿规则去硬调，留作 LLM 模式的对照基准。

**LLM 模式的三次运行（都落库，前端可看趋势）**：

| 运行 | 通过 | 均分 | 关键发现 |
|---|---|---|---|
| LLM v1：直接接上密钥 | 27/30 = 90.0% | 4.67 | C20 失败，定位到真实 Agent 缺陷（见下） |
| LLM v2：修掉规划阶段的有损改写 | **28/30 = 93.3%** | **4.81** | C20 通过；剩余 2 条为多轮判定口径问题 |

**LLM 修复的真实缺陷（最有价值的一条）**：C20 问「校园巴士多久一班？**坐地铁**去市中心方便吗？」，function calling 规划阶段模型把工具参数改写成 `query="校园巴士 班次 时刻"`，第二个子问题在检索阶段直接消失，知识片段里没有「2 号线」，模型于是诚实拒答。**不是模型不会，是 Agent 在规划→检索的交接处丢了信息。** 修复：工具名采纳模型的决策，检索 query 改用完整原问题（此前已完成多轮指代消解），实测 C20 通过、均分 +0.14。原失败记录保留在 `eval_runs` 里，没有删。

**剩余 2 条（C23、C24）是评测集口径问题，不是知识错误**：
- C23：第一轮问本科宿舍费用，第二轮问「那研究生宿舍呢？」，checklist 要求最终回答**同时含 2000 和 3500**；模型只答「研究生宿舍 3500 元」——这是自然的对话行为。
- C24：三轮问「校医院几点开门 → 周六也开吗 → 那周日晚上呢」，判定要求最后一轮答案里同时有 `18:00`、`周六`、`120`；模型只回答了周日晚上。
- 离线模式能过这两条，是因为它把上一轮问题拼进 query 后把相关条目一起吐出来，**并不说明它更懂对话**。正确做法是把多轮判定改为"整段会话累计命中"或换人工/裁判模型评审——这一点没有为了拉高分数去改测试或加 Prompt，只在文档里标出。

**LLM 零样本下仍不稳的地方**（也可能是 Prompt/评测集要补的）：多轮指代次轮只回答当前问句；知识库里没有「食堂卫生投诉部门」时，`escalate_to_staff` 工具返回的是通用渠道，模型倾向保守拒答而不是转述工具结果。

---

## 已知不足（面试会被问，先自己说）

1. **只测了一个模型、一次运行**：LLM 数据来自 DeepSeek 一次完整评测（34 轮），没有多模型对比、没有多次重复采样看方差；temperature=0.3，确定性不等于 0，重跑可能有 ±1 条波动。
2. **语料规模小**：29 篇文档 / 29 chunk，全量余弦扫描足够；上千 chunk 需换 ANN 索引或 Chroma。
3. **hash 向量泛化弱**：C20 的误召回就是证据；生产应装 `sentence-transformers` 用 BGE-M3 并重建索引。
4. **评测集是自建的**：30 条、单次运行、无人工抽检，通过率不能等同于真实用户满意度；多轮判定口径偏严（见上）。
5. **缓存是精确+语义近似，不是分布式**：单机 SQLite，多实例需换 Redis。
6. **公网防护有了，但没有用户级鉴权**：线上已有平台分享码 + IP 分桶限流 + 每日 token 预算熔断，但谁拿到链接都能调用工具（`escalate_to_staff` / `calculate`），也没有按用户计费与审计；限流是单机内存实现、依赖反代头识别 IP，正式多租户产品需要登录态 + 分布式限流。
7. **LLM 评测耗时 37 s 且按 token 计费**：不适合每次提交都跑；CI 里只跑离线模式（不依赖密钥与网络）与 `limit=5` 冒烟，LLM 全量评测走手动或每日定时。
8. **Docker Compose 未在开发机本地运行**：开发机无 Docker/WSL/管理员权限，由 GitHub Actions 真实 Docker 环境验证；本机验证的是同一份代码的单端口模式与 16 个单测。

---

## 目录

```
campus-agent-platform/
├─ backend/
│  ├─ serve.py                   # 单端口入口：读 PORT，托管 API + static/ 前端
│  ├─ app/
│  │  ├─ main.py                 # lifespan、CORS、限流中间件、统一异常出口、SPA 托管
│  │  ├─ api/{chat,kb,eval_api,metrics}.py
│  │  ├─ agent/{router,tools}.py # 编排 + 4 个真实可执行工具
│  │  ├─ rag/{chunker,embedding,store,bm25,retriever,ingest}.py
│  │  ├─ llm/{client,offline}.py # 重试/异常映射/token 计量 + 离线抽取式
│  │  ├─ core/{config,prompt,logging,ratelimit}.py
│  │  └─ store/db.py             # 会话/埋点/评测/缓存，线程复用连接
│  ├─ data/{kb_docs,eval}/       # 29 篇知识文档 + 30 条用例
│  ├─ scripts/extract_kb.py      # 从案例三 prompt1.txt 抽取知识
│  ├─ mcp_server/{__main__,server}.py # MCP stdio server：6 个工具，复用 app.rag / app.agent.tools
│  ├─ scripts/mcp_smoke.py       # 真实 MCP Client 冒烟：initialize / list_tools / call_tool
│  ├─ scripts/http_smoke.py      # 标准库端到端冒烟（Compose 与线上链接共用）
│  ├─ static/                    # 单端口模式的前端构建产物（构建生成，不入库）
│  ├─ tests/test_smoke.py        # 8 个 HTTP 链路用例，标准库 unittest，无需 pytest
│  ├─ tests/test_mcp.py          # 2 个 MCP 协议级用例（拉起 stdio 子进程）
│  ├─ tests/test_guard.py        # 6 个部署防护用例（限流 / 预算 / 单端口 SPA）

│  ├─ Dockerfile  requirements.txt  .env.example
├─ frontend/
│  ├─ src/pages/{ChatPage,KnowledgePage,EvalPage}.tsx
│  ├─ src/lib/api.ts             # SSE 解析（fetch + ReadableStream）
│  ├─ src/App.tsx  src/styles.css
│  ├─ Dockerfile  nginx.conf  vite.config.ts
├─ docker-compose.yml
└─ .github/workflows/ci.yml      # 后端 unittest + 前端 build + Docker Compose 冒烟
```

---

## 与前身项目的差异

| 维度 | 案例三（课程实验） | 本项目 |
|---|---|---|
| 服务形态 | Gradio 单文件 | FastAPI 分层 + React 前端 + SSE |
| 知识载体 | 5227 字 Prompt 内联 89 条 | 29 篇文档 → RAG 检索 + 引用溯源 |
| 检索 | 无（全量知识塞上下文） | 向量 + BM25 混合，RRF 融合 |
| Agent | 无 | 4 工具 function calling 路由，max_steps=5 |
| 对外协议 | 无 | HTTP + SSE + **MCP（stdio，6 个工具）** |
| 评测 | 脚本直接调类 | 打 HTTP 全链路，落库、可看趋势 |
| 可观测 | 日志文件 | 埋点 + 指标接口 + 口径定义 + 前端看板 |
| 降级 | 单一异常映射 | 8 类降级路径，全部留痕 |
| 部署 | `python xxx.py` | Docker Compose 一键起（CI 真实验证）+ 单端口模式已公网上线，含限流与预算熔断 |
