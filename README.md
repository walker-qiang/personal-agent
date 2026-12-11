# Project Matrix — 个人智能协作网络

基于“通用底座 + 领域聚焦”架构的 Agent API 与 Runtime 服务，内置 5 个 Agent（Commander + 4 个 Domain Agent），覆盖编程、投资、知识管理、媒体生成四大领域。顶层执行统一进入独立 Runtime；Runtime 负责可恢复 operation、approval、effect 和 session 状态。

在 `personal-system` 中，`personal-agent` 是通用 Agent Application
和 Runtime 执行引擎。`personal-os` 拥有用户、Finance、Research
和 durable write；`personal-agent` 负责自身的 MCP 客户端配置与注册，
其 Runtime Core 只接收不透明运行上下文
和受控 Tool Provider 能力，整个服务不拥有 `personal-assets` 的长期事实。
Application/Adapter 层可从配置的 `personal-assets` 路径只读加载 Skills、RAG
文档和启动时 Memory projection；`personal-agent` 不直接修改 Vault，也不对
Vault 执行 Git 操作。

方法驱动投研还有独立的受控子进程入口：OS 调用 `matrix.investment.synthesis`
消费冻结事实与授权、最多综合一次。它不经过通用聊天的 LangGraph/Runtime 调度，
也不持有金融计算、资料补查和归档职责。

## 架构

```
personal-agent/                     # 独立 Git 仓库
├── src/matrix/                     # 核心框架包
│   ├── agent/                      # Agent 定义与注册
│   │   ├── base.py                 # AgentDefinition 数据类
│   │   ├── commander.py            # Commander Agent 定义
│   │   ├── registry.py             # AgentRegistry 注册中心
│   │   └── domain_agents/          # 领域 Agent 定义
│   │       ├── coding_assistant.py # 编程助手
│   │       ├── investment_analyst.py # 投资分析员
│   │       ├── knowledge_manager.py  # 知识管理员
│   │       └── media_generator.py  # 媒体生成器
│   ├── chat/                       # 对话编排服务
│   ├── context/                    # 上下文管理（DataBus、Compaction、Budget）
│   ├── evaluation/                 # 评估框架（Eval runner、baseline、metrics）
│   ├── guardrails/                 # 安全护栏（输入/输出/间接注入/隐私/Tool）
│   ├── investment/                 # OS 授权的契约校验与单次模型综合传输
│   ├── llm/                        # LLM 客户端（DeepSeek；Agnes 用于媒体生成）
│   ├── memory/                     # 记忆演化（MemoryEvolution 4 阶段管线）
│   ├── observability/              # 可观测性（SQLite Trace、OTel）
│   ├── orchestration/              # LangGraph 编排（图、节点、状态、反幻觉）
│   ├── rag/                        # 向量检索（ChromaDB + BM25）
│   ├── runtime/                    # 独立 Runtime Core（operation 生命周期、model/tool loop、approval、effect）
│   ├── server/                     # FastAPI API 服务（路由、中间件）
│   ├── skills/                     # 技能加载与执行
│   ├── tools/                      # 工具注册（finance/agnes/code/web/mcp/rag）
│   ├── config.py                   # 统一配置
│   ├── rate_limiter.py             # 请求限流
│   ├── store.py                    # 持久化存储（SQLite）
│   └── vault_client.py             # personal-os 受控 Vault API 客户端（Memory / Skill mutation）
├── docs/                           # 项目文档
│   ├── architecture.md             # 当前系统架构
│   ├── quality-gate-plan.md        # 当前质量门禁
│   └── archive/                    # 已完成方案和历史差距记录
├── scripts/                        # 运维脚本
├── tools/mcp/                      # 独立 MCP server 源码（browser/utility）
├── tests/                          # 测试用例
└── var/                            # 运行时数据（不提交）
```

## 快速开始

```bash
# 安装依赖
uv sync

# 配置环境变量
cp .env.example .env
# 至少配置 JWT_SECRET 和 DEEPSEEK_API_KEY。
# 当前文本 provider 为 DeepSeek。

# 启动
./.venv/bin/python -m matrix
```

## Agent 列表

| Agent | 领域 | 说明 |
|-------|------|------|
| `commander` | 通用 | 指挥官，负责规划、路由和汇总 |
| `coding-assistant` | coding | 编程开发、代码分析、重构、调试 |
| `investment-analyst` | investment | 投资分析、持仓管理、市场研究 |
| `knowledge-manager` | knowledge | 知识整理、信息检索、学习笔记 |
| `media-generator` | media | 图片/视频生成 |

## 端点

### 聊天与会话

| 端点 | 方法 | 说明 |
|------|------|------|
| `/chat` | POST | SSE 流式对话 |
| `/chat/stream` | GET | SSE 流式对话（兼容 EventSource） |
| `/chat/confirm` | POST/GET | HITL 确认，恢复暂停的对话 |
| `/reset` | GET/POST | 重置会话 |

### 会话管理

| 端点 | 方法 | 说明 |
|------|------|------|
| `/sessions` | GET | 列出最近会话 |
| `/sessions/{id}` | GET/DELETE | 会话详情/删除 |
| `/sessions/{id}/messages` | GET | 会话消息历史 |
| `/sessions/batch-delete` | POST | 批量删除 |
| `/sessions/batch-archive` | POST | 批量归档 |
| `/sessions/batch-unarchive` | POST | 批量取消归档 |
| `/sessions/{id}/branch` | POST | 从指定消息创建会话分支 |
| `/sessions/{id}/branch-summaries` | GET | 获取分支摘要 |
| `/sessions/{id}/branches` | GET | 列出会话的所有分支 |
| `/sessions/{id}/leaf` | GET | 获取会话当前叶子节点 |

### 技能管理

| 端点 | 方法 | 说明 |
|------|------|------|
| `/skills` | GET/POST | 技能列表/创建 |
| `/skills/{name}` | PUT/DELETE | 技能更新/删除 |
| `/skills/{name}/knowledge/{file}` | GET/PUT/DELETE | 知识文件读写 |
| `/skills/{name}/scripts/{file}` | GET/PUT/DELETE | 脚本文件读写 |
| `/skills/{name}/knowledge` | GET | 列出技能知识文件 |

### 工具与提供商

| 端点 | 方法 | 说明 |
|------|------|------|
| `/tools` | GET | 列出已注册工具 |
| `/tools/call` | POST | 直接调用工具 |
| `/api/provider` | GET/POST | LLM 提供商列表/切换 |

### Runtime 与记忆

| 端点 | 方法 | 说明 |
|------|------|------|
| `/api/runtime/operations` | GET | 查询当前用户的 Runtime operations |
| `/api/runtime/approvals` | GET | 查询待处理审批 |
| `/api/runtime/operations/{id}/events` | GET | 查询 operation 事件 |
| `/api/runtime/operations/{id}/retry-context` | GET | 获取 recovery-required operation 的安全重试上下文 |
| `/memory/list` | GET | 查询用户记忆 |
| `/memory/candidates` | GET | 查询待确认或已审核的记忆候选 |
| `/memory/candidates/{id}/approve` | POST | 确认候选并写入 policy（需要 `confirm: true`） |
| `/memory/candidates/{id}/reject` | POST | 拒绝记忆候选 |
| `/memory` | POST | 创建用户记忆 |
| `/memory/{key}` | DELETE | 删除用户记忆 |
| `/memory/evolve` | POST | 手动触发记忆演化 |
| `/memory/lessons` | GET | 查询跨会话经验教训 |
| `/memory/lessons/{id}` | DELETE | 删除经验教训 |

### 投研综合（由 personal-os 授权）

股票与基金的新请求由 `personal-os /api/investment/research/core/requests` 统一接收。
Go 方法驱动内核拥有身份核验、资料、公式、预算、恢复和归档；Agent 提供
`python -m matrix.investment.synthesis inspect|prepare|execute` 的受控传输，不提供旧 V3 HTTP 研究路由。
`inspect` 离线核验可信契约和 `deepseek-recipe==0.2.0` 依赖，返回实际 CLI 构建身份；
它不读取凭据、tokenizer 或调用模型。新机器的研究环境需安装 `[mcp,research]` extra，
可通过 `personal-os/tools/setup-mac.py --install` 初始化。
`prepare` 校验请求/事实/契约/授权绑定并计算精确输入预算，`execute` 只发送一次
已授权模型请求，原始回执交回 OS 保存；未知结果不自动重试或修复。

2026-12-11 源码基线为 OS `6453d60`（内核 v40、方法 18）、Agent `90c62fd`（两者均与 `origin/master` 一致），建议协议为 v6、追加校验 v9。
只消费程序提供的事实、价格、计算和限制，模型负责定性解释及行动取舍；新研究不发送
个人持仓数据、不执行交易、不直接写 Vault。已登记方法与已适配市场是不同覆盖边界。
工程检查、零模型回放和真实建议有用性分别验收；六样本内容审查未全部通过，
本轮工程改进的验收尚待统一收口。当前边界见
[方法与缺口处理](../personal-os/docs/research-gap-resolution.md)；旧引用修复与 V3 记录仅作历史追溯。

### 其他

| 端点 | 方法 | 说明 |
|------|------|------|
| `/healthz` | GET | 健康检查 |
| `/api/auth/register` | POST | 注册 |
| `/api/auth/login` | POST | 登录 |
| `/api/auth/logout` | POST | 登出 |
| `/api/auth/stream-ticket` | POST | 创建 SSE 流式请求票据 |
| `/api/upload` | POST | 文件上传 |
| `/rag/warmup` | POST | 异步启动 RAG 初始化 |
| `/api/trace/sessions` | GET | Trace 会话列表 |
| `/api/trace/sessions/{id}` | GET | Trace 详情 |
| `/api/trace/events` | GET | Trace 事件查询 |
| `/api/trace/stats` | GET | Trace 统计 |
| `/api/trace/spans` | GET | OTEL 标准化 spans |
| `/api/trace/otlp/export` | GET | OTLP 导出数据 |
| `/mcp/servers` | GET/POST | MCP 服务器管理 |
| `/mcp/servers/{name}` | PUT/DELETE | MCP 服务器更新/删除 |
| `/mcp/servers/{name}/toggle` | POST | MCP 服务器启用/禁用 |

服务本身不再内置 Web 管理界面。客户端通过 HTTP API 和 SSE 接入；
`/docs`、`/redoc` 和 `/openapi.json` 仅用于 API 调试与契约查看。

## 当前执行边界

- 默认模式为 `read_only`。
- `writeback` 只允许显式 allowlist 操作，并且必须经过 Runtime approval。
- `writeback.execute_plan` 通过 `personal-os` API 执行，Agent 不直接写 `personal-assets`。
- Memory 和 Skill mutation 调用 `personal-os /api/vault/*`，由 AssetStore 提交和同步。
- Finance/Research 的 `personal_os.*` 工具属于远程 Tool Provider connector；
  Runtime Core 不直接依赖 `personal-os` 业务对象。
- 当前运行时的 web、code、MCP 和媒体生成工具由 `personal-agent` 注册；
  `personal-tools` 当前提供独立的捕获工具和 Codex Skill，不是 Agent
  运行时工具注册中心。
- Skills、RAG 和启动时 Memory projection 可只读访问 `personal-assets`；所有
  durable mutation 仍由 `personal-os` API 和 AssetStore 执行。
- Runtime SQLite 保存可恢复运行态，不是 finance facts 或 broader knowledge 的事实源。
- 会话、检查点、审批、effect、模型/工具原始结果、授权和审计等可能不可重建，不能按普通
  缓存清理。现有保全工具只覆盖声明路径，定制路径需 `--extra`，具体见
  [运行态数据保全与恢复](../docs/runtime-data-lifecycle.md)。

## 开发

```bash
# 运行测试
./.venv/bin/python -m pytest

# 开发启动
bash scripts/dev.sh
```
