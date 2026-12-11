# 系统架构

## 概述

Project Matrix 是一个基于"岗位制"设计的通用 Agent 底座，首个落地场景为投资分析员。服务端为 Python FastAPI + LangGraph，通过 HTTP API 和 SSE 向外部客户端提供能力。

在 `personal-system` 中，`personal-agent` 是独立的 Agent Application
和 Runtime 执行引擎，不拥有 `personal-assets` 的事实，也不拥有
`personal-os` 的用户和业务领域。用户、Finance、Research、durable write
由 `personal-os` 负责；Agent 通过通用 Tool Provider 协议使用这些能力。
Application/Adapter 层可从配置的 `personal-assets` 路径只读加载 Skills、RAG
文档和启动时 Memory projection，但不直接修改 Vault，也不执行 Vault Git。

当前另有由 OS 授权的 `matrix.investment.synthesis` 子进程入口。它消费 Go 内核准备的
冻结事实和版本化建议契约，只负责一次模型综合传输，不把研究方法、计算和写入职责
放入通用 Runtime。2026-12-11 源码基线为 OS `6453d60`（内核 v40、方法 18）、Agent `90c62fd`，两仓均与 `origin/master` 一致。

## 整体架构

```
┌────────────────────────────────────────────────────┐
│                   服务层 (FastAPI)                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────┐   │
│  │ 路由层    │ │ 中间件    │ │ 生命周期           │   │
│  │ /chat    │ │ Auth     │ │ 工具注册           │   │
│  │ /sessions│ │ CORS     │ │ Guardrails 装配    │   │
│  │ /skills  │ │          │ │ MCP Client 连接    │   │
│  │ /tools   │ │          │ │ RAG 初始化         │   │
│  │ /api/*   │ │          │ │ Code Sandbox 注册  │   │
│  └──────────┘ └──────────┘ └──────────────────┘   │
└────────────────────────────────────────────────────┘
             │
┌────────────┴────────────────────────────────────────┐
│                   核心层                             │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────┐   │
│  │ Agent    │ │ LLM      │ │ 编排              │   │
│  │ 岗位制   │ │ 多模型    │ │ Runtime + LangGraph│  │
│  │ 注册表   │ │ 客户端    │ │ Commander→Agent   │   │
│  └──────────┘ └──────────┘ └──────────────────┘   │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────┐   │
│  │ 工具      │ │ 技能      │ │ Guardrails       │   │
│  │ 注册表    │ │ 加载器    │ │ 输入/输出/工具     │   │
│  │ 能力声明  │ │ 执行器    │ │ 隐私/Trace        │   │
│  │ Finance  │ │          │ │ 间接注入          │   │
│  │ Web/Search│ │          │ │                   │   │
│  │ Code/MCP  │ │          │ │                   │   │
│  └──────────┘ └──────────┘ └──────────────────┘   │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────┐   │
│  │ 弹性机制  │ │ 进度监控  │ │                   │   │
│  │ 熔断器    │ │ 事件系统  │ │                   │   │
│  │ 优雅降级  │ │          │ │                   │   │
│  └──────────┘ └──────────┘ └──────────────────┘   │
└─────────────────────────────────────────────────────┘
             │
┌────────────┴────────────────────────────────────────┐
│                   基础设施层                          │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────┐   │
│  │ Store    │ │ Trace    │ │ Memory            │   │
│  │ 会话持久化│ │ OTel 导出 │ │ 演化引擎          │   │
│  │ SQLite   │ │ SQLite   │ │ 上下文压缩         │   │
│  └──────────┘ └──────────┘ └──────────────────┘   │
└─────────────────────────────────────────────────────┘
```

## 领域边界

### Runtime Core

Runtime Core 只负责一个独立 Agent operation 的执行：

- model/tool loop；
- operation phase、event、approval、effect journal；
- retry、timeout、cancel 和 recovery；
- 通用 `ModelPort`、`ToolExecutorPort`、`ContextPort` 和 `OperationStorePort`。

Runtime Core 不应依赖 FastAPI、LangGraph、AgentRegistry、`personal-os`、
Finance、Research、`personal-assets`、Vault 或 Git。

`owner_id`、`session_id` 在 Runtime 中只是不可解释的运行态关联键，
不代表 Runtime 拥有用户领域。

### Agent Application / Orchestration

Application 层负责：

- Commander 和 Domain Agent 定义；
- LangGraph 计划、DAG、Replan、Aggregate 和 Reflection；
- 将业务上下文转换为通用 Runtime request；
- 将用户确认和产品事件转换为 Runtime resume；
- 维护 HTTP/SSE 兼容契约。

这一层可以知道 Agent、Skill 和产品请求，但不应直接写 durable Vault。

### Tool Provider Boundary

工具分为三类：

1. 通用工具：当前运行时的 web、code、MCP 和媒体生成由
   `personal-agent` 注册；`personal-tools` 当前提供独立的捕获工具和
   Codex Skill，不是 Agent 运行时工具注册中心。未来接入其他独立通用工具时，
   仍不得定义个人事实。
2. 业务工具：Finance、Research 等产品数据优先由 `personal-os` 提供；
   Skills、RAG 和启动时 Memory projection 允许通过配置路径只读加载
   `personal-assets`，属于 Adapter 投影，不转移事实所有权。
3. durable write 工具：只调用 `personal-os` 的 operation-specific
   API，必须经过 Runtime approval 和 API/AssetStore 校验。

`src/matrix/tools/adapters/personal_os.py` 是远程 Tool Provider connector，属于
Adapter，不属于 Runtime Core。未来可以替换为其他 RPC 或进程内实现，
而不改变 Runtime domain/ports。

### User Boundary

当前系统是单用户单节点。`personal-agent` 可以接收不透明的用户和
session 上下文，用于运行态隔离、审计和恢复，但用户身份、产品配置和
业务权限的权威边界属于 `personal-os`。当前不建设多租户 Agent 服务。

### Agent Gateway 与运行时回调

```text
personal-os Agent Gateway
    -> personal-agent HTTP/SSE
        -> Generic ToolExecutorPort
            -> personal-os Tool Provider
```

这是一个受控的数据回调，不是 Runtime Core 对 `personal-os` 的领域依赖。
Tool Provider 只能执行请求中声明的工具，不能重新启动同一个 Agent operation，
也不能绕过 Runtime approval、personal-os API 或 AssetStore。

上述图描述通用聊天与工具回调。方法驱动投资研究使用另一条显式链路：

```text
personal-os ReviewService / Go researchengine
    -> matrix.investment.synthesis prepare|execute（受控 Python 子进程）
        -> 单次授权的 DeepSeek 请求
    -> Go 校验、原始回复/用量保全、API-owned AssetStore 归档
```

两条链路都不允许 Agent 直接修改 Vault。子进程入口不自行取数或调度，不共享通用
聊天的模型循环；恢复和是否允许本地重验由 OS 的冻结快照与授权规则判定。

## 关键设计决策

### API 与客户端边界

`personal-agent` 当前不内置 Web 管理界面，也不承担客户端页面渲染。
外部客户端通过 HTTP API 和 SSE 接入，使用登录、聊天、会话、技能、工具、
Runtime、记忆、Trace 和 MCP 等能力。`/docs`、`/redoc` 和 `/openapi.json`
仅用于 API 调试与契约查看。

### 岗位制 Agent

Agent 按"岗位"定义，每个岗位有独立的系统提示、工具集、技能集。系统采用"通用底座 + 领域聚焦"架构：Commander 作为通用底座负责规划和路由，4 个 Domain Agent 各聚焦一个领域。

| Agent ID | 名称 | 领域 | 工具 | 通用技能 | 领域技能 |
|----------|------|------|------|----------|----------|
| `commander` | 指挥官 | 通用 | 全部 | decision-mirror | wiki-health-check, karpathy-guidelines, personal-reflection, ingest-source-to-knowledge |
| `coding-assistant` | 编程助手 | coding | code.run_python, web_search, web_fetch, knowledge_search, mcp_browser_* | decision-mirror, karpathy-guidelines, planning-with-files | brainstorming |
| `investment-analyst` | 投资分析员 | investment | finance.*, finance_query, web_search, web_fetch, news_search, code.run_python, mcp_browser_* | decision-mirror | anomaly-diagnosis, portfolio-review, allocation-check, investment-research, investment-watchlist |
| `knowledge-manager` | 知识管理员 | knowledge | knowledge_search, web_search, web_fetch, news_search, code.run_python, mcp_browser_* | decision-mirror | ingest-source-to-knowledge, wiki-health-check, personal-reflection, brainstorming |
| `media-generator` | 媒体生成器 | media | agnes.* | — | — |

**路由逻辑**：Commander 根据用户意图自动路由到对应 Agent：
- 编程开发、代码分析、重构、调试 → `coding-assistant`
- 投资/金融分析 → `investment-analyst`
- 知识整理、信息检索、学习笔记 → `knowledge-manager`
- 图片/视频生成 → `media-generator`
- 简单问题 Commander 直接回答，跨领域问题制定计划后委派

#### AgentDefinition 数据类

每个 Agent 通过 `AgentDefinition` dataclass 定义，位于 `src/matrix/agent/base.py`：

| 字段 | 类型 | 说明 |
|------|------|------|
| `id` | `str` | 唯一标识（如 `coding-assistant`） |
| `name` | `str` | 中文名称（如 `编程助手`） |
| `description` | `str` | 简短描述，供 Commander 决策委派 |
| `domain` | `str` | 领域标签（`coding` / `investment` / `knowledge` / `media` / `commander`） |
| `persona` | `str` | System prompt 核心内容 |
| `expertise` | `list[str]` | 专业领域列表 |
| `tools` | `list[str]` | 工具名模式（支持 `*` 通配，空列表 = 全部可用） |
| `general_skills` | `list[str]` | 通用技能（skills/common/） |
| `domain_skills` | `list[str]` | 领域技能（skills/{domain}/） |
| `system_guidelines` | `list[str]` | 按需注入的行为准则（guidelines/） |
| `output_constraints` | `list[str]` | 输出约束规则 |
| `safety_rules` | `list[str]` | 安全规则 |
| `llm_provider` | `str` | LLM 提供方覆盖（可选） |
| `llm_model` | `str` | 具体模型覆盖（可选） |

`AgentDefinition` 提供以下关键方法：
- `all_skills` — 合并 `general_skills + domain_skills`
- `to_system_prompt()` — 生成完整的中文 system prompt
- `matches_tool(tool_name)` — 判断工具是否在 Agent 可用范围内
- `matches_skill(skill_name)` — 判断技能是否在 Agent 技能集中

### 工具体系

所有工具通过 `ToolRegistry` 统一注册，分类管理：
- `finance/` — 金融数据（持仓、快照、资产配置、资产查找）
- `web/` — 网页搜索、新闻搜索、网页抓取、天气、实时行情查询（finance_query）
- `code/` — Python 代码沙箱（需 `MATRIX_CODE_SANDBOX_ENABLED=true`）
- `mcp/` — 外部 MCP 服务器工具（如 Playwright 浏览器自动化）
- `rag/` — 知识库检索
- `agnes/` — 图片/视频生成

#### 工具能力声明（P3）

每个工具通过 `ToolDefinition.capabilities` 字段声明其能力标签，支持 Commander 在规划阶段根据任务需求匹配合适的工具和 Agent：

```python
ToolDefinition(
    name="finance.asset_lookup",
    description="按 ID、代码或名称查找资产",
    capabilities=["portfolio_analysis", "market_data"],
    ...
)
```

**能力标签体系**：

| 能力标签 | 含义 | 对应工具 |
|----------|------|----------|
| `market_data` | 实时行情/资产数据 | `finance_query`, `finance.asset_lookup` |
| `portfolio_analysis` | 持仓分析、资产配置 | `finance.holdings_summary`, `finance.bucket_allocation`, `finance.asset_lookup`, `finance.recent_snapshots`, `finance.snapshot_history` |
| `web_search` | 网页搜索 | `web_search` |
| `web_fetch` | 网页抓取 | `web_fetch` |
| `news_search` | 新闻搜索 | `news_search` |
| `weather` | 天气查询 | `weather` |
| `code_execution` | Python 代码沙箱 | `code.run_python` |
| `knowledge_base` | 知识库检索 | `knowledge_search` |
| `image_generation` | 图片生成 | `agnes.generate_image` |
| `video_generation` | 视频生成 | `agnes.generate_video` |

**能力聚合机制**：
- `ToolRegistry.get_capabilities_summary()` — 返回全局 `{capability: [tool_name, ...]}` 映射（capability 标签 → 具备该能力的工具名列表）
- `ToolRegistry.get_tool_capabilities()` — 返回 `{tool_name: [capabilities]}` 映射
- `AgentRegistry.agents_for_commander()` — 为每个 Agent 计算其可用工具集的 `capabilities_summary`，注入 Commander 的 system prompt 中

```
investment-analyst 可用能力示例（capability → 工具列表）：
- market_data: finance_query, finance.asset_lookup
- portfolio_analysis: finance.holdings_summary, finance.bucket_allocation,
  finance.asset_lookup, finance.recent_snapshots, finance.snapshot_history
- web_search: web_search
- web_fetch: web_fetch
- news_search: news_search
- code_execution: code.run_python
```

这使 Commander 能够在规划时做出更精准的 Agent 选择，例如："需要实时行情数据 → 选 investment-analyst（有 market_data 能力）"。

#### 统一执行策略入口

工具实际执行先经过 Runtime 的 `PlanCompiler`，再交给
`ToolExecutionGateway`。Compiler 只负责解析工具元数据、生成不可变
`ExecutionPlan` 并完成第一次策略判断，不调用任何 handler；Gateway 在真正
进入 `ToolRegistry` 前再次复核策略、审批绑定和参数摘要，然后才执行。
`ToolExecutionGateway.call()` 仍保留为兼容入口，但内部已经变为
`compile → execute`。

`ToolDefinition.policy_class` 用于声明工具的策略类别；如果无法从声明、
名称或能力标签解析出类别，工具归为 `unclassified`。

Runtime 管理的 Agent、ReAct 兼容入口和 Skill 入口均启用严格分类：
`unclassified` 工具会被拒绝，handler 不会执行。这样可以避免新接入工具
绕过统一策略边界。当前动态 MCP 工具仍默认标记为 `unclassified`，接入
具体 MCP 能力时需要先完成策略分类，再允许其进入严格入口。

### 独立 Runtime 的执行策略与调试边界

标准 function-calling 单 Agent 路径和 Agent-as-Tool 嵌套 Agent 均通过 Runtime Adapter 进入独立 AgentRuntime；Commander、LangGraph DAG、replan、aggregate 和 reflection
仍由上层编排。Runtime 只接收应用层已经解析好的 ExecutionPolicy，不反向
依赖 AgentRegistry、LangGraph 或 FastAPI。

- read_only 是默认策略；标记为 side_effect 的工具会在 Runtime 工具边界被拦截。
- writeback 允许普通、可恢复的 durable write 继续执行；只有工具显式声明
  `requires_approval=True` 的关键或不可逆操作才会暂停等待人工确认。
- 这不是放宽 Gateway：Gateway 仍会在执行前复核策略，`writeback.execute_plan`
  等高风险操作继续走 Runtime approval。
- Memory/Skill 管理 API 不直接写 Vault；mutation 经 `personal-os /api/vault/*`
  使用 operation-specific 校验和 AssetStore。
- WritebackService 第一批只开放 `finance.snapshot.create`，采用 plan → approval → execute；
  `MATRIX_WRITEBACK_APPROVAL_MODE=auto_allowlist` 可对显式 allowlist 操作启用策略自动审批，
  但仍会创建 Runtime approval 和 effect journal。
- preset（当前 default、investment_research）只是命名配置，负责输出风格和策略参数，不是另一套 Agent。
- DebugTrace 默认关闭。开启后只挂在当前 RunHandle 和 SSE 调试事件上，保存模型请求/响应、工具轨迹和策略诊断的脱敏内存副本，不写 Runtime SQLite durable events，也不写 Vault。
- 进程重启恢复采用 fail-closed：`waiting_approval` 保留并允许用户继续审批；模型请求、工具执行、恢复中的其他中间态统一转为 `recovery_required`，记录 `recovery_required` 事件，不自动重放外部 effect。
- Runtime effect journal 只用于审计未结算副作用，不作为自动重放授权；需要重试时由上层发起新的操作。
- Workflow run、DAG step、ApprovalSet、ApprovalRequest 和 operation snapshot 共享 durable 标识链路；
  审批决定必须同时通过 owner、operation、approval set 和 expected version 校验。
- 同一 session 的多个 DAG waiting operation 可由一次 `/chat/confirm` 批量恢复；
  请求必须显式携带 `approval_set_id` 和逐条 `decisions`，ApprovalSet 负责聚合审批状态和幂等决定。
- Agent-as-Tool 的递归深度控制仍属于应用层；每次嵌套委派创建独立的非 top-level Runtime operation，避免与父操作共享可变执行快照。
- Runtime SQLite 中的会话、operation、审批、effect、工具结果和检查点可能不可重建，
  在完成受控归档前不得按缓存清理，schema 变化也不是删除授权。内存 DebugTrace 与
  持久化 Trace/审计数据库分开处理；定制数据路径须加入实际保全范围。盘点、备份、
  复验与隔离恢复边界见[运行态数据保全与恢复](../../docs/runtime-data-lifecycle.md)。

#### Runtime 真流式事件链路

Runtime 的模型执行采用增量事件消费，不再等待一次完整 `complete()` 结果后再生成事件：

```text
Provider SSE / CLI stream
    -> ModelPort.stream()
    -> RuntimeEvent
    -> durable operation journal
    -> bounded RunHandle event channel
    -> LangGraph event queue / HTTP SSE
```

- `RuntimeEvent` 是 Runtime 内部唯一事件信封，按 operation 的 `sequence` 有序提交。
- `message_delta`、`tool_update`、`message_end` 等事件在模型流到达时立即提交并转发；工具参数 delta 在 Runtime Core 内组装为完整 `ToolCall` 后才执行。
- DeepSeek Chat Completions API 和 Anthropic Messages API 使用原生文本/工具流；其他 provider 仍通过同一个 `ModelPort.stream()` 契约进入 Runtime，未提供原生工具流的 provider 只在工具决策处降级为一次性 provider 调用。
- LangGraph 在后台线程推进，前台持续排空结构化事件队列，因此图节点未结束时 token、工具状态和审批事件也可以抵达 SSE。
- 客户端重连使用 `/api/runtime/operations/{id}/events?after_sequence=N` 补拉 durable 事件；`N` 应保存为客户端已处理的最大 sequence。
- 事件先完成 durable commit，再进入实时通道。事件通道关闭只取消当前消费，不会自动重放未确认的外部 effect。

HTTP /api/chat 可选接收 agent_mode 与 preset；未提供时保持现有默认行为。

### 编排系统

#### Plan-and-Execute 流程

多步任务通过 Commander + DAG 拓扑排序协调执行：

```
commander_plan → _route_dag_first → [Send("runtime_delegate") × N 并行]
    → replan_node → _route_after_replan（循环）
    → aggregate
```

- **Commander** 生成 `delegation_plan`，包含步骤定义、Agent 分配、依赖关系
- **DAG 路由** 按拓扑排序取出无依赖步骤并行执行，有依赖步骤顺序执行
- **重规划** 每批步骤执行后检查，最多 2 次修正机会
- **聚合** 汇总所有步骤结果生成最终回答

#### 执行进度监控（P2）

通过结构化进度事件实时反馈多步执行状态，客户端从 SSE 流中接收 `type: "progress"` 事件。

**事件类型**：

| 事件 | 触发节点 | 数据结构 |
|------|----------|----------|
| `plan_created` | `commander_plan_node` | `{type, plan_type, total_steps, steps, message}` |
| `step_start` | `runtime_delegate_node` / Runtime | `{type, step, total, agent, task, message}` |
| `step_done` | `runtime_delegate_node` / Runtime | `{type, step, total, result_preview, message}` |
| `step_error` | `runtime_delegate_node` / Runtime | `{type, step, error, message}` |
| `replan` | `replan_node` | `{type, reason, attempt, message}` |

**传输机制**：编排事件和 `RuntimeEvent` 通过 `configurable.event_queue`（`queue.Queue`）
传递，SSE 适配层统一映射为产品事件。无 event_queue 时静默丢弃，不崩溃。
LangGraph 执行与队列排空并行，避免节点完成前阻塞实时输出。

### 弹性机制

#### CircuitBreaker 熔断器

防止工具连续失败浪费 token 和 API 配额。位于 `_helpers.py`。

**状态机**：

```
CLOSED ──(3 次连续失败)──> OPEN ──(30s 冷却)──> HALF_OPEN
  ↑                                                    │
  └────────────(成功)──────────────────────────────────┘
  └────────────(失败)────────> OPEN
```

**关键参数**：
- `failure_threshold`: 3 次连续失败
- `cooldown_seconds`: 30 秒冷却
- 隔离：按 `session_id` 隔离，不同会话互不影响

**集成点**：Runtime Tool Adapter/工具注册表在每次工具调用前检查熔断状态，被熔断的工具从模型可见工具列表中移除（`_prune_tools()`），避免模型反复调用已失败的工具。

#### 优雅降级（P0）

在 `aggregate_node` 中实现三层回退，确保用户始终收到有意义的回复：

1. **正常聚合**：所有 Agent 结果正常，LLM 汇总生成回答
2. **LLM 友好降级**：所有 Agent 结果均含错误时，用 LLM 生成友好的错误说明
3. **硬编码回退**：LLM 调用也失败时，返回硬编码的兜底消息，包含尝试的操作和失败原因

```python
# aggregate_node 三层降级
if all_errors:
    try:
        final_answer = await llm.complete(degradation_prompt, ...)
    except Exception:
        final_answer = _hardcoded_fallback(attempted_actions, errors)
```

### 安全模型

- 所有工具默认只读，写操作需受控接口
- 代码执行：7 层安全（进程隔离/文件隔离/资源限制/超时/输出截断/HITL/CodeGuard）
- Guardrails 管线：输入守卫 → 间接注入检测 → 工具守卫 → 输出守卫 → 隐私脱敏
- 工具调用记录审计日志（SQLite Trace，支持 OTel spans）

### 记忆系统

Matrix 采用多层记忆架构，结合 MemoryEvolution 管线自动维护记忆质量。

#### 记忆层级

| 记忆层 | 实现 | 说明 |
|--------|------|------|
| 工作记忆 | `state.working_memory` (pinned + insights) | 当前会话的临时上下文 |
| 情景记忆 | SQLite `messages` 表 + `get_history()`（返回含 `message_id` 的消息树） | 历史对话消息 |
| 语义记忆 | RAG (ChromaDB + BM25) | 长期知识检索 |
| 程序记忆 | Skills（目录化 `SKILL.md` + YAML frontmatter） | 可复用的执行流程 |
| 用户画像 | `user_profile` 表 | 用户偏好、策略 |
| 记忆候选 | `memory_candidates` 表 | 自动抽取的硬规则，需用户确认后才升级为 policy |

硬规则的自动抽取不会直接进入 `user_profile` 或提示词，而是先进入 `pending`
候选区。用户通过候选审批接口确认后，系统才写入 `policy`、同步 Vault 并更新
记忆检索索引；拒绝候选只记录审核结果，不产生长期记忆。

#### MemoryEvolution 4 阶段管线

每次对话后以后台任务运行，位于 `src/matrix/memory/evolution.py`：

**Stage 1: Importance Scoring（重要性评分）**
- 公式：`importance = decay_weight × type_weight × (1 + recency_boost)`
- `decay_weight`：`2^(-age / half_life)`，policy 类型固定为 1.0（不衰减）
- `type_weight`：policy = 2.0，preference = 1.0
- `recency_boost`：3 天内更新的记忆乘 1.5

**Stage 2: Conflict Detection（冲突检测）**
- 两条记忆 key 相似度 ≥ 0.75 且 value 矛盾时判定为冲突
- 检测逻辑：布尔对立（yes/no）、否定词模式（"不xxx"、"not xxx"）
- 解决策略：保留更新时间更新的那条

**Stage 3: Consolidation（合并）**
- 条件：key 相似度 ≥ 阈值、values 不冲突、同类型
- 有 LLM 时调用 LLM 语义合并，无 LLM 时用 Jaccard 相似度判断
- 精确重复直接删除旧条目

**Stage 4: Active Forgetting（主动遗忘）**
- 触发条件：记忆总数 > `max_memories`（默认 80）
- 保护规则：policy 类型永不遗忘、1 天内更新的不遗忘
- 按 importance 升序删除最低价值的 preference 记忆

### 反思回路（Reflexion）

位于 `orchestration/nodes/commander.py → reflection_node`，在 Agent 输出后评估回答质量：

- LLM 评估回答是否完整、准确、符合用户要求
- 不合格时生成 self-reflection 并重试（最多 1 次）
- 与 `anti_hallucination.py` 的 `verify_all_claims()` 配合，将事实性验证结果注入反思 prompt
- 验证通过（无 contradicted / unverified 声明）时跳过反思，节省 token

### HITL 确认系统

高风险操作需要人工确认（Human-in-the-Loop），通过 SSE 暂停-恢复机制实现：

| 端点 | 方法 | 说明 |
|------|------|------|
| `/chat/confirm` | POST | 确认或跳过高风险操作，恢复对话 |

**高风险操作类型**：
- `code.run_python` — 代码执行
- `mcp_browser_click`、`mcp_browser_type`、`mcp_browser_select_option`、`mcp_browser_press_key` — 浏览器交互
- `mcp_browser_save_state`、`mcp_browser_restore_state` — 浏览器状态操作

HITL 流程：Agent 遇到高风险操作后，Runtime 创建 durable ApprovalSet 和 ApprovalRequest，
SSE 流暂停并发送 `confirm_request` 事件；客户端展示确认界面，用户确认/跳过后，
通过 POST `/chat/confirm` 携带 `approval_set_id` 和逐条 `decisions` 恢复执行。Runtime approval
不依赖 ChatService 的进程内缓存；进程重启后仍可依据 operation_id、approval_set_id
和 expected operation version 恢复。

### DataBus 上下文管理

`src/matrix/context/` 实现 4 层上下文管理架构，解决长对话中的 token 窗口溢出问题：

**L1: ToolResultRefStore（工具结果引用存储）**
- 阈值：单结果 > 8000 字符 或 > 10 个数组元素 → 触发外化
- 大结果存入 SQLite，上下文中仅保留引用对象 `{__stored, __refId, __summary, __hint}`
- 提供 `get_stored_data(refId)` 工具供 LLM 按需取回完整数据
- 默认 TTL 1 小时，过期自动清理

**L2: SemanticCompressor（语义压缩，预留）**

**L3: Compaction（上下文压缩）**
- 触发条件：token 使用量 ≥ 85% 上下文窗口
- 目标：压缩到约 30% 窗口
- 输出结构化 JSON：`user_goal`、`execution_history`、`abandoned_paths`、`critical_context`、`data_references`
- 使用 pipeline LLM 执行，失败时降级为简单截断

**L4: DataBus（数据索引）**
- 扫描 messages 中的 `__refId` 引用，构建 `refId → summary` 紧凑索引
- 索引注入系统提示，让 LLM 知道有哪些数据可用

**Budget 预算控制**（`context/budget.py`）：
- 拒绝阈值：98%（具体成本和模型由当前评估配置决定）
- 警告阈值：90%
- 输出预留：4096 tokens

## 路由表

### 根路由

| 路径 | 方法 | 功能 |
|------|------|------|
| `/healthz` | GET | 健康检查（服务状态、LLM 可用性、provider/model） |
| `/rag/warmup` | POST | 异步启动 RAG 初始化 |

### 聊天与会话

| 路径 | 方法 | 功能 |
|------|------|------|
| `/chat` | POST | SSE 流式对话 |
| `/chat/stream` | GET | SSE 流式对话（兼容 EventSource） |
| `/chat/confirm` | POST | HITL 确认，恢复暂停的对话 |
| `/chat/confirm` | GET | GET 版 HITL 确认 |
| `/reset` | GET/POST | 重置会话 |

### 会话管理

| 路径 | 方法 | 功能 |
|------|------|------|
| `/sessions` | GET | 列出当前用户的最近会话 |
| `/sessions/{id}` | GET | 获取会话元数据 |
| `/sessions/{id}` | DELETE | 删除会话 |
| `/sessions/{id}/messages` | GET | 获取会话消息历史 |
| `/sessions/batch-delete` | POST | 批量删除多个会话 |
| `/sessions/batch-archive` | POST | 批量归档（隐藏）会话 |
| `/sessions/batch-unarchive` | POST | 批量取消归档 |
| `/sessions/{id}/branch` | POST | 从指定消息创建会话分支 |
| `/sessions/{id}/branch-summaries` | GET | 获取已放弃分支的生成摘要 |
| `/sessions/{id}/branches` | GET | 列出会话的所有分支 |
| `/sessions/{id}/leaf` | GET | 获取会话当前叶子节点 |

### 技能管理

| 路径 | 方法 | 功能 |
|------|------|------|
| `/skills` | GET | 列出所有可用技能 |
| `/skills` | POST | 创建新技能 |
| `/skills/{name}` | PUT | 更新技能 SKILL.md |
| `/skills/{name}` | DELETE | 删除技能目录 |
| `/skills/{name}/knowledge` | GET | 列出技能知识文件 |
| `/skills/{name}/knowledge/{filename}` | GET/PUT/DELETE | 读写删知识文件 |
| `/skills/{name}/scripts/{filename}` | GET/PUT/DELETE | 读写删脚本文件 |

PUT/POST/DELETE mutation 由 `personal-os` 执行 durable write；本服务只负责请求
校验、内容生成和成功后的 Skill reload。

### 工具与提供商

| 路径 | 方法 | 功能 |
|------|------|------|
| `/tools` | GET | 列出已注册工具 |
| `/tools/call` | POST | 直接调用工具 |
| `/api/provider` | GET | 列出可用 LLM/图像/视频提供商 |
| `/api/provider` | POST | 切换会话的 LLM 提供商/模型 |

### Runtime 与记忆

| 路径 | 方法 | 功能 |
|------|------|------|
| `/api/runtime/operations` | GET | 查询当前用户的 Runtime operations |
| `/api/runtime/approvals` | GET | 查询待处理审批 |
| `/api/runtime/operations/{id}/events` | GET | 查询 operation 事件，支持 `after_sequence` 增量补拉 |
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

### 投研综合契约与保全

旧 V3 研究 HTTP 路由已退出，不属于本服务的现行端点。新提交和当前报告读取由
OS 的 `/api/investment/research/core/requests` 与 `/api/investment/research/core/state`
提供；本仓 `investment/` 消费可信能力包、冻结事实和外部授权。

当前 `investment-advice-v6` 要求绑定研究/标的/方法/上下文及事实摘要；程序拥有金融
数值、估值、方法适用性和买入限制，模型只解释经营依据与行动取舍。股票、指数基金、
主动基金使用不同方法和提示输入，不能将基金倍数参考解释为完整内在价值。
当前新研究不接收个人持仓，不授权文件写入或交易。

模型请求先精确计量并校验 tokenizer、授权对象及预算，最多一次综合；原始请求、
回复和用量由 OS 保全，响应未知时不自动重发。已结清回复的本地重验、归档失败恢复
与新收费请求分开，失败记录不覆盖或改写为成功。

当前方法与验证边界见[研究缺口处理](../../personal-os/docs/research-gap-resolution.md)。
六样本真实调用的内容审查尚未全部通过，本轮能力和部署工程检查也不替代真实建议
有用性验收；历史 V3 设计及旧验收记录只保留其阶段语境。

### 认证

| 路径 | 方法 | 功能 |
|------|------|------|
| `/api/auth/register` | POST | 注册新用户 |
| `/api/auth/login` | POST | 用户登录 |
| `/api/auth/logout` | POST | 用户登出 |
| `/api/auth/stream-ticket` | POST | 创建 SSE 流式请求票据 |

### 文件上传

| 路径 | 方法 | 功能 |
|------|------|------|
| `/api/upload` | POST | 上传文件（PNG/JPEG/WebP/GIF/PDF/TXT/MD/CSV/JSON/YAML/YML，最大 10MB） |

### Trace 追踪

| 路径 | 方法 | 功能 |
|------|------|------|
| `/api/trace/sessions` | GET | 列出最近的 trace 会话 |
| `/api/trace/sessions/{id}` | GET | 获取指定会话的 trace 事件 |
| `/api/trace/events` | GET | 查询 trace 事件（支持过滤和分页） |
| `/api/trace/stats` | GET | 整体 trace 统计 |
| `/api/trace/spans` | GET | 查询 OTel 标准化 spans |
| `/api/trace/otlp/export` | GET | 获取缓冲的 OTLP 导出数据（调试） |

### MCP 管理

| 路径 | 方法 | 功能 |
|------|------|------|
| `/mcp/servers` | GET | 列出所有 MCP 服务器及连接状态 |
| `/mcp/servers` | POST | 添加 MCP 服务器 |
| `/mcp/servers/{name}` | PUT | 更新 MCP 服务器配置 |
| `/mcp/servers/{name}` | DELETE | 删除 MCP 服务器 |
| `/mcp/servers/{name}/toggle` | POST | 切换启用/禁用状态 |

## 技术栈

| 层 | 技术 |
|----|------|
| 后端框架 | Python 3.10+, FastAPI, LangGraph |
| LLM | DeepSeek（`llm/deepseek.py`）；Agnes 用于图片/视频生成 |
| 向量检索 | ChromaDB, sentence-transformers, BM25 |
| 可观测 | OpenTelemetry (OTLP), SQLite Trace |
| 存储 | SQLite (会话), 本地文件系统 (技能) |
| MCP | mcp>=1.27.0, Playwright |
