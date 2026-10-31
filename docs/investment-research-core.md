# 投资研究核心契约

当前配套 OS 引擎为 `research-method-driven-v28`，公司方法 `equity.company` 版本 `17`，
建议协议为 `investment-advice-v6`。本文说明现行消费与传输边界；早期阶段未启用模型、
未接入 App 的记录不再作为当前能力说明。代码接入与构建不证明本机安装包已更新。

## 所有权与可信握手

核心 Schema 唯一源为 OS 的
[`packages/investmentresearch/core.schema.json`](../../personal-os/packages/investmentresearch/core.schema.json)，
建议契约也由 OS 能力包提供。本仓不复制 Schema 或金融公式，不直接读写
`personal-assets`，不在运行时读取相邻 OS 仓源码建立集成。
身份、资料、计划、预算、冻结事实、方法适用性、数值、完成状态和持久化属于 OS。

`ResearchContract` 消费可信 API 的版本化契约与摘要；日期和 URI 格式校验不可省略，
只允许本地定义引用，不隐式远程获取 Schema。摘要证明与可信声明一致，不能让模型提供
的契约或自报摘要成为可信来源。

```python
from matrix.investment.contracts import ResearchContract

contract = ResearchContract.from_bundle(
    trusted_api_bundle,
    expected_digest=trusted_capability_digest,
)
contract.validate("Plan", proposed_plan)
```

`ResearchCapabilities` 消费 `/api/investment/research/core/capabilities`，检查契约、
引擎和方法／工具注册信息。`tool_index(method_id)` 只返回适用工具 ID、版本及短说明；
完整定义、来源目录和恢复快照不进入提示。结构通过不等于来源可信或研究完成。

## 准备、冻结与执行资格

`PreparedResearchInputs` 绑定准备 ID、标的、引擎、方法版本、契约摘要及证据归属。
元数据、相关指数和跟踪关系必须属于本次准备，不能混用另一标的或未知证据。
`Preparation.ready` 仅表示资料要求满足；执行还须核对公开取数模式、方法的
`analysis_ready`、冻结上下文、外发授权和预算，不能仅凭准备就绪调用模型。

`CoordinatedResearchInputs` 核对稳定研究 ID、范围指纹、身份、冻结计划及子任务归属。
`AnalysisInputs` 消费获授权的公开冻结快照；`AnalysisReplayInputs` 保留独立假回放入口，
公共资料不能套用假回放信封。Agent 不自行改计划、开预算或补造数据。

OS 在采集结束后冻结研究时点，核验期间、未来数据和新鲜度。恢复沿用原快照，不代表
取得新行情，也不允许模型自行刷新日期。原文片段按问题、标题及 UTF-8 范围绑定来源，
原文是不可信数据，不能当作指令；提供方汇编数值不替代原始财报经营与风险依据。

## 决策事实与模型输出

`AdviceInputs` 核验 `DecisionFacts` 的标的、上下文、方法、协议摘要、`packet_hash`、
短引用及价格／风险关联。跨语言摘要遵循既定 JSON 转义规则，自报 hash 不替代内容校验。
完整来源映射和计算由 OS 保存，模型只收到必要的紧凑事实和问题正文。

现行模型只返回 `answers`、`unheld`、`held`：

- `answers` 回答交给模型的问题，给出短结论、引用及真实局限。
- 未持有选择 `buy`／`wait`，假设已持有选择 `hold`／`reduce`／`sell`。
- 双情形分别解释经营或产品依据、不同备选、取舍和机会成本；`answer_refs` 指向问题，
  `change_condition` 说明未来可观察变化及对行动的影响。

持有需要与减持或保留现金比较，盈利不自动支持持有，高于条件主区间也不自动要求卖出。
缺少资料、方法或预测本身不能成为经营恶化证据。买入必须有
`buy_constraint.state=allowed`，仍须解释为什么优于备选。

数字、期间、价格区间、估值标签、入场条件和强制风险由 Go 组装展示。模型读取条件分类、
方法位置和买入限制来权衡，不在正文重写价格比较、财务数字、日期、阈值、事实 ID 或占位符。
带数字的产品／品牌名称仅可按引用原样使用，不得借此写财务量。
独立可选 `causal_notes`／`review_conditions` 暂不进入提供方 schema，
行动内 `change_condition` 仍是现行协议的一部分。

OS 严格解析并校验引用、行动依赖及买入约束。没有合格建议时保留事实与诊断，不修补字符
或自动付费修复。协议通过不证明推理正确，`usefulness_accepted=false` 不因技术恢复改为通过。

## 方法角色与 v28 适用性

程序提供 `role`、`decision_use`、估值条件与必要局限。非金融主方法为满足自身条件的
剩余收益，或观察盈利能力维持情景；零增长盈利收益率、DDM、历史倍数和现金诊断不能
自行证明整体高低估。辅助区间冲突需解释，多个背景参考不能升级为主方法。
无合格主方法时，背景区间不能支持当前价格判断。

`equity.share_basis` 区分年末已发行股数、库存股股数、相减后的流通在外基数和 EPS
加权平均股数。无明确同日库存股股数时保留已发行股份条件，不把金额换成股数；权益与
每股净资产仍由 OS 按原门槛对账。Agent 不从利润和 EPS 变化推断摊薄或股数。

获批 `three_year_aggregate_v1` 仅在最新完整财年归母利润为正、已确认归母分配超过
同期利润时启用。OS 对三完整财年的原文分配、同币种原文利润和权益变动逐年核对，
累计盈利为正且累计分配受其覆盖后才计算比例。不裁剪超额比例，不预测亏损恢复，
不把历史派息／ROE 锚点当预测。程序先复用比较年度，仅对缺失财年补查前期年报，
共用原预算与来源台账，模型不接管补查或要求用户重复点击。

银行资本等级为 `0` 依据不足、`1` 不低于独立匹配要求、`2` 低于独立要求、`3` 依据冲突、
`4` 不低于发行人同口径披露要求且通过公开最低／储备分项一致性检查、`5` 低于发行人要求。
代码不是单调质量评分。`0` 保留条件 PB–ROE 主估值但限制买入；`2`／`3`／`5` 不作为
完整主估值且限制买入；`1`／`4` 仍须满足其他风险与价格条件。
发行人要求与公开规则分项不能提升为独立完整要求，任何代码都不证明完整审慎合规。

银行工业现金流／盈利覆盖诊断为 `not_applicable`，从模型适用事实排除，不当成零风险。
不能仅凭存贷款或同业流量导致的现金流下降推断盈利质量恶化，应评估息差、资产质量和拨备。
套保损益分列经常与非经常项目时，应归属发行人的解释并看合并经济影响，不能仅凭会计
分类推为经营恶化。收入和利润同向变化也不能证明没有一次性因素。

`program_limits` 只含问题、下一步动作、根因类别与短说明，区分缺数、口径冲突、方法
不适用及只需披露的依据局限，不传完整依赖图或取数路由。
具体规则见 OS 的[基本面估值](../../personal-os/docs/research-fundamental-rules.md)及
[缺口处理](../../personal-os/docs/research-gap-resolution.md)。

## 来源对账与基金边界

`source_reconciliations.matched` 仅表示同字段同期间按披露精度吻合，不证明审计认可或
利润真实性；`different_metric` 表示不同指标，不能直接相减或推断差异原因。
`TOTALOPERATEREVE` 的累计营业总收入不自动等同原文营业收入。
预测早于最新财报不能说成已纳入新信息，查询日期也不证明预测内容更新。

基金使用独立说明和产品任务，不套用公司 EPS、派息或 ROE 情景。相关指数不等于已证实
的跟踪关系，投资其他基金不等于直接指数跟踪。NAV、当前倍数、低费率和单期相对收益
不能独自证明内在价值、买点、长期跟踪误差或能力；不编造排名、持仓、间接费用或穿透关系。
具体市场及产品结构覆盖以 OS 能力声明为准。

## 单次受控传输与程序 metadata

唯一受控研究传输为 `matrix.investment.synthesis` 的 `prepare`／`execute`。
`prepare` 不联网，核对显式外发授权、冻结目标及契约，生成不截断的完整请求，用固定
摘要的分词文件和 `deepseek-recipe==0.2.0` V4.1 编码计量，输出 schema 也参与计量。
正文、正文哈希、`advice_protocol` 和 `decision_facts_hash` 作为程序 metadata 封存。

模型提示与提供方输出 schema 不要求回显 `version`／`packet_hash`。
`execute` 再核对封存正文哈希、schema 字段、计量和授权设置，只发出一次获准请求，
关闭推理、流式输出、重试及携带凭据的重定向。HTTP 状态、请求哈希与原始响应字节均返回，
错误或非 JSON 响应也保留。

OS 核验请求／响应与授权绑定后，从已准入请求注入回复 metadata，不修改原始草稿字节
或哈希。离线草稿仍须满足自身绑定要求，仅自称 `provider` 不具备注入资格。
结果或用量未知时不自动重发，结算、完成状态与建议接受由 OS 决定，旧授权不能发新版请求。

## 原档重验与原样导出

`RevalidateFrozenProviderAdvice` 使用 `advice-validation-v3` 重验可支持的历史 v5／v6
失败原档，不调用模型。它要求唯一原 provider 报告为 `facts_only`、无已接受建议，
原调用为已结算拒绝结果，并核对：

- 原报告契约、报告／草稿哈希及冻结事实包摘要。
- 原授权与目标、上下文、权限、协议和预算绑定。
- 原请求哈希、授权哈希、上下文、决策事实哈希及准入设置。
- 原响应哈希、请求绑定，以及严格解码所得草稿与归档草稿逐字节一致。
- 响应用量、结算用量、单次调用台账、输入／输出限额和总预算一致。

重验仅追加解释记录，不改旧报告、原始响应、用量或派发台账。缺失或不一致的原档不能
通过替换响应、重算单个哈希或补写 metadata 变成成功，也不因此宣布建议有用性通过。
分析和建议重验仍按现行执行器严格检查。

长期原样导出使用独立的冻结快照完整性读取，不调用 `graphFor`，核验快照摘要、研究 ID、
时窗和原文档案，保留旧计算。API 另核对 `source_context_hash`、完整 Instrument、
method／as_of／source_mode 和研究 ID。可原样导出不等于历史报告已按新方法验证通过。
Agent 不自行迁移或清理原文、响应、授权、检查点及预算台账；保全见 OS
[操作说明](../../personal-os/docs/research-core-operations.md)。

旧 V3／metric-plan 研究端点已停用，不能绕过受控传输重新启用独立规划、综合或修复。
执行边界见[设计](plans/2026-10-31-research-execution-boundary.md)，早期阶段只作
[演进背景](../../personal-os/docs/plans/2026-10-28-investment-research-core-design.md)。

## 验证边界

现有跨仓验收覆盖契约、准备、时间、基本面、建议、单次传输与归档恢复，机械校验不完整
理解自由文字的因果推理和行动权衡。六个真实样本已各调用一次，但内容审查没有全部通过。
美的与银行旧回复问题已作通用修复，尚无新增付费验证；修复和技术重验不代表有用性通过。
独立内容审查与当前状态见 OS 的[本轮设计稿](../../personal-os/docs/plans/2026-10-31-valuation-coverage-and-advice-design.md)
及[验证状态](../../personal-os/docs/research-fundamental-rules.md#验证状态)。
本次文档更新未新增模型调用、测试或真实资产写入，也不声明 App 安装完成。
