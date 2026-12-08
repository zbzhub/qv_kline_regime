# quant_btc_kline_regime 表结构说明

## 1. 用途与边界

`public.quant_btc_kline_regime` 保存 BTCUSDT 现货 UTC 日 K 的六状态形态结果。同一已闭合日 K 可以同时保存 V2、V3 等算法代际；`as_of_date + model_algorithm` 是联合主键。

> 文档版本：2026-08-18。字段已与测试库实际结构核对，共56个字段。

| 项目 | 当前定义 |
|---|---|
| Schema | `public` |
| 表名 | `quant_btc_kline_regime` |
| 业务粒度 | 一个算法代际、一个UTC自然日一条记录 |
| 联合主键 | `as_of_date + model_algorithm` |
| 当前生产算法 | `model_algorithm=v2`，`calculation_version=v2.5.0-preview11h-guard` |
| 生产执行时间 | 每天北京时间19:00 |
| 主要消费字段 | `stable_state` |
| 完整证据 | `features`、`quality`、`reason_codes`及V2.5预览字段 |

- 固定范围：`symbol = BTCUSDT`、`market = spot`、`interval = 1d`；当前生产算法为 `v2`；
- 结果日期：`as_of_date` 为 K 线所属 UTC 日期。例如 UTC 0 点后计算完成的 7 月 19 日日 K，仍写为 `2026-07-19`；
- 版本原则：`model_algorithm` 区分 V2/V3 等算法代际，`calculation_version` 记录代际内的精确版本；同一天的不同代际结果可以并存；
- 完整特征保留在 `features`，日常筛选频繁使用的关键特征同步拆列，便于 SQL 查询。

建表迁移见 [001_create_quant_btc_kline_regime.sql](../sql/001_create_quant_btc_kline_regime.sql)。已有 V2 表先执行 [002_v2_3_regime_metadata.sql](../sql/002_v2_3_regime_metadata.sql)，再执行 [003_versioned_regime_results.sql](../sql/003_versioned_regime_results.sql)和[010_add_v25_preview_features.sql](../sql/010_add_v25_preview_features.sql)。

## 2. K线与主键字段

| 字段 | 类型 | 中文解释 |
|---|---|---|
| `as_of_date` | `date` | 已闭合日 K 所属 UTC 日期；与 `model_algorithm` 组成联合主键。 |
| `as_of_time` | `timestamptz` | 日 K 开始时刻，固定为该日期 UTC `00:00:00`。 |
| `symbol` | `varchar(16)` | 固定为 `BTCUSDT`。 |
| `market` | `varchar(16)` | 固定为 `spot`，表示现货。 |
| `interval` | `varchar(8)` | 固定为 `1d`，表示日线。 |
| `open_price` | `numeric(28,10)` | 当日日 K 开盘价。 |
| `high_price` | `numeric(28,10)` | 当日日 K 最高价。 |
| `low_price` | `numeric(28,10)` | 当日日 K 最低价。 |
| `close_price` | `numeric(28,10)` | 当日日 K 收盘价。 |
| `volume` | `numeric(30,10)` | 当日日 K 成交量；源数据缺失时为空。 |
| `is_closed` | `boolean` | 是否已闭合；表约束只允许 `true`。 |

除`volume`外，本组字段均不能为空。`as_of_time`必须等于`as_of_date`对应的UTC
`00:00:00`，OHLC还受到最高价、最低价关系约束。

## 3. 六状态与切换字段

| 字段 | 类型 | 中文解释 |
|---|---|---|
| `raw_state` | `varchar(32)` | 当日特征直接判定的原始六状态，变化较快。 |
| `stable_state` | `varchar(32)` | 经 V2 状态机确认后的稳定六状态；策略与环境感知应默认使用该字段。 |
| `previous_stable_state` | `varchar(32)` | 切换前的稳定状态；首次计算时可为空。 |
| `pending_state` | `varchar(32)` | 正在等待确认的候选状态；没有候选时为空。 |
| `pending_days` | `smallint` | 候选状态已连续满足确认条件的天数。 |
| `state_changed` | `boolean` | 当日稳定状态是否发生切换。 |
| `change_reason` | `varchar(128)` | 切换或保护规则的原因码。 |
| `transition_rule` | `varchar(64)` | 当前稳定状态使用的状态机规则，例如质量门禁、单边降级或快速反转。 |
| `raw_confidence` | `numeric(8,6)` | 原始分类器的基础置信度，范围 `0~1`；不含质量上限和待确认折减。 |
| `confidence` | `numeric(8,6)` | 输出置信度，已叠加数据质量和待确认折减；不表示稳定状态的概率。 |
| `transition_risk` | `numeric(9,6)` | 当前状态处于趋势、宽度或路径切换边缘的风险分，范围 `0~100`；越高表示边界更近或冲突更强。 |

六状态取值和中文含义固定如下：

| 枚举值 | 中文名称 | 含义 |
|---|---|---|
| `UNILATERAL_UP` | 单边上涨 | 上涨方向明确，位移和路径效率较强。 |
| `CHOPPY_UP` | 震荡上涨 | 整体向上，但中间回撤和反复较多。 |
| `NARROW_RANGE` | 窄幅震荡 | 方向不明确，价格区间和波动相对较小。 |
| `WIDE_RANGE` | 宽幅震荡 | 方向不明确，但价格区间或波动较大。 |
| `UNILATERAL_DOWN` | 单边下跌 | 下跌方向明确，位移和路径效率较强。 |
| `CHOPPY_DOWN` | 震荡下跌 | 整体向下，但中间反弹和反复较多。 |

`raw_state`和`stable_state`不能为空；`previous_stable_state`、`pending_state`、
`change_reason`和`transition_rule`在没有对应状态或规则时允许为空。

## 4. 日K关键特征

| 字段 | 类型 | 中文解释 |
|---|---|---|
| `trend_score` | `numeric(12,6)` | 多尺度趋势方向分数，正值偏上行、负值偏下行。 |
| `trend_evidence_score` | `numeric(12,6)` | 综合趋势证据强度，用于判断是否具备趋势条件。 |
| `width_score` | `numeric(12,6)` | 区间宽窄分数，低值偏窄幅，高值偏宽幅。 |
| `adx_14` | `numeric(12,6)` | 14 日 ADX，衡量趋势强度而非涨跌方向。 |
| `adaptive_er` | `numeric(12,6)` | 10/20/30 日综合路径效率，越高表示走势越接近单向。 |
| `effective_move_atr` | `numeric(12,6)` | 以 ATR 标准化后的有效净位移，衡量移动是否足够显著。 |
| `swing_direction_score` | `numeric(12,6)` | 已确认摆动高低点的结构方向分数。 |
| `range_pct_30` | `numeric(12,6)` | 最近 30 日价格区间相对宽度。 |
| `rv_30` | `numeric(12,6)` | 最近 30 日日收益波动率。 |
| `features` | `jsonb` | V2 全量特征快照，包括趋势、摆动、宽度、ATR、ADX、路径及变化率等；用于复现和后续扩展。 |
| `quality` | `jsonb` | 数据完整性、连续性、来源状态、修复比例、置信度上限和质量标记。 |
| `reason_codes` | `text[]` | 触发当日分类或切换规则的原因码列表。 |

独立数值特征允许为空，以兼容V3、V7等不使用同一套日K指标的算法记录；
`features`、`quality`和`reason_codes`不能为空。

## 5. V2.5预览特征

V2.5在北京时间19:00判断UTC日期`T`的形态。除`T`及以前的完整日K外，还会读取
`T+1` UTC 00:00至10:59的11根已闭合小时K，用于加速确认或否决状态切换。

| 字段 | 类型 | 中文解释 |
|---|---|---|
| `decision_time` | `timestamptz` | 本次V2.5实际决策时间；正常生产任务为北京时间19:00左右。 |
| `preview_as_of_time` | `timestamptz` | 预览数据的UTC截止时刻，不包含该时刻之后的数据；11小时窗口正常为`T+1 11:00 UTC`。 |
| `preview_ready` | `boolean` | 是否已经取得完整、连续且闭合的预览小时K；V2.5正式结果必须为`true`。 |
| `preview_hours` | `smallint` | 实际使用的小时K数量；V2.5固定为`11`。 |
| `preview_return` | `numeric(18,10)` | 预览收盘价相对`T`日收盘价的收益率。 |
| `preview_move_atr` | `numeric(18,10)` | 预览收盘价相对`T`日收盘价的位移，再除以`T`日ATR。正值偏上涨，负值偏下跌。 |
| `preview_range_atr` | `numeric(18,10)` | 11小时最高价与最低价之差，再除以`T`日ATR。 |
| `preview_body_atr` | `numeric(18,10)` | 11小时聚合K线的收盘减开盘，再除以`T`日ATR。 |
| `preview_excursion_balance_atr` | `numeric(18,10)` | 向上试探幅度减去向下试探幅度，并以`T`日ATR标准化。 |
| `preview_direction_score` | `numeric(12,6)` | 综合收盘位移、实体、上下探幅和突破的方向分，范围`-100~100`。正值偏上涨，负值偏下跌。 |
| `preview_break_above` | `boolean` | 预览收盘价是否高于`T`日日K最高价。 |
| `preview_break_below` | `boolean` | 预览收盘价是否低于`T`日日K最低价。 |
| `preview_data_digest` | `char(64)` | 实际参与计算的11根小时K的SHA-256指纹，用于识别源数据是否变化。 |

旧V2.3.3和其他非预览算法记录中，`preview_ready=false`，其余预览字段允许为空。
当`preview_ready=true`时，数据库约束要求本组证据字段全部存在。

## 6. 数据血缘与运行字段

| 字段 | 类型 | 中文解释 |
|---|---|---|
| `data_source` | `varchar(64)` | K 线来源，例如 `binance`。 |
| `input_data_digest` | `char(64)` | 当日 OHLCV 与质量字段的 SHA-256 指纹，用于识别源数据修订。 |
| `model_algorithm` | `varchar(8)` | 算法代际，例如 `v2`、`v3`；用于标注页面切换。 |
| `calculation_version` | `varchar(32)` | 代际内精确计算版本，例如`v2.5.0-preview11h-guard`、`v3.3.0`。 |
| `config_digest` | `char(64)` | 全部计算配置的 SHA-256 摘要，用于防止参数变更后与旧增量状态混算。 |
| `data_validation_version` | `varchar(32)` | 输入数据校验规则版本。 |
| `calculation_mode` | `varchar(32)` | 写入方式：`historical_backfill`、`daily_incremental` 或受控人工使用的 `manual_recompute`。 |
| `calculated_at` | `timestamptz` | 本次形态实际计算时间。 |
| `updated_at` | `timestamptz` | 最近一次 UPSERT 更新时间。 |

## 7. 主键、约束与索引

1. 主键为`(as_of_date, model_algorithm)`，同一天可以同时保存V2、V3、V7等不同算法结果。
2. `symbol/market/interval`固定为`BTCUSDT/spot/1d`。
3. 六个形态字段只能使用本文列出的六种枚举值。
4. `confidence`和`raw_confidence`范围为`0~1`，`transition_risk`范围为`0~100`。
5. `preview_hours`范围为`1~23`，`preview_direction_score`范围为`-100~100`。
6. 已建立`model_algorithm + as_of_date`、`stable_state + as_of_date`以及状态变化日期索引。

## 8. 写入规则

1. V2.5每天北京时间19:00计算上一根完整UTC日K，并使用下一UTC日前11根已闭合小时K进行切换守门。
2. 同一次计算在一个数据库事务内UPSERT `quant_btc_kline_regime(model_algorithm=v2)`，并同步更新`quant_btc_kline_regime_stable.regime_algorithm_1`；任一写入失败时整体回滚。
3. 稳定表已有相同结果时按幂等任务处理；已有不同结果时拒绝覆盖并报错。
4. `features`保留完整特征包，V2.5高频查询和验收所需的预览证据同时拆分为独立字段。

旧V2.3.3的08:10计算任务已停用；标准表日K补齐任务仍在08:05执行。部署边界见[《K线形态独立同步与标注部署》](KLINE_REGIME_RUNTIME_DEPLOYMENT.md)。

## 9. 常用查询

查询最新V2.5结果：

```sql
SELECT
    as_of_date,
    stable_state,
    confidence,
    preview_direction_score,
    preview_move_atr,
    transition_rule,
    calculation_version,
    calculated_at
FROM public.quant_btc_kline_regime
WHERE model_algorithm = 'v2'
ORDER BY as_of_date DESC
LIMIT 20;
```

核对明细表与稳定表算法一结果：

```sql
SELECT
    detail.as_of_date,
    detail.stable_state AS detail_state,
    stable.regime_algorithm_1 AS stable_state,
    detail.stable_state = stable.regime_algorithm_1 AS is_consistent
FROM public.quant_btc_kline_regime AS detail
JOIN public.quant_btc_kline_regime_stable AS stable USING (as_of_date)
WHERE detail.model_algorithm = 'v2'
ORDER BY detail.as_of_date DESC;
```

## 10. Python 写入适配器

安装数据库可选依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[postgres]"
```

`btc_kline_regime.storage.postgres` 中的 `build_regime_records` 负责将版本化计算结果映射为表字段，`upsert_regime_records` 负责批量 UPSERT。连接信息应通过运行环境变量或密钥管理服务注入，不写入项目代码或文档。
