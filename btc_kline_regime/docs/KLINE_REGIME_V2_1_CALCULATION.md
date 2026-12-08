# BTC 日 K 六状态形态计算说明（V2.3.3）

## 1. 目的与范围

本文档是测试与联调的**唯一计算说明**，描述 BTC 日 K 六状态形态计算的输入、特征、判定、状态稳定化和复现方法。

范围仅包含计算内核，不包含网页、人工标注、数据库、任务调度或任何交易执行逻辑。

模型在每个 UTC 日线收盘后，基于该日及其之前已经闭合的数据，输出当日的价格形态；它不预测下一日涨跌，也不产生仓位建议。

| 状态代码 | 中文名称 | 含义 |
|---|---|---|
| `UNILATERAL_UP` | 单边上涨 | 上行方向明确，路径连续，回撤受控且结构确认 |
| `CHOPPY_UP` | 震荡上涨 | 总体偏上行，但过程存在明显回撤或结构尚不足以确认单边 |
| `NARROW_RANGE` | 窄幅震荡 | 无有效趋势，且区间与波动均偏低 |
| `WIDE_RANGE` | 宽幅震荡 | 无有效趋势，但区间或波动偏高 |
| `UNILATERAL_DOWN` | 单边下跌 | 下行方向明确，路径连续，反弹受控且结构确认 |
| `CHOPPY_DOWN` | 震荡下跌 | 总体偏下行，但过程存在明显反弹或结构尚不足以确认单边 |

正式计算配置：`configs/default.toml`，其中 `model.version = "v2.3.3"`、`model.algorithm = "v2"`。

计算实现位于 `src/btc_kline_regime/calculation/`；标注服务与 HTML 位于独立的 `src/btc_kline_regime/annotation_system/`，不参与本说明中的形态计算。

## 2. 输入与时间边界

### 2.1 必需输入

每行是一根已经闭合的 UTC 日 K，至少包含：

```text
timestamp,open,high,low,close
```

可选字段：`volume,is_closed,repaired,anomaly_flags,source_status,quality_level`。

输入要求：

- `timestamp` 必须为 UTC `00:00:00`，每日仅一条且严格递增；
- 仅计算 `is_closed=true` 的 K 线，未闭合日线必须被排除；
- OHLC 必须为正，且满足 `high >= max(open, close)`、`low <= min(open, close)`、`high >= low`；
- 至少 90 根日 K 才开始输出；为稳定复现历史分位数，推荐提供至少 800 根历史日 K；
- 要复现日期 `T` 的结果，只能使用 `timestamp <= T` 的数据。不得补入 `T` 之后的任何 K 线。
- `classify_range`、CLI 的 `classify/history` 默认只输出 `2020-01-01` 起的结果；该输出边界不改变指标和状态机所需的历史预热数据。

### 2.2 窗口定义

| 用途 | 窗口（根） | 作用 |
|---|---:|---|
| 主形态 | 30 | 形态的主要观察窗口 |
| 快速趋势 | 10 | 捕捉近期反转或加速 |
| 中期趋势 | 20 | 平衡短期与主形态 |
| 慢速趋势 | 30 | 主方向 |
| 延展背景 | 45 | 防止短期冲击单独主导 |
| 上下文背景 | 60 | 防止旧趋势惯性单独主导 |
| 摆动结构 | 45 | 已确认高低点、突破和结构方向 |
| ATR / ADX | 14 | 波动尺度与趋势强度 |
| 波动快速窗口 | 7 | 检查近期波动是否扩张 |
| 历史分位窗口 | 730 | 宽窄判断的历史参考，最少 60 个有效历史值 |

30 根是主形态窗口，而不是全部计算历史。45/60 根只用作低权重趋势背景；历史分位、ATR 和状态机均需要更长的已知历史。

## 3. 计算顺序

对每个计算日 `t`，按以下顺序执行：

```text
已闭合 UTC 日K
  -> 数据校验与质量评估
  -> 特征计算（只到 t）
  -> 原始六状态分类 raw_state
  -> 顺序状态机 stable_state
  -> 置信度、转换风险、原因码和结果输出
```

`raw_state` 是当日特征直接给出的判断，允许快速变化；`stable_state` 是顺序状态机确认后的可消费形态。策略、环境感知和日报应默认使用 `stable_state`，同时保留 `raw_state`、`pending_state` 观察切换早期信号。

## 4. 特征与公式

记收盘价为 `C_t`，最高/最低价为 `H_t/L_t`，对数收益为：

```text
r_t = ln(C_t / C_(t-1))
```

所有 `clip(x, 0, 1)` 都表示将结果限制在 `[0, 1]`。

### 4.1 多尺度趋势分数

对窗口 `h in {10, 20, 30, 45, 60}`：

```text
net_return_h = ln(C_t / C_(t-h+1))
sigma_h      = std(r_(t-h+2), ..., r_t, ddof=1)
ret_z_h      = net_return_h / (sigma_h * sqrt(h-1) + 1e-12)
z_h          = tanh(ret_z_h / 1.50)
```

先计算三个时间尺度：

```text
short  = 100 * (0.65*z_10 + 0.35*z_20)
medium = 100 * (0.35*z_20 + 0.65*z_30)
long   = 100 * (0.30*z_30 + 0.35*z_45 + 0.35*z_60)
```

常规趋势分数与短长冲突分数：

```text
regular  = 0.45*short + 0.35*medium + 0.20*long
conflict = 0.70*short + 0.20*medium + 0.10*long
```

当 `sign(short) != sign(long)` 且 `abs(short) >= 35` 时，使用 `conflict`；否则使用 `regular`。结果即 `trend_score`。

该设计让近期强反转更快进入判断，但仍保留中长周期背景，避免只用 10 日信号直接翻转状态。

### 4.2 路径效率、ATR、ADX 与有效位移

价格路径效率比（ER）对 `h in {10,20,30}`：

```text
ER_h = abs(C_t - C_(t-h+1)) / sum(abs(C_i - C_(i-1)), i=t-h+2...t)
adaptive_ER = 0.45*ER_10 + 0.35*ER_20 + 0.20*ER_30
```

真实波幅与 Wilder 平滑：

```text
TR_t = max(H_t-L_t, abs(H_t-C_(t-1)), abs(L_t-C_(t-1)))
Wilder_t = (Wilder_(t-1)*13 + value_t) / 14
ATR_14 = Wilder(TR, 14)
```

`+DM/-DM` 按经典 DMI 定义计算并使用同一 Wilder 平滑：

```text
up_move   = H_t - H_(t-1)
down_move = L_(t-1) - L_t
+DM = up_move   if up_move > down_move and up_move > 0 else 0
-DM = down_move if down_move > up_move and down_move > 0 else 0
+plus_DI  = 100 * Wilder(+DM, 14) / ATR_14
minus_DI = 100 * Wilder(-DM, 14) / ATR_14
DX       = 100 * abs(plus_DI - minus_DI) / (plus_DI + minus_DI)
ADX = Wilder(DX, 14)   # 首个 ADX 是首段 14 个 DX 的均值
```

不同窗口的净位移以 ATR 归一化：

```text
move_ATR_h = abs(C_t - C_(t-h+1)) / ATR_14
effective_move_ATR = 0.45*move_ATR_10 + 0.35*move_ATR_20 + 0.20*move_ATR_30
```

### 4.3 方向投票

以下 7 个符号各投一票：10/20/30/45/60 日 `net_return`，20 日对数价格回归斜率，以及 30 日对数价格回归斜率。

```text
majority_direction = +1 / -1 / 0  # 上票更多 / 下票更多 / 平票
vote_agreement = max(up_votes, down_votes) / valid_votes
```

### 4.4 因果摆动结构

摆动点使用左右各 2 根 K 的确认规则，因此不会使用未来数据：

1. 在确认日 `t`，候选摆动点为 `t-2`；
2. 候选高点必须不低于左右各 2 根的最高点，候选低点必须不高于左右各 2 根的最低点；
3. 高/低点显著性必须至少为 `0.45 * ATR_14`；
4. 仅在确认日之后，该摆动点才对模型可见；
5. 保留按确认日计最近 45 根内的事件；相邻同类事件只保留更极端的一个。

使用最近至多 3 个高点和至多 3 个低点，分别比较相邻同类摆动值：

```text
comparison = tanh((current_pivot - previous_pivot) / (0.75 * ATR_14))
swing_direction_score = 100 * mean(all comparisons)
swing_up_score   = clip(50 + 0.5*swing_direction_score, 0, 100)
swing_down_score = clip(50 - 0.5*swing_direction_score, 0, 100)
```

突破条件使用收盘价并加缓冲，避免价格刚好触碰结构位就切换：

```text
break_above_swing_high = C_t > latest_confirmed_high + 0.15*ATR_14
break_below_swing_low  = C_t < latest_confirmed_low  - 0.15*ATR_14
```

### 4.5 路径分数：区分单边与震荡趋势

在 30 根主形态窗口中：

```text
price_span = max(H) - min(L)
up_pullback_ratio = max(running_max(C) - C) / price_span
down_rebound_ratio = max(C - running_min(C)) / price_span
```

若 `price_span = 0`，两个比例均为 0。基础组件：

```text
ER_component  = clip((adaptive_ER - 0.15) / 0.45, 0, 1)
ADX_component = clip((ADX_14 - 15) / 25, 0, 1)
R2_component  = clip((max(R2_20, R2_30) - 0.20) / 0.60, 0, 1)
```

其中 `R2_20/R2_30` 是对数收盘价对时间序列做一元线性回归的决定系数。路径分数：

```text
up_path_score = 100 * (
  0.30*ER_component + 0.20*ADX_component + 0.15*R2_component
  + 0.20*(swing_up_score/100) + 0.15*(1-up_pullback_ratio)
)

down_path_score = 100 * (
  0.30*ER_component + 0.20*ADX_component + 0.15*R2_component
  + 0.20*(swing_down_score/100) + 0.15*(1-down_rebound_ratio)
)
```

### 4.6 连续趋势证据分

连续趋势证据分用于确认“有方向”而不只是“价格涨跌了一段”。

```text
direction_component  = clip((abs(trend_score) - 15) / 50, 0, 1)
move_component       = clip((effective_move_ATR - 0.80) / 3.00, 0, 1)
efficiency_component = clip((adaptive_ER - 0.08) / 0.35, 0, 1)
adx_component        = clip((ADX_14 - 12) / 25, 0, 1)
vote_component       = clip((vote_agreement - 0.50) / 0.50, 0, 1)
```

结构组件为：摆动方向绝对值小于 15 时取 0.5；否则，摆动方向与 `trend_score` 同向取 1，反向取 0。

```text
trend_evidence_score = 100 * (
  0.30*direction_component + 0.20*move_component
  + 0.15*efficiency_component + 0.15*adx_component
  + 0.10*vote_component + 0.10*structure_component
)
```

### 4.7 宽窄分数：区分窄幅与宽幅震荡

```text
range_pct_30 = (max(H, 30) - min(L, 30)) / median(C, 30)
rv_30 = std(log returns, 29, ddof=1) * sqrt(365)
rv_7  = std(log returns, 6, ddof=1) * sqrt(365)
volatility_ratio = rv_7 / rv_30
```

对 `range_pct_30` 与 `rv_30` 各自计算因果历史分位：只使用当前日之前、最多 730 个有效值，至少需要 60 个有效值。

```text
percentile = (count(history < current) + 0.5*count(history == current)) / count(history)
historical_width_score = 100 * (0.5*range_rank + 0.5*rv_rank)

local_width_score = 100 * clip((range_pct_30 - 0.10) / (0.22 - 0.10), 0, 1)
expansion_width_score = 100 * clip((volatility_ratio - 0.65) / (1.35 - 0.65), 0, 1)

width_score = 0.45*historical_width_score
            + 0.35*local_width_score
            + 0.20*expansion_width_score
```

## 5. 原始六状态判定

### 5.1 是否为趋势

方向取 `sign(trend_score)`。满足以下全部条件时，形成趋势候选：

```text
abs(trend_score) >= 24
trend_evidence_score >= 52
effective_move_ATR >= 1.40
direction_supported = (majority_direction 与 trend_score 同向)
                      或 (abs(short_trend_score) >= 45 且同向)
vote_supported = (vote_agreement >= 0.60)
                 或 (abs(short_trend_score) >= 45 且同向)
```

后一个短周期条件称为“短期覆盖”。它只在短周期明显强、且方向与综合趋势分数一致时替代投票一致性，不能让短周期反向信号直接主导。

### 5.2 趋势：单边还是震荡

若趋势候选成立，按方向使用 `up_path_score` 或 `down_path_score`。同时满足以下四项才是单边趋势：

```text
direction_path_score >= 62
adaptive_ER >= 0.28
directional_pullback <= 0.60
directional_structure_confirmed
```

其中：

- 上行结构确认：`break_above_swing_high = true` 或 `swing_direction_score >= 15`；
- 下行结构确认：`break_below_swing_low = true` 或 `swing_direction_score <= -15`；
- 上行的 `directional_pullback` 是 `up_pullback_ratio`；下行时是 `down_rebound_ratio`。

趋势成立但不满足单边条件，则为同方向的震荡上涨/震荡下跌。

### 5.3 非趋势：窄幅还是宽幅

若趋势候选不成立：

```text
width_score < 50  -> NARROW_RANGE
width_score >= 50 -> WIDE_RANGE
```

这一步得到的是 `raw_state`，尚未经过稳定化确认。

## 6. 稳定状态机

状态机从第一个可计算日开始顺序重放，必须保存并传入前一日的状态记忆；因此只计算最后一行特征不能复现 `stable_state`。

### 6.1 数据质量门禁

质量分数：

```text
score = 0.35*(completeness*continuity)
      + 0.25*freshness
      + 0.20*source_status_score
      + 0.20*unrepaired_ratio
```

当最近 30 根出现缺日、`score < 0.70`、最新日K带异常标记、最新来源状态明确降级，或生产同步发现最新闭合日K缺失时，禁止切换，保留上一稳定状态，并输出 `QUALITY_GATE_RETAINED_STATE`。首次可计算日若不满足门禁，不初始化稳定状态，直到出现第一根可用日K。

V2.3 的质量处理约定如下：

| 情况 | 正式状态 | 输出置信度上限 |
|---|---|---:|
| 最新日K异常 | 不切换 | `0.40` |
| 最新来源或明确质量等级降级 | 不切换 | `0.50` |
| 生产同步缺少最新闭合日K | 不写库、不更新状态 | `0.00` |
| 历史中存在修复K或预热不足 | 可按其它门禁继续计算 | `0.60` / `0.80` |

未知的 `quality_level` 枚举值只保留在质量快照中，不会被擅自解释为降级；数据团队确认枚举契约后再扩展该规则。

### 6.2 进入确认期与防抖

原始目标经过滞后规则后，与当前稳定状态不同才开始确认。确认期如下：

| 目标切换类型 | 所需连续确认日 | 说明 |
|---|---:|---|
| 普通切换 | 2 | 默认防抖 |
| 趋势 -> 震荡区间 | 1 | 趋势证据消退时尽快退出 |
| 单边 -> 同向震荡趋势 | 2 | 路径连续两日恶化后降级，降低两日短状态 |
| 进入单边趋势 | 2 | 防止一次冲击升级为单边 |
| 窄幅保护后同向单边趋势 | 当日直接确认 | 前至少 2 日为同方向的保护期趋势证据，见 6.6 |
| 结构确认的反向趋势 | 1 | 见 6.3 |
| 刚离开后回到上一个状态 | 至少 2 | 离开后两日内的回切冷静期 |

确认尚未完成时，`stable_state` 保持不变，输出 `pending_state`、`pending_days` 和 `change_reason = PENDING_CONFIRMATION`。确认完成才设置 `state_changed = true`。

### 6.3 反向快速切换

当当前稳定状态为上行趋势时，满足：

```text
short_trend_score <= -45
且 (break_below_swing_low 或 medium_trend_score <= 0)
```

会先给出 `CHOPPY_DOWN` 反向目标；下行趋势的对称条件给出 `CHOPPY_UP`。若同时满足：

```text
abs(short_trend_score) >= 65
且存在对应方向的摆动突破
且不在回切冷静期
```

则当日直接切换，原因码为 `FAST_REVERSAL_IMMEDIATE_SWITCH`；否则按 1 日确认后切换，原因码为 `FAST_REVERSAL_CONFIRMED_SWITCH`。

### 6.4 滞后与路径降级规则

- 稳定趋势但原始状态短暂变为区间：若 `abs(trend_score) >= 15`，且短期分数仍同向或趋势证据分仍不少于 52，则保留原趋势；
- 稳定区间但原始状态短暂变为趋势：若 `abs(trend_score) < 30`，则保留原区间；
- 稳定单边、原始状态变为同方向震荡趋势：若路径分数仍不少于 52，保留单边；低于 52 时允许降级为同向震荡趋势；
- 窄幅与宽幅区间分别在 `width_score <= 55`、`width_score >= 45` 时保持当前状态，避免在 50 附近来回切换。

### 6.5 窄幅区间优先保护

当上一稳定状态为 `NARROW_RANGE`，目标是任一趋势状态，且：

```text
width_score <= 25
```

则继续保持窄幅震荡。只有同时满足以下三项，才允许突破保护：

```text
effective_move_ATR >= 3.0
trend_evidence_score >= 70
对应方向的摆动突破为 true
```

保留窄幅状态时，原因码为 `NARROW_RANGE_PROTECTED`。该规则用于防止极窄区间中的短暂价格刺穿被错误识别为趋势启动。

### 6.6 保护期同向证据继承（V2.2）

窄幅保护会延后趋势切换，但不应丢弃连续、同方向的趋势证据。状态记忆新增：

| 字段 | 含义 |
|---|---|
| `protected_direction` | 最近连续保护期的方向：`+1` 上行、`-1` 下行、`0` 无有效证据。 |
| `protected_direction_days` | 最近连续保护期内，同方向趋势原始状态的天数。 |

仅在上一稳定状态为 `NARROW_RANGE` 且当日因为 6.5 的窄幅规则被保护时累积该记忆。原始状态可以是同方向的单边趋势或震荡趋势；方向相反、非趋势、数据质量门禁或离开窄幅状态时清零。

当保护解除后的当日同时满足：

```text
当前原始/候选状态为 UNILATERAL_UP 或 UNILATERAL_DOWN
当前方向 = protected_direction
protected_direction_days >= 2
当前不在回切冷静期
```

则不再额外等待两日单边确认，直接切换到该单边状态，原因码为 `PROTECTED_DIRECTIONAL_STREAK_CONFIRMED`。该规则不适用于震荡趋势、方向反转、仍处于窄幅保护中的趋势，因而不会取消窄幅保护或放大反复切换。

可复现案例：2026-05-29 至 2026-05-31 的原始状态连续为下跌方向，并被窄幅保护保留；2026-06-01 原始状态为 `UNILATERAL_DOWN` 且已解除保护，因此会直接确认 `UNILATERAL_DOWN`。该例适用保护期同向证据继承，不受普通单边降级确认期影响。

### 6.7 V2.3 状态诊断与切换风险

每条结果新增 `transition_rule`，说明稳定状态来自哪条状态机规则，例如 `QUALITY_GATE`、`UNILATERAL_DOWNGRADE`、`NARROW_RANGE_PROTECTION`、`FAST_REVERSAL` 或 `STANDARD_CONFIRMATION`。`change_reason` 保留具体事件结果，例如待确认、已确认或保护。

`transition_risk` 仍为 `0~100` 的观察分，不直接触发切换。V2.3 同时考虑：趋势证据阈值、有效 ATR 位移阈值、宽度 50 边界、单边路径阈值、趋势/路径/宽度变化速度、短长周期冲突、摆动突破、待确认状态和原始/稳定状态冲突。区间判断靠近宽度边界时，风险会提高，避免只因趋势证据离阈值很远而被误判为低风险。

## 7. 输出字段与测试断言

核心输出字段：

| 字段 | 测试含义 |
|---|---|
| `raw_state` | 特征直接分类结果 |
| `stable_state` | 状态机确认后的正式形态 |
| `previous_stable_state` | 切换前的稳定状态 |
| `pending_state` / `pending_days` | 尚在确认中的目标与天数 |
| `state_changed` | 当日是否完成稳定状态切换 |
| `change_reason` | 初始、确认、快速反转、质量保留或窄幅保护等原因 |
| `transition_rule` | 生效的状态机规则，用于解释确认期、保护或快速切换 |
| `raw_confidence` | 原始分类器的基础置信度，含质量分数但不受质量硬上限和待确认折减影响 |
| `confidence` | 输出置信度：在基础置信度上叠加待确认折减和数据质量上限；它不是稳定状态的概率 |
| `transition_risk` | 0-100，越高表示越接近趋势、宽度或路径边界，或信号冲突越多 |
| `features` | 本文计算的原始特征，便于逐项复算 |
| `reason_codes` | 原始分类的成立/未成立原因 |
| `quality` | 数据质量和切换许可状态 |
| `calculation_version` | 必须为 `v2.3.3` |
| `config_digest` | 完整 `default.toml` 参数的 SHA-256 摘要；增量状态必须与它一致 |

V2.3.3 将增量状态中的 OHLC、质量字段和时间戳规范化为可复现表示：价格按币安 8 位小数精度，数值质量状态统一数值化，文本状态统一小写，UTC 时间戳统一到纳秒精度。这样同一份数据写入和读取 CSV 后不会因浮点、列类型或时间精度表示差异误报“历史已修改”。此变更只影响增量校验的存储稳定性，不改变原始分类或稳定状态公式。

测试验收时至少断言：同一份输入快照、同一份 `default.toml`、同一版本代码下，以上字段及所依赖特征数值一致。`stable_state` 的回放必须从最早的可计算日顺序运行。

## 8. 可执行复现步骤

### 8.1 创建独立环境

在 `btc_kline_regime` 目录执行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

可选功能：读取 Parquet 时安装 `.[dev,parquet]`；生成 HTML 时安装 `.[dev,visual]`。计算内核本身只依赖 `numpy` 和 `pandas`。

### 8.2 固定数据快照

从币安下载或从数据中台导出后，将用于复现的 CSV 固定保存。若使用币安公开数据：

```powershell
.\.venv\Scripts\btc-kline-regime.exe download-binance `
  --symbol BTCUSDT `
  --start 2020-01-01 `
  --output data/BTCUSDT_1d_binance_spot.csv
```

验证历史某一日 `T` 时，先把该 CSV 截断到 `T`，再运行计算。不要用含 `T` 之后数据的文件直接验证特征或状态机。

### 8.3 复现指定日期

以下 Python 示例会严格截断到指定日期，再从完整前缀顺序回放：

```python
import pandas as pd

from btc_kline_regime.calculation import KlineRegimeEngine, load_config
from btc_kline_regime.calculation.io import load_daily_bars

as_of = pd.Timestamp("2026-03-18", tz="UTC")
config = load_config("configs/default.toml")
bars = load_daily_bars("data/BTCUSDT_1d_binance_spot.csv", input_frequency="1d")
bars = bars.loc[pd.to_datetime(bars["timestamp"], utc=True) <= as_of].copy()

result = KlineRegimeEngine(config).classify_latest(
    bars,
    symbol="BTCUSDT",
    market="spot",
    source="binance",
)
print(result.to_dict())
```

也可以生成全历史结果，供逐日比对：

```powershell
.\.venv\Scripts\btc-kline-regime.exe `
  --config configs/default.toml `
  history `
  --input data/BTCUSDT_1d_binance_spot.csv `
  --input-frequency 1d `
  --output-symbol BTCUSDT `
  --market spot `
  --source binance `
  --output outputs/history_v2_3.csv
```

### 8.4 每日增量复现

首次执行会完整回放并写入增量状态；第二次及之后若输入只新增一根已闭合日 K，只计算最后一根的 `raw_state` 与 `stable_state`：

```powershell
.\.venv\Scripts\btc-kline-regime.exe `
  --config configs/default.toml `
  incremental `
  --input data/BTCUSDT_1d_binance_spot.csv `
  --input-frequency 1d `
  --state-file runtime/calculation_state.json `
  --output outputs/latest.json
```

增量状态记录上次计算日期、状态机记忆、模型版本、完整配置摘要、历史数据指纹和最新结果。库接口在模型版本或配置摘要不一致、历史数据变动、日期不连续时会拒绝增量更新。生产同步器不会自动重建或覆盖历史，必须由人工审批后执行受控历史重算；本地 CLI 的 `incremental` 命令仅作为开发复现工具，可重建本地状态文件。

### 8.5 推荐的测试用例

1. 输入校验：未闭合 K、重复日期、缺失 OHLC、非 UTC 日线、异常高低价必须失败或被排除。
2. 无未来数据：对同一日期分别使用“截断数据”和“截断数据加后续数据后再调用 point-in-time”的结果必须一致。
3. 原始分类：构造满足/不满足趋势五项门槛、单边四项门槛及宽度 50 边界的样本。
4. 状态机：覆盖普通两日确认、趋势退出一天确认、单边降级、快速反转、两日回切冷静期、窄幅区间保护和保护期同向证据继承。
5. 端到端回放：固定同一数据快照，逐日对比 `raw_state`、`stable_state`、`pending_state`、`change_reason` 和全部特征。

## 9. 独立模块边界

K 线形态计算已是独立 Python 包：`btc_kline_regime.calculation`。其计算核心仅由以下模块构成：

```text
config.py -> validation.py -> indicators.py -> classifier.py
          -> state_machine.py -> engine.py -> models.py
```

通过 `KlineRegimeEngine`、`load_config` 和命令行 `btc-kline-regime` 即可独立使用；核心不依赖 FastAPI、SQLite、网页、标注数据或定时服务。数据下载、文件读取、可视化与 Web 服务是外围适配层，可以按部署场景选择是否安装或调用。

日常运行使用 `bootstrap_incremental` 建立一次状态，再使用 `classify_incremental` 处理下一根日 K。命令行状态文件和标注服务运行目录中的 `outputs/calculation_state.json` 都会持久化模型版本、上次计算日期、状态机记忆、历史数据指纹和最新结果；一旦出现数据修订、缺少中间日或跨越多根新日 K，必须完整重放，不能跳过状态机确认。

生产/回测接入时，应将 `configs/default.toml` 与数据快照版本一起固化，输出中保存 `calculation_version`、`config_digest`、输入数据来源及计算日；参数或公式变化必须提升模型版本，不能与 V2.3.3 结果混写。
