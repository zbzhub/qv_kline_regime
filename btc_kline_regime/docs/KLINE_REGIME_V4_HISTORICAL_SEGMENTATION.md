# BTC日K六状态历史分段计算说明（V4.0.0）

> 本文档对应 `historical_v4` 离线历史分段算法、`configs/v4.default.toml` 默认配置和数据库版本号 `v4.0.0`。

## 1. 使用边界

V4加载完整BTCUSDT现货日K，并允许使用观察日之后的数据确认边界。结果用于历史行情归因、人工标注和训练数据，不是实时预测信号，也不能直接作为无未来函数的交易条件。

- 输入：币安BTCUSDT现货日K，至少包含 `timestamp/open/high/low/close`。
- 依赖数据：默认从 `2017-08-17` 开始。
- 输出标签：默认从 `2021-01-01` 开始。
- 计算模式：`offline_historical`。
- 六状态：单边上涨、震荡上涨、窄幅震荡、宽幅震荡、震荡下跌、单边下跌。

## 2. 三维分类原则

V4将三个问题独立处理：

1. 方向分数 `D`：决定上涨、下跌或无明显方向。
2. 路径质量 `Q`：方向成立后，决定单边还是震荡式趋势。
3. 区间宽度 `W`：方向不成立后，决定宽幅还是窄幅震荡。

涨跌幅大小只描述位移强弱，不能单独证明路径是单边。强位移只写入附加原因码，不会越过路径质量条件改变六状态。

## 3. 分段指标

```text
net_move = ln(close_end / close_start)
atr_move = |net_move| / median(NATR_segment)
direction_t = |mean(日对数收益)| / (std(日对数收益) + 1e-12) * sqrt(收益天数)
aligned_share = 与net_move方向一致的非零收益日占比
ER = |net_move| / sum(|日对数收益|)
```

上涨段的 `adverse_ratio` 使用最大回撤，下跌段使用最大反弹：

```text
adverse_ratio = 最大反向对数运动 / max(|net_move|, median(NATR_segment))
adverse_component = 1 - clip01(adverse_ratio)
```

路径质量：

```text
Q = 0.35 * ER
  + 0.30 * R2
  + 0.20 * adverse_component
  + 0.15 * (1 - reversal_rate)
```

方向分数：

```text
D = 0.45 * clip01(atr_move / 3.0)
  + 0.35 * clip01(direction_t / 2.0)
  + 0.20 * clip01((aligned_share - 0.50) / 0.25)
```

## 4. 宽度分数

按分段长度选择最接近的 `7/14/28/56/112` 日标准窗口，使用完整历史同窗口滚动样本计算分位数：

```text
realized_volatility = std(日对数收益) * sqrt(365)
range_atr = ln(max(high) / min(low)) / median(NATR_segment)
duration_adjusted_range = range_atr / sqrt(分段天数)
W = 0.60 * volatility_percentile + 0.40 * range_percentile
```

## 5. 六状态阈值

方向成立要求全部满足：

- `D >= 0.50`
- `atr_move >= 1.50`
- `direction_t >= 0.80` 或 `ER >= 0.20`

方向成立后，单边状态要求全部满足：

- `Q >= 0.65`
- `ER >= 0.38`
- `adverse_ratio <= 0.65`

否则进入同方向的震荡上涨或震荡下跌。方向不成立时，`W >= 0.60` 为宽幅震荡，否则为窄幅震荡。

强位移要求累计涨跌幅至少 `8%`、位移至少 `2.4 ATR`、日均净对数变化至少 `0.6%` 且 `D >= 0.60`。满足后只增加 `STRONG_DISPLACEMENT`，不改变路径分类。

## 6. 边界生成

候选边界来自四条通道：

- PELT：10日有符号方向、21日波动率、10日ER和10日Q，`model=rbf`、`min_size=7`、`penalty=7.5`。
- 自适应ZigZag：普通反转阈值为 `max(2.4 NATR, 2.5%)`，普通强制候选波段为 `3.5 ATR`。
- 强趋势终点：前置波段至少 `8.0 ATR`、反向运动至少 `2.2 ATR`、反向结构持续至少10天。
- 路径语义变化：14日滚动D/Q/W在边界前后各7日的中位数变化，D或Q至少 `0.18`，W至少 `0.20`。

建议稿没有规定语义变化候选的最低综合得分。正式实现增加 `semantic_boundary_score_min = 0.50`：只有前后标准化特征距离形成的边界得分达到0.50，才进入初始边界集合。该门槛防止语义候选按最短7天间距铺满历史、把完整趋势提前切成多个无方向短段。

## 7. 合并与异质性复检

相邻分段只有同时满足以下条件才合并：

- 具体六状态完全相同；
- 边界得分小于 `0.62`；
- 两段D/Q/W差值均小于 `0.12`；
- 合并后重新分类仍为原状态；
- 合并后不存在满足拆分条件的内部异质点。

长度不少于21天的分段会枚举左右均不少于7天的切分点。左右具体六状态不同、D/Q/W最大差值至少 `0.18`，且两侧置信度均至少 `0.55` 时，选择分离度最大的点递归拆分。

## 8. 置信度

所有分类条件使用连续阈值边际计算置信度。默认边际尺度为对应阈值的25%，最终置信度取所属分类条件的组合最小值或最大值。最新开放分段缺少右侧确认，置信度上限为 `0.58`。

## 9. 输出与复现

每日结果写入 `quant_btc_kline_regime`：

- `model_algorithm = v4`
- `calculation_version = v4.0.0`
- `calculation_mode = offline_historical`

分段明细写入 `quant_btc_kline_regime_segment`，完整D/Q/W、边界、强位移和原因码同时保存在独立字段及 `metrics` JSON中。

```powershell
.\.venv\Scripts\btc-kline-regime.exe `
  --config configs/v4.default.toml `
  v4-history `
  --download-start 2017-08-17 `
  --label-start 2021-01-01 `
  --bars-output outputs/BTCUSDT_1d_binance_spot_latest.csv `
  --output outputs/v4_daily_2021_latest.csv `
  --segments-output outputs/v4_segments_2021_latest.csv
```

截至 `2026-08-06` 的默认配置结果为2044条每日标签、172个分段，最短7天、最长32天，包含一个开放分段。该统计只用于复现当前版本，不代表参数已经通过人工金标准最终定版。
