# BTC K线形态多窗口人工标注

## 数据口径

| 窗口 | 北京时间通知 | 观察数据 | 最终结果字段 |
| --- | --- | --- | --- |
| 过去24小时 | 14:30 | 上一根完整闭合的UTC日K | `quant_btc_kline_regime_manual_window.regime_24h` |
| 过去7天 | 14:30 | 截至目标日连续7根已闭合UTC日K | `quant_btc_kline_regime_stable.regime_state` |
| 过去30天 | 14:30 | 截至目标日连续30根已闭合UTC日K | `quant_btc_kline_regime_manual_window.regime_30d` |

三种口径均使用相同六分类：单边上涨、震荡上涨、窄幅震荡、宽幅震荡、单边下跌、
震荡下跌。卡片展示观察区间、有效K线数、区间开高低收、区间涨跌幅和高低振幅。
初标与审核卡使用固定周期配色：24小时为绿色、7天为蓝色、30天为紫色。

## 工作流

上表为A组。启用B组后，B组09:00发卡、09:30提醒，结果写入[独立对照表](MANUAL_B_GROUP_TABLE.md)。
每个`as_of_date + label_type + label_group`对应一条独立工作流。系统通知配置的初标人，第一次有效提交后
立即写库并发出审核卡；审核人可以确认或改选，原审核卡支持重复修正，以最后一次审核为准。
A组三个窗口均在15:00检查未完成初标并提醒。

`quant_btc_kline_regime_lark_audit`追加保存初标、审核、重复点击和拒绝原因，审计记录中的
`label_type`用于区分`PAST_24H`、`PAST_7D`和`PAST_30D`。

## 新表

`quant_btc_kline_regime_manual_window`每天最多一条：

| 字段 | 含义 |
| --- | --- |
| `as_of_date` | 目标UTC日K日期，主键并关联Stable表 |
| `regime_24h` | 过去24小时窗口最终人工形态，可空 |
| `regime_30d` | 过去30天窗口最终人工形态，可空 |
| `regime_24h_updated_at` | 24小时结果最后写入时间 |
| `regime_30d_updated_at` | 30天结果最后写入时间 |
| `created_at` / `updated_at` | 记录创建及整体更新时间 |

两个形态字段只允许现有六种枚举值。过去7天继续使用Stable表的`regime_state`，保持现有
回测框架和下游读取逻辑不变。
