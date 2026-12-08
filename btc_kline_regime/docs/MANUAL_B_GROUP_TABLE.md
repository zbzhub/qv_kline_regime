# BTC 人工形态 B 组对照表

配置日期：2026-11-09。时间均为北京时间（UTC+8）。

- 算法形态：每天 08:30；仍使用完整 UTC 日 K，算法版本、公式不变。
- 人工 A 组保留原时间：每天 14:30，三个窗口发初标卡；15:00 提醒未完成初标。
- 人工 B 组：每天 09:00，24 小时、7 天、30 天各一张独立初标卡；09:30 提醒未完成初标。
- B 组首批：2026-11-10 09:00，目标日 `2026-11-09`。部署当天不追补 B 组卡片或历史结果。
- 使用现有群、初标人和审核人；有效初标后立即发审核卡。初标首次有效点击生效，指定审核人可重复修正，以最后一次为准。

## 表位置与粒度

表：`public.quant_btc_kline_regime_manual_b`，连接由标注服务的本地数据库配置提供。

主键：`(as_of_date, label_type)`。每个目标日期最多三行。A 组仍使用原表，B 组不会覆盖 A 组。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `as_of_date` | date | 最后一根闭合日 K 的 UTC 日期，并非卡片发送日期 |
| `label_type` | varchar(16) | `PAST_24H`、`PAST_7D`、`PAST_30D`，分别聚合 1、7、30 根完整 UTC 日 K |
| `workflow_id` | bigint | 对应工作流唯一 ID；关联卡片、操作人和审核审计 |
| `window_start_at` | timestamptz | 观察区间起点，含起点 |
| `window_end_at` | timestamptz | 观察区间终点，不含终点；等于目标日次日 00:00 UTC |
| `data_cutoff_time` | timestamptz | 使用的行情截止边界，等于 `window_end_at`，不是结果可用时间 |
| `regime_state` | varchar(32)，可空 | 当前 B 组结果：未初标为空；待审核时为初标结果；审核后为最新审核结果 |
| `initial_state` | varchar(32)，可空 | 首次有效初标，不因审核修正而覆盖 |
| `final_state` | varchar(32)，可空 | 最新审核结果，未审核为空 |
| `status` | varchar(24) | `PENDING_INITIAL` 待初标、`PENDING_REVIEW` 待审核、`COMPLETED` 已审核 |
| `initial_labeled_at` | timestamptz，可空 | 实际初标时间 |
| `reviewed_at` | timestamptz，可空 | 最近一次审核时间 |
| `review_revision` | integer | 审核次数；初标阶段为 0，每次有效审核递增，包括再次确认 |
| `created_at` | timestamptz | B 组观察记录建立时间 |
| `updated_at` | timestamptz | B 组结果最近变更时间；调度轮询不重复刷新 |

形态仅允许六种：`UNILATERAL_UP` 单边上涨、`CHOPPY_UP` 震荡上涨、`NARROW_RANGE` 窄幅震荡、`WIDE_RANGE` 宽幅震荡、`UNILATERAL_DOWN` 单边下跌、`CHOPPY_DOWN` 震荡下跌。

窗口计算：`end = (as_of_date + 1 日) 00:00 UTC`；`start = end − N 日`，N 为 1、7、30。缺少连续完整日 K 时等待，不填造结果。

例如首批 `PAST_7D` 对应 `[2026-11-03 00:00 UTC, 2026-11-10 00:00 UTC)`；北京时间为 11 月 3 日 08:00 至 11 月 10 日 08:00，09:00 发卡。

## 查询

只取审核完成的最新结果：

```sql
SELECT as_of_date, label_type, final_state,
       window_start_at, data_cutoff_time, reviewed_at, review_revision
FROM public.quant_btc_kline_regime_manual_b
WHERE status = 'COMPLETED'
ORDER BY as_of_date DESC, label_type;
```

查询三窗口并查看审核人信息：

```sql
SELECT b.as_of_date, b.label_type, b.status,
       b.initial_state, b.final_state, b.review_revision,
       w.initial_operator_open_id, w.review_operator_open_id
FROM public.quant_btc_kline_regime_manual_b AS b
JOIN public.quant_btc_kline_regime_lark_workflow AS w
  ON w.id = b.workflow_id AND w.label_group = 'B'
ORDER BY b.as_of_date DESC, b.label_type;
```

两组工作流共用原表，但唯一键升级为 `(as_of_date, label_type, label_group)`。审计表新增 `label_group`，旧记录均为 A，保留原 ID、消息 ID、时间及结果。B 组首次标注前表为空是正常状态；发卡后待初标行的形态为空，不能当作已完成样本。

历史时点研究必须依据审计表中 `applied = true` 的实际操作时间重建，不能把最新修正后的 `final_state` 当作当日 08:00 已知。`data_cutoff_time` 只描述行情边界，不代表人工结果当时已经发布。

两组同群、同人员，不属于双盲实验；卡片本身不预填另一组或算法的答案。
