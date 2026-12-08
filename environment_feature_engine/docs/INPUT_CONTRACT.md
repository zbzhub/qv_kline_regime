# 结构化输入数据合同

本文档依据《1.数据中台开发计划以及规范》1.2、1.3 的数据源清单和《环境感知非行情特征计算与AI文本评分设计》定义首版输入合同。

## 1. 通用约定

所有时间使用 UTC ISO 8601：

- `observed_at`：指标对应的观测时间或快照时间；
- `available_at`：该记录实际可被环境感知任务读取的时间；
- 历史回放同时要求`observed_at <= as_of_time`和`available_at <= as_of_time`；
- 未来宏观日历只要求`available_at <= as_of_time`，`event_time`可以在未来；
- 如果没有`available_at`，适配器暂用观测时间并标记`ASSUMED_AVAILABILITY_TIME`。

布尔质量字段：

```text
is_backfilled   是否为回补或修复记录
anomaly_flag    是否被上游质量规则标为异常
```

文件名固定，扩展名可为`.csv`、`.parquet/.pq`、`.json`或`.jsonl`。同一种数据不能同时提供多种格式。

## 2. series

统一承载 Coinglass、Glassnode、FRED、BEA、EIA、外汇、商品和利率时间序列，以及按交易所、币种、热区划分的聚合数据。

| 字段 | 必填 | 说明 |
|---|---|---|
| `observed_at` | 是 | 指标观测时间 |
| `available_at` | 建议 | 实际入库/可读取时间 |
| `source` | 建议 | `coinglass/glassnode/fred/bea/eia/cross_asset`等 |
| `scope` | 建议 | 默认`BTC`，宏观可用`MACRO/GLOBAL` |
| `metric` | 是 | 规范指标名或支持的上游别名 |
| `value` | 是 | 数值 |
| `unit` | 建议 | `USD/BTC/percent/ratio/count`等 |
| `dimension_type` | 可选 | `exchange/symbol/bucket` |
| `dimension_value` | 可选 | `binance/ETH/upper_1`等 |
| `is_backfilled` | 可选 | 默认`false` |
| `anomaly_flag` | 可选 | 默认`false` |

示例：

```csv
observed_at,available_at,source,scope,metric,value,unit,dimension_type,dimension_value
2026-07-10T00:00:00Z,2026-07-10T08:00:00Z,coinglass,BTC,total_oi_value,25600000000,USD,,
2026-07-10T00:00:00Z,2026-07-10T08:00:00Z,coinglass,BTC,oi_by_exchange,12500000000,USD,exchange,binance
2026-07-10T00:00:00Z,2026-07-10T08:00:00Z,fred,MACRO,DGS2,4.35,percent,,
2026-07-10T00:00:00Z,2026-07-10T08:00:00Z,cross_asset,GLOBAL,DXY,104.2,index,,
```

也支持宽表：当没有`metric/value`时，除通用字段外的列会被展开为指标，例如`date,DXY,EURUSD,USDJPY,USDCNH`。

### 2.1 规范指标

衍生品：

```text
total_oi_value, oi_by_exchange, oi_change_by_symbol,
oi_change_ranking, oi_heatmap, funding_rate,
funding_by_exchange, long_short_ratio, top_trader_ratio
```

链上与交易所：

```text
active_addresses, new_addresses, address_growth,
exchange_balance, exchange_net_position_change,
exchange_inflow, exchange_outflow, exchange_netflow,
circulating_supply
```

宏观时序：

```text
cpi_yoy, pce_yoy, cpi_mom, pce_mom,
nonfarm_payrolls, unemployment_rate,
gdp_growth, gdp_revision
```

外部市场：

```text
us2y, us10y, real_yield,
dxy, eurusd, usdjpy, usdcnh,
wti, brent, gold, copper
```

已支持数据源别名：`DGS2 -> us2y`、`DGS10 -> us10y`、`DFII10 -> real_yield`、`CL=F -> wti`、`BZ=F -> brent`、`GC=F -> gold`、`HG=F -> copper`。

## 3. holders

字段参考 Bubblemaps Map Data、Holder列表、Etherscan和Covalent：

| 字段 | 必填 | 说明 |
|---|---|---|
| `observed_at` | 是 | Holder快照时间 |
| `available_at` | 建议 | 入库时间 |
| `source` | 建议 | `bubblemaps/etherscan/covalent` |
| `scope` | 建议 | 资产代码 |
| `token_address` | 可选 | Token合约地址 |
| `chain` | 可选 | 链 |
| `holder_address` | 是 | Holder地址 |
| `cluster_id` | 可选 | 关联集群 |
| `node_type` | 可选 | `wallet/contract/cex` |
| `balance` | 可选 | 持仓数量 |
| `percentage_supply` | 是 | 占供应量比例，接受`0-1`或`0-100` |
| `rank` | 可选 | Holder排名 |

上游`percentage/holder_percentage`会映射到`percentage_supply`。

## 4. holder_relations

字段参考 Bubblemaps 地址关联关系和历史快照：

```text
observed_at, available_at, source, scope,
from_address, to_address,
from_node_type, to_node_type,
cluster_id, relation_type, transfer_amount,
is_backfilled, anomaly_flag
```

用于计算大户流向/流出CEX比例和地址网络中心化。没有该表时，SH11-SH13明确输出缺失。

## 5. prediction_markets

字段参考 Polymarket Events、Markets和概率快照：

| 字段 | 必填 | 说明 |
|---|---|---|
| `observed_at` | 是 | 概率快照时间 |
| `available_at` | 建议 | 入库时间 |
| `event_id` | 建议 | 事件ID |
| `market_id` | 是 | 市场ID |
| `outcome` | 建议 | `YES/NO`或多结果名称 |
| `probability` | 是 | `0-1`或`0-100` |
| `volume` | 可选 | 成交量 |
| `liquidity` | 可选 | 流动性 |
| `open_interest` | 可选 | 未平仓量 |
| `end_date` | 可选 | 到期时间 |
| `active` | 可选 | 是否活跃 |

Polymarket原始`outcomes`和`outcomePrices`可以JSON数组形式直接输入，适配器会展开为每个结果一行。问题文本、描述、规则及与BTC的方向映射属于AI模块，不在本引擎计算。

## 6. macro_events

字段参考 TradingEconomics、BLS、Federal Reserve和CME FedWatch：

| 字段 | 必填 | 说明 |
|---|---|---|
| `event_id` | 建议 | 稳定事件ID |
| `event_time` | 是 | 发布时间或未来计划时间 |
| `available_at` | 建议 | 日历记录或发布结果实际可见时间 |
| `source` | 建议 | 数据源 |
| `country` | 可选 | 国家 |
| `event_name` | 是 | 事件名称 |
| `category` | 建议 | `cpi/core_cpi/pce/nonfarm/unemployment`等 |
| `actual` | 可选 | 实际值 |
| `forecast` | 可选 | 预测值 |
| `previous` | 可选 | 初始前值 |
| `revised` | 可选 | 修订前值 |
| `importance` | 可选 | `0-3`或`low/medium/high` |
| `unit` | 可选 | 单位 |
| `vintage_id` | 建议 | 初值、修订版本或发布时间版本 |

实际值、预测值和前值支持百分号、千分位及`K/M/B/T`数量级。宏观修订不能覆盖旧记录，应以新的`available_at/vintage_id`追加。

## 7. 数据团队联调时需要确认

1. 每张表的真实表名、SDK返回字段、分页和时间区间参数；
2. `observed_at`、`available_at`和入库完成状态的准确来源；
3. Coinglass聚合值是全市场总量还是按交易所明细；
4. Funding频率、单位和日聚合规则；
5. Holder快照是否覆盖全部Holder，百分比的分母口径；
6. Polymarket概率、成交量和流动性的历史保存频率；
7. 宏观初值、修订值、发布时间和vintage保存方式；
8. 缺失、迟到、回补和异常字段的正式编码。
