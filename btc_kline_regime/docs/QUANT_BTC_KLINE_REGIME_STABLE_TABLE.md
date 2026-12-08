# quant_btc_kline_regime_stable 表结构说明

## 1. 用途

`public.quant_btc_kline_regime_stable` 是面向业务查询、回测和训练的BTC日K形态标准结果表。每个来源每天最多保存一个形态，不保存算法版本、置信度、特征、原因码或状态切换证据。

标准表由V8冻结结果初始化。之后由独立同步任务每天补充最新已闭合UTC日K；新增记录的形态为空，等待在Stable标注页面确认。V8只作为初始化来源，目标表中不保存任何版本号。

## 2. 字段说明

| 字段 | 类型 | 中文说明 |
|---|---|---|
| `as_of_date` | `date` | 已闭合BTC日K所属UTC日期，也是表主键。 |
| `symbol` | `varchar(16)` | 交易对，固定为 `BTCUSDT`。 |
| `market` | `varchar(16)` | 市场类型，固定为 `spot`。 |
| `interval` | `varchar(8)` | K线周期，固定为 `1d`。 |
| `open_price` | `numeric(28,10)` | 当日开盘价。 |
| `high_price` | `numeric(28,10)` | 当日最高价。 |
| `low_price` | `numeric(28,10)` | 当日最低价。 |
| `close_price` | `numeric(28,10)` | 当日收盘价。 |
| `volume` | `numeric(30,10)` | 当日BTC成交量。 |
| `is_closed` | `boolean` | 日K是否闭合，标准表只允许 `true`。 |
| `regime_state` | `varchar(32)` | 默认人工标注列，也是现有框架继续读取的标准形态；未标注时允许为空。 |
| `regime_ml` | `varchar(32)` | 机器学习标注；允许为空，只允许六种标准形态。 |
| `regime_algorithm_1` | `varchar(32)` | 算法一标注；允许为空，只允许六种标准形态。 |
| `regime_algorithm_2` | `varchar(32)` | 算法二标注；允许为空，只允许六种标准形态。 |
| `created_at` | `timestamptz` | 记录首次写入时间。 |
| `updated_at` | `timestamptz` | 记录最近更新时间。 |

## 3. 形态枚举

| 数据库存储值 | 中文含义 |
|---|---|
| `UNILATERAL_UP` | 单边上涨 |
| `CHOPPY_UP` | 震荡上涨 |
| `NARROW_RANGE` | 窄幅震荡 |
| `WIDE_RANGE` | 宽幅震荡 |
| `CHOPPY_DOWN` | 震荡下跌 |
| `UNILATERAL_DOWN` | 单边下跌 |

## 4. 与原表的区别

| 对比项 | `quant_btc_kline_regime` | `quant_btc_kline_regime_stable` |
|---|---|---|
| 同一天记录 | 可以有多个算法版本 | 只能有一条标准结果 |
| 主键 | 日期加算法代际 | 仅日期 |
| 算法证据 | 完整保存 | 不保存 |
| 版本号 | 保存 | 不保存 |
| 主要用途 | 算法研发、诊断和版本对比 | 业务查询、回测、训练和系统对接 |

## 5. 建表与迁移

建表SQL：`sql/007_create_quant_btc_kline_regime_stable.sql`。已存在的旧表需依次执行：

1. `sql/008_allow_null_stable_regime_state.sql`：允许新增K线暂不填写人工形态。
2. `sql/009_add_stable_regime_source_columns.sql`：增加机器学习、算法一、算法二三个可空标注列及六状态约束。

执行现有数据库升级：

```powershell
$env:KLINE_REGIME_DB_PASSWORD='<database-password>'
.\.venv\Scripts\python.exe scripts\migrate_stable_regime_sources.py `
  --database-config runtime\config\database.toml
```

脚本会在一个事务中执行幂等迁移，并确认行数、日期范围及人工标签数量没有变化。

从V8全量初始化：

```powershell
$env:KLINE_REGIME_DB_PASSWORD='<database-password>'
.\.venv\Scripts\python.exe scripts\migrate_regime_stable.py `
  --database-config runtime\config\database.toml `
  --source-algorithm v8 `
  --confirm-replace
```

迁移在一个数据库事务中完成。脚本会先验证来源日期连续、成交量完整且精确版本唯一，然后全量替换标准表，最后逐字段比较日期、OHLCV和形态；任何检查失败都会整体回滚。

## 6. 日常增量与标注

常驻任务每天北京时间 `08:05` 从币安获取最新已闭合BTCUSDT现货日K，并按日期补齐表内缺口。写入采用 `ON CONFLICT DO NOTHING`，不会覆盖已有OHLCV或任何形态字段。新增记录的 `regime_state`、`regime_ml`、`regime_algorithm_1`、`regime_algorithm_2` 均为 `NULL`。

```powershell
.\.venv\Scripts\btc-kline-regime.exe serve-stable-sync `
  --runtime-dir runtime\stable-sync `
  --database-config runtime\config\database.toml `
  --schedule-config runtime\config\stable_sync.toml
```

打开 `/stable` 后无需填写姓名。页面直接读取标准表，可选择连续区块、调整起止日期并写入六状态形态；“清空”会把所选日期范围重新设为未标注。该页面维护的是全局唯一标准结果，不保存用户身份和版本号。

## 7. 查询示例

```sql
SELECT
    as_of_date,
    open_price,
    high_price,
    low_price,
    close_price,
    volume,
    regime_state,
    regime_ml,
    regime_algorithm_1,
    regime_algorithm_2
FROM public.quant_btc_kline_regime_stable
WHERE as_of_date >= DATE '2025-01-01'
ORDER BY as_of_date;
```
