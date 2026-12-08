# K线形态独立同步与标注部署

## 1. 服务边界

| 服务 | 职责 | 数据读写 |
|---|---|---|
| `btc-kline-regime-v25-sync` | 每天08:30运行闭合日K版，原子写入新目标日明细和Stable算法一字段，提交后发送Lark卡片 | 读Stable闭合日K、读写 PostgreSQL、写增量状态 |
| `btc-kline-regime-stable-sync` | 每天08:05补齐标准表缺失日K，不计算形态、不覆盖历史 | 读币安，只向 `quant_btc_kline_regime_stable` 插入缺失日期 |
| `btc-kline-regime-annotation` | 展示版本化形态与协作标签，并提供Stable标准标注页 | 版本页只读PostgreSQL、人工标签写SQLite；Stable页直接读写标准表 |

标注服务不包含 `KlineRegimeEngine`、币安下载或状态机执行路径。数据库是两个服务之间唯一的形态数据接口。

## 2. 配置文件

部署前在 `deploy/v2_preview_sync/runtime/config/` 提供数据库和Lark密钥文件。该目录被Git忽略，真实密码不得放入仓库。

`runtime/config/database.toml`：

```toml
[postgres]
host = "<database-host>"
port = 5432
database = "nextalpha"
user = "<database-user>"
password_env = "KLINE_REGIME_DB_PASSWORD"
connect_timeout_seconds = 15
```

也可以使用 `password = "..."`，但生产环境优先使用 `password_env` 配合容器环境变量或密钥管理服务。

生产调度使用`configs/preview_sync.production.toml`，北京时间08:30；容器重启不自动补跑，人工补跑使用`--once`。算法配置为`configs/v2.5.closed_daily.toml`。算法服务的 `runtime/config/lark.env` 需提供 `LARK_APP_ID`、`LARK_APP_SECRET`、`LARK_CHAT_ID` 和数据库配置引用的密码环境变量。人工A组14:30发卡、15:00提醒；启用B组后09:00发卡、09:30提醒。

`runtime/config/stable_sync.toml`：

```toml
[schedule]
timezone = "Asia/Shanghai"
daily_time = "08:05"
run_on_start = false
retry_seconds = 300
```

## 3. 运行流程

1. Stable同步任务每天08:05补齐上一根完整UTC日K，只写OHLCV，新形态字段保持为空。
2. 算法容器每天08:30读取Stable表至前一UTC日的完整日K，不下载小时K。
3. 闭合模式首次启动回放历史建立状态，后续使用`closed_daily_state.json`计算一根新日K；只持久化目标日。
4. 写库前先校验`regime_algorithm_1`：为空或与本次结果相同才继续；不同则停止并告警。
5. 同一个PostgreSQL事务插入明细表V2记录并填充Stable算法一字段，任一失败整体回滚。已存在明细只校验，不覆盖。
6. 明细表保存完整`features JSONB`，包括7日最高最低价、均价及振幅比例。新记录不含预览证据，保存真实执行时间。
7. 数据库提交成功后发送Lark只读结果卡片；通知状态持久化，重试不会重复发卡。
8. 标注容器每300秒读取明细表；人工标签与V2.5算法结果保持独立。

## 4. Docker 部署

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f btc-kline-regime-stable-sync
docker compose -f deploy/v2_preview_sync/docker-compose.yml up -d --build
docker logs -f btc-kline-regime-v25-sync
curl http://127.0.0.1:9666/api/health
```

V2.5容器健康状态必须为`healthy`，同步状态位于`deploy/v2_preview_sync/runtime/outputs/preview_sync_status.json`。状态中的目标日期、形态、计算版本、明细表写入数和Lark通知状态必须完整。

算法健康检查按实际调度判断应完成的目标日期，默认宽限2小时，不改变实际执行时间。
当前08:30调度下，10:30仍缺少当天应处理的目标日即判为不健康；错误状态立即失败。

Stable同步状态保存在 `runtime/stable-sync/outputs/sync_status.json`。其写入数量只代表补齐的日K数量，`labels_assigned` 固定为0。

## 5. 手动执行与排障

首次升级V2.5时执行字段迁移：

```bash
psql "$DATABASE_URL" -f sql/010_add_v25_preview_features.sql
```

执行一次V2.5同步：

```bash
python scripts/run_v2_preview_sync.py \
  --config configs/v2.5.closed_daily.toml \
  --database-config runtime/config/database.toml \
  --schedule-config configs/preview_sync.production.toml \
  --lark-config configs/preview_sync.production.toml \
  --runtime-dir runtime/preview-sync \
  --algorithm-column regime_algorithm_1 \
  --once
```

手动补齐标准表缺失日K：

```bash
btc-kline-regime sync-stable-kline \
  --runtime-dir runtime/stable-sync \
  --database-config runtime/config/database.toml
```

数据库中无新行时，依次检查Stable同步是否已补齐目标日闭合K线、增量状态是否连续、`preview_sync_status.json`和容器日志。已有不同结果时拒绝覆盖，需人工核对。完整计算与阈值说明见[KLINE_REGIME_V2_5_CLOSED_DAILY.md](KLINE_REGIME_V2_5_CLOSED_DAILY.md)。
