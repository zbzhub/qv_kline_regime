# 数据服务器同步与补数

| 任务 | 输入 | 写入 |
| --- | --- | --- |
| `regime-sync` | 源 PostgreSQL 中闭合的 BTCUSDT 现货日K及形态 | 目标 PostgreSQL 的 `public.quant_btc_kline_regime_stable` |
| `btc-kline-backfill` | Canonical 中闭合的 BTCUSDT 现货日K Parquet | 目标表缺失的日K，不覆盖形态 |

目标表保留已有本地人工修改及仅在本地存在的日K。标准形态字段的回退顺序为
`regime_state`、`regime_algorithm_1`、`regime_ml`、`regime_algorithm_2`，不是人工标注审核回执。
**B组对照表、A组额外窗口和 Lark 工作流表均不同步。**

## 部署

1. 目标库已具备平台角色时，可以用 `scripts/migrate_regime_stable_table.py prepare` 初始化目标表。通过 `TARGET_RESULTS_ADMIN_DSN` 提供管理员连接；普通同步不使用管理员连接。仅在迁移旧平台表时使用 `finalize`，该操作会切换旧表到兼容视图。
2. 将 `.env.example` 复制为 `.env`，填入源库只读连接、目标库专用连接和 Canonical 根目录，保护文件权限。源表和目标表虽同名，但物理字段不同，不要配置成同一数据库。
3. 从本目录构建镜像并验证两个一次性任务：

~~~bash
mkdir -p state
# 镜像以 UID 65532 运行；先允许这个账号写入 state 目录。
docker compose --profile jobs build regime-sync
docker compose --profile jobs run --rm --no-deps regime-sync
docker compose --profile jobs run --rm --no-deps btc-kline-backfill
~~~

已有平台统一调度器的部署继续使用该调度器，不重复安装 cron。独立 Linux 部署可运行
`python scripts/install_regime_cron.py --stack-root "$PWD"`，使用北京时间 12:15/14:15 补数、
22:15/22:45 同步标准形态。运行日志和最近状态位于 `state/`。核对成功时间、`max_date` 基于
已闭合 UTC 日K，并在目标表检查缺失日期。若补数卡在共享存储 I/O，先确认旧进程与任务锁，再做单任务恢复。
