# BTC K线形态每日 Lark 标注服务

这是独立于 K 线计算模块、网页标注系统和 Kronos/Wilson 模型的每日人工标注服务。服务只读取已完成的 BTCUSDT 现货日 K，不计算 K 线形态。

- A组过去 24 小时窗口：每天北京时间 14:30 发起，写入 `quant_btc_kline_regime_manual_window.regime_24h`。
- A组过去 7 天窗口：每天北京时间 14:30 发起，继续写入 `quant_btc_kline_regime_stable.regime_state`。
- A组过去 30 天窗口：每天北京时间 14:30 发起，写入 `quant_btc_kline_regime_manual_window.regime_30d`。

B组从2026-11-10 09:00开始，沿用现有群和人员，每个窗口发送独立的“B组对照”卡片，09:30提醒。B组只写 `quant_btc_kline_regime_manual_b`，不修改上列A组数据。两组使用同一闭合UTC日K；A组保持14:30发卡、15:00提醒。

同群同人员属于重复对照标注，不是双盲独立样本。B卡片不预填A组或算法结果。

## 每日流程

1. 稳定 K 线同步服务在北京时间 08:05 写入上一根已收盘 UTC 日 K，形态为空。
2. B组09:00、A组14:30分别发起过去24小时、7天和30天标注；若同步尚未完成，会每30秒继续检查。数据存在且对应组、窗口尚未标注时，机器人提醒配置的初标通知人并发送初标卡。
3. 初标卡的第一次有效点击写入各组自己的结果表，并记录操作审计。初标结果在审核前为待审核状态。
4. 机器人立即提醒配置的审核人，告知初标结果并发送审核卡。
5. 仅指定审核人可确认初标结果，或直接选择另一种形态。
6. 审核卡允许重复修正，以最后一次点击为准。每次都会写入审计记录，必要时更新各组自己的结果表，并在群里发布最新审核结果。
7. B组09:30、A组15:00仍无人完成初标时，每个未完成窗口发送一次 @所有人提醒；初标完成后不会发送该提醒。迟到的补发卡至少等待30分钟才提醒。

多人同时初标时，数据库行锁保证只有第一次点击生效。审核阶段由指定审核人操作，允许重复修正，每次操作按修订号顺序记录。

## 六种状态

| 数据库存储值 | 中文名称 |
| --- | --- |
| `UNILATERAL_UP` | 单边上涨 |
| `CHOPPY_UP` | 震荡上涨 |
| `NARROW_RANGE` | 窄幅震荡 |
| `WIDE_RANGE` | 宽幅震荡 |
| `UNILATERAL_DOWN` | 单边下跌 |
| `CHOPPY_DOWN` | 震荡下跌 |

## 数据表

- `quant_btc_kline_regime_stable`：现有标准 K 线与最终形态表，每天一条。
- `quant_btc_kline_regime_manual_window`：新增的 24 小时和 30 天窗口人工形态，每天一条。
- `quant_btc_kline_regime_manual_b`：B组三窗口结果，每个“UTC日期 + 窗口类型”一条；[完整字段与读取方式](../docs/MANUAL_B_GROUP_TABLE.md)。
- `quant_btc_kline_regime_lark_workflow`：每个“日期 + 窗口类型 + A/B分组”一条初标/审核流程，保存卡片、操作人和最终状态。
- `quant_btc_kline_regime_lark_audit`：追加式操作日志。有效、重复和过期卡片点击都会留下结果记录。

建表由服务启动时幂等执行，也可参考 [sql/001_create_lark_daily_workflow.sql](sql/001_create_lark_daily_workflow.sql) 、[sql/002_add_manual_window_labels.sql](sql/002_add_manual_window_labels.sql) 是历史迁移；当前完整幂等迁移使用 [sql/003_add_b_group_labels.sql](sql/003_add_b_group_labels.sql)，不可在B组启用后单独执行旧迁移恢复两列唯一约束。

## 配置

敏感信息不进入镜像和代码仓库：

- `runtime/config/database.toml`：PostgreSQL 配置，格式参考 `database.example.toml`。
- `runtime/config/service.toml`：群 ID、初标通知人和审核人的 `open_id`、Lark 域名和每日时间，格式参考 `service.example.toml`。
- `runtime/config/lark.env`：`LARK_APP_ID` 和 `LARK_APP_SECRET`，格式参考 `lark.env.example`。

Lark 自建应用必须启用机器人、`im:message:send_as_bot` 权限、`card.action.trigger` 回调和长连接订阅，并将应用机器人加入目标群。

## Docker 部署

```bash
mkdir -p runtime/config runtime/status
cp database.example.toml runtime/config/database.toml
cp service.example.toml runtime/config/service.toml
cp lark.env.example runtime/config/lark.env
docker compose up -d --build
docker compose ps
docker compose logs --tail=100 btc-kline-daily-labeler
```

容器只建立出站 HTTPS/WebSocket 连接，不监听公网端口。健康检查依赖 `/app/runtime/status.json`，调度线程超过 180 秒未刷新会变为 unhealthy。

## 运维命令

```bash
# 发送不写数据库的联调卡
docker compose run --rm btc-kline-daily-labeler \
  python -m daily_labeler send-test-card \
  --database-config /app/config/database.toml \
  --service-config /app/config/service.toml

# 对指定未标注日期补发初标卡
docker compose run --rm btc-kline-daily-labeler \
  python -m daily_labeler send-once \
  --database-config /app/config/database.toml \
  --service-config /app/config/service.toml \
  --label-type PAST_30D \
  --date 2026-08-12

# 只执行幂等建表
docker compose run --rm btc-kline-daily-labeler \
  python -m daily_labeler migrate \
  --database-config /app/config/database.toml \
  --service-config /app/config/service.toml
```

`send-once` 不会覆盖已有形态；目标日期缺少 K 线或已经标注时返回退出码 `2`。

## 本地验证

```bash
python -m pip install -r requirements.txt
python -m pytest
python -m ruff check .
```
