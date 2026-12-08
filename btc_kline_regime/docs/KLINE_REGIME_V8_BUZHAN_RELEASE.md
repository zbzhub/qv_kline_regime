# BTC日K六状态buzhan人工标注冻结发布说明（V8.0.0）

## 1. 版本定位

V8把协作标注系统中 `buzhan` 已保存的完整区块标签冻结为正式历史版本。它保留人工后视判断，仅用于历史对比、标签验收和机器学习训练，不用于每日增量计算或实盘信号。

- 数据库代际：`model_algorithm=v8`
- 精确版本：`calculation_version=v8.0.0`
- 来源用户：`buzhan`
- 来源修订：`revision=15`
- 来源更新时间：`2026-08-11T04:51:09.492252Z`
- 发布范围：`2021-01-01` 至 `2026-08-07`，UTC日线
- 日标签数量：2045条
- 连续区块数量：42段

V8是一次冻结快照。`buzhan` 后续在标注系统中的修改不会自动改变V8；需要重新发布时应使用新的算法代际，不能静默覆盖本版本定义。

## 2. 冻结规则

1. 发布时重新读取标注服务，并要求来源仍为修订15；修订号变化立即终止。
2. 删除2021年以前的区块，跨越起始日的第一个区块裁剪到 `2021-01-01`。
3. 保留其余人工区块的起止边界和六状态标签，并从1开始重新编号。
4. 每个区块展开为逐日标签，要求日期连续、每天唯一且结束日等于输入K线最后一个闭合日。
5. 每日记录使用 `offline_historical` 模式，来源为 `binance_human_annotation_buzhan_v8`。

## 3. 单日缺口处理

原始修订15在以下两个区块之间缺少一天：

| 前一段 | 缺失日 | 后一段 |
|---|---|---|
| 2024-03-13至2024-08-05，宽幅震荡 | 2024-08-06 | 2024-08-07至2024-12-17，震荡上涨 |

V3和V7在 `2024-08-06` 均为宽幅震荡，因此V8发布清单将前一段延长至 `2024-08-06`。该调整只存在于V8冻结清单，不修改标注系统中的原始记录，并在 `visual_rationale` 中记录 `EXTEND_PREVIOUS_1D_GAP`。

## 4. 发布产物

| 文件 | 内容 |
|---|---|
| `outputs/V8_BUZHAN_ANNOTATION_REVISION_15.json` | 来源标注完整快照和发布参数 |
| `manual_labels/v8_buzhan_segments_2021.csv` | V8正式连续区块清单 |
| `outputs/BTCUSDT_V8_BUZHAN_2021_20260807.csv` | 2045条逐日标签及审计字段 |
| `outputs/BTCUSDT_V8_BUZHAN_SEGMENTS_2021_20260807.csv` | 42段区块摘要 |

正式区块清单SHA-256：

```text
4db8e3b1d680a750b716b4c1fcd00d650b3001d77b90dc01cc722c439787496d
```

## 5. 状态分布

| 状态 | 日数 |
|---|---:|
| 单边上涨 | 54 |
| 震荡上涨 | 585 |
| 窄幅震荡 | 288 |
| 宽幅震荡 | 652 |
| 震荡下跌 | 396 |
| 单边下跌 | 70 |

合计2045天。

## 6. 复现命令

```powershell
$env:KLINE_REGIME_DB_PASSWORD='<database-password>'
.\.venv\Scripts\python.exe scripts\publish_annotation_release.py `
  --annotation-base-url http://localhost:9666 `
  --annotator buzhan `
  --source-view-version v7 `
  --expected-revision 15 `
  --target-algorithm v8 `
  --calculation-version v8.0.0 `
  --start-date 2021-01-01 `
  --gap-policy extend_previous `
  --max-gap-days 1 `
  --input outputs\BTCUSDT_1d_binance_spot_latest.csv `
  --snapshot-output outputs\V8_BUZHAN_ANNOTATION_REVISION_15.json `
  --manifest-output manual_labels\v8_buzhan_segments_2021.csv `
  --daily-output outputs\BTCUSDT_V8_BUZHAN_2021_20260807.csv `
  --segments-output outputs\BTCUSDT_V8_BUZHAN_SEGMENTS_2021_20260807.csv `
  --database-config runtime\config\database.toml `
  --confirm-history-rewrite
```

脚本在同一数据库事务内删除目标代际旧记录、写入新记录并校验数量、起止日期和精确版本；任一检查失败都会回滚。

## 7. 数据库验收结果

| 检查项 | 结果 |
|---|---|
| `model_algorithm` | `v8` |
| `calculation_version` | `v8.0.0` |
| 最早日期 | `2021-01-01` |
| 最晚日期 | `2026-08-07` |
| 记录数 | 2045 |
| 发布前V8记录 | 0 |
| 写入记录 | 2045 |
| 对比接口 | 已识别V8，可与V3至V7并列展示 |
