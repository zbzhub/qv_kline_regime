# BTC K-line Regime

本项目包含七套职责明确的BTC日K六状态版本：V2基于当日及之前数据进行每日因果识别；V3、V4和V5加载完整历史并使用后视数据进行离线全历史分段；V6是不依赖分类器或指标的人工目视历史基准；V7在V6基础上增加反向修复、宽窄一致性和大级别位移三类人工复核护栏；V8是 `buzhan` 协作标注修订15从2021年开始的冻结发布版本。

| Code | 中文状态 |
|---|---|
| `UNILATERAL_UP` | 单边上涨 |
| `CHOPPY_UP` | 震荡上涨 |
| `NARROW_RANGE` | 窄幅震荡 |
| `WIDE_RANGE` | 宽幅震荡 |
| `UNILATERAL_DOWN` | 单边下跌 |
| `CHOPPY_DOWN` | 震荡下跌 |

本模块描述截至当前的价格形态，不预测下一日涨跌，不生成仓位和交易动作。

计算逻辑、正式阈值、状态机和测试复现步骤见[《BTC 日 K 六状态形态计算说明（V2.3.3）》](docs/KLINE_REGIME_V2_1_CALCULATION.md)。该文档仅覆盖计算内核，不包含人工标注服务。

V3离线分层的跨源历史、候选拐点、三方向稳定、六状态细分和复现命令见[《BTC日K六状态历史分层计算说明（V3.4.0）》](docs/KLINE_REGIME_V3_HISTORICAL_SEGMENTATION.md)。V3至V8均包含后视信息，只用于历史标注、人工校验和训练数据，不用于增量实盘信号。

V4实际发布参数、D/Q/W公式、语义候选筛选和复现统计见[《BTC日K六状态历史分段计算说明（V4.0.0）》](docs/KLINE_REGIME_V4_HISTORICAL_SEGMENTATION.md)。

V5的V3结构锚点、V4微段粗化规则、快速行情例外和发布统计见[《BTC日K六状态历史融合计算说明（V5.0.0）》](docs/KLINE_REGIME_V5_HISTORICAL_FUSION.md)。

V6的人工看图原则、分段清单、复现命令和维护规则见[《BTC日K六状态人工目视基准说明（V6.0.0）》](docs/KLINE_REGIME_V6_HUMAN_VISUAL_BASELINE.md)。

V7的一致性复核规则、重点调整、分段清单和发布统计见[《BTC日K六状态人工目视一致性复核说明（V7.0.0）》](docs/KLINE_REGIME_V7_HUMAN_VISUAL_REVIEW.md)。

V8的来源修订、发布日期范围、单日缺口处理和复现命令见[《BTC日K六状态buzhan人工标注冻结发布说明（V8.0.0）》](docs/KLINE_REGIME_V8_BUZHAN_RELEASE.md)。

PostgreSQL 生产结果表及字段中文说明见[《quant_btc_kline_regime 表结构说明》](docs/QUANT_BTC_KLINE_REGIME_TABLE.md)。

面向业务消费的无版本标准结果表见[《quant_btc_kline_regime_stable 表结构说明》](docs/QUANT_BTC_KLINE_REGIME_STABLE_TABLE.md)。

## 主要能力

- 币安现货BTCUSDT日K下载，自动分页、重试并排除未闭合K线；
- CSV和Parquet输入，支持将完整UTC小时线聚合为日线；
- 项目内固定实现Wilder ATR、DMI和ADX；
- V2多尺度趋势：10/20日快速响应、30日主形态、45/60日背景确认；
- ATR过滤且右侧确认的摆动结构、方向回撤质量和连续趋势证据分；
- 历史分位、30日绝对振幅和7/30日波动扩张共同判断宽窄；
- 六状态原始分类、非对称确认、快速反转和单边/震荡路径降级；
- 输出基础分类置信度、质量调整后的输出置信度、转换风险、状态机规则、数据质量和计算版本；
- 支持最新结果、全历史和point-in-time重放；
- 计算结果可按 UTC 日期范围输出，默认从 `2020-01-01` 开始；
- 支持每日单根增量更新；首次完整重放后，正常日更只对最新闭合日 K 执行分类和状态机更新；
- 生成交互式K线HTML，按日展示稳定形态、原始形态和状态切换；
- Docker化的多人盲标服务：每日自动刷新、持久化 V2.3.3 结果、署名标注、提交后协作查看和分歧复核；
- 无需姓名的Stable标准标注页，直接维护唯一标准结果；独立任务每天08:05补齐日K，新增形态允许为空；
- 完整单元、集成和无未来数据测试。

## 目录结构

```text
btc_kline_regime/
├── configs/default.toml
├── src/btc_kline_regime/
│   ├── calculation/              # 独立的形态计算内核
│   │   ├── binance.py
│   │   ├── classifier.py
│   │   ├── config.py
│   │   ├── engine.py
│   │   ├── indicators.py
│   │   ├── io.py
│   │   ├── models.py
│   │   ├── state_machine.py
│   │   ├── validation.py
│   │   └── visualization.py
│   ├── annotation_system/        # 标注服务与浏览器资源
│   │   ├── app.py
│   │   ├── store.py
│   │   └── assets/annotation_ui.html
│   ├── historical_v3/            # V3离线全历史分层、跨源数据与报告
│   ├── historical_v4/            # V4 D/Q/W历史分段内核与分段存储
│   ├── historical_v5/            # V3结构锚点与V4微段融合内核
│   ├── manual_v6/                # V6人工分段校验与逐日展开
│   ├── manual_v7/                # V7一致性复核版本入口
│   ├── cli.py
│   └── __init__.py
├── manual_labels/                # 人工目视分段唯一标签源
├── tests/
├── pyproject.toml
└── README.md
```

## 创建独立环境

在本目录执行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev,parquet,visual]"
```

如果不需要读取Parquet：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,visual]"
```

## 下载币安BTC现货日K

币安公开市场数据接口不需要API Key：

```powershell
.\.venv\Scripts\btc-kline-regime.exe download-binance `
  --symbol BTCUSDT `
  --start 2020-01-01 `
  --output data/BTCUSDT_1d_binance_spot.csv
```

下载结果只保留已经闭合的日K。

## 计算V3离线全历史标签

V3.4使用Coinbase BTC-USD补充早期历史，2015年数据用于暖机，从 `2016-01-01` 输出标签；2020年起保留Binance BTCUSDT。构建脚本会校验30日重叠价格尺度并同时生成CSV、元数据和离线HTML：

```powershell
.\.venv\Scripts\python.exe scripts\build_v3_2016_hierarchical.py `
  --binance outputs/BTCUSDT_1d_binance_spot_latest.csv `
  --config configs/v3.default.toml `
  --coinbase-cache outputs/BTCUSD_1d_coinbase_2015_2020.csv `
  --bars-output outputs/BTCUSD_1d_composite_2015_latest.csv `
  --daily-output outputs/v3_daily_2016_hierarchical_latest.csv `
  --segments-output outputs/v3_segments_2016_hierarchical_latest.csv `
  --metadata-output outputs/v3_2016_hierarchical_metadata.json `
  --report-output outputs/V3_4_BTC_HISTORICAL_SEGMENTATION_REPORT.html
```

V3是完整历史重算，不提供每日增量入口。数据库写入必须同时提供 `--database-config` 和 `--confirm-history-rewrite`。

## 计算V4离线全历史标签

V4保留全历史PELT和自适应ZigZag候选边界，使用D/Q/W完成分类、同状态弱边界合并和段内异质性复检：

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

写入PostgreSQL时增加 `--database-config <path>` 和 `--confirm-history-rewrite`。数据按 `model_algorithm=v4` 保存，不覆盖V2或V3结果；标注页和 `/compare` 页面会自动发现V4。

## 计算V5离线融合标签

V5保留V3高置信结构锚点，将V4微段按最短持续时间、A-B-A孤岛和同家族D/Q/W差异进行粗化：

```powershell
.\.venv\Scripts\btc-kline-regime.exe `
  --config configs/v5.default.toml `
  v5-history `
  --download-start 2017-08-17 `
  --label-start 2021-01-01 `
  --bars-output outputs/BTCUSDT_1d_binance_spot_latest.csv `
  --output outputs/v5_daily_2021_latest.csv `
  --segments-output outputs/v5_segments_2021_latest.csv
```

V5同样是完整历史重算。数据库结果按 `model_algorithm=v5` 独立保存，标注页和 `/compare` 页面会从数据库自动发现该版本。

## 生成人工目视V6标签

V6不调用分类器，也不读取V2-V5标签，只将人工维护的连续分段清单展开成逐日数据：

```powershell
.\.venv\Scripts\btc-kline-regime.exe `
  v6-manual `
  --input outputs/BTCUSDT_1d_binance_spot_latest.csv `
  --segments manual_labels/v6_manual_segments_2021.csv `
  --output outputs/v6_daily_2021_latest.csv `
  --segments-output outputs/v6_segments_2021_latest.csv
```

V6是后视人工标签，不提供每日自动增量入口。新增日K后必须人工复核最后一段再重新发布。

## 生成人工目视V7标签

V7沿用人工分段方式，但使用统一护栏复核反向修复、宽窄震荡和大级别下跌：

```powershell
.\.venv\Scripts\btc-kline-regime.exe `
  v7-manual `
  --input outputs/BTCUSD_1d_composite_2015_latest.csv `
  --segments manual_labels/v7_manual_segments_2016.csv `
  --output outputs/v7_daily_2016_latest.csv `
  --segments-output outputs/v7_segments_2016_latest.csv
```

V7保存为独立的 `model_algorithm=v7`，不会覆盖V6。

## 发布协作标注V8快照

V8将标注服务中 `buzhan` 的修订15冻结为2021年起的独立历史版本。发布脚本会校验来源修订、连续区块、日期覆盖和数据库写入结果：

```powershell
$env:KLINE_REGIME_DB_PASSWORD='<database-password>'
.\.venv\Scripts\python.exe scripts\publish_annotation_release.py `
  --annotation-base-url http://localhost:9666 `
  --annotator buzhan --source-view-version v7 --expected-revision 15 `
  --target-algorithm v8 --calculation-version v8.0.0 `
  --start-date 2021-01-01 --gap-policy extend_previous --max-gap-days 1 `
  --input outputs\BTCUSDT_1d_binance_spot_latest.csv `
  --snapshot-output outputs\V8_BUZHAN_ANNOTATION_REVISION_15.json `
  --manifest-output manual_labels\v8_buzhan_segments_2021.csv `
  --daily-output outputs\BTCUSDT_V8_BUZHAN_2021_20260807.csv `
  --segments-output outputs\BTCUSDT_V8_BUZHAN_SEGMENTS_2021_20260807.csv `
  --database-config runtime\config\database.toml --confirm-history-rewrite
```

V8是不可增量更新的人工标注快照；后续个人标签变化不会修改已发布V8。

## 计算最新状态

```powershell
.\.venv\Scripts\btc-kline-regime.exe `
  --config configs/default.toml `
  classify `
  --input data/BTCUSDT_1d_binance_spot.csv `
  --input-frequency 1d `
  --output-symbol BTCUSDT `
  --market spot `
  --source binance `
  --output outputs/latest.json
```

## 计算全部历史状态

```powershell
.\.venv\Scripts\btc-kline-regime.exe `
  --config configs/default.toml `
  history `
  --input data/BTCUSDT_1d_binance_spot.csv `
  --input-frequency 1d `
  --output-symbol BTCUSDT `
  --market spot `
  --source binance `
  --output outputs/history.csv
```

`history` 和 `classify` 都支持 `--start YYYY-MM-DD`、`--end YYYY-MM-DD`。未传 `--start` 时，使用配置中的 `data.default_start_date`，正式配置为 `2020-01-01`；计算时仍会使用输入文件中更早的历史作为指标和状态机背景。

```powershell
.\.venv\Scripts\btc-kline-regime.exe `
  --config configs/default.toml `
  history `
  --input data/BTCUSDT_1d_binance_spot.csv `
  --input-frequency 1d `
  --start 2024-01-01 `
  --end 2024-12-31 `
  --output outputs/history_2024.csv
```

## 每日增量更新

首次执行会完整回放并创建状态文件；后续输入新增一根已闭合日 K 时，只对该最新日 K 输出形态结果。状态文件保存状态机记忆、模型版本和历史数据指纹；生产定时同步检测到历史修订、漏日或配置版本变化时会安全停止，不会自动重建或覆盖历史记录。

```powershell
.\.venv\Scripts\btc-kline-regime.exe `
  --config configs/default.toml `
  incremental `
  --input data/BTCUSDT_1d_binance_spot.csv `
  --input-frequency 1d `
  --state-file runtime/calculation_state.json `
  --output outputs/latest.json
```

## 生成交互式K线报告

```powershell
.\.venv\Scripts\btc-kline-regime.exe `
  --config configs/default.toml `
  chart `
  --input data/BTCUSDT_1d_binance_spot.csv `
  --input-frequency 1d `
  --output-symbol BTCUSDT `
  --market spot `
  --source binance `
  --view-days 365 `
  --table-days 30 `
  --output outputs/BTCUSDT_daily_regime.html
```

HTML默认内嵌Plotly脚本，可直接打开且无需本地服务。页面保留全部历史数据，首次打开显示最近365天；可切换30天、90天、180天、1年和全部历史。

## V2判定流程

1. 使用10、20、30、45、60根日K计算波动调整趋势，短周期与长周期冲突时提高短周期权重；
2. 只使用当日已确认的摆动高低点，计算高低点结构、向上回撤和向下反弹质量；
3. 将方向强度、ATR净位移、ER、ADX、方向投票和摆动结构合成为连续趋势证据分；
4. 趋势成立后，按方向路径分区分单边与震荡；趋势不成立时，由三层宽度分区分窄幅与宽幅；
5. 稳定状态采用非对称确认：反向结构突破可快速切换，普通进入需连续确认，单边路径退化时先降级为震荡趋势。

主形态定义仍以最近30根日K为中心。45/60根只作为低权重背景，防止单日冲击和旧趋势惯性同时主导结果。

## 运行Demo和测试

```powershell
.\.venv\Scripts\btc-kline-regime.exe demo --bars 900
.\.venv\Scripts\python.exe -m pytest
```

## Python API

```python
from btc_kline_regime.calculation import KlineRegimeEngine, load_config
from btc_kline_regime.calculation.io import load_daily_bars

config = load_config("configs/default.toml")
bars = load_daily_bars(
    "data/BTCUSDT_1d_binance_spot.csv",
    input_frequency="1d",
)

engine = KlineRegimeEngine(config)
latest = engine.classify_latest(
    bars,
    symbol="BTCUSDT",
    market="spot",
    source="binance",
)
print(latest.to_dict())
```

## 输入约定

必需字段：

```text
timestamp, open, high, low, close
```

建议字段：

```text
volume, is_closed, quality_level, anomaly_flags,
repaired, source_status, validation_version
```

接受以下别名：

- `datetime/date/open_time/start_time` → `timestamp`
- `confirm` → `is_closed`
- `ticker`可通过`--symbol-filter`过滤

日K时间戳必须对齐UTC 00:00。主形态窗口为30根，V2附加60根背景；正式运行至少需要90根，推荐读取800根以获得稳定的历史分位。

## 仓库内1小时Parquet验证

仓库现有CC数据是Binance USDT永续小时线，可用于工程验证，但不替代首版推荐的现货数据：

```powershell
.\.venv\Scripts\btc-kline-regime.exe `
  --config configs/default.toml `
  classify `
  --input ../data/cc/history_kline_20240101_20260505_230000.parquet `
  --input-frequency 1h `
  --symbol-filter BTC_USDT `
  --exchange BINANCE `
  --business-type SWAP-UM `
  --output-symbol BTCUSDT `
  --market swap-um `
  --source cc `
  --output outputs/latest_cc_swap.json
```

## 生产注意事项

- 生产和回测必须使用相同配置和指标实现；
- 历史分位严格排除当前日之后的数据；
- 即使只需要最新结果，也要顺序重放必要历史状态机；
- 配置或公式变化时升级`model.version`，并记录 `config_digest`；日常增量不能与不同摘要的状态文件混算；
- 生产配置固定为 `model.algorithm = v2`；
- 数据不连续、历史不足或质量门禁失败时，不形成新的正式状态；
- 环境感知和因子库应同时消费连续分数与离散状态。

## Docker 运行模式

生产运行拆为四个独立服务：

- `btc-kline-regime-v25-sync`：每天北京时间`08:30`运行`v2.5.1-closed-daily-range7`，仅使用上一根完整UTC日K及其历史；同一事务向`quant_btc_kline_regime(model_algorithm=v2)`插入新结果并填充`quant_btc_kline_regime_stable.regime_algorithm_1`，提交后发送Lark结果卡片。关闭次日小时K预览，历史日期不自动重写。
- `btc-kline-regime-stable-sync`：每天北京时间 `08:05` 只补齐 `quant_btc_kline_regime_stable` 缺失的已闭合日K。它不计算形态，也不修改已有日期；新行形态为空。
- `btc-kline-daily-labeler`：A组14:30发卡、15:00提醒；启用B组后，B组09:00发卡、09:30提醒。每组都有24小时、7天和30天窗口及独立的初标、审核和审计记录。见[多窗口人工标注](docs/KLINE_REGIME_MANUAL_WINDOW_LABELS.md)和[B组表说明](docs/MANUAL_B_GROUP_TABLE.md)。
- `btc-kline-regime-annotation`：版本化页面只读 PostgreSQL，并将协作人工标注保存在 SQLite；`/stable` 页面直接读写标准表。它不会下载数据、计算指标或维护形态状态机。

闭合日K算法复用`src/btc_kline_regime/calculation/`，配置为`configs/v2.5.closed_daily.toml`；旧预览回放保留在`algorithms/v2_5/`，调度和通知位于`preview_sync/`。详见[闭合日K版技术说明](docs/KLINE_REGIME_V2_5_CLOSED_DAILY.md)。数据库连接、Lark密钥和运行状态通过部署目录挂载，旧V2.3.3的08:10计算容器不再部署。

```bash
docker compose up -d --build
docker compose ps
curl http://127.0.0.1:9666/api/health
```

同步器将增量状态和通知幂等记录保存在`deploy/v2_preview_sync/runtime/`，旧小时K缓存保留但新模式不读取；标注服务每5分钟从PostgreSQL刷新一次。完整部署及故障处理说明见[《K线形态独立同步与标注部署》](docs/KLINE_REGIME_RUNTIME_DEPLOYMENT.md)。

打开 `http://<server-ip>:9666` 后，用户填写姓名即可加载连续历史K线。图表提供 `半年`、`1年`、`2年`、`3年`和`全部`窗口，默认加载两年；
标注页可在V3和V7连续区块之间切换系统参考轨道，首次标注或主动重置时复制当前版本作为底稿；个人人工标注保持版本独立，其他用户结果只读展示。用户也可以选择一名已有标注者，将其完整区块标签复制到自己的记录中，或删除当前姓名下已保存的整份记录；复制覆盖和删除均通过修订号校验并要求二次确认。对比页可同时选择多个算法版本。日期控件可跳转到 `2016-01-01` 起数据库中实际存在的任意 UTC 日，版本清单由 PostgreSQL 中的 `model_algorithm` 动态生成。

当前页面采用**协作标注**：每日形态带用于快速定位，人工标注带与下方列表用于回看已有判断；两位用户对同一观察日给出不同标签后，仍可由第三位用户通过复核接口形成共识或标记为边界样本。

打开 `http://<server-ip>:9666/stable` 可维护无版本的标准表。该页面不要求姓名，默认显示最近两年，并按连续区块展示人工标注、机器学习和算法1三条对照轨道；只有人工轨道可编辑，保存或清空只会更新 `quant_btc_kline_regime_stable.regime_state`。

用户只需从六种形态中选择一个并提交；当前简化页面不采集备注、理由、第二候选或切换信息。所有提交记录均不可直接覆盖，SQLite 保存样本、观察日、模型快照、用户名称、最终标签和复核结果。人工意见不会直接修改线上每日形态输出。对于需要无偏评估的 V2.3.3 校准样本，应另行保留不展示模型和他人标签的独立盲标批次。

标注完成后再统一导出与评估，作为 V2.3.3 参数校准的输入；评估命令不会自行修改生产配置：

```bash
docker compose exec btc-kline-regime-annotation \
  btc-kline-regime annotation-export \
  --db /app/runtime/annotation.sqlite \
  --output /app/runtime/outputs/annotations.csv

docker compose exec btc-kline-regime-annotation \
  btc-kline-regime annotation-evaluate \
  --db /app/runtime/annotation.sqlite \
  --output /app/runtime/outputs/annotation_evaluation.json
```

发布后，应先以共识标签校准方向、路径、宽窄和状态机参数，再在固定时间外样本检查
Macro F1、方向准确率、切换延迟和抖动率。只有通过验证的新配置才能升级 `model.version` 并重新部署。
