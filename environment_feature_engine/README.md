# Environment Structured Feature Engine

环境感知 A 类结构化数据日频计算引擎。输入数据来自数据中台 1.2 爬虫数据和 1.3 环境感知扩展数据，输出连续特征、复合分数、质量信息和每日快照。

本项目不读取或计算 K线、逐笔成交、盘口、原始强平订单及行情技术指标。K线六状态由独立模块提供。

## 已实现能力

- 109 项结构化特征注册表：`SD01-SD19`、`SO01-SO19`、`SH01-SH15`、`SP01-SP11`、`SM01-SM17`、`SX01-SX21`、`DQ01-DQ07`；
- Coinglass、Glassnode、Bubblemaps/Holder、Polymarket、TradingEconomics、FRED、BEA、EIA及跨资产日频数据的统一输入层；
- diff、pct change、log change、MAD稳健Z分、历史分位、HHI、TopN、广度、熵、宏观意外和配置化复合分数；
- `observed_at`与`available_at`双时间字段，历史回放只使用当时已经可见的数据；
- 数据缺失、历史不足、迟到、回补、异常和来源不足的显式降级；
- 单日计算、历史逐日回放、元数据导出和确定性样例数据；
- 每日定时运行、同日幂等、进程锁、原子写入和运行状态记录。

## 目录结构

```text
environment_feature_engine/
├── configs/default.toml
├── docs/INPUT_CONTRACT.md
├── scripts/run_daily.ps1
├── src/environment_features/
│   ├── adapters.py
│   ├── calculators/
│   ├── cli.py
│   ├── config.py
│   ├── context.py
│   ├── demo.py
│   ├── engine.py
│   ├── formulas.py
│   ├── models.py
│   ├── registry.py
│   ├── scheduler.py
│   └── storage.py
├── tests/
├── pyproject.toml
└── README.md
```

## 安装

激活虚拟环境后，在本目录执行：

```powershell
python -m pip install -e ".[dev,parquet]"
```

命令入口安装在：

```text
environment-features
```

## 输入文件

输入目录支持 CSV、Parquet、JSON或JSONL，每类最多放置一种格式：

```text
input_dir/
├── series.csv                 # 时间序列和带维度聚合值
├── holders.csv                # Holder日快照，可选
├── holder_relations.csv       # 地址关系和迁移，可选
├── prediction_markets.csv     # 预测市场概率快照，可选
└── macro_events.csv           # 宏观发布及未来日历，可选
```

完整字段、上游别名和示例见 [INPUT_CONTRACT.md](docs/INPUT_CONTRACT.md)。没有提供的可选数据不会阻止任务运行，对应特征输出`MISSING_INPUT`、`coverage=0`和`confidence=0`。

## 生成样例数据

样例只包含非行情结构化数据：

```powershell
environment-features `
  demo-data `
  --days 800 `
  --output-dir data\demo
```

校验输入：

```powershell
environment-features `
  validate `
  --input-dir data\demo
```

## 计算每日快照

```powershell
environment-features `
  --config configs\default.toml `
  calculate `
  --input-dir data\demo `
  --output-dir outputs
```

指定历史时点：

```powershell
environment-features `
  --config configs\default.toml `
  calculate `
  --input-dir data\demo `
  --output-dir outputs `
  --as-of 2026-07-11T12:00:00Z `
  --force
```

输出：

```text
outputs/
├── latest.json
├── snapshots/YYYY-MM-DD.json
├── features/YYYY-MM-DD.csv
└── runs/YYYY-MM-DD.json
```

`snapshots`保存完整环境向量和所有底层特征；`features`是适合因子库、回测和数据仓库读取的明细表；`runs`记录成功或失败状态。

## 历史回放

```powershell
environment-features `
  --config configs\default.toml `
  history `
  --input-dir data\demo `
  --output-dir outputs\replay `
  --start 2026-07-01 `
  --end 2026-07-11
```

每个历史日只读取`available_at <= as_of_time`的数据。宏观修订和未来日历同样遵守该规则。

## 每天定时计算

内置调度器默认使用`Asia/Hong_Kong 08:15`，配置位于`configs/default.toml`：

```powershell
environment-features `
  --config configs\default.toml `
  schedule `
  --input-dir D:\data\environment_inputs `
  --output-dir D:\data\environment_features `
  --run-now
```

进程需持续运行。生产上也可以用 Windows Task Scheduler 每天调用 [run_daily.ps1](scripts/run_daily.ps1)，由操作系统负责拉起一次计算。上游最终到数时间确定后，应把执行时间调整到所有 P0 数据的 SLA 之后。

## Python API

```python
from environment_features import StructuredFeatureEngine, load_config, load_data_bundle

config = load_config("configs/default.toml")
bundle = load_data_bundle("data/demo")
snapshot = StructuredFeatureEngine(config).calculate(
    bundle,
    "2026-07-11T12:00:00Z",
)

print(snapshot.structured_scores)
print(snapshot.labels)
```

## 复合分数

每日快照直接输出：

```text
derivative_crowding
derivative_fragility
onchain_activity
exchange_flow_pressure
onchain_anomaly_risk
holder_concentration_risk
holder_distribution_health
prediction_uncertainty
prediction_confidence
macro_inflation
macro_growth
macro_event_risk
rate_pressure
usd_pressure
commodity_cycle
external_risk_appetite
external_signal_conflict
data_quality
```

方向分数范围为`[-100,100]`，风险和质量分数范围为`[0,100]`。权重和标签阈值全部配置化；调整权重或公式时必须升级`calculation_version`并重算历史。
