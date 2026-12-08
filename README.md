# QV K线形态与环境特征

| 目录 | 内容 |
| --- | --- |
| [btc_kline_regime](btc_kline_regime/README.md) | BTC 日K六态分类、V2 闭合日K增量计算、V3–V8 历史分段与发布工具、标注与对比网页，以及 V7、Wilson、Kronos 形态分类实验 |
| [daily_lark_annotation](btc_kline_regime/daily_lark_annotation/README.md) | Lark 人工初标和审核；A/B 组各有 24 小时、7 天、30 天三个窗口 |
| [environment_feature_engine](environment_feature_engine/README.md) | 结构化环境特征输入、计算、每日快照、历史回放和调度；不处理 K线或逐笔行情 |
| [data_server](data_server/README.md) | 数据服务器的标准表同步、Canonical 闭合日K补数、目标库迁移及定时入口 |

## 快速验证

从仓库根目录创建并激活 Python 3.12 虚拟环境：

~~~bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e "./btc_kline_regime[dev,annotation,postgres,visual,parquet]"
python -m pip install -e "./environment_feature_engine[dev,parquet]"
python -m pip install -r btc_kline_regime/daily_lark_annotation/requirements.txt
python -m pip install -e ./btc_kline_regime/ml_wilson
python -m pip install -r btc_kline_regime/ml_v7_classifier/requirements-gpu.txt
~~~

各套件独立运行，避免同名的测试模块互相覆盖：

~~~bash
cd btc_kline_regime
python -m pytest
cd daily_lark_annotation
python -m pytest
cd ../ml_wilson
python -m pytest
cd ../../environment_feature_engine
python -m pytest
cd ../data_server
python -m pytest
~~~

Kronos 使用独立环境，见[运行说明](btc_kline_regime/TKronos/regime_classifier/README.md)。
历史发布复核和真实 PostgreSQL 集成用例需要自行提供数据或测试数据库，不会自动访问生产环境。

## 数据与部署边界

- 线上算法只使用已经闭合的 UTC 日K及历史。离线历史标注和延迟确认实验不属于实时输出。
- 数据服务器**只同步原标准表** `public.quant_btc_kline_regime_stable`，不复制 B组、A组24小时/30天或 Lark 工作流表。目标表的 `regime_state` 可能来自算法回退，不能据此判断源库是否已人工标注。
- 使用示例配置在本地或部署主机配置连接。仓库不包含真实凭据、生产连接配置、人工标签数据、训练权重或运行结果。
- 标注网页应部署在受控网络或认证代理之后。不要将标注写入接口直接暴露到公网。
