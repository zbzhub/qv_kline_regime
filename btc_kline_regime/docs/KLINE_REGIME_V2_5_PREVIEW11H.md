# BTC K线形态 V2.5 晚19点守门版

> 历史方案，仅用于复现旧数据。2026-10-17起生产切换为09:00运行的闭合日K版，
> 已关闭次日小时预览。当前规范见[KLINE_REGIME_V2_5_CLOSED_DAILY.md](KLINE_REGIME_V2_5_CLOSED_DAILY.md)。

## 1. 版本定位

V2.5用于北京时间每天19:00判断上一根完整BTC UTC日K的形态。它保留V2.4的日K主分类公式，只使用下一UTC日已经走完的前11小时检查“状态切换是否可信”。

该版本是决策时点模型，不是日K收盘时点模型：

| 项目 | 时间口径 |
| --- | --- |
| 标签日期 | UTC日K `T` |
| `T`完整收盘 | `T+1` 北京时间08:00 |
| 执行时间 | `T+1` 北京时间19:00 |
| 允许使用的预览 | `T+1` UTC 00:00至10:59，共11根已收盘小时K |
| 禁止使用 | `T+1` UTC 11:00及之后的数据 |

## 2. 输入

1. `T`及以前的BTCUSDT币安现货日K：`open/high/low/close/volume`。
2. `T+1`前11根币安现货小时K，小时开盘时间必须依次为UTC `00:00`至`10:00`。
3. V2.4完整历史状态。状态机必须从最早可计算日顺序回放，不能只根据单日原始分类推断稳定状态。

小时K缺失、重复、未收盘或时间未对齐时，当日拒绝计算，不使用不完整预览降级生成结果。

## 3. 主方向保持不变

V2.5沿用V2.4方向分数：

```text
基础方向分数 = 20% * 短周期趋势 + 40% * 中周期趋势 + 40% * 长周期趋势
上涨门槛 = +40
下跌门槛 = -20
共同门槛 = 趋势证据 >= 40，位移 >= 0.4 ATR，方向一致率 >= 60%
跨方向默认确认期 = 2天
```

11小时预览不混入基础方向分数，也不放宽上述趋势门槛。这样可以避免一段盘中涨跌持续改变30日和60日趋势判断。

## 4. 11小时预览分数

先使用`T`日ATR对价格位移做标准化：

```text
收盘位移 = (预览收盘 - T日收盘) / ATR(T)
实体位移 = (预览收盘 - 预览开盘) / ATR(T)
上行位移 = (预览最高 - T日收盘) / ATR(T)
下行位移 = (T日收盘 - 预览最低) / ATR(T)
上下位移差 = 上行位移 - 下行位移
```

收盘突破`T`日最高价记`+100`，收盘跌破`T`日最低价记`-100`，否则记`0`。预览方向分数为：

```text
50% * tanh(收盘位移 / 1.5) * 100
+ 15% * tanh(实体位移 / 1.5) * 100
+ 20% * tanh(上下位移差 / 1.5) * 100
+ 15% * 突破分数
```

结果限制在`[-100, 100]`。`1.5 ATR`缩放用于抑制11小时盘中噪声，避免很小的波动过快得到满分。

## 5. 状态切换守门

### 5.1 默认确认

跨上涨、震荡、下跌三个方向切换时，仍要求目标方向连续出现2天。六状态内部细分继续沿用V2.4状态机。

### 5.2 强同向快速确认

同时满足以下条件时，将`T`日完整K线和`T+1`前11小时视为两段连续证据，当晚可以完成方向切换：

1. 预览方向与待切换目标方向一致；
2. 预览方向绝对分数不低于`70`；
3. 预览收盘相对`T`日收盘位移不低于`0.6 ATR`。

记录的切换规则为`PREVIEW_DUAL_CONFIRMATION`。

### 5.3 反向否决

同时满足以下条件时，取消当日待切换计数并保持原状态：

1. 预览方向与待切换目标相反；
2. 预览方向绝对分数不低于`30`；
3. 预览位移不低于`0.6 ATR`。

从趋势准备切到震荡时，如果预览仍明显沿原趋势运行，也执行否决。记录规则为`PREVIEW_TRANSITION_VETO`。

## 6. 选参与验证

参数只使用2021-01-01至2024-12-31的V8人工后视标签选择；2025-01-01至2026-08-07只用于最终验证。评价主指标为三方向严格准确率、2天/3天边界容忍准确率、Macro F1和切换次数。

| 指标 | V2.4收盘版 | V2.5晚19点版 |
| --- | ---: | ---: |
| 全样本严格方向准确率 | 57.63% | 57.87% |
| 全样本3天容忍准确率 | 61.89% | 62.09% |
| 全样本Macro F1 | 56.19% | 56.43% |
| 全样本方向切换数 | 133 | 127 |
| 2025+严格方向准确率 | 48.63% | 48.97% |
| 2025+ 3天容忍准确率 | 54.11% | 54.28% |
| 2025+方向切换数 | 32 | 28 |

V2.5自2026-08-14起作为晚19点生产算法运行。自2026-08-18起，同一次计算在
一个事务内写入`quant_btc_kline_regime(model_algorithm=v2)`的完整结果和证据，
并同步写入`quant_btc_kline_regime_stable.regime_algorithm_1`。它不覆盖人工标准
标签`regime_state`、机器学习字段或其他算法字段。

## 7. 代码与复现

| 内容 | 路径 |
| --- | --- |
| 生产配置 | `configs/v2.5.preview11h.toml` |
| 小时K聚合和预览引擎 | `src/btc_kline_regime/calculation/preview.py` |
| 状态切换守门 | `src/btc_kline_regime/calculation/state_machine.py` |
| 选参与评估 | `src/btc_kline_regime/experiments/v2_preview_guard_study.py` |
| 19点同步任务 | `src/btc_kline_regime/preview_sync/runner.py` |

复现评估：

```powershell
python scripts/run_v2_preview_guard_study.py `
  --bars outputs/BTCUSDT_1d_binance_spot_latest.csv `
  --hourly outputs/BTCUSDT_1h_binance_spot_latest.csv `
  --reference outputs/BTCUSDT_V8_BUZHAN_2021_20260807.csv `
  --base-config configs/v2.4.direction.toml `
  --output-dir outputs/v2_preview11h_guard_study
```

单次日常同步：

```powershell
python scripts/run_v2_preview_sync.py `
  --config configs/v2.5.preview11h.toml `
  --database-config configs/database.toml `
  --schedule-config configs/preview_sync.production.toml `
  --lark-config configs/preview_sync.production.toml `
  --runtime-dir runtime/preview-sync `
  --algorithm-column regime_algorithm_1 `
  --once
```

常驻运行时去掉`--once`。稳定表字段已有相同结果时按幂等任务处理；若已有不同结果，
任务报错并停止，不自动覆盖。明细表和稳定表在同一事务提交。数据库提交后，
服务向配置的Lark群发送一张只读算法结果卡片，通知状态持久化在
`runtime/outputs/preview_notification_state.json`，重试不会重复发卡。

## 8. 生产运行

Docker服务名为`btc-kline-regime-v25-sync`，部署文件为
`deploy/v2_preview_sync/docker-compose.yml`。容器时区为`Asia/Shanghai`，每天
19:00计算上一UTC日K，并使用下一UTC日前11根已收盘小时K进行切换守门。

上线核验至少包含：

1. `preview_sync_status.json`的`status`为`ok`，目标日期为上一UTC日；
2. 稳定表目标日`regime_algorithm_1`与状态文件一致；
3. Lark通知状态为`sent`或`already_sent`；
4. 容器健康检查为`healthy`，日志显示下一次任务时间为次日19:00。
