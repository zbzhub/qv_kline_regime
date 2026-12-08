# ruff: noqa: E501
from __future__ import annotations

import argparse
import csv
import html
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

STATE_NAMES = {
    "UNILATERAL_UP": "单边上涨",
    "CHOPPY_UP": "震荡上涨",
    "NARROW_RANGE": "窄幅震荡",
    "WIDE_RANGE": "宽幅震荡",
    "CHOPPY_DOWN": "震荡下跌",
    "UNILATERAL_DOWN": "单边下跌",
}

STATE_COLORS = {
    "UNILATERAL_UP": "#16835d",
    "CHOPPY_UP": "#58a982",
    "NARROW_RANGE": "#3e78b2",
    "WIDE_RANGE": "#d19a2a",
    "CHOPPY_DOWN": "#dc765e",
    "UNILATERAL_DOWN": "#b93645",
}

MODEL_NOTES = {
    "LogisticRegression": (
        "透明基线",
        "把每个特征乘一个权重后相加，再比较六类得分。",
        "先判断问题是否存在近似线性的可学习关系，也便于发现复杂模型是否真的有增益。",
    ),
    "RandomForest": (
        "稳健树模型",
        "训练许多不同的决策树，再用多数树的概率平均作为答案。",
        "能学习阈值和特征组合，对缩放不敏感，是金融表格数据的可靠基准。",
    ),
    "ExtraTrees": (
        "高随机树模型",
        "比随机森林更随机地选择切分点，以降低单棵树记住噪声的风险。",
        "用于检查更强随机化能否改善跨时间泛化。",
    ),
    "HistGradientBoosting": (
        "CPU提升树",
        "每一轮新树都重点修正上一轮分错的样本。",
        "训练快、非线性能力强，可作为不依赖GPU的提升树基准。",
    ),
    "XGBoost GPU": (
        "主流提升树",
        "逐轮增加树来纠正残差，并用正则化限制模型过度复杂。",
        "业内常用于结构化数据，GPU可快速比较参数和特征组合。",
    ),
    "CatBoost GPU": (
        "本次最优模型",
        "同样逐轮纠错，但树结构和正则化方式不同，对复杂非线性关系较稳健。",
        "验证集六类Macro F1最高且切换频率通过稳定性约束，因此选为最终模型。",
    ),
}


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    default_run = (
        project_root
        / "ml_v7_classifier"
        / "artifacts"
        / "v3_4_hierarchical_2016_20260809"
    )
    parser = argparse.ArgumentParser(description="Build the dedicated V3.4 beginner ML report")
    parser.add_argument("--run-dir", type=Path, default=default_run)
    parser.add_argument(
        "--segmentation-metadata",
        type=Path,
        default=project_root / "outputs" / "v3_2016_hierarchical_metadata.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_run / "V3_4_ML_BEGINNER_GUIDE.html",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def pct(value: Any, digits: int = 1) -> str:
    return f"{number(value) * 100:.{digits}f}%"


def decimal(value: Any, digits: int = 2) -> str:
    return f"{number(value):.{digits}f}"


def h(value: Any) -> str:
    return html.escape(str(value))


def state_name(code: str) -> str:
    return STATE_NAMES.get(code, code)


def feature_explanation(feature: str) -> str:
    exact = {
        "ret_1": "当天收盘涨跌幅",
        "ret_abs_1": "当天涨跌幅绝对值",
        "gap_pct": "开盘相对前收的跳空幅度",
        "body_pct": "K线实体相对价格的大小",
        "true_range_pct": "考虑跳空后的真实振幅",
        "upper_wick_share": "上影线占整根K线比例",
        "lower_wick_share": "下影线占整根K线比例",
        "body_share": "实体占整根K线比例",
        "close_location": "收盘在当日高低区间的位置",
    }
    if feature in exact:
        return exact[feature]
    prefix_notes = {
        "vol_asymmetry_": "上涨波动和下跌波动的不对称程度",
        "upside_vol_": "上涨日的波动强度",
        "downside_vol_": "下跌日的波动强度",
        "range_pct_": "窗口内最高价与最低价的区间宽度",
        "realized_vol_": "窗口内每日收益的实际波动率",
        "return_": "窗口累计收益率",
        "return_z_": "收益相对历史波动的标准化强度",
        "efficiency_ratio_": "净移动占总路径的比例，越高越接近直线趋势",
        "direction_score_": "上涨和下跌方向的一致程度",
        "reversal_rate_": "相邻日涨跌方向反转的频率",
        "trend_quality_": "趋势斜率和拟合稳定性的综合值",
        "slope_return_": "价格回归线的日均方向和速度",
        "trend_r2_": "价格沿直线趋势运行的贴合程度",
        "slope_t_": "趋势斜率相对噪声的显著程度",
        "atr_pct_": "平均真实波幅占价格的比例",
        "drawdown_": "窗口内从高点回落的幅度",
        "rebound_": "窗口内从低点反弹的幅度",
    }
    for prefix, note in prefix_notes.items():
        if feature.startswith(prefix):
            window = feature.removeprefix(prefix)
            return f"{window}日{note}"
    return "由历史价格路径计算的衍生特征"


def family_best_rows(experiments: list[dict[str, str]]) -> list[dict[str, str]]:
    by_family: dict[str, list[dict[str, str]]] = {}
    for row in experiments:
        by_family.setdefault(row["model_family"], []).append(row)
    best = [
        max(rows, key=lambda item: number(item["validation_macro_f1_mean"]))
        for rows in by_family.values()
    ]
    return sorted(best, key=lambda item: number(item["validation_macro_f1_mean"]), reverse=True)


def distribution_html(state_days: dict[str, int]) -> str:
    total = sum(state_days.values())
    pieces = []
    legend = []
    for code in STATE_NAMES:
        days = int(state_days.get(code, 0))
        share = days / total if total else 0
        pieces.append(
            f'<span style="width:{share * 100:.4f}%;background:{STATE_COLORS[code]}" '
            f'title="{state_name(code)}：{days}天，占{share * 100:.1f}%"></span>'
        )
        legend.append(
            f'<li><i style="background:{STATE_COLORS[code]}"></i>'
            f'<strong>{state_name(code)}</strong><span>{days}天 · {share * 100:.1f}%</span></li>'
        )
    return (
        f'<div class="distribution">{"".join(pieces)}</div>'
        f'<ul class="legend">{"".join(legend)}</ul>'
    )


def model_table_html(experiments: list[dict[str, str]]) -> str:
    rows = []
    for result in family_best_rows(experiments):
        family = result["model_family"]
        role, mechanism, reason = MODEL_NOTES.get(family, ("候选模型", "结构化数据分类模型。", "用于对比。"))
        winner = " winner" if family == "CatBoost GPU" else ""
        rows.append(
            f"""<tr class="{winner.strip()}">
              <td><strong>{h(family)}</strong><small>{h(role)}</small></td>
              <td>{h(mechanism)}</td>
              <td>{h(reason)}</td>
              <td><strong>{pct(result['validation_macro_f1_mean'])}</strong><small>验证集六类平均</small></td>
              <td>{decimal(result['validation_run_ratio_mean'])} 倍<small>预测区块数 / 真实区块数</small></td>
            </tr>"""
        )
    return "".join(rows)


def per_class_html(rows: list[dict[str, str]]) -> str:
    body = []
    for row in rows:
        code = row["class"]
        f1 = number(row["f1"])
        status = "可识别" if f1 >= 0.4 else "较弱" if f1 >= 0.15 else "未学会"
        body.append(
            f"""<tr>
              <td><span class="state-dot" style="background:{STATE_COLORS.get(code, '#667085')}"></span>
                  <strong>{state_name(code)}</strong><small>{h(code)}</small></td>
              <td>{int(number(row['support']))}</td>
              <td>{pct(row['precision'])}</td>
              <td>{pct(row['recall'])}</td>
              <td><strong>{pct(row['f1'])}</strong></td>
              <td><span class="status {'bad' if status == '未学会' else ''}">{status}</span></td>
            </tr>"""
        )
    return "".join(body)


def feature_bars_html(rows: list[dict[str, str]], limit: int = 15) -> str:
    selected = rows[:limit]
    maximum = max((number(row["importance"]) for row in selected), default=1.0)
    body = []
    for row in selected:
        feature = row["feature"]
        importance = number(row["importance"])
        width = importance / maximum * 100 if maximum else 0
        body.append(
            f"""<div class="feature-row">
              <div><strong>{h(feature)}</strong><small>{h(feature_explanation(feature))}</small></div>
              <div class="bar"><i style="width:{width:.2f}%"></i></div>
              <span>{importance:.4f}</span>
            </div>"""
        )
    return "".join(body)


def quarter_rows_html(rows: list[dict[str, str]]) -> str:
    return "".join(
        f"""<tr>
          <td>{h(row['quarter'])}</td><td>{int(number(row['samples']))}</td>
          <td>{pct(row['accuracy'])}</td><td>{pct(row['macro_f1'])}</td>
          <td>{pct(row['weighted_f1'])}</td>
        </tr>"""
        for row in rows
    )


def confusion_html(path: Path) -> str:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        data = list(csv.reader(handle))
    headers = data[0][1:]
    head = "".join(f"<th>{state_name(code)}</th>" for code in headers)
    rows = []
    for row in data[1:]:
        label = row[0]
        cells = []
        for column, value in zip(headers, row[1:]):  # noqa: B905
            correct = label == column
            cells.append(f'<td class="{"diag" if correct else ""}">{int(number(value))}</td>')
        rows.append(f"<tr><th>{state_name(label)}</th>{''.join(cells)}</tr>")
    return f"<thead><tr><th>真实 / 预测</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody>"


def build_report(run_dir: Path, metadata_path: Path, output_path: Path) -> Path:
    metadata = read_json(run_dir / "run_metadata.json")
    summary = metadata["summary"]
    run_meta = metadata["run_meta"]
    segmentation = read_json(metadata_path)
    experiments = read_rows(run_dir / "experiment_results.csv")
    per_class = read_rows(run_dir / "per_class_metrics.csv")
    quarterly = read_rows(run_dir / "quarterly_metrics.csv")
    importance = read_rows(run_dir / "model_feature_importance.csv")
    test_predictions = read_rows(run_dir / "test_predictions.csv")

    true_counts = Counter(row["true_state"] for row in test_predictions)
    pred_counts = Counter(row["pred_state"] for row in test_predictions)
    generated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    train_share = summary["train_rows"] / summary["sample_rows"] * 100
    test_share = summary["test_rows"] / summary["sample_rows"] * 100

    prediction_comparison = "".join(
        f"""<tr><td>{state_name(code)}</td><td>{true_counts.get(code, 0)}</td>
        <td>{pred_counts.get(code, 0)}</td><td>{pred_counts.get(code, 0) - true_counts.get(code, 0):+d}</td></tr>"""
        for code in STATE_NAMES
    )

    body = f"""
    <header class="hero">
      <div class="hero-inner">
        <div class="identity">
          <span class="version">标签版本 V3.4.0</span>
          <span class="scope">机器学习实验报告</span>
        </div>
        <h1>BTC K线形态模型，小白也能看懂的完整说明</h1>
        <p>本报告只解释模型如何学习<strong>V3.4分层全历史算法标签</strong>。它不是V7人工目视标签报告，所有样本、指标和结论均不得套用到V7。</p>
      </div>
    </header>
    <nav>
      <a href="#version">版本口径</a><a href="#task">任务流程</a><a href="#features">特征</a>
      <a href="#models">模型</a><a href="#results">结果</a><a href="#why">准确率</a><a href="#next">改进</a>
    </nav>
    <main>
      <section id="version">
        <span class="section-kicker">先把口径说清楚</span>
        <h2>1. 这是V3.4报告，不是V7报告</h2>
        <div class="scope-banner">
          <strong>本报告的数据链路</strong>
          <span>复合历史日K → V3.4全历史分段 → V3.4每日标签 → 因果特征 → 六分类模型</span>
        </div>
        <div class="table-wrap">
          <table class="version-table">
            <thead><tr><th>比较项</th><th class="active-version">V3.4，本报告</th><th>V7，另一个标签版本</th></tr></thead>
            <tbody>
              <tr><th>标签怎么产生</th><td><strong>算法后视分段</strong>：把完整历史切成趋势/震荡大段，再细分为六种形态。</td><td><strong>人工目视整理</strong>：以人看图的整体判断为主，经过规则优化和人工复核。</td></tr>
              <tr><th>标签起点</th><td>2016-01-01，共 {segmentation['daily_rows']} 个交易日。</td><td>2021年起，属于另一套样本范围。</td></tr>
              <tr><th>用途</th><td>研究全历史算法标签是否能被“只看过去”的模型学习。</td><td>研究人类视觉判断是否能被模型模仿。</td></tr>
              <tr><th>本次是否参与训练</th><td><strong class="yes">是</strong>，训练目标就是V3.4每日标签。</td><td><strong class="no">否</strong>，没有混入V7样本或指标。</td></tr>
            </tbody>
          </table>
        </div>
        <div class="warning"><strong>不能直接横向比较。</strong>V3.4与V7的标签来源、日期范围、区块边界和类别分布不同。除非固定同一时间段、同一输入特征和同一测试方法，否则两个版本的准确率高低没有可比性。</div>
      </section>

      <section id="task">
        <span class="section-kicker">模型在学什么</span>
        <h2>2. 把“看图”翻译成模型能读懂的数字</h2>
        <p class="lead">模型不会直接理解K线图。我们把截至当天能够看到的价格路径转换成257个数字，再让模型猜当天属于哪一种V3.4形态。</p>
        <div class="flow">
          <div><b>历史日K</b><span>只用当天及以前</span></div><i>1</i>
          <div><b>257个价格特征</b><span>趋势、波动、路径</span></div><i>2</i>
          <div><b>V3.4历史答案</b><span>算法后视六分类</span></div><i>3</i>
          <div><b>20组模型实验</b><span>六个模型族</span></div><i>4</i>
          <div><b>每日六类概率</b><span>再做稳定化解码</span></div>
        </div>
        <div class="metrics six">
          <div><span>标签版本</span><strong>V3.4.0</strong><small>全历史分层算法</small></div>
          <div><span>标签日期</span><strong>2016-2026</strong><small>{summary['sample_rows']}天</small></div>
          <div><span>标签区块</span><strong>{segmentation['segments']}段</strong><small>中位{decimal(segmentation['median_segment_days'], 0)}天</small></div>
          <div><span>输入特征</span><strong>{summary['selected_feature_count']}个</strong><small>仅历史价格</small></div>
          <div><span>候选实验</span><strong>{len(experiments)}组</strong><small>{len(set(row['model_family'] for row in experiments))}个模型族</small></div>
          <div><span>最终模型</span><strong>CatBoost</strong><small>RTX 4090训练</small></div>
        </div>
        <h3>训练集和测试集如何分开</h3>
        <div class="split">
          <div class="train" style="width:{train_share:.3f}%"><strong>训练与时间验证</strong><span>{summary['train_start']} 至 {summary['train_end']} · {summary['train_rows']}天</span></div>
          <div class="test" style="width:{test_share:.3f}%"><strong>最终测试</strong><span>{summary['test_start']} 至 {summary['test_end']} · {summary['test_rows']}天</span></div>
        </div>
        <p class="note">按时间先后切分，不随机打乱。训练内部再做4折扩展窗口验证，并在训练段和验证段之间留5天间隔，减少相邻日期互相泄漏。</p>
      </section>

      <section id="labels">
        <span class="section-kicker">V3.4标签画像</span>
        <h2>3. 六种形态并不均匀</h2>
        <p class="lead">V3.4先用完整历史确定趋势/震荡大区块，再细分子形态。因此一天的标签包含未来走势信息，这是“历史解释标签”，不是当天实时结论。</p>
        {distribution_html(segmentation['state_days'])}
        <div class="plain-grid">
          <article><strong>大方向</strong><p>先判断这一整段主要是上涨、下跌还是横向运行。</p></article>
          <article><strong>形态细分</strong><p>上涨/下跌区分单边与震荡；横向区分窄幅与宽幅。</p></article>
          <article><strong>边界修正</strong><p>在价格峰谷附近微调切换日，并吸收过短、没有足够强度的小段。</p></article>
        </div>
      </section>

      <section id="features">
        <span class="section-kicker">257个特征是什么</span>
        <h2>4. 不是257种神秘指标，而是同一组问题看不同时间尺度</h2>
        <p class="lead">3、5、7、10、14、20、30、45、60、90、120日窗口会重复计算同类测量值。模型因此能同时感知最近几天的变化和几个月的大背景。</p>
        <div class="feature-groups">
          <article><span class="tag green">单日K线</span><h3>今天发生了什么</h3><p>涨跌幅、实体、上下影线、真实振幅、收盘位置和跳空。</p><small>例：长下影只说明当天有承接，不等于一段行情已经反转。</small></article>
          <article><span class="tag blue">趋势动量</span><h3>价格往哪里走</h3><p>累计收益、回归斜率、均线距离、趋势显著度和方向一致性。</p><small>回答“方向是否明显”和“速度是否足够快”。</small></article>
          <article><span class="tag gold">波动区间</span><h3>走得有多宽</h3><p>实际波动率、ATR、区间宽度、上下行波动和高低价估计波动。</p><small>帮助区分窄幅震荡、宽幅震荡与快速趋势。</small></article>
          <article><span class="tag red">路径质量</span><h3>过程直不直</h3><p>效率比、反转率、回撤、反弹、R²和涨跌日比例。</p><small>同样涨20%，一路上涨与反复拉扯应属于不同形态。</small></article>
          <article><span class="tag dark">跨尺度关系</span><h3>短期和长期是否一致</h3><p>短长周期波动比、趋势差、效率差和区间比。</p><small>识别短期急变是否足以改变长期背景。</small></article>
          <article><span class="tag muted-tag">明确排除</span><h3>本次没有成交活跃度</h3><p>没有使用成交量、成交额、笔数等字段，也没有使用任何V3.4区块结束后的后视字段。</p><small>原因是2015-2019 Coinbase与2020年后Binance的活跃度口径不可直接拼接。</small></article>
        </div>
        <h3>最终模型最重视的前15个特征</h3>
        <div class="feature-bars">{feature_bars_html(importance)}</div>
        <div class="callout"><strong>如何解读重要性：</strong>数值越大，表示CatBoost在树分裂中更常从该特征获得有效区分；它不代表因果关系，也不代表单独使用这个指标就能判断形态。</div>
      </section>

      <section id="models">
        <span class="section-kicker">为什么选择这些模型</span>
        <h2>5. 从简单基线到GPU提升树逐级比较</h2>
        <p class="lead">金融日线样本不多，特征又是结构化表格，所以优先比较线性模型和成熟树模型，没有直接上需要海量独立样本的深度神经网络。</p>
        <div class="table-wrap">
          <table>
            <thead><tr><th>模型</th><th>通俗原理</th><th>选择理由</th><th>最佳验证Macro F1</th><th>切换稳定性</th></tr></thead>
            <tbody>{model_table_html(experiments)}</tbody>
          </table>
        </div>
        <div class="winner-box">
          <div><span>最终胜出</span><strong>{h(summary['best_display_name'])}</strong></div>
          <p>它在满足“预测区块数不能少于真实的0.5倍、不能多于2倍”的候选中，验证集六类Macro F1最高。随后对每日概率做Markov状态约束和3日确认，减少无意义的一日切换。</p>
        </div>
      </section>

      <section id="results">
        <span class="section-kicker">模型实际表现</span>
        <h2>6. 比简单基线好，但还不能替代最终标签</h2>
        <div class="metrics five">
          <div><span>测试准确率</span><strong>{pct(summary['test_accuracy'])}</strong><small>775天逐日完全一致</small></div>
          <div><span>简单基线</span><strong>{pct(summary['baseline_accuracy'])}</strong><small>只猜训练期最多类别</small></div>
          <div><span>六类Macro F1</span><strong>{pct(summary['test_macro_f1'])}</strong><small>每个类别权重相同</small></div>
          <div><span>真实区块</span><strong>{summary['true_runs']}段</strong><small>V3.4测试标签</small></div>
          <div><span>预测区块</span><strong>{summary['predicted_runs']}段</strong><small>仍是实际的{summary['predicted_runs'] / summary['true_runs']:.1f}倍</small></div>
        </div>
        <div class="verdict"><strong>结论：</strong>模型确实学到了一部分V3.4规律，准确率比简单基线高{(summary['test_accuracy'] - summary['baseline_accuracy']) * 100:.1f}个百分点；但六类平均F1只有{pct(summary['test_macro_f1'])}，且区间类召回率为0，当前只能作为研究基线或人工复核候选。</div>
        <h3>六个类别分别学得怎样</h3>
        <div class="table-wrap">
          <table><thead><tr><th>V3.4真实类别</th><th>测试天数</th><th>查准率</th><th>召回率</th><th>F1</th><th>判断</th></tr></thead><tbody>{per_class_html(per_class)}</tbody></table>
        </div>
        <p class="note"><strong>查准率</strong>回答“模型说是这一类时，有多少次说对”；<strong>召回率</strong>回答“真实属于这一类的日子，模型找回了多少”；F1同时考虑两者。</p>
        <div class="two-columns">
          <div>
            <h3>真实与预测数量</h3>
            <div class="table-wrap"><table><thead><tr><th>形态</th><th>真实天数</th><th>预测天数</th><th>偏差</th></tr></thead><tbody>{prediction_comparison}</tbody></table></div>
          </div>
          <div>
            <h3>季度稳定性</h3>
            <div class="table-wrap compact"><table><thead><tr><th>季度</th><th>天数</th><th>准确率</th><th>Macro F1</th><th>加权F1</th></tr></thead><tbody>{quarter_rows_html(quarterly)}</tbody></table></div>
          </div>
        </div>
        <details><summary>查看六分类混淆矩阵</summary><p class="note">每一行是真实V3.4标签，每一列是模型预测。对角线表示判断正确。</p><div class="table-wrap"><table class="matrix">{confusion_html(run_dir / 'confusion_matrix.csv')}</table></div></details>
      </section>

      <section id="why">
        <span class="section-kicker">为什么准确率不高</span>
        <h2>7. 最大困难不是“模型不够高级”，而是视角和样本结构</h2>
        <ol class="reasons">
          <li><strong>V3.4看完整区间，模型只能看当时。</strong><p>V3.4会用后来的峰谷和整段持续性修正边界。模型在区块刚开始时不知道未来会不会延续，因此天生存在信息差。</p></li>
          <li><strong>3872天并不等于3872个独立案例。</strong><p>相邻日期高度相似，V3.4实际上只有{segmentation['segments']}个连续区块。模型真正见过的独立市场故事远少于日数。</p></li>
          <li><strong>类别不均衡，区间形态尤其少。</strong><p>单边上涨有{segmentation['state_days']['UNILATERAL_UP']}天，窄幅震荡只有{segmentation['state_days']['NARROW_RANGE']}天。树模型更容易优先照顾样本多的类别。</p></li>
          <li><strong>边界不是唯一正确答案。</strong><p>人看图时把切换日放在峰值前后两三天都可能合理，但逐日准确率会把每一天都当成绝对对错。</p></li>
          <li><strong>区间类在测试期没有学会。</strong><p>模型把窄幅和宽幅震荡大量判成震荡上涨或震荡下跌，说明“方向”和“宽度”一次六分类对当前样本过难。</p></li>
          <li><strong>不同时期的市场规律变化。</strong><p>季度结果波动明显，部分季度Macro F1为0。一个固定模型难以同时覆盖趋势牛市、快速下跌和低波动整理。</p></li>
        </ol>
      </section>

      <section id="next">
        <span class="section-kicker">下一步怎么改</span>
        <h2>8. 先改标签与任务，再增加模型复杂度</h2>
        <div class="roadmap">
          <article><span>P0 · 版本治理</span><h3>V3和V7永远分开训练</h3><ul><li>模型、预测表、报告都写入明确的label_version。</li><li>V3.4和V7分别保留训练集、测试集与指标。</li><li>只有在统一日期与统一特征后，才制作公平对比报告。</li></ul><strong>避免再次混淆</strong></article>
          <article><span>P0 · 评估口径</span><h3>增加区块级与边界容忍指标</h3><ul><li>允许边界前后2至3天误差。</li><li>评估整段方向、形态和持续时间。</li><li>按完整区块切分训练与测试，避免一段行情跨两侧。</li></ul><strong>更接近人看图</strong></article>
          <article><span>P1 · 分层建模</span><h3>先判方向，再判子形态</h3><ul><li>第一层：上涨、震荡、下跌。</li><li>第二层：单边/震荡，窄幅/宽幅。</li><li>分别处理类别不均衡和阈值。</li></ul><strong>降低一次六分类难度</strong></article>
          <article><span>P1 · 序列解码</span><h3>直接约束区块持续时间</h3><ul><li>使用HSMM或持续时间先验。</li><li>对新状态设置信心和最短持续期。</li><li>输出边界不确定区，而不是强行给唯一日期。</li></ul><strong>减少55段对16段的过切换</strong></article>
          <article><span>P1 · 标签复核</span><h3>用V7人工经验审查V3边界</h3><ul><li>抽样盲评，不先展示算法答案。</li><li>保留V3.4原始标签和人工共识标签两个版本。</li><li>记录分歧，不直接覆盖历史。</li></ul><strong>建立可量化的人类基准</strong></article>
          <article><span>P2 · 扩充样本</span><h3>增加独立市场故事</h3><ul><li>加入ETH等高流动性资产做迁移验证。</li><li>按数据源分别处理成交活跃度特征。</li><li>输出概率与拒判状态，低置信度交给人工。</li></ul><strong>提高泛化能力</strong></article>
        </div>
        <div class="use-grid">
          <div><h3>现在适合</h3><ul><li>作为V3.4标签可学习性的基线。</li><li>批量给出候选类别和六类概率。</li><li>筛选模型最不确定、最值得人工复核的区间。</li><li>验证新特征或新标签是否带来真实提升。</li></ul></div>
          <div><h3>现在不适合</h3><ul><li>直接替代V3.4历史分段结果。</li><li>把本报告指标当成V7模型指标。</li><li>只凭硬标签自动切换实盘策略。</li><li>反复观察测试集后继续调参。</li></ul></div>
        </div>
      </section>

      <section>
        <span class="section-kicker">可复现事实</span>
        <h2>附录：本报告对应的唯一实验</h2>
        <div class="facts">
          <span>标签版本<strong>{h(segmentation['calculation_version'])}</strong></span>
          <span>标签摘要<strong>{h(segmentation['config_digest'][:16])}...</strong></span>
          <span>数据截止<strong>{h(segmentation['cutoff_date'])}</strong></span>
          <span>特征策略<strong>{h(summary['feature_policy'])}</strong></span>
          <span>最优实验<strong>{h(run_meta['winner']['experiment_id'])}</strong></span>
          <span>GPU<strong>{h(run_meta['gpu'])}</strong></span>
          <span>模型文件<strong>v3_4_regime_classifier.joblib</strong></span>
          <span>逐日预测<strong>test_predictions.csv</strong></span>
          <span>生成时间<strong>{h(generated_at)}</strong></span>
        </div>
        <p class="footer-note"><strong>版本声明：</strong>本文件中的“真实标签”均指V3.4算法标签，不代表人工真值；文件没有读取V7标签数据。V7需要单独生成、单独评估、单独发布报告。</p>
      </section>
    </main>
    """

    css = """
    :root{--ink:#172033;--muted:#667085;--line:#d9e1e9;--base:#f3f6f8;--paper:#fff;--navy:#20364f;--blue:#3e78b2;--green:#16835d;--gold:#d19a2a;--red:#b93645}
    *{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--base);color:var(--ink);font:15px/1.72 "Microsoft YaHei",Arial,sans-serif}h1,h2,h3,p{letter-spacing:0}h1{max-width:980px;margin:12px 0 10px;font-size:34px;line-height:1.3}h2{margin:3px 0 15px;font-size:23px}h3{margin:21px 0 9px;font-size:17px}p{margin:8px 0}.hero{background:var(--navy);color:#fff}.hero-inner{max-width:1260px;margin:auto;padding:38px 26px}.hero p{max-width:1050px;color:#d6e0ea;font-size:16px}.identity{display:flex;gap:8px;flex-wrap:wrap}.identity span{padding:5px 9px;border-radius:3px;font-size:12px;font-weight:700}.version{background:#fff;color:var(--navy)}.scope{background:#d6e8f8;color:#204a73}nav{position:sticky;z-index:10;top:0;display:flex;justify-content:center;gap:3px;padding:7px;background:#fff;border-bottom:1px solid var(--line);overflow:auto}nav a{padding:7px 11px;color:var(--ink);text-decoration:none;white-space:nowrap}nav a:hover{color:#1456d9}main{max-width:1260px;margin:auto;padding:20px 24px 58px}section{margin-bottom:18px;padding:25px 28px;background:var(--paper);border:1px solid var(--line);border-radius:6px}.section-kicker{color:var(--blue);font-size:12px;font-weight:700}.lead{max-width:1040px;color:#3b4758;font-size:16px}.scope-banner{display:flex;align-items:center;gap:16px;margin:13px 0;padding:15px 17px;border-left:5px solid var(--green);background:#eef8f4}.scope-banner strong{white-space:nowrap}.scope-banner span{color:#354052}.warning,.callout,.verdict,.footer-note,.note{margin-top:14px;padding:12px 15px;border-left:4px solid var(--gold);background:#fff8e8}.callout{border-color:var(--blue);background:#eef5fb}.verdict,.footer-note{border-color:var(--green);background:#eef8f4}.note{border-color:#8795a7;background:#f5f7f9;color:#46536a}.yes{color:var(--green)}.no{color:var(--red)}.table-wrap{overflow:auto;border:1px solid var(--line)}table{width:100%;border-collapse:collapse}th,td{padding:9px 10px;border-bottom:1px solid #e8edf2;text-align:left;vertical-align:top}thead th{background:#f2f5f8;font-size:12px;white-space:nowrap}tbody th{background:#fafbfc;white-space:nowrap}td{font-size:13px}td small{display:block;color:var(--muted);font-size:10px}.version-table td{min-width:260px}.version-table .active-version{background:#e6f3ed;color:#106b4c}.flow{display:flex;align-items:stretch;gap:7px;margin:18px 0}.flow div{flex:1;padding:13px 9px;text-align:center;background:#f4f7fa;border:1px solid var(--line)}.flow b,.flow span{display:block}.flow span{color:var(--muted);font-size:11px}.flow i{display:flex;flex:0 0 24px;height:24px;align-self:center;align-items:center;justify-content:center;border-radius:50%;background:var(--navy);color:#fff;font-style:normal;font-size:11px}.metrics{display:grid;gap:8px}.metrics.six{grid-template-columns:repeat(6,1fr)}.metrics.five{grid-template-columns:repeat(5,1fr)}.metrics>div{min-width:0;padding:12px;background:#f4f7fa;border-top:3px solid var(--blue)}.metrics span,.metrics small{display:block;color:var(--muted);font-size:11px}.metrics strong{display:block;overflow-wrap:anywhere;font-size:19px}.split{display:flex;min-height:75px;border:1px solid var(--line);color:#fff}.split div{display:flex;flex-direction:column;justify-content:center;padding:13px}.split span{font-size:11px}.train{background:var(--blue)}.test{background:var(--gold)}.distribution{display:flex;height:36px;margin-top:16px;overflow:hidden;border-radius:4px}.distribution span{display:block;min-width:2px}.legend{display:grid;grid-template-columns:repeat(6,1fr);gap:7px;margin:9px 0 17px;padding:0;list-style:none}.legend li{padding:8px;background:#f5f7f9}.legend i{display:inline-block;width:9px;height:9px;margin-right:6px}.legend strong,.legend span{display:block}.legend span{color:var(--muted);font-size:11px}.plain-grid,.feature-groups,.roadmap,.use-grid,.two-columns{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.plain-grid article,.feature-groups article,.roadmap article{padding:15px;border:1px solid var(--line);border-radius:5px}.plain-grid p,.feature-groups p,.roadmap p{color:#46536a}.feature-groups{grid-template-columns:repeat(3,1fr)}.feature-groups h3,.roadmap h3{margin:8px 0 5px}.feature-groups small{color:var(--muted)}.tag{display:inline-block;padding:2px 7px;border-radius:3px;color:#fff;font-size:11px}.green{background:var(--green)}.blue{background:var(--blue)}.gold{background:var(--gold)}.red{background:var(--red)}.dark{background:#46536a}.muted-tag{background:#8795a7}.feature-bars{display:grid;gap:7px}.feature-row{display:grid;grid-template-columns:minmax(270px,1.25fr) 2fr 65px;align-items:center;gap:10px}.feature-row strong,.feature-row small{display:block}.feature-row small{color:var(--muted);font-size:10px}.feature-row>span{text-align:right;font-size:11px}.bar{height:13px;background:#eaf0f4}.bar i{display:block;height:100%;background:var(--blue)}tr.winner td{background:#eef8f4}.winner-box{display:grid;grid-template-columns:310px 1fr;gap:16px;margin-top:15px;padding:15px;border-left:5px solid var(--green);background:#eef8f4}.winner-box span,.winner-box strong{display:block}.winner-box span{color:var(--green);font-size:11px;font-weight:700}.winner-box p{margin:0}.state-dot{display:inline-block;width:9px;height:9px;margin-right:7px}.status{display:inline-block;padding:2px 6px;border-radius:3px;background:#e7f4ee;color:#106b4c;font-size:11px}.status.bad{background:#fdebed;color:#9b2837}.two-columns{grid-template-columns:1fr 1fr;margin-top:10px}.compact{max-height:350px}.matrix th,.matrix td{text-align:center;white-space:nowrap}.matrix .diag{background:#e2f3ea;font-weight:700}details{margin-top:13px;padding:11px 13px;border:1px solid var(--line)}summary{cursor:pointer;font-weight:700}.reasons{padding-left:30px}.reasons li{padding:7px 10px}.reasons li::marker{color:var(--blue);font-weight:700}.reasons p{color:#46536a}.roadmap{grid-template-columns:repeat(3,1fr)}.roadmap article>span{color:var(--blue);font-size:11px;font-weight:700}.roadmap article>strong{color:var(--green)}.roadmap ul,.use-grid ul{padding-left:19px}.use-grid{grid-template-columns:1fr 1fr;margin-top:14px}.use-grid>div{padding:15px;background:#f5f7f9}.use-grid>div:first-child{border-top:3px solid var(--green)}.use-grid>div:last-child{border-top:3px solid var(--red)}.facts{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.facts span{padding:10px;background:#f5f7f9;color:var(--muted);font-size:11px}.facts strong{display:block;overflow-wrap:anywhere;color:var(--ink);font-size:13px}@media(max-width:1000px){.metrics.six{grid-template-columns:repeat(3,1fr)}.metrics.five{grid-template-columns:repeat(3,1fr)}.legend{grid-template-columns:repeat(3,1fr)}.feature-groups,.roadmap{grid-template-columns:repeat(2,1fr)}}@media(max-width:760px){.hero-inner,main{padding-left:13px;padding-right:13px}h1{font-size:26px}section{padding:19px 14px}.scope-banner,.winner-box{display:block}.flow{display:grid;grid-template-columns:1fr}.flow i{display:none}.split{display:block}.split div{width:100%!important}.plain-grid,.feature-groups,.roadmap,.two-columns,.use-grid{grid-template-columns:1fr}.feature-row{grid-template-columns:1fr 55px}.feature-row .bar{grid-column:1/-1;grid-row:2}.facts{grid-template-columns:1fr 1fr}}@media(max-width:480px){.metrics.six,.metrics.five,.legend,.facts{grid-template-columns:1fr 1fr}}
    """

    document = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>BTC K线形态 V3.4 机器学习小白版报告</title>'
        f"<style>{css}</style></head><body>{body}</body></html>"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path


def main() -> None:
    args = parse_args()
    result = build_report(
        args.run_dir.resolve(),
        args.segmentation_metadata.resolve(),
        args.output.resolve(),
    )
    print(result)


if __name__ == "__main__":
    main()
