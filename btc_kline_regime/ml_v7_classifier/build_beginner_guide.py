# ruff: noqa: E501

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import pandas as pd

STATE_TEXT = {
    "UNILATERAL_UP": "单边上涨",
    "CHOPPY_UP": "震荡上涨",
    "NARROW_RANGE": "窄幅震荡",
    "WIDE_RANGE": "宽幅震荡",
    "CHOPPY_DOWN": "震荡下跌",
    "UNILATERAL_DOWN": "单边下跌",
}

MODEL_EXPLANATIONS = {
    "LogisticRegression": (
        "逻辑回归",
        "作为最简单、最透明的基线，确认六种形态能否被一条条线性边界分开。",
        "把每个特征乘一个权重后相加，再把六个得分转换成概率。它像一套固定评分表。",
        "训练快、容易解释；但很难表达“波动率高且趋势强才算单边”这类弯曲规则。",
    ),
    "RandomForest": (
        "随机森林",
        "适合样本不大、特征较多、关系非线性的表格数据，也是本次最有希望的稳健模型。",
        "训练很多棵略有差异的决策树，每棵树独立判断，最后由全部树投票。",
        "能学习特征组合且不太依赖缩放；缺点是逐日输出仍可能跳动，外推能力有限。",
    ),
    "ExtraTrees": (
        "极端随机树",
        "用比随机森林更强的随机性检查模型是否过度依赖某些阈值，也是一种抗过拟合对照。",
        "同样由很多树投票，但切分点更随机，像让更多不同风格的分析师独立看图。",
        "速度快、方差低；随机性太强时也会忽略细腻的形态边界。",
    ),
    "HistGradientBoosting": (
        "直方图梯度提升树",
        "验证“后一棵树专门修正前一棵树的错误”是否优于并行投票。",
        "先训练一棵较弱的树，再连续训练新树去修正当前最难的样本。",
        "擅长复杂非线性；小样本和噪声标签下容易把偶然差异学得太认真。",
    ),
    "XGBoost GPU": (
        "GPU XGBoost",
        "它是业内常见的强表格模型，必须作为高质量基准，并验证RTX 4090训练链路。",
        "属于梯度提升树，通过正则化、抽样和逐轮纠错构建大量树，训练在GPU上完成。",
        "通常精度很强；但参数较多，标签边界不稳定时未必胜过简单随机森林。",
    ),
    "CatBoost GPU": (
        "GPU CatBoost",
        "补充另一套成熟提升树框架，检查排序式训练和更强随机化能否提高泛化。",
        "也是逐轮纠错的树模型，原本尤其擅长类别特征；本次用它比较连续金融特征。",
        "默认稳健、GPU效率高；本任务没有类别字段，优势没有完全发挥。",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a novice-friendly V7 ML guide")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def feature_label(name: str) -> str:
    patterns = [
        (r"garman_klass_vol_(\d+)", "Garman-Klass波动率（{}日）"),
        (r"parkinson_vol_(\d+)", "Parkinson波动率（{}日）"),
        (r"atr_pct_(\d+)", "ATR相对振幅（{}日）"),
        (r"close_position_(\d+)", "收盘价在区间中的位置（{}日）"),
        (r"downside_vol_(\d+)", "下跌波动率（{}日）"),
        (r"upside_vol_(\d+)", "上涨波动率（{}日）"),
        (r"realized_vol_(\d+)", "实现波动率（{}日）"),
        (r"return_z_(\d+)", "风险标准化收益（{}日）"),
        (r"return_(\d+)", "累计收益（{}日）"),
        (r"ma_distance_(\d+)", "价格偏离均线（{}日）"),
        (r"range_pct_(\d+)", "最高最低区间宽度（{}日）"),
        (r"rebound_(\d+)", "相对区间低点反弹（{}日）"),
        (r"drawdown_(\d+)", "相对区间高点回撤（{}日）"),
        (r"vol_asymmetry_(\d+)", "上涨/下跌波动不对称（{}日）"),
        (r"momentum_vol_(\d+)", "波动调整后的动量（{}日）"),
        (r"slope_return_(\d+)", "价格趋势斜率（{}日）"),
        (r"efficiency_ratio_(\d+)", "走势效率（{}日）"),
        (r"reversal_rate_(\d+)", "涨跌反转频率（{}日）"),
    ]
    for pattern, label in patterns:
        match = re.fullmatch(pattern, name)
        if match:
            return label.format(match.group(1))
    return name


def feature_color(name: str) -> str:
    if any(token in name for token in ("vol", "atr", "range")):
        return "#3e78b2"
    if any(token in name for token in ("return", "slope", "momentum", "ma_distance")):
        return "#16835d"
    if any(token in name for token in ("position", "drawdown", "rebound", "efficiency")):
        return "#d19a2a"
    return "#7656a8"


def model_table(experiments: pd.DataFrame) -> str:
    best = (
        experiments.sort_values("validation_macro_f1_mean", ascending=False)
        .groupby("model_family", sort=False)
        .head(1)
        .set_index("model_family")
    )
    rows = []
    for family, (label, reason, principle, tradeoff) in MODEL_EXPLANATIONS.items():
        result = best.loc[family]
        rows.append(
            f"""<tr>
              <td><strong>{label}</strong><small>{family}</small></td>
              <td>{reason}</td><td>{principle}</td><td>{tradeoff}</td>
              <td><strong>{pct(float(result["validation_macro_f1_mean"]))}</strong><small>{html.escape(str(result["feature_set"]))}</small></td>
            </tr>"""
        )
    return "".join(rows)


def importance_bars(importance: pd.DataFrame, limit: int = 20) -> str:
    shown = importance.head(limit)
    maximum = float(shown["importance"].max())
    rows = []
    for _, row in shown.iterrows():
        feature = str(row["feature"])
        value = float(row["importance"])
        width = max(2.0, value / maximum * 100)
        rows.append(
            f"""<div class="feature-bar">
              <div class="feature-name"><strong>{feature_label(feature)}</strong><code>{feature}</code></div>
              <div class="bar-track"><i style="width:{width:.2f}%;background:{feature_color(feature)}"></i></div>
              <span>{pct(value)}</span>
            </div>"""
        )
    return "".join(rows)


def class_rows(per_class: pd.DataFrame) -> str:
    rows = []
    for _, row in per_class.iterrows():
        state = str(row["class"])
        support = int(row["support"])
        interpretation = {
            "UNILATERAL_UP": "测试段没有真实样本，不能评价。",
            "CHOPPY_UP": "预测为它时较可信，但漏掉了很多真实震荡上涨。",
            "NARROW_RANGE": "最容易识别，找回了绝大多数样本，也吸收了不少其他类别。",
            "WIDE_RANGE": "区间扩大与趋势启动容易混淆。",
            "CHOPPY_DOWN": "反弹中的下跌与震荡区间重叠明显。",
            "UNILATERAL_DOWN": "召回率很低，大量快速下跌被判成震荡或窄幅状态。",
        }[state]
        rows.append(
            f"""<tr><td><strong>{STATE_TEXT[state]}</strong></td><td>{support}</td>
            <td>{pct(float(row["precision"]))}</td><td>{pct(float(row["recall"]))}</td>
            <td>{pct(float(row["f1"]))}</td><td>{interpretation}</td></tr>"""
        )
    return "".join(rows)


def confusion_table(confusion: pd.DataFrame) -> str:
    head = "".join(f"<th>{STATE_TEXT[column]}</th>" for column in confusion.columns)
    rows = []
    for state, row in confusion.iterrows():
        total = int(row.sum())
        cells = []
        for value in row:
            ratio = 0.0 if total == 0 else float(value) / total
            alpha = 0.05 + ratio * 0.55
            label = "—" if total == 0 else pct(ratio, 1)
            cells.append(f'<td style="background:rgba(62,120,178,{alpha:.3f})">{label}</td>')
        rows.append(f"<tr><th>{STATE_TEXT[str(state)]}</th>{''.join(cells)}</tr>")
    return f"<table class='matrix'><thead><tr><th>真实 / 预测</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def build_guide(run_dir: Path, output_path: Path) -> Path:
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    summary = metadata["summary"]
    run_meta = metadata["run_meta"]
    experiments = pd.read_csv(run_dir / "experiment_results.csv")
    per_class = pd.read_csv(run_dir / "per_class_metrics.csv")
    quarterly = pd.read_csv(run_dir / "quarterly_metrics.csv")
    confusion = pd.read_csv(run_dir / "confusion_matrix.csv", index_col=0)
    importance = pd.read_csv(run_dir / "model_feature_importance.csv")
    improvement = summary["test_accuracy"] - summary["baseline_accuracy"]
    worst_quarter = quarterly.loc[quarterly["samples"].ge(30)].sort_values("accuracy").iloc[0]
    best_quarter = quarterly.loc[quarterly["samples"].ge(30)].sort_values("accuracy").iloc[-1]

    body = f"""
    <header><div class="header-inner"><span class="eyebrow">V7 MACHINE LEARNING GUIDE</span><h1>BTC K线形态模型，小白也能看懂的完整说明</h1><p>这份文档解释我们做了什么、为什么这样做、结果为什么不高，以及下一步怎样把它变成更可靠的工具。</p></div></header>
    <nav><a href="#answer">先看结论</a><a href="#task">任务原理</a><a href="#features">特征</a><a href="#models">模型</a><a href="#metrics">结果</a><a href="#why-low">准确率原因</a><a href="#improve">改进方案</a></nav>
    <main>
      <section id="answer"><h2>1. 先看结论</h2>
        <div class="metrics"><div><span>测试准确率</span><strong>{pct(summary["test_accuracy"])}</strong></div><div><span>只猜最多类别</span><strong>{pct(summary["baseline_accuracy"])}</strong></div><div><span>实际提升</span><strong>+{pct(improvement)}</strong></div><div><span>验证 Macro F1</span><strong>{pct(summary["validation_macro_f1"])}</strong></div><div><span>预测区块 / 真实区块</span><strong>{summary["predicted_runs"]} / {summary["true_runs"]}</strong></div></div>
        <div class="verdict"><strong>一句话判断：</strong>模型已经学到了一些真实规律，明显好于“永远猜最常见形态”，但还远远不能独立代替人工看图，更不能直接用于交易。</div>
        <div class="callout"><strong>35.21%到底算好还是差？</strong><p>对于六分类，完全均匀乱猜大约是16.67%；但本数据类别不均衡，永远猜“震荡上涨”也能达到29.58%。因此35.21%说明模型有增量信息，但增量只有5.62个百分点。它适合做研究和人工标注助手，不满足生产级自动判断。</p></div>
      </section>

      <section id="task"><h2>2. 模型到底在做什么</h2><p class="lead">可以把模型想成一名只会看数字的研究助理。我们不给它“K线图片”，而是把图片中人会观察的内容变成298个数字，让它学习这些数字与V7标签之间的关系。</p>
        <div class="flow"><div><b>原始日K</b><span>开、高、低、收、成交量</span></div><i>→</i><div><b>298个测量值</b><span>趋势、波动、路径、活跃度</span></div><i>→</i><div><b>V7历史答案</b><span>六种人工目视形态</span></div><i>→</i><div><b>训练模型</b><span>学习数字与答案的对应关系</span></div><i>→</i><div><b>六类概率</b><span>选择概率最高的形态</span></div></div>
        <h3>为什么必须按时间切分</h3><div class="timeline"><div class="train" style="width:80%"><strong>前80%训练</strong><span>{summary["train_start"]} 至 {summary["train_end"]} · {summary["train_rows"]}天</span></div><div class="test" style="width:20%"><strong>后20%测试</strong><span>{summary["test_start"]} 至 {summary["test_end"]} · {summary["test_rows"]}天</span></div></div>
        <p>模型只能用过去学习，再去面对后来发生的行情。我们还在训练段内部做了4次“向前走”的验证，并在训练与验证之间留5天空档。特征、缺失值处理和特征筛选全部只在每个训练折内拟合。</p>
        <div class="warning"><strong>明确没有使用：</strong>V7文件里的区块收益、区块起止边界、区块R²、后视分数等字段。那些数字本身来自完整区间，若用于训练就等于提前看答案。</div>
      </section>

      <section id="features"><h2>3. 我们构建了哪些特征</h2><p class="lead">“特征”就是模型能理解的观察指标。它不是越多越好，而是要把人看图时关心的方向、速度、宽度和路径翻译成数字。</p>
        <div class="feature-groups">
          <article><span class="tag green">方向</span><h3>涨还是跌，走了多远</h3><p>3、5、7、10、14、20、30、45、60、90、120日累计收益，趋势斜率，均线距离。</p><code>30日收益 = ln(今天收盘价 / 30日前收盘价)</code></article>
          <article><span class="tag blue">波动</span><h3>路面平不平，振幅有多大</h3><p>实现波动率、上涨/下跌波动率、ATR、Parkinson与Garman-Klass波动率。</p><code>ATR% ≈ 近期每天真实振幅的平均值 / 当前价格</code></article>
          <article><span class="tag gold">路径</span><h3>直线前进，还是来回折返</h3><p>走势效率、反转频率、上涨天数占比、区间位置、回撤和反弹幅度。</p><code>走势效率 = 净移动距离 / 每日移动距离之和</code></article>
          <article><span class="tag red">蜡烛</span><h3>当天这根K线长什么样</h3><p>跳空、实体大小、上下影线比例、收盘价在当日高低点中的位置。</p><code>实体占比 = |收盘 - 开盘| / (最高 - 最低)</code></article>
          <article><span class="tag purple">活跃度</span><h3>市场参与是否突然变化</h3><p>成交量、成交额、成交笔数的历史标准分，收益与成交量相关性、成交压力。</p><code>标准分 = (今天数值 - 近期平均) / 近期波动</code></article>
          <article><span class="tag dark">组合</span><h3>短期与长期是否冲突</h3><p>5日/30日波动比、10日/60日趋势差、短长周期效率差等多尺度关系。</p><code>例：短期突然放量，但长期仍处于低波动区间</code></article>
        </div>
        <h3>三套特征方案</h3><div class="three-columns"><div><strong>160个核心特征</strong><p>以30日以内的价格、波动和路径为主。最终获胜。</p></div><div><strong>257个多尺度价格特征</strong><p>加入45至120日趋势和波动，提供更长背景。</p></div><div><strong>298个全部特征</strong><p>再加入成交量、成交额和成交笔数等活跃度特征。</p></div></div>
        <div class="callout"><strong>为什么160个反而胜过298个？</strong><p>样本只有2045天，而且相邻日期高度相似。额外特征会带来更多噪声和偶然关系。结果说明，V7标签主要与20至30日的价格路径和波动有关，成交活跃度在当前样本中没有提供稳定增益。</p></div>
        <h3>随机森林最重视的20个特征</h3><p class="muted">右侧百分比是相对重要性，不是“准确率贡献”。多个相似波动率指标会分摊重要性，因此不要单独神化第一名。</p><div class="importance">{importance_bars(importance)}</div>
      </section>

      <section id="models"><h2>4. 为什么选择这些模型</h2><p class="lead">我们不是先认定某个模型最好，而是安排从简单到复杂的六类候选，让训练段的时序验证决定。</p>
        <div class="table-wrap"><table><thead><tr><th>模型</th><th>为什么试</th><th>小白版工作原理</th><th>优缺点</th><th>该模型族最好验证成绩</th></tr></thead><tbody>{model_table(experiments)}</tbody></table></div>
        <h3>为什么最后选择随机森林</h3><div class="two-columns"><div><strong>选择依据正确</strong><p>随机森林的验证Macro F1为{pct(summary["validation_macro_f1"])}，是21组实验中最高。选择发生在测试集打开之前，不是看到测试结果后反向挑选。</p></div><div><strong>复杂度合适</strong><p>600棵树、每个叶子至少3个样本、每棵树只看随机一部分特征。它能学非线性组合，又比更复杂的提升树更不容易追逐噪声。</p></div></div>
        <div class="plain-example"><strong>一棵树可能这样想：</strong><span>如果30日波动很低 → 看30日区间宽度；区间也窄 → 倾向窄幅震荡。否则再看30日收益与走势效率，判断趋势方向和是否单边。</span><strong>森林的做法：</strong><span>让600棵不同的树分别判断，然后统计六种形态各获得多少票，转成概率。</span></div>
      </section>

      <section id="metrics"><h2>5. 实际结果应该怎么读</h2>
        <div class="metric-explain"><div><strong>准确率 {pct(summary["test_accuracy"])}</strong><p>409天中，大约144天与V7标签完全一致。它直观，但会被样本最多的类别影响。</p></div><div><strong>六类 Macro F1 {pct(summary["test_macro_f1"])}</strong><p>先分别计算六类F1再平均，少数类也有同等话语权。测试缺少单边上涨，该类按0计。</p></div><div><strong>已出现类别 Macro F1 {pct(summary["test_macro_f1_observed"])}</strong><p>只平均测试段实际出现的五类，更适合描述本段行情，但不能证明第六类能力。</p></div></div>
        <h3>每种形态的表现</h3><div class="table-wrap"><table><thead><tr><th>形态</th><th>测试样本</th><th>精确率</th><th>召回率</th><th>F1</th><th>通俗解释</th></tr></thead><tbody>{class_rows(per_class)}</tbody></table></div>
        <details><summary>精确率、召回率、F1分别是什么？</summary><p><strong>精确率：</strong>模型说“这是单边下跌”的那些天里，有多少真的是。<strong>召回率：</strong>所有真实单边下跌里，模型找回了多少。<strong>F1：</strong>同时考虑两者，避免只报一个好看的数字。</p></details>
        <h3>模型最常把什么混在一起</h3><p class="muted">每一行代表真实形态，每一列代表模型预测。颜色越深，比例越高。</p><div class="table-wrap">{confusion_table(confusion)}</div>
      </section>

      <section id="why-low"><h2>6. 为什么准确率不高</h2><p class="lead">最重要的结论不是“换一个更强模型”，而是先看任务本身为什么难。下面每一项都能在本次数据中找到证据。</p>
        <ol class="reasons">
          <li><strong>V7标签带有后视视角，模型只有当时视角。</strong><p>人工划分一个长区块时，会看到后来价格是否继续上涨、是否回到起点。模型严格只看当天及以前的数据，因此在区块刚开始时不可能知道未来会不会延续。</p></li>
          <li><strong>2045天不等于2045个独立案例。</strong><p>相邻日K高度相关，V7完整历史实际只有约72个连续形态区块。真正独立的“行情故事”更接近72个，而不是2045个，深度模型很容易记住故事而不是学会规律。</p></li>
          <li><strong>六种定义天然重叠。</strong><p>震荡上涨和单边上涨都可能在30天内上涨；宽幅震荡中也可能出现一次很深的下跌。人类需要结合起点、终点、回撤与后续确认，单日分类边界并不锋利。</p></li>
          <li><strong>类别分布不均，测试还缺一类。</strong><p>训练段震荡上涨406天，单边下跌122天；后20%完全没有单边上涨。模型更容易学会常见类别，单边类的评估证据不足。</p></li>
          <li><strong>市场阶段发生变化。</strong><p>测试中{worst_quarter["quarter"]}准确率只有{pct(float(worst_quarter["accuracy"]))}，而{best_quarter["quarter"]}达到{pct(float(best_quarter["accuracy"]))}。同一套关系跨市场阶段并不稳定，这是典型的金融分布漂移。</p></li>
          <li><strong>按“每天完全一致”评分非常严格。</strong><p>如果真实切换日是6月10日，模型在6月12日才切换，视觉上可能仍合理，但两天都会算错。靠近真实边界3天内准确率为{pct(summary["boundary_accuracy"])}，低于区块内部的{pct(summary["interior_accuracy"])}。</p></li>
          <li><strong>模型切换仍然太频繁。</strong><p>测试真实只有{summary["true_runs"]}个连续区块，模型预测出{summary["predicted_runs"]}个。它能看到局部变化，却不够理解“一个形态应该持续多久”。</p></li>
          <li><strong>输入数据只描述价格自身。</strong><p>本模型没有资金费率、持仓量、期限价差、清算、期权偏度、链上资金流和宏观流动性。很多单边行情由这些外部力量推动，仅看日K存在信息上限。</p></li>
        </ol>
        <div class="verdict"><strong>所以，准确率不高不是单一Bug。</strong>它由标签的后视属性、独立区块太少、类别重叠、市场漂移和缺少外部信息共同造成。盲目增加树的数量或换成神经网络，通常不会根治。</div>
      </section>

      <section id="improve"><h2>7. 可执行的改进方案</h2>
        <div class="roadmap">
          <article><span>P0 · 最高优先级</span><h3>先把标签和评估做对</h3><ul><li>让2至3名标注人独立盲标，不先展示V7答案，再形成共识标签。</li><li>记录形态区块和边界不确定区，允许切换日有±2至3天容忍度。</li><li>训练/测试尽量按完整区块切分，避免80/20分界落在同一区块。</li><li>补充测试集缺失的单边上涨，并保证每类有足够区块而不只是足够天数。</li></ul><strong>预期价值：最大</strong></article>
          <article><span>P1 · 模型结构</span><h3>从“直接六分类”改成分层判断</h3><ul><li>第一层只判断上涨、震荡、下跌三个方向。</li><li>第二层再判断单边/震荡路径，或窄幅/宽幅区间。</li><li>加入变点检测找到候选边界，再用HSMM等持续期模型限制碎片化。</li><li>保留低置信度“待人工复核”，不要强迫每一天都给确定答案。</li></ul><strong>预期价值：高</strong></article>
          <article><span>P2 · 数据扩展</span><h3>加入价格以外的市场力量</h3><ul><li>永续资金费率、合约持仓量、现货/合约基差。</li><li>多空清算、期权隐含波动率与偏度。</li><li>稳定币供给、交易所净流入、链上活跃度。</li><li>美元流动性、利率、风险资产联动等宏观特征。</li></ul><strong>预期价值：中高</strong></article>
          <article><span>P3 · 模型升级</span><h3>数据足够后再上更复杂模型</h3><ul><li>对随机森林、XGBoost做更系统的贝叶斯参数搜索和概率校准。</li><li>组合多个模型的概率，而不是只选择一个冠军。</li><li>区块数量显著增加后，再比较TCN、Transformer或序列标注模型。</li><li>采用滚动训练与季度监控，发现市场漂移后触发重训。</li></ul><strong>预期价值：取决于数据</strong></article>
        </div>
        <h3>推荐的下一轮实验顺序</h3><div class="sequence"><div><b>1</b><span><strong>共识标签V8</strong>先解决标签歧义和边界</span></div><div><b>2</b><span><strong>三方向模型</strong>验证大方向是否可学</span></div><div><b>3</b><span><strong>二阶段六分类</strong>降低类别重叠</span></div><div><b>4</b><span><strong>区块持续期约束</strong>把68段压向合理水平</span></div><div><b>5</b><span><strong>外部特征增量实验</strong>逐类确认真正贡献</span></div></div>
        <h3>建议的验收指标</h3><div class="three-columns"><div><strong>逐日指标</strong><p>Accuracy、六类Macro F1、逐类召回率、概率校准误差。</p></div><div><strong>区块指标</strong><p>区块IoU、边界误差天数、预测区块数、平均持续期。</p></div><div><strong>交易相关指标</strong><p>切换延迟、错误切换成本、低置信度覆盖率、环境适配策略表现。</p></div></div>
      </section>

      <section><h2>8. 现在可以怎么使用</h2><div class="do-dont"><div><h3>适合</h3><ul><li>给人工标注提供第一候选，减少从零判断的工作量。</li><li>筛选模型最不确定或多人分歧的日期，集中复核。</li><li>作为V7标签可学习性的基线，比较后续标签和特征方案。</li><li>批量输出六类概率，研究概率与策略收益之间的关系。</li></ul></div><div><h3>暂不适合</h3><ul><li>直接替代环境感知系统的最终形态结论。</li><li>仅凭预测标签自动开仓或切换大额实盘策略。</li><li>宣称已经验证完整六类，因为测试没有单边上涨。</li><li>反复查看同一测试集后调参，否则测试集会变成训练集。</li></ul></div></div>
        <div class="footer-note"><strong>最终建议：</strong>保留当前随机森林作为基线和标注助手；下一步优先投入标签共识、区块级评估和分层模型，而不是先追求更复杂的算法名称。</div>
      </section>

      <section><h2>附录：本次实验事实</h2><div class="facts"><span>GPU服务器<strong>{html.escape(run_meta["gpu"])}</strong></span><span>实验数量<strong>{len(experiments)}组</strong></span><span>模型族<strong>{experiments["model_family"].nunique()}类</strong></span><span>候选特征<strong>{run_meta["feature_sets"]["all_multiscale"]}个</strong></span><span>最优模型<strong>RandomForest</strong></span><span>失败实验<strong>{len(run_meta["failed_experiments"])}个</strong></span></div><p class="muted">详细混淆矩阵、季度表现、逐日预测、训练环境和模型文件请参考同目录的专业版报告与CSV产物。</p></section>
    </main>"""

    document = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BTC V7 K线形态模型小白版说明</title><style>
    :root{{--ink:#172033;--muted:#667085;--line:#d8e0e9;--base:#f3f6f9;--paper:#fff;--blue:#3e78b2;--green:#16835d;--gold:#d19a2a;--red:#b93645;--purple:#7656a8}}*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}body{{margin:0;background:var(--base);color:var(--ink);font:15px/1.7 "Microsoft YaHei",Arial,sans-serif}}header{{background:#172033;color:#fff}}.header-inner{{max-width:1260px;margin:auto;padding:34px 24px}}h1{{max-width:980px;margin:5px 0 8px;font-size:32px;letter-spacing:0}}header p{{margin:0;color:#cad4e1;font-size:16px}}.eyebrow{{color:#82b0e7;font-size:12px;font-weight:700}}nav{{position:sticky;z-index:10;top:0;display:flex;gap:4px;justify-content:center;padding:8px;background:#fff;border-bottom:1px solid var(--line);overflow:auto}}nav a{{padding:7px 12px;color:var(--ink);text-decoration:none;white-space:nowrap}}nav a:hover{{color:#1456d9}}main{{max-width:1260px;margin:auto;padding:20px 24px 60px}}section{{margin-bottom:18px;padding:25px 28px;background:var(--paper);border:1px solid var(--line);border-radius:6px}}h2{{margin:0 0 14px;font-size:22px}}h3{{margin:22px 0 9px;font-size:17px}}p{{margin:8px 0}}.lead{{max-width:1000px;color:#354052;font-size:16px}}.muted{{color:var(--muted)}}code{{display:block;margin-top:8px;color:#354052;font:12px/1.5 Consolas,monospace;white-space:normal}}.metrics{{display:grid;grid-template-columns:repeat(5,1fr);gap:9px}}.metrics>div{{padding:13px;background:#f5f7fa;border-left:3px solid var(--blue)}}.metrics span{{display:block;color:var(--muted);font-size:12px}}.metrics strong{{display:block;margin-top:2px;font-size:20px}}.verdict,.callout,.warning,.footer-note{{margin-top:14px;padding:13px 15px;border-left:4px solid var(--green);background:#eff9f5}}.callout{{border-color:var(--blue);background:#eff5fb}}.warning{{border-color:var(--gold);background:#fff8e8}}.flow{{display:flex;align-items:stretch;gap:8px;margin:18px 0}}.flow div{{flex:1;padding:13px;text-align:center;background:#f4f7fa;border:1px solid var(--line)}}.flow b,.flow span{{display:block}}.flow span{{margin-top:4px;color:var(--muted);font-size:12px}}.flow i{{align-self:center;color:var(--muted);font-style:normal;font-size:20px}}.timeline{{display:flex;min-height:76px;margin:12px 0;border:1px solid var(--line)}}.timeline div{{display:flex;flex-direction:column;justify-content:center;padding:12px;color:#fff}}.timeline .train{{background:#3e78b2}}.timeline .test{{background:#d19a2a}}.timeline span{{font-size:11px}}.feature-groups,.roadmap{{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}}.feature-groups article,.roadmap article{{padding:15px;border:1px solid var(--line);border-radius:5px;background:#fff}}.feature-groups h3,.roadmap h3{{margin:6px 0}}.tag{{display:inline-block;padding:2px 7px;border-radius:3px;color:#fff;font-size:11px}}.green{{background:var(--green)}}.blue{{background:var(--blue)}}.gold{{background:var(--gold)}}.red{{background:var(--red)}}.purple{{background:var(--purple)}}.dark{{background:#46536a}}.three-columns,.two-columns,.metric-explain,.do-dont{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}}.two-columns,.do-dont{{grid-template-columns:repeat(2,1fr)}}.three-columns>div,.two-columns>div,.metric-explain>div,.do-dont>div{{padding:14px;background:#f5f7fa}}.importance{{display:grid;gap:7px}}.feature-bar{{display:grid;grid-template-columns:minmax(240px,1.2fr) 2fr 60px;align-items:center;gap:10px}}.feature-name strong,.feature-name code{{display:block;margin:0}}.feature-name code{{color:var(--muted);font-size:10px}}.bar-track{{height:13px;background:#edf1f5}}.bar-track i{{display:block;height:100%}}.feature-bar>span{{font-size:12px;text-align:right}}.table-wrap{{overflow:auto;border:1px solid var(--line)}}table{{width:100%;border-collapse:collapse}}th,td{{padding:9px 10px;border-bottom:1px solid #e8edf3;text-align:left;vertical-align:top}}thead th{{background:#f4f7fa;font-size:12px;white-space:nowrap}}td{{font-size:13px}}td small{{display:block;color:var(--muted);font-size:10px}}.plain-example{{display:grid;grid-template-columns:170px 1fr;gap:8px;margin-top:12px;padding:15px;background:#f5f7fa}}details{{margin-top:12px;padding:10px 12px;border:1px solid var(--line)}}summary{{cursor:pointer;font-weight:700}}.matrix td,.matrix th{{text-align:center;white-space:nowrap}}.reasons{{padding-left:28px}}.reasons li{{padding:8px 10px}}.reasons li::marker{{color:var(--blue);font-weight:700}}.reasons p{{color:#46536a}}.roadmap article>span{{color:var(--blue);font-size:11px;font-weight:700}}.roadmap article>strong{{color:var(--green)}}.sequence{{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}}.sequence div{{display:flex;gap:8px;padding:12px;background:#f5f7fa}}.sequence b{{display:flex;flex:0 0 25px;height:25px;align-items:center;justify-content:center;border-radius:50%;background:#172033;color:#fff}}.sequence span,.sequence strong{{display:block}}.sequence span{{font-size:12px}}ul{{padding-left:20px}}li{{margin:4px 0}}.do-dont>div:first-child{{border-top:3px solid var(--green)}}.do-dont>div:last-child{{border-top:3px solid var(--red)}}.facts{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}}.facts span{{padding:10px;background:#f5f7fa;color:var(--muted);font-size:12px}}.facts strong{{display:block;color:var(--ink);font-size:13px}}@media(max-width:900px){{.metrics{{grid-template-columns:repeat(2,1fr)}}.flow{{display:grid;grid-template-columns:1fr}}.flow i{{display:none}}.feature-groups,.roadmap,.three-columns,.two-columns,.metric-explain,.do-dont{{grid-template-columns:1fr}}.sequence{{grid-template-columns:1fr}}.facts{{grid-template-columns:1fr 1fr}}}}@media(max-width:620px){{.header-inner,main{{padding-left:12px;padding-right:12px}}h1{{font-size:24px}}section{{padding:18px 14px}}.metrics{{grid-template-columns:1fr 1fr}}.feature-bar{{grid-template-columns:1fr 48px}}.bar-track{{grid-column:1/-1;grid-row:2}}.timeline{{display:block}}.timeline div{{width:100%!important}}.plain-example{{grid-template-columns:1fr}}}}
    </style></head><body>{body}</body></html>"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path


def main() -> int:
    args = parse_args()
    result = build_guide(args.run_dir.resolve(), args.output.resolve())
    print(f"wrote beginner guide to {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
