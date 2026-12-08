# ruff: noqa: E501
from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

CLASSES = [
    "UNILATERAL_UP",
    "CHOPPY_UP",
    "NARROW_RANGE",
    "WIDE_RANGE",
    "CHOPPY_DOWN",
    "UNILATERAL_DOWN",
]
STATE_NAMES = {
    "UNILATERAL_UP": "单边上涨",
    "CHOPPY_UP": "震荡上涨",
    "NARROW_RANGE": "窄幅震荡",
    "WIDE_RANGE": "宽幅震荡",
    "CHOPPY_DOWN": "震荡下跌",
    "UNILATERAL_DOWN": "单边下跌",
}
STATE_FAMILY = {
    "UNILATERAL_UP": "上涨",
    "CHOPPY_UP": "上涨",
    "NARROW_RANGE": "震荡",
    "WIDE_RANGE": "震荡",
    "CHOPPY_DOWN": "下跌",
    "UNILATERAL_DOWN": "下跌",
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    artifacts = root / "ml_v7_classifier" / "artifacts"
    parser = argparse.ArgumentParser(description="Build the V3.4 versus V7.6 ML comparison")
    parser.add_argument(
        "--v3-run",
        type=Path,
        default=artifacts / "v3_4_hierarchical_2016_20260809",
    )
    parser.add_argument(
        "--v7-run",
        type=Path,
        default=artifacts / "v7_enhanced_full_20260810",
    )
    parser.add_argument(
        "--v7-old-run",
        type=Path,
        default=artifacts / "v7_gpu_full_20260809",
    )
    parser.add_argument(
        "--v3-labels",
        type=Path,
        default=root / "outputs" / "v3_daily_2016_hierarchical_latest.csv",
    )
    parser.add_argument(
        "--v7-labels",
        type=Path,
        default=root / "outputs" / "v7_daily_2021_latest.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=artifacts / "V3_V7_TRAINING_COMPARISON_20260810.html",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: Any, digits: int = 1) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def pp(value: Any, digits: int = 2) -> str:
    return f"{float(value) * 100:+.{digits}f}个百分点"


def h(value: Any) -> str:
    return html.escape(str(value))


def count_runs(values: pd.Series) -> int:
    return int(values.ne(values.shift()).sum())


def run_lengths(values: pd.Series) -> pd.Series:
    groups = values.ne(values.shift()).cumsum()
    return values.groupby(groups).size()


def prediction_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": len(frame),
        "accuracy": accuracy_score(frame["true_state"], frame["pred_state"]),
        "macro_f1": f1_score(
            frame["true_state"],
            frame["pred_state"],
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),
        "true_runs": count_runs(frame["true_state"]),
        "pred_runs": count_runs(frame["pred_state"]),
        "observed_classes": int(frame["true_state"].nunique()),
    }


def load_predictions(run_dir: Path) -> pd.DataFrame:
    frame = pd.read_csv(run_dir / "test_predictions.csv")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.sort_values("timestamp", kind="stable").reset_index(drop=True)


def load_labels(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    time_column = "timestamp" if "timestamp" in header else "as_of_time"
    frame = pd.read_csv(path, usecols=[time_column, "stable_state"])
    frame["date"] = pd.to_datetime(frame[time_column], utc=True).dt.date
    return frame[["date", "stable_state"]].sort_values("date", kind="stable")


def class_metric_rows(v3_run: Path, v7_run: Path) -> str:
    v3 = pd.read_csv(v3_run / "per_class_metrics.csv").set_index("class")
    v7 = pd.read_csv(v7_run / "per_class_metrics.csv").set_index("class")
    rows = []
    for code in CLASSES:
        v3_row = v3.loc[code]
        v7_row = v7.loc[code]
        rows.append(
            f"""<tr><th>{STATE_NAMES[code]}</th>
            <td>{int(v3_row['support'])}</td><td>{pct(v3_row['f1'])}</td>
            <td>{int(v7_row['support'])}</td><td>{pct(v7_row['f1'])}</td></tr>"""
        )
    return "".join(rows)


def experiment_rows(experiments: pd.DataFrame, limit: int = 10) -> str:
    ranked = experiments.sort_values("validation_macro_f1_mean", ascending=False).head(limit)
    rows = []
    for _, row in ranked.iterrows():
        kind = "旧特征基线" if str(row["experiment_id"]).startswith("baseline_") else "增强特征"
        rows.append(
            f"""<tr><td><strong>{h(row['display_name'])}</strong><small>{h(row['experiment_id'])}</small></td>
            <td>{kind}</td><td>{int(row['input_feature_count'])}</td>
            <td><strong>{pct(row['validation_macro_f1_mean'])}</strong></td>
            <td>{float(row['validation_run_ratio_mean']):.2f}倍</td></tr>"""
        )
    return "".join(rows)


def build_report(
    v3_run: Path,
    v7_run: Path,
    v7_old_run: Path,
    v3_labels_path: Path,
    v7_labels_path: Path,
    output_path: Path,
) -> Path:
    v3_meta = read_json(v3_run / "run_metadata.json")
    v7_meta = read_json(v7_run / "run_metadata.json")
    v7_old_meta = read_json(v7_old_run / "run_metadata.json")
    v3 = v3_meta["summary"]
    v7 = v7_meta["summary"]
    v7_old = v7_old_meta["summary"]

    v3_predictions = load_predictions(v3_run)
    v7_predictions = load_predictions(v7_run)
    common_start = max(v3_predictions["timestamp"].min(), v7_predictions["timestamp"].min())
    common_end = min(v3_predictions["timestamp"].max(), v7_predictions["timestamp"].max())
    v3_common = v3_predictions[
        v3_predictions["timestamp"].between(common_start, common_end)
    ].copy()
    v7_common = v7_predictions[
        v7_predictions["timestamp"].between(common_start, common_end)
    ].copy()
    v3_common_metrics = prediction_metrics(v3_common)
    v7_common_metrics = prediction_metrics(v7_common)

    v3_labels = load_labels(v3_labels_path)
    v7_labels = load_labels(v7_labels_path)
    labels = v3_labels.merge(v7_labels, on="date", suffixes=("_v3", "_v7"))
    exact_agreement = float(labels["stable_state_v3"].eq(labels["stable_state_v7"]).mean())
    family_v3 = labels["stable_state_v3"].map(STATE_FAMILY)
    family_v7 = labels["stable_state_v7"].map(STATE_FAMILY)
    family_agreement = float(family_v3.eq(family_v7).mean())
    exact_kappa = float(cohen_kappa_score(labels["stable_state_v3"], labels["stable_state_v7"]))
    family_kappa = float(cohen_kappa_score(family_v3, family_v7))
    v3_lengths = run_lengths(v3_labels["stable_state"])
    v7_lengths = run_lengths(v7_labels["stable_state"])

    experiments = pd.read_csv(v7_run / "experiment_results.csv")
    baseline = experiments.loc[
        experiments["experiment_id"].eq("baseline_rf_core_leaf3")
    ].iloc[0]
    enhanced = experiments.loc[
        ~experiments["experiment_id"].str.startswith("baseline_")
    ].sort_values("validation_macro_f1_mean", ascending=False).iloc[0]
    enhanced_delta = float(
        enhanced["validation_macro_f1_mean"] - baseline["validation_macro_f1_mean"]
    )
    run_reduction = 1.0 - v7["predicted_runs"] / v7_old["predicted_runs"]
    feature_sets = v7_meta["run_meta"]["feature_sets"]
    visual_count = feature_sets["v7_visual_activity"] - feature_sets["all_multiscale"]
    generated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")

    body = f"""
    <header><div class="hero-inner"><span class="eyebrow">V3.4 × V7.6 TRAINING REVIEW</span>
      <h1>BTC K线形态：V3与V7训练对比及适用性结论</h1>
      <p>比较两套标签的来源、可学习性、稳定性和业务用途，并记录V7增强特征实验的真实结果。</p>
    </div></header>
    <nav><a href="#verdict">结论</a><a href="#versions">版本</a><a href="#v7">V7增强</a><a href="#metrics">训练对比</a><a href="#agreement">标签差异</a><a href="#usage">适用性</a><a href="#roadmap">路线</a></nav>
    <main>
      <section id="verdict"><span class="kicker">先看结论</span><h2>1. 哪个更适用，不是一个答案覆盖全部场景</h2>
        <div class="decision">
          <div><strong>最终人工语义与验收</strong><b>优先V7</b><p>更接近人类看图习惯，适合作为最终金标准和模型验收口径。</p></div>
          <div><strong>批量历史切分与预标注</strong><b>优先V3</b><p>规则统一、历史更长、可完全复现，适合自动生产大规模弱标签。</p></div>
          <div><strong>当前直接实时生产</strong><b>两者都不建议</b><p>现有六分类模型Macro F1约22%，应先作为候选提示，不能直接驱动实盘切换。</p></div>
        </div>
        <div class="recommend"><strong>推荐体系：V3做底座，V7做答案。</strong><span>使用V3自动切分和预训练，用V7人工共识标签微调、校准和验收；实时模型输出概率与不确定区，低置信度交给人工。</span></div>
      </section>

      <section id="versions"><span class="kicker">版本边界</span><h2>2. V3.4和V7.6本来就在回答不同问题</h2>
        <div class="table-wrap"><table><thead><tr><th>维度</th><th>V3.4分层全历史标签</th><th>V7.6人工目视标签</th></tr></thead><tbody>
          <tr><th>产生方式</th><td>算法读取完整历史，先分上涨/震荡/下跌大段，再划分六类。</td><td>人工按整张K线图判断区块，并经过多轮视觉规则修订。</td></tr>
          <tr><th>观察视角</th><td>后视算法，可利用区间终点、峰谷和整段持续性。</td><td>后视人工，可看到区块后来是否延续或回到起点。</td></tr>
          <tr><th>标签范围</th><td>{v3_labels.iloc[0]['date']} 至 {v3_labels.iloc[-1]['date']}，{len(v3_labels)}天。</td><td>{v7_labels.iloc[0]['date']} 至 {v7_labels.iloc[-1]['date']}，{len(v7_labels)}天。</td></tr>
          <tr><th>连续区块</th><td>{len(v3_lengths)}段，中位{np.median(v3_lengths):.0f}天。</td><td>{len(v7_lengths)}段，中位{np.median(v7_lengths):.0f}天。</td></tr>
          <tr><th>最大优势</th><td>一致、便宜、可复现、历史长。</td><td>符合业务人员对图形的直观语义。</td></tr>
          <tr><th>主要风险</th><td>算法定义不等于人工真值，区块可能过长。</td><td>主观性较强、样本少，标注人之间可能不一致。</td></tr>
        </tbody></table></div>
      </section>

      <section id="v7"><span class="kicker">本轮新增工作</span><h2>3. V7增强特征实验：信息更丰富，但没有超过旧基线</h2>
        <div class="metrics five">
          <div><span>新增视觉特征</span><strong>{visual_count}个</strong><small>严格只看当日及以前</small></div>
          <div><span>完整实验</span><strong>{len(experiments)}组</strong><small>六个模型族</small></div>
          <div><span>旧特征验证F1</span><strong>{pct(baseline['validation_macro_f1_mean'])}</strong><small>160个价格特征</small></div>
          <div><span>最佳增强验证F1</span><strong>{pct(enhanced['validation_macro_f1_mean'])}</strong><small>{h(enhanced['feature_set'])}</small></div>
          <div><span>增强相对旧特征</span><strong class="negative">{pp(enhanced_delta)}</strong><small>没有形成稳定增益</small></div>
        </div>
        <div class="feature-list">
          <article><h3>趋势路径</h3><p>ADX/DMI、净位移、最大回撤与反弹、高低点先后、创新高/新低比例。</p></article>
          <article><h3>震荡宽度</h3><p>Choppiness、区间/波动/ATR相对过去252天的分位、宽度综合分数。</p></article>
          <article><h3>形态原型</h3><p>分别构建单边上涨、震荡上涨、窄幅、宽幅、震荡下跌、单边下跌候选分数。</p></article>
          <article><h3>短长周期</h3><p>5至60日多窗口趋势加速、效率差、波动扩张和区间位置关系。</p></article>
        </div>
        <div class="warning"><strong>结论不是“这些特征没用”。</strong>它们更适合解释图形和后续分层模型，但在目前约72个独立V7区块、一次六分类的设定下，额外维度增加了估计难度。按训练期验证规则，最终仍选择旧160特征随机森林。</div>
        <h3>验证表现前10名</h3><div class="table-wrap"><table><thead><tr><th>配置</th><th>类型</th><th>特征数</th><th>验证Macro F1</th><th>区块比例</th></tr></thead><tbody>{experiment_rows(experiments)}</tbody></table></div>
        <h3>新旧V7模型变化</h3>
        <div class="before-after"><div><span>旧V7报告</span><strong>{pct(v7_old['test_accuracy'])}准确率</strong><b>{v7_old['predicted_runs']}个预测区块</b></div><i>→</i><div><span>本轮稳定版</span><strong>{pct(v7['test_accuracy'])}准确率</strong><b>{v7['predicted_runs']}个预测区块</b></div></div>
        <p class="note">稳定化使预测区块减少{pct(run_reduction)}，更接近真实{v7['true_runs']}段；代价是准确率下降{abs((v7['test_accuracy'] - v7_old['test_accuracy']) * 100):.1f}个百分点。两版的后处理选择规则不同，因此应同时看准确率和碎片率。</p>
      </section>

      <section id="metrics"><span class="kicker">训练结果</span><h2>4. 原始测试和同日期观察都要看</h2>
        <h3>各自原始测试集</h3>
        <div class="table-wrap"><table><thead><tr><th>项目</th><th>V3.4模型</th><th>V7.6增强实验</th></tr></thead><tbody>
          <tr><th>测试日期</th><td>{v3['test_start']} 至 {v3['test_end']}</td><td>{v7['test_start']} 至 {v7['test_end']}</td></tr>
          <tr><th>测试天数</th><td>{v3['test_rows']}</td><td>{v7['test_rows']}</td></tr>
          <tr><th>准确率</th><td><strong>{pct(v3['test_accuracy'])}</strong></td><td><strong>{pct(v7['test_accuracy'])}</strong></td></tr>
          <tr><th>六类Macro F1</th><td><strong>{pct(v3['test_macro_f1'])}</strong></td><td><strong>{pct(v7['test_macro_f1'])}</strong></td></tr>
          <tr><th>简单基线准确率</th><td>{pct(v3['baseline_accuracy'])}</td><td>{pct(v7['baseline_accuracy'])}</td></tr>
          <tr><th>真实 / 预测区块</th><td>{v3['true_runs']} / {v3['predicted_runs']}</td><td>{v7['true_runs']} / {v7['predicted_runs']}</td></tr>
          <tr><th>测试覆盖类别</th><td>{6 - len(v3['test_absent_classes'])}/6</td><td>{6 - len(v7['test_absent_classes'])}/6，缺少单边上涨</td></tr>
        </tbody></table></div>
        <div class="warning"><strong>原始指标不能直接判胜负。</strong>V3测试期更长，而且两套“真实标签”不同；V7测试缺少单边上涨，六类能力尚未完整验证。</div>
        <h3>相同409天窗口：{common_start.date()} 至 {common_end.date()}</h3>
        <div class="metrics four">
          <div><span>V3同窗准确率</span><strong>{pct(v3_common_metrics['accuracy'])}</strong><small>Macro F1 {pct(v3_common_metrics['macro_f1'])}</small></div>
          <div><span>V7同窗准确率</span><strong>{pct(v7_common_metrics['accuracy'])}</strong><small>Macro F1 {pct(v7_common_metrics['macro_f1'])}</small></div>
          <div><span>V3同窗区块</span><strong>{v3_common_metrics['pred_runs']} / {v3_common_metrics['true_runs']}</strong><small>预测 / 标签</small></div>
          <div><span>V7同窗区块</span><strong>{v7_common_metrics['pred_runs']} / {v7_common_metrics['true_runs']}</strong><small>预测 / 标签</small></div>
        </div>
        <p class="note">相同日期下V7拟合更好且区块数量更接近标签，说明它在近期样本上更适合作为“接近人工判断”的目标。但双方标签不同，这仍不是严格的同一答案竞赛。</p>
        <h3>逐类别结果</h3><div class="table-wrap"><table><thead><tr><th>形态</th><th>V3测试天数</th><th>V3 F1</th><th>V7测试天数</th><th>V7 F1</th></tr></thead><tbody>{class_metric_rows(v3_run, v7_run)}</tbody></table></div>
      </section>

      <section id="agreement"><span class="kicker">标签本身是否一致</span><h2>5. 两套标签只有34.3%逐日完全一致</h2>
        <div class="metrics four">
          <div><span>重叠日期</span><strong>{len(labels)}天</strong><small>{labels.iloc[0]['date']} 至 {labels.iloc[-1]['date']}</small></div>
          <div><span>六类完全一致</span><strong>{pct(exact_agreement)}</strong><small>Kappa {exact_kappa:.3f}</small></div>
          <div><span>大方向一致</span><strong>{pct(family_agreement)}</strong><small>上涨 / 震荡 / 下跌</small></div>
          <div><span>大方向Kappa</span><strong>{family_kappa:.3f}</strong><small>扣除随机一致后的强度</small></div>
        </div>
        <p class="note">一致率低不是模型误差，而是标签定义差异。训练V3是在复现算法观点，训练V7是在复现人工观点，因此报告、模型文件和预测表必须携带标签版本。</p>
      </section>

      <section id="usage"><span class="kicker">场景选择</span><h2>6. 适用性矩阵</h2>
        <div class="table-wrap"><table class="usage"><thead><tr><th>使用场景</th><th>更适用</th><th>理由</th></tr></thead><tbody>
          <tr><td>批量生成2016年以来历史标签</td><td><b class="v3">V3</b></td><td>历史长、成本低、规则固定，可重复生成。</td></tr>
          <tr><td>向研究员解释“人看图会怎么分”</td><td><b class="v7">V7</b></td><td>标签直接来自人工视觉判断，语义更贴近业务预期。</td></tr>
          <tr><td>人工标注页面默认底稿</td><td><b class="v7">V7</b></td><td>减少研究员修改量，更适合作为共识标签起点。</td></tr>
          <tr><td>大规模预训练或弱监督</td><td><b class="v3">V3</b></td><td>样本跨度更长，可作为自动预标签和辅助任务。</td></tr>
          <tr><td>最终监督模型的金标准</td><td><b class="v7">V7</b></td><td>前提是增加多人盲标、分歧记录与类别覆盖。</td></tr>
          <tr><td>实时环境感知候选输出</td><td><b class="mix">V7路线</b></td><td>业务语义更合适，但当前模型只应输出候选概率，不能直接定案。</td></tr>
          <tr><td>直接驱动实盘策略切换</td><td><b class="none">暂不使用</b></td><td>两套模型准确率和边界稳定性都未达到交易级要求。</td></tr>
        </tbody></table></div>
      </section>

      <section id="roadmap"><span class="kicker">推荐落地路线</span><h2>7. 不再继续堆特征，改成分层任务和标签闭环</h2>
        <div class="roadmap">
          <article><span>第一步</span><h3>建立V7金标准</h3><p>2至3名研究员独立盲标，保留分歧区和边界容忍范围；补齐测试期缺失的单边上涨。</p></article>
          <article><span>第二步</span><h3>V3预训练</h3><p>使用V3长历史学习上涨/震荡/下跌和基本路径表示，不把V3当成人工真值。</p></article>
          <article><span>第三步</span><h3>V7分层微调</h3><p>先判三大方向，再判单边/震荡或窄幅/宽幅，降低一次六分类的难度。</p></article>
          <article><span>第四步</span><h3>区块级解码</h3><p>使用持续时间模型和边界容忍指标，直接优化区块数量、持续期与切换质量。</p></article>
          <article><span>第五步</span><h3>影子运行</h3><p>每天输出六类概率、置信度和不确定原因，与人工结论并行记录，暂不触发交易。</p></article>
        </div>
        <div class="final"><strong>最终建议</strong><p>业务口径选择V7，数据规模利用V3，线上输出采用“V3预训练 + V7微调 + 人工验收”。当前不要继续无目标增加特征，优先增加独立标注区块和改造分层评估。</p></div>
      </section>

      <section><span class="kicker">复现信息</span><h2>附录：本次报告使用的实验</h2>
        <div class="facts"><span>V3标签<strong>V3.4.0</strong></span><span>V3模型<strong>{h(v3['best_display_name'])}</strong></span><span>V7标签<strong>V7.6.0</strong></span><span>V7模型<strong>{h(v7['best_display_name'])}</strong></span><span>V7完整实验<strong>{len(experiments)}组</strong></span><span>生成时间<strong>{h(generated_at)}</strong></span></div>
        <p class="foot">本报告将V3和V7视为两套不同监督目标。任何指标引用时都应同时标注标签版本、测试日期和特征策略。</p>
      </section>
    </main>"""

    css = """
    :root{--ink:#172033;--muted:#667085;--line:#d9e1e9;--base:#f3f6f8;--paper:#fff;--navy:#20364f;--blue:#3e78b2;--green:#16835d;--gold:#d19a2a;--red:#b93645}
    *{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--base);color:var(--ink);font:15px/1.72 "Microsoft YaHei",Arial,sans-serif}h1,h2,h3,p{letter-spacing:0}header{background:var(--navy);color:#fff}.hero-inner{max-width:1260px;margin:auto;padding:38px 25px}.eyebrow{color:#9fc7ea;font-size:12px;font-weight:700}h1{max-width:1000px;margin:7px 0;font-size:33px;line-height:1.3}header p{margin:0;color:#d5dfe9;font-size:16px}nav{position:sticky;z-index:10;top:0;display:flex;justify-content:center;gap:3px;padding:7px;background:#fff;border-bottom:1px solid var(--line);overflow:auto}nav a{padding:7px 10px;color:var(--ink);text-decoration:none;white-space:nowrap}nav a:hover{color:#1456d9}main{max-width:1260px;margin:auto;padding:20px 24px 58px}section{margin-bottom:18px;padding:25px 28px;background:var(--paper);border:1px solid var(--line);border-radius:6px}.kicker{color:var(--blue);font-size:12px;font-weight:700}h2{margin:3px 0 15px;font-size:23px}h3{margin:21px 0 9px;font-size:17px}p{margin:8px 0}.decision{display:grid;grid-template-columns:repeat(3,1fr);gap:9px}.decision>div{padding:16px;background:#f4f7f9;border-top:4px solid var(--blue)}.decision strong,.decision b{display:block}.decision strong{color:var(--muted);font-size:12px}.decision b{margin:3px 0;font-size:19px}.decision p{color:#46536a}.recommend,.final{display:flex;gap:18px;margin-top:14px;padding:15px;border-left:5px solid var(--green);background:#eef8f4}.recommend strong{white-space:nowrap}.table-wrap{overflow:auto;border:1px solid var(--line)}table{width:100%;border-collapse:collapse}th,td{padding:9px 10px;border-bottom:1px solid #e8edf2;text-align:left;vertical-align:top}thead th{background:#f2f5f8;font-size:12px;white-space:nowrap}tbody th{background:#fafbfc;white-space:nowrap}td{font-size:13px}td small{display:block;color:var(--muted);font-size:10px}.metrics{display:grid;gap:8px}.metrics.five{grid-template-columns:repeat(5,1fr)}.metrics.four{grid-template-columns:repeat(4,1fr)}.metrics>div{min-width:0;padding:13px;background:#f4f7f9;border-top:3px solid var(--blue)}.metrics span,.metrics small{display:block;color:var(--muted);font-size:11px}.metrics strong{display:block;font-size:20px;overflow-wrap:anywhere}.negative{color:var(--red)}.feature-list{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;margin-top:14px}.feature-list article{padding:14px;border:1px solid var(--line);border-radius:5px}.feature-list h3{margin:0 0 6px}.feature-list p{color:#46536a}.warning,.note,.foot{margin-top:14px;padding:12px 15px;border-left:4px solid var(--gold);background:#fff8e8}.note{border-color:var(--blue);background:#eef5fb}.foot{border-color:#8795a7;background:#f4f7f9}.before-after{display:flex;align-items:center;gap:13px}.before-after>div{flex:1;padding:14px;background:#f4f7f9}.before-after span,.before-after strong,.before-after b{display:block}.before-after span{color:var(--muted);font-size:11px}.before-after i{font-style:normal;font-size:23px}.usage b{display:inline-block;min-width:72px;padding:3px 7px;border-radius:3px;text-align:center}.v3{background:#e7f0fa;color:#245f96}.v7{background:#e7f4ee;color:#106b4c}.mix{background:#fff3d8;color:#8a6210}.none{background:#fdebed;color:#9b2837}.roadmap{display:grid;grid-template-columns:repeat(5,1fr);gap:9px}.roadmap article{padding:14px;border:1px solid var(--line);border-radius:5px}.roadmap span{color:var(--blue);font-size:11px;font-weight:700}.roadmap h3{margin:7px 0}.roadmap p{color:#46536a}.final{display:block}.final strong{color:var(--green)}.facts{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.facts span{padding:10px;background:#f4f7f9;color:var(--muted);font-size:11px}.facts strong{display:block;color:var(--ink);font-size:13px;overflow-wrap:anywhere}@media(max-width:960px){.metrics.five{grid-template-columns:repeat(3,1fr)}.feature-list{grid-template-columns:repeat(2,1fr)}.roadmap{grid-template-columns:repeat(2,1fr)}}@media(max-width:720px){.hero-inner,main{padding-left:13px;padding-right:13px}h1{font-size:26px}section{padding:19px 14px}.decision,.feature-list,.roadmap{grid-template-columns:1fr}.metrics.five,.metrics.four{grid-template-columns:1fr 1fr}.recommend{display:block}.before-after{display:block}.before-after i{display:block;text-align:center}.facts{grid-template-columns:1fr 1fr}}
    """
    document = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>BTC K线形态 V3与V7训练对比及适用性报告</title>'
        f"<style>{css}</style></head><body>{body}</body></html>"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path


def main() -> None:
    args = parse_args()
    output = build_report(
        args.v3_run.resolve(),
        args.v7_run.resolve(),
        args.v7_old_run.resolve(),
        args.v3_labels.resolve(),
        args.v7_labels.resolve(),
        args.output.resolve(),
    )
    print(output)


if __name__ == "__main__":
    main()
