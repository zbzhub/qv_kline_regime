from __future__ import annotations

# ruff: noqa: E501
import argparse
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import cohen_kappa_score

CLASSES = [
    "UNILATERAL_UP",
    "CHOPPY_UP",
    "NARROW_RANGE",
    "WIDE_RANGE",
    "CHOPPY_DOWN",
    "UNILATERAL_DOWN",
]
STATE_TEXT = {
    "UNILATERAL_UP": "单边上涨",
    "CHOPPY_UP": "震荡上涨",
    "NARROW_RANGE": "窄幅震荡",
    "WIDE_RANGE": "宽幅震荡",
    "CHOPPY_DOWN": "震荡下跌",
    "UNILATERAL_DOWN": "单边下跌",
}
FAMILY = {
    "UNILATERAL_UP": "UP",
    "CHOPPY_UP": "UP",
    "NARROW_RANGE": "RANGE",
    "WIDE_RANGE": "RANGE",
    "CHOPPY_DOWN": "DOWN",
    "UNILATERAL_DOWN": "DOWN",
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    artifacts = root / "ml_v7_classifier" / "artifacts"
    parser = argparse.ArgumentParser(description="Build the V3/V7 hierarchical release report")
    parser.add_argument(
        "--v3-run", type=Path, default=artifacts / "v3_4_hierarchical_2016_20260809"
    )
    parser.add_argument(
        "--flat-run", type=Path, default=artifacts / "v7_flat_2016_full_20260810"
    )
    parser.add_argument(
        "--hierarchical-run",
        type=Path,
        default=artifacts / "v7_hierarchical_2016_full_20260810",
    )
    parser.add_argument(
        "--v3-labels",
        type=Path,
        default=root / "outputs" / "v3_daily_2016_hierarchical_latest.csv",
    )
    parser.add_argument(
        "--v7-labels", type=Path, default=root / "outputs" / "v7_daily_2016_latest.csv"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=artifacts / "V3_V7_HIERARCHICAL_COMPARISON_20260810.html",
    )
    return parser.parse_args()


def read_run(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = json.loads((path / "run_metadata.json").read_text(encoding="utf-8"))
    return payload["summary"], payload.get("run_meta", payload.get("run", {}))


def read_labels(path: Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    time_column = "timestamp" if "timestamp" in header else "as_of_time"
    frame = pd.read_csv(path, usecols=[time_column, "stable_state"])
    frame["date"] = pd.to_datetime(frame[time_column], utc=True).dt.date
    return frame[["date", "stable_state"]]


def runs(values: pd.Series) -> int:
    return int(values.ne(values.shift()).sum())


def pct(value: Any, digits: int = 1) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def pp(value: float) -> str:
    return f"{value * 100:+.2f}个百分点"


def esc(value: Any) -> str:
    return html.escape(str(value))


def build_report(args: argparse.Namespace) -> Path:
    v3, _ = read_run(args.v3_run)
    flat, _ = read_run(args.flat_run)
    hierarchical, hierarchical_meta = read_run(args.hierarchical_run)
    if (flat["train_start"], flat["train_end"], flat["test_start"], flat["test_end"]) != (
        hierarchical["train_start"],
        hierarchical["train_end"],
        hierarchical["test_start"],
        hierarchical["test_end"],
    ):
        raise ValueError("flat and hierarchical V7 runs do not use the same chronological split")

    layers = pd.read_csv(args.hierarchical_run / "layer_metrics.csv")
    flat_classes = pd.read_csv(args.flat_run / "per_class_metrics.csv").set_index("class")
    hierarchical_classes = pd.read_csv(
        args.hierarchical_run / "per_class_metrics.csv"
    ).set_index("class")
    v3_labels = read_labels(args.v3_labels)
    v7_labels = read_labels(args.v7_labels)
    aligned = v3_labels.merge(v7_labels, on="date", suffixes=("_v3", "_v7"))
    exact = aligned["stable_state_v3"].eq(aligned["stable_state_v7"])
    family_v3 = aligned["stable_state_v3"].map(FAMILY)
    family_v7 = aligned["stable_state_v7"].map(FAMILY)
    family_equal = family_v3.eq(family_v7)
    exact_kappa = cohen_kappa_score(aligned["stable_state_v3"], aligned["stable_state_v7"])
    family_kappa = cohen_kappa_score(family_v3, family_v7)
    generated_at = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")

    comparison_rows = []
    for label, key in (
        ("验证 Macro F1", "validation_macro_f1"),
        ("测试准确率", "test_accuracy"),
        ("测试 Macro F1", "test_macro_f1"),
        ("平衡准确率", "test_balanced_accuracy"),
        ("加权 F1", "test_weighted_f1"),
    ):
        delta = float(hierarchical[key]) - float(flat[key])
        comparison_rows.append(
            f"<tr><th>{label}</th><td>{pct(flat[key])}</td><td>{pct(hierarchical[key])}</td>"
            f"<td class=\"{'positive' if delta >= 0 else 'negative'}\">{pp(delta)}</td></tr>"
        )
    comparison_rows.extend(
        [
            f"<tr><th>真实 / 预测区块</th><td>{flat['true_runs']} / {flat['predicted_runs']}</td><td>{hierarchical['true_runs']} / {hierarchical['predicted_runs']}</td><td>越接近越好</td></tr>",
            f"<tr><th>切换确认</th><td>{flat['confirmation_days']}天</td><td>{hierarchical['confirmation_days']}天</td><td>均由训练期验证选择</td></tr>",
        ]
    )

    layer_rows = "".join(
        f"<tr><td>{esc(row.layer)}</td><td>{esc(row.scope)}</td><td>{int(row.samples)}</td><td>{pct(row.accuracy)}</td><td>{pct(row.macro_f1)}</td></tr>"
        for row in layers.itertuples(index=False)
    )
    class_rows = "".join(
        f"<tr><th>{STATE_TEXT[state]}</th><td>{int(flat_classes.loc[state, 'support'])}</td><td>{pct(flat_classes.loc[state, 'f1'])}</td><td>{pct(hierarchical_classes.loc[state, 'f1'])}</td><td>{pp(float(hierarchical_classes.loc[state, 'f1']) - float(flat_classes.loc[state, 'f1']))}</td></tr>"
        for state in CLASSES
    )
    architecture = hierarchical_meta.get(
        "architecture", "direction-first hierarchical classification"
    )

    body = f"""
    <header><div><span>V3.4 × V7.7 RELEASE REVIEW</span><h1>BTC K线形态分层训练与版本适用性报告</h1><p>2016年至今统一数据边界 · 同窗口平面六分类基线 · 方向层与子形态层公平对比</p></div></header>
    <nav><a href="#result">结论</a><a href="#architecture">分层结构</a><a href="#fair">公平对比</a><a href="#layers">分层结果</a><a href="#labels">标签版本</a><a href="#limits">限制</a></nav>
    <main>
      <section id="result"><span class="kicker">结论</span><h2>1. 分层建模是当前V7更合适的实验基线</h2>
        <div class="metrics four"><div><span>V7历史标签</span><strong>{hierarchical['sample_rows']}天</strong><small>{hierarchical['train_start']} 至 {hierarchical['test_end']}</small></div><div><span>分层测试准确率</span><strong>{pct(hierarchical['test_accuracy'])}</strong><small>相对平面 {pp(float(hierarchical['test_accuracy']) - float(flat['test_accuracy']))}</small></div><div><span>分层Macro F1</span><strong>{pct(hierarchical['test_macro_f1'])}</strong><small>相对平面 {pp(float(hierarchical['test_macro_f1']) - float(flat['test_macro_f1']))}</small></div><div><span>模型结论</span><strong>保留实验</strong><small>尚不能驱动实盘切换</small></div></div>
        <div class="callout good"><strong>推荐：</strong>V3继续承担可复现的历史预分段，V7.7作为人工语义金标准；自动模型采用“方向层 + 子形态层”，低置信度与边界样本进入人工复核。</div>
      </section>
      <section id="architecture"><span class="kicker">工作原理</span><h2>2. 先回答大方向，再回答同方向内的细分类</h2>
        <div class="flow"><article><b>输入</b><p>截至当日可获得的OHLC价格路径、趋势效率、波动宽度、ADX/DMI和视觉原型特征。</p></article><i>→</i><article><b>第一层</b><p>判断上涨、震荡、下跌三大方向。</p></article><i>→</i><article><b>第二层</b><p>上涨/下跌判单边或震荡，横盘判窄幅或宽幅。</p></article><i>→</i><article><b>输出</b><p>方向概率乘以条件子类概率，合成六类概率，再做因果平滑和切换确认。</p></article></div>
        <p class="note">模型文件记录结构为 <code>{esc(architecture)}</code>，推理仍通过统一的 <code>ml_v7_classifier.predict</code> 入口执行。</p>
      </section>
      <section id="fair"><span class="kicker">公平实验</span><h2>3. 平面六分类与分层分类使用完全相同的时间边界</h2>
        <p>{flat['train_start']} 至 {flat['train_end']} 为训练与模型选择区间，{flat['test_start']} 至 {flat['test_end']} 的 {flat['test_rows']} 天为独立测试集。两套模型使用同一V7.7标签和严格后向特征，差异集中在任务结构。</p>
        <div class="table"><table><thead><tr><th>指标</th><th>平面六分类</th><th>分层分类</th><th>分层变化</th></tr></thead><tbody>{''.join(comparison_rows)}</tbody></table></div>
        <p class="note">模型选择以训练期四折扩展窗口验证为准，不根据测试结果回头改模型。分层最优配置为“{esc(hierarchical['best_display_name'])}”。</p>
      </section>
      <section id="layers"><span class="kicker">诊断</span><h2>4. 宽窄震荡容易区分，方向和下跌子类仍是瓶颈</h2>
        <div class="table"><table><thead><tr><th>层级</th><th>范围</th><th>测试样本</th><th>准确率</th><th>Macro F1</th></tr></thead><tbody>{layer_rows}</tbody></table></div>
        <h3>最终六类结果</h3><div class="table"><table><thead><tr><th>形态</th><th>测试样本</th><th>平面F1</th><th>分层F1</th><th>变化</th></tr></thead><tbody>{class_rows}</tbody></table></div>
      </section>
      <section id="labels"><span class="kicker">标签边界</span><h2>5. V3和V7都已扩展到2016年，但仍是不同监督目标</h2>
        <div class="metrics four"><div><span>共同日期</span><strong>{len(aligned)}天</strong><small>{aligned.iloc[0]['date']} 至 {aligned.iloc[-1]['date']}</small></div><div><span>六类完全一致</span><strong>{pct(exact.mean())}</strong><small>Kappa {exact_kappa:.3f}</small></div><div><span>三大方向一致</span><strong>{pct(family_equal.mean())}</strong><small>Kappa {family_kappa:.3f}</small></div><div><span>连续区块</span><strong>V3 {runs(v3_labels['stable_state'])} / V7 {runs(v7_labels['stable_state'])}</strong><small>算法分段 / 人工分段</small></div></div>
        <div class="table"><table><thead><tr><th>用途</th><th>建议版本</th><th>理由</th></tr></thead><tbody><tr><td>批量历史预分段与弱监督</td><td>V3.4</td><td>规则固定、成本低、可重复生成。</td></tr><tr><td>研究员看图语义与验收金标准</td><td>V7.7</td><td>由完整历史目视分段，并通过一致性审计。</td></tr><tr><td>当前自动分类实验</td><td>V7.7分层模型</td><td>在同数据测试中与平面基线比较后选用。</td></tr><tr><td>直接实盘切换</td><td>暂不使用</td><td>逐类召回、边界稳定性和时间外类别覆盖仍不足。</td></tr></tbody></table></div>
        <p class="note">V3模型自身测试准确率为{pct(v3['test_accuracy'])}、Macro F1为{pct(v3['test_macro_f1'])}，但其答案是V3算法标签，不能与V7人工标签指标直接判胜负。</p>
      </section>
      <section id="limits"><span class="kicker">上线门槛</span><h2>6. 为什么现在仍不能直接用于交易</h2>
        <ul><li>测试区间没有真实“单边上涨”，六类能力没有完整时间外覆盖。</li><li>“单边下跌”测试F1仍偏低，模型容易退化为震荡下跌或其他大方向。</li><li>分层预测区块为{hierarchical['predicted_runs']}个，真实为{hierarchical['true_runs']}个，边界仍偏敏感。</li><li>人工V7只有108个独立区块，日样本虽多，但同一区块内高度相关，不能当作3872个完全独立样本。</li></ul>
        <div class="callout"><strong>下一步：</strong>继续积累多人独立区块标注，按完整区块做留出验证，并重点补充单边上涨、单边下跌和方向切换边界；在影子运行中记录概率、延迟和人工修订。</div>
      </section>
      <section><span class="kicker">复现</span><h2>附录</h2><p>V7模型：{esc(hierarchical['best_display_name'])}；特征数：{hierarchical['selected_feature_count']}；解码：{hierarchical['decoder']}，确认期{hierarchical['confirmation_days']}天。报告生成于 {generated_at}。</p></section>
    </main>"""
    css = """
    :root{--ink:#172033;--muted:#667085;--line:#d8e0e9;--base:#f3f6f9;--paper:#fff;--blue:#1456d9;--green:#087f5b;--red:#b93645;--gold:#d19a2a}*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--base);color:var(--ink);font:14px/1.65 "Microsoft YaHei",Arial,sans-serif}header{background:#172033;color:#fff}header>div{max-width:1320px;margin:auto;padding:34px 26px}header span,.kicker{color:#78aaf0;font-size:12px;font-weight:700}h1{margin:6px 0;font-size:30px;letter-spacing:0}header p{margin:0;color:#cbd5e1;font-size:16px}nav{position:sticky;top:0;z-index:4;display:flex;justify-content:center;gap:4px;padding:7px;background:#fff;border-bottom:1px solid var(--line)}nav a{padding:6px 10px;color:var(--ink);text-decoration:none}main{max-width:1320px;margin:auto;padding:20px 24px 54px}section{margin-bottom:16px;padding:23px 26px;background:var(--paper);border:1px solid var(--line);border-radius:6px}h2{margin:3px 0 14px;font-size:22px;letter-spacing:0}h3{margin:19px 0 8px;font-size:16px}.metrics{display:grid;gap:9px}.metrics.four{grid-template-columns:repeat(4,1fr)}.metrics>div{padding:13px;border-top:3px solid var(--blue);background:#f5f7fa}.metrics span,.metrics small{display:block;color:var(--muted);font-size:11px}.metrics strong{display:block;margin:3px 0;font-size:19px}.flow{display:grid;grid-template-columns:1fr auto 1fr auto 1fr auto 1fr;align-items:stretch;gap:8px}.flow article{padding:13px;border:1px solid var(--line);border-radius:5px}.flow article b{font-size:15px}.flow article p{margin:5px 0;color:#46536a}.flow i{align-self:center;font-style:normal;font-size:20px}.table{overflow:auto;border:1px solid var(--line)}table{width:100%;border-collapse:collapse}th,td{padding:9px 11px;border-bottom:1px solid #e8edf3;text-align:left}thead th{background:#f2f5f8;font-size:12px}tbody th{background:#fafbfc}.positive{color:var(--green);font-weight:700}.negative{color:var(--red);font-weight:700}.callout,.note{margin-top:14px;padding:12px 14px;border-left:4px solid var(--gold);background:#fff8e8}.callout.good{border-color:var(--green);background:#eef8f4}.note{border-color:var(--blue);background:#eef5fb}code{font-family:Consolas,monospace}li{margin:5px 0}@media(max-width:900px){.metrics.four{grid-template-columns:1fr 1fr}.flow{grid-template-columns:1fr}.flow i{display:none}}@media(max-width:620px){main,header>div{padding-left:12px;padding-right:12px}section{padding:18px 13px}.metrics.four{grid-template-columns:1fr}h1{font-size:24px}nav{justify-content:flex-start;overflow:auto}}
    """
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>BTC K线形态 V3/V7分层训练对比</title><style>{css}</style></head><body>{body}</body></html>',
        encoding="utf-8",
    )
    return output


def main() -> int:
    output = build_report(parse_args())
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
