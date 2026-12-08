"""Export the exact V7 hierarchical-model feature dictionary."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_v7_classifier.features import build_features  # noqa: E402

FAMILY_NAMES = {
    "price_core": "价格趋势与动量",
    "candle": "单根K线结构",
    "volatility": "波动率与振幅",
    "path": "区间位置与路径",
    "interaction": "跨指标关系",
    "visual_path": "目视路径结构",
    "visual_candle": "目视K线压力",
    "visual_volatility": "目视波动分布",
    "visual_trend": "目视趋势与突破",
    "visual_interaction": "目视多尺度关系",
    "visual_context": "历史宽度环境",
    "visual_prototype": "六类形态原型分数",
}

BASE_FEATURES = {
    "ret_1": ("单日对数收益", "ln(C_t / C_t-1)", "close"),
    "ret_abs_1": ("单日绝对收益", "|ln(C_t / C_t-1)|", "close"),
    "gap_pct": ("跳空幅度", "O_t / C_t-1 - 1", "open, close"),
    "body_pct": ("实体涨跌幅", "(C_t - O_t) / C_t-1", "open, close"),
    "true_range_pct": (
        "真实波幅占比",
        "max(H-L, |H-C_t-1|, |L-C_t-1|) / C_t-1",
        "high, low, close",
    ),
    "upper_wick_share": ("上影线占比", "(H - max(O, C)) / (H - L)", "open, high, low, close"),
    "lower_wick_share": ("下影线占比", "(min(O, C) - L) / (H - L)", "open, high, low, close"),
    "body_share": ("实体占比", "|C - O| / (H - L)", "open, high, low, close"),
    "close_location": ("收盘区间位置", "(C - L) / (H - L)", "high, low, close"),
    "volatility_ratio_5_30": (
        "短长波动比",
        "5日实现波动率 / 30日实现波动率",
        "close",
    ),
}

WINDOW_FEATURES = {
    "return": ("窗口对数收益", "ln(C_t / C_t-w)", "close"),
    "return_z": (
        "标准化窗口收益",
        "窗口对数收益 / (窗口日收益标准差 × sqrt(w))",
        "close",
    ),
    "realized_vol": ("实现波动率", "窗口日对数收益标准差 × sqrt(365)", "close"),
    "downside_vol": ("下行波动率", "窗口负日收益标准差 × sqrt(365)", "close"),
    "upside_vol": ("上行波动率", "窗口正日收益标准差 × sqrt(365)", "close"),
    "vol_asymmetry": (
        "上下行波动差",
        "(上行波动率 - 下行波动率) / 实现波动率",
        "close",
    ),
    "range_pct": ("窗口价格区间", "max(H_w) / min(L_w) - 1", "high, low"),
    "close_position": (
        "收盘区间位置",
        "(C_t - min(L_w)) / (max(H_w) - min(L_w))",
        "high, low, close",
    ),
    "drawdown": ("距窗口高点回撤", "C_t / max(H_w) - 1", "high, close"),
    "rebound": ("距窗口低点反弹", "C_t / min(L_w) - 1", "low, close"),
    "efficiency_ratio": (
        "趋势效率",
        "|窗口净对数收益| / 窗口每日绝对对数收益之和",
        "close",
    ),
    "direction_score": ("方向一致性", "窗口每日涨跌方向的均值，范围约[-1, 1]", "close"),
    "up_day_share": ("上涨日占比", "窗口内 C_t > C_t-1 的天数比例", "close"),
    "reversal_rate": ("方向反转率", "窗口内相邻两日涨跌方向发生切换的比例", "close"),
    "ma_distance": ("均线偏离", "C_t / 窗口收盘均值 - 1", "close"),
    "bollinger_position": ("布林位置", "(C_t - 窗口收盘均值) / 窗口收盘标准差", "close"),
    "atr_pct": ("ATR占比", "窗口平均真实波幅 / C_t", "high, low, close"),
    "momentum_vol": (
        "风险调整动量",
        "窗口净对数收益 / (实现波动率 × sqrt(w / 365))",
        "close",
    ),
    "slope_return": ("回归趋势幅度", "窗口log(C)线性回归斜率 × w", "close"),
    "trend_r2": ("趋势拟合度", "窗口log(C)线性回归 R²", "close"),
    "slope_t": ("趋势显著性", "窗口log(C)回归斜率的t统计量，截断至[-20,20]", "close"),
    "trend_quality": ("趋势质量", "sign(斜率) × R² × sqrt(w)", "close"),
    "parkinson_vol": (
        "Parkinson波动率",
        "sqrt(mean(ln(H/L)^2 / (4ln2)) × 365)",
        "high, low",
    ),
    "garman_klass_vol": (
        "Garman-Klass波动率",
        "由H、L、O、C估计的年化波动率",
        "open, high, low, close",
    ),
}

VISUAL_PATH_FEATURES = {
    "signed_efficiency": (
        "带方向趋势效率",
        "窗口净对数收益 / 窗口每日绝对对数收益之和",
        "close",
    ),
    "net_range_ratio": (
        "净移动与区间比",
        "窗口净对数收益 / ln(max(H_w) / min(L_w))",
        "high, low, close",
    ),
    "max_drawdown": ("窗口最大回撤", "窗口内从历史峰值到后续收盘的最大跌幅", "close"),
    "max_runup": ("窗口最大反弹", "窗口内从历史低点到后续收盘的最大涨幅", "close"),
    "excursion_balance": (
        "涨跌路径平衡",
        "(最大反弹 - 最大回撤) / (最大反弹 + 最大回撤)",
        "close",
    ),
    "high_age": ("高点距今天数比例", "(w - 1 - 最高价所在位置) / (w - 1)", "high"),
    "low_age": ("低点距今天数比例", "(w - 1 - 最低价所在位置) / (w - 1)", "low"),
    "extreme_order": ("高低点先后顺序", "(最高价位置 - 最低价位置) / (w - 1)", "high, low"),
    "impulse_share": (
        "单日冲击占比",
        "窗口最大单日绝对对数收益 / 窗口总绝对对数收益",
        "close",
    ),
    "choppiness": (
        "路径曲折度",
        "100 × log10(sum(TR) / (max(H_w)-min(L_w))) / log10(w)",
        "high, low, close",
    ),
}

VISUAL_FIXED = {
    "visual_trend_acceleration_5_20": (
        "5/20日趋势加速",
        "5日平均对数收益 - 20日平均对数收益",
        "close",
    ),
    "visual_trend_acceleration_10_30": (
        "10/30日趋势加速",
        "10日平均对数收益 - 30日平均对数收益",
        "close",
    ),
    "visual_trend_acceleration_20_60": (
        "20/60日趋势加速",
        "20日平均对数收益 - 60日平均对数收益",
        "close",
    ),
    "visual_choppiness_spread_10_30": (
        "短长曲折度差",
        "10日路径曲折度 - 30日路径曲折度",
        "high, low, close",
    ),
    "visual_signed_efficiency_spread_10_30": (
        "短长趋势效率差",
        "10日带方向趋势效率 - 30日带方向趋势效率",
        "close",
    ),
    "visual_adx_spread_7_30": ("短长ADX差", "7日ADX - 30日ADX", "high, low, close"),
}

PROTOTYPE_NAMES = {
    "unilateral_up": "单边上涨",
    "choppy_up": "震荡上涨",
    "narrow_range": "窄幅震荡",
    "wide_range": "宽幅震荡",
    "choppy_down": "震荡下跌",
    "unilateral_down": "单边下跌",
}

WINDOW_FEATURE_PATTERN = re.compile(
    rf"({'|'.join(WINDOW_FEATURES)})_(\d+)"
)
VISUAL_PATH_PATTERN = re.compile(rf"visual_({'|'.join(VISUAL_PATH_FEATURES)})_(\d+)")
VISUAL_CANDLE_PATTERN = re.compile(
    r"visual_(body_pressure|wick_pressure|higher_high_share|higher_low_share|return_skew|breakout_up|breakout_down)_(\d+)"
)


def _explain_feature(name: str) -> tuple[str, str, str]:
    if name in BASE_FEATURES:
        return BASE_FEATURES[name]
    if name in VISUAL_FIXED:
        return VISUAL_FIXED[name]

    match = WINDOW_FEATURE_PATTERN.fullmatch(name)
    if match:
        base, window = match.groups()
        title, formula, inputs = WINDOW_FEATURES[base]
        return f"{window}日{title}", formula.replace("w", window), inputs

    match = VISUAL_PATH_PATTERN.fullmatch(name)
    if match:
        base, window = match.groups()
        title, formula, inputs = VISUAL_PATH_FEATURES[base]
        return f"{window}日{title}", formula.replace("w", window), inputs

    match = VISUAL_CANDLE_PATTERN.fullmatch(name)
    if match:
        base, window = match.groups()
        definitions = {
            "body_pressure": ("实体压力", "sum(C-O) / sum(TR)", "open, high, low, close"),
            "wick_pressure": ("影线压力", "sum(下影线-上影线) / sum(TR)", "open, high, low, close"),
            "higher_high_share": ("抬高高点占比", "窗口内 H_t > H_t-1 的比例", "high"),
            "higher_low_share": ("抬高低点占比", "窗口内 L_t > L_t-1 的比例", "low"),
            "return_skew": ("收益偏度", "窗口日对数收益的样本偏度", "close"),
            "breakout_up": ("向上突破幅度", "max(C_t / prior_max(H_w) - 1, 0)", "high, close"),
            "breakout_down": ("向下突破幅度", "max(prior_min(L_w) / C_t - 1, 0)", "low, close"),
        }
        title, formula, inputs = definitions[base]
        return f"{window}日{title}", formula.replace("w", window), inputs

    match = re.fullmatch(r"visual_(adx|dmi_balance)_(\d+)", name)
    if match:
        base, window = match.groups()
        if base == "adx":
            return f"{window}日ADX", "基于+DI、-DI计算DX后再取窗口均值", "high, low, close"
        return f"{window}日DMI多空差", "(+DI - -DI) / (+DI + -DI)", "high, low, close"

    match = re.fullmatch(r"visual_(range_rank|volatility_rank|atr_rank|width_rank)_(\d+)_252", name)
    if match:
        base, window = match.groups()
        titles = {
            "range_rank": "价格区间历史分位",
            "volatility_rank": "实现波动历史分位",
            "atr_rank": "ATR历史分位",
            "width_rank": "综合宽度历史分位",
        }
        formulas = {
            "range_rank": f"{window}日价格区间在最近252日中的百分位",
            "volatility_rank": f"{window}日实现波动率在最近252日中的百分位",
            "atr_rank": f"{window}日ATR占比在最近252日中的百分位",
            "width_rank": "价格区间、实现波动率、ATR三项历史分位的均值",
        }
        return f"{window}日{titles[base]}", formulas[base], "high, low, close"

    match = re.fullmatch(
        r"visual_(unilateral_up|choppy_up|narrow_range|wide_range|choppy_down|unilateral_down)_score_(\d+|max|mean)",
        name,
    )
    if match:
        state, period = match.groups()
        period_name = {"max": "跨窗口最大值", "mean": "跨窗口均值"}.get(period, f"{period}日")
        return (
            f"{period_name}{PROTOTYPE_NAMES[state]}原型分数",
            "由收益强度、路径效率、曲折度、区间宽度、最大回撤/反弹组合得到的启发式相似度分数",
            "open, high, low, close",
        )
    raise ValueError(f"missing V7 feature dictionary entry: {name}")


def export_feature_dictionary(
    bars_path: Path, metadata_path: Path, output_path: Path
) -> pd.DataFrame:
    run_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    input_features = run_metadata["run_meta"]["input_features"]
    bundle = build_features(pd.read_csv(bars_path))
    rows: list[dict[str, object]] = []
    for order, feature in enumerate(input_features, start=1):
        metadata = bundle.feature_metadata.get(feature)
        if metadata is None:
            raise ValueError(f"feature is absent from current builder: {feature}")
        title, formula, inputs = _explain_feature(feature)
        rows.append(
            {
                "feature_order": order,
                "feature_name": feature,
                "feature_group": FAMILY_NAMES[metadata["family"]],
                "feature_family": metadata["family"],
                "rolling_window_days": metadata["window"],
                "feature_name_cn": title,
                "calculation_logic": formula,
                "input_columns": inputs,
                "feature_set": "v7_visual_core",
                "used_by": "方向模型、上涨子模型、震荡子模型、下跌子模型",
                "strictly_trailing": True,
            }
        )
    result = pd.DataFrame(rows)
    if len(result) != 319:
        raise ValueError(f"expected 319 V7 core features, got {len(result)}")
    if result["feature_name"].duplicated().any():
        raise ValueError("feature dictionary contains duplicate feature names")
    if result["feature_family"].eq("activity").any():
        raise ValueError("V7 visual core must not include activity features")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bars",
        type=Path,
        default=Path("outputs/BTCUSD_1d_composite_2015_latest.csv"),
        help="composite daily K-line input used to validate the feature builder",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path(
            "ml_v7_classifier/artifacts/v7_hierarchical_2016_full_20260810/run_metadata.json"
        ),
        help="V7 hierarchical-model metadata JSON",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/V7_ML_FEATURE_DICTIONARY.csv"),
        help="output feature dictionary CSV",
    )
    args = parser.parse_args()
    result = export_feature_dictionary(args.bars, args.metadata, args.output)
    print(
        {
            "output": str(args.output),
            "features": len(result),
            "groups": result.groupby("feature_group").size().to_dict(),
        }
    )


if __name__ == "__main__":
    main()
