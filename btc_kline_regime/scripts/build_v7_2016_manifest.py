from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "manual_labels" / "v7_manual_segments_2021.csv"
TARGET = ROOT / "manual_labels" / "v7_manual_segments_2016.csv"


# These boundaries were reviewed as whole-chart visual phases. V3 turning points are
# used as navigation aids only; the V7 state and any merged boundary are authored here.
PREFIX_SEGMENTS = [
    (
        "2016-01-01",
        "2016-02-21",
        "WIDE_RANGE",
        0.88,
        "年初在大区间内多次急涨急跌，价格往返充分且方向不连续",
    ),
    ("2016-02-22", "2016-03-05", "NARROW_RANGE", 0.87, "大幅波动后短期收敛在紧凑区间内横向整理"),
    (
        "2016-03-06",
        "2016-04-26",
        "CHOPPY_UP",
        0.89,
        "低点逐步抬高并震荡上行，途中回撤明显但整体重心上移",
    ),
    ("2016-04-27", "2016-05-19", "NARROW_RANGE", 0.91, "突破前价格长期压缩在窄幅平台内"),
    (
        "2016-05-20",
        "2016-06-16",
        "UNILATERAL_UP",
        0.97,
        "平台突破后连续快速拉升，累计幅度大且回撤较浅",
    ),
    (
        "2016-06-17",
        "2016-08-27",
        "CHOPPY_DOWN",
        0.90,
        "高点后重心持续下移，期间多次反弹但未恢复前高",
    ),
    ("2016-08-28", "2016-09-22", "NARROW_RANGE", 0.90, "下跌结束后在有限价格带内低波动整理"),
    (
        "2016-09-23",
        "2017-01-04",
        "CHOPPY_UP",
        0.93,
        "长期震荡抬升并在年末加速，上行过程仍包含多轮整理",
    ),
    (
        "2017-01-05",
        "2017-03-03",
        "WIDE_RANGE",
        0.88,
        "高位急跌后完全修复并创新高，形成大幅双向往返",
    ),
    ("2017-03-04", "2017-03-24", "CHOPPY_DOWN", 0.89, "阶段高点后连续回落，幅度尚未达到强单边层级"),
    ("2017-03-25", "2017-06-11", "UNILATERAL_UP", 0.97, "突破后连续跨越多个价格平台，累计涨幅巨大"),
    ("2017-06-12", "2017-07-16", "CHOPPY_DOWN", 0.91, "高点回撤并反复下探，反弹未改变下行重心"),
    (
        "2017-07-17",
        "2017-09-01",
        "UNILATERAL_UP",
        0.96,
        "低点后快速持续拉升，回撤有限并大幅刷新高点",
    ),
    (
        "2017-09-02",
        "2017-09-14",
        "CHOPPY_DOWN",
        0.91,
        "阶段高点后快速回落但单向幅度未达到强趋势门槛",
    ),
    (
        "2017-09-15",
        "2017-12-16",
        "UNILATERAL_UP",
        0.99,
        "大级别连续加速上涨，累计涨幅和趋势强度极高",
    ),
    (
        "2017-12-17",
        "2018-03-04",
        "CHOPPY_DOWN",
        0.94,
        "历史高点后总体重心显著下移，期间包含数次大幅反弹",
    ),
    (
        "2018-03-05",
        "2018-04-06",
        "UNILATERAL_DOWN",
        0.94,
        "反弹结束后持续破位下跌，回升不足以改变主导方向",
    ),
    (
        "2018-04-07",
        "2018-05-05",
        "UNILATERAL_UP",
        0.93,
        "低位快速连续修复，最大上行幅度达到强单边层级",
    ),
    (
        "2018-05-06",
        "2018-06-28",
        "UNILATERAL_DOWN",
        0.96,
        "高点后持续跌破平台，累计下行幅度达到强单边层级",
    ),
    (
        "2018-06-29",
        "2018-07-24",
        "CHOPPY_UP",
        0.90,
        "阶段低点后震荡修复，整体上行但幅度低于强单边门槛",
    ),
    ("2018-07-25", "2018-09-25", "CHOPPY_DOWN", 0.89, "反弹高点后缓慢下移，过程反复且缺少连续加速"),
    ("2018-09-26", "2018-11-11", "NARROW_RANGE", 0.94, "波动持续压缩并形成长期窄幅平台"),
    ("2018-11-12", "2018-11-26", "UNILATERAL_DOWN", 0.98, "窄幅平台破位后连续快速下跌，回撤极少"),
    (
        "2018-11-27",
        "2019-01-26",
        "WIDE_RANGE",
        0.90,
        "新低附近多次大幅反弹和回落，整体缺少持续方向",
    ),
    ("2019-01-27", "2019-02-07", "NARROW_RANGE", 0.91, "低位波动明显收敛并维持紧凑横盘"),
    ("2019-02-08", "2019-03-04", "WIDE_RANGE", 0.86, "短期突破后多次上下往返，区间宽度明显扩大"),
    ("2019-03-05", "2019-04-01", "CHOPPY_UP", 0.88, "低点逐步抬高并震荡上行，为后续突破积累趋势"),
    ("2019-04-02", "2019-06-26", "UNILATERAL_UP", 0.98, "平台突破后持续加速并跨越多个价格层级"),
    (
        "2019-06-27",
        "2019-10-27",
        "WIDE_RANGE",
        0.92,
        "高位大幅回落与急速修复交替出现，双向波动主导",
    ),
    ("2019-10-28", "2019-12-17", "CHOPPY_DOWN", 0.91, "消息拉升结束后重心逐级下移，途中反弹较多"),
    (
        "2019-12-18",
        "2020-02-14",
        "CHOPPY_UP",
        0.91,
        "阶段低点后震荡修复并持续抬高，但路径存在多次回撤",
    ),
    (
        "2020-02-15",
        "2020-03-12",
        "UNILATERAL_DOWN",
        0.99,
        "风险事件驱动连续崩跌，累计跌幅和速度均达到强单边层级",
    ),
    ("2020-03-13", "2020-03-29", "WIDE_RANGE", 0.94, "暴跌后出现剧烈修复和再次回落，双向振幅极大"),
    (
        "2020-03-30",
        "2020-08-17",
        "CHOPPY_UP",
        0.94,
        "低点后长期台阶式恢复，累计涨幅大但包含多个整理平台",
    ),
    ("2020-08-18", "2020-09-08", "CHOPPY_DOWN", 0.91, "阶段高点后快速回落并形成更低重心"),
    ("2020-09-09", "2020-10-10", "CHOPPY_UP", 0.88, "回落后逐步修复并震荡抬升至突破前沿"),
    (
        "2020-10-11",
        "2021-01-08",
        "UNILATERAL_UP",
        0.98,
        "突破后持续加速上涨并跨越多个价格平台，回撤总体有限",
    ),
]


def main() -> int:
    existing = pd.read_csv(SOURCE)
    existing = existing.loc[existing["end_date"] >= "2021-01-09"].copy()
    prefix = pd.DataFrame(
        PREFIX_SEGMENTS,
        columns=["start_date", "end_date", "state", "confidence", "visual_rationale"],
    )
    combined = pd.concat(
        [prefix, existing.drop(columns=["segment_id"])],
        ignore_index=True,
    )
    combined.insert(0, "segment_id", range(1, len(combined) + 1))
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(TARGET, index=False, encoding="utf-8-sig")
    print(f"wrote {len(combined)} V7 segments to {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
