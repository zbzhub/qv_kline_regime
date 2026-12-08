from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SegmentFold:
    name: str
    train_segments: tuple[int, ...]
    validation_segments: tuple[int, ...]


@dataclass(frozen=True)
class SegmentSplit:
    folds: tuple[SegmentFold, ...]
    pretest_segments: tuple[int, ...]
    test_segments: tuple[int, ...]
    test_start: pd.Timestamp


def segment_table(frame: pd.DataFrame) -> pd.DataFrame:
    table = (
        frame.groupby("segment_id", sort=True)
        .agg(
            start=("date", "min"),
            end=("date", "max"),
            regime=("regime_code", "first"),
            days=("date", "size"),
        )
        .reset_index()
    )
    return table.sort_values("start").reset_index(drop=True)


def build_segment_split(
    frame: pd.DataFrame,
    test_date_hint: str = "2025-06-25",
    validation_folds: int = 3,
    validation_segments: int = 12,
    minimum_train_segments: int = 24,
) -> SegmentSplit:
    table = segment_table(frame)
    hint = pd.Timestamp(test_date_hint)
    containing = table.loc[(table["start"] <= hint) & (table["end"] >= hint)]
    if not containing.empty:
        test_first_index = int(containing.index[0])
    else:
        candidates = table.index[table["start"] >= hint]
        if len(candidates) == 0:
            raise ValueError("No complete segment at or after requested test date")
        test_first_index = int(candidates[0])

    pretest = table.iloc[:test_first_index]
    test = table.iloc[test_first_index:]
    required = minimum_train_segments + validation_folds * validation_segments
    if len(pretest) < required:
        raise ValueError(
            f"Need at least {required} pre-test segments, found {len(pretest)}. "
            "Reduce folds/block size only with an explicit methodology change."
        )

    folds: list[SegmentFold] = []
    validation_end = len(pretest)
    for reverse_index in range(validation_folds):
        validation_start = validation_end - validation_segments
        train_ids = tuple(int(value) for value in pretest.iloc[:validation_start]["segment_id"])
        validation_ids = tuple(
            int(value) for value in pretest.iloc[validation_start:validation_end]["segment_id"]
        )
        folds.append(
            SegmentFold(
                name=f"fold_{validation_folds - reverse_index}",
                train_segments=train_ids,
                validation_segments=validation_ids,
            )
        )
        validation_end = validation_start
    folds.reverse()

    return SegmentSplit(
        folds=tuple(folds),
        pretest_segments=tuple(int(value) for value in pretest["segment_id"]),
        test_segments=tuple(int(value) for value in test["segment_id"]),
        test_start=pd.Timestamp(test.iloc[0]["start"]),
    )


def assert_no_segment_overlap(split: SegmentSplit) -> None:
    for fold in split.folds:
        overlap = set(fold.train_segments).intersection(fold.validation_segments)
        if overlap:
            raise AssertionError(f"{fold.name} has overlapping segments: {sorted(overlap)}")
    if set(split.pretest_segments).intersection(split.test_segments):
        raise AssertionError("Pre-test and test segments overlap")
