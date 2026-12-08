"""Compare two regime history CSV files for a controlled model upgrade."""

from __future__ import annotations

import argparse
import json

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--sample-size", type=int, default=20)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    baseline = _load(args.baseline)
    candidate = _load(args.candidate)
    joined = baseline.merge(
        candidate,
        on="as_of_time",
        how="inner",
        suffixes=("_baseline", "_candidate"),
        validate="one_to_one",
    )
    stable_changed = joined["stable_state_baseline"] != joined["stable_state_candidate"]
    raw_changed = joined["raw_state_baseline"] != joined["raw_state_candidate"]
    transition_rule_column = (
        "transition_rule_candidate"
        if "transition_rule_candidate" in joined.columns
        else "transition_rule"
    )
    samples = joined.loc[
        stable_changed,
        [
            "as_of_time",
            "stable_state_baseline",
            "stable_state_candidate",
            "raw_state_baseline",
            "raw_state_candidate",
            "change_reason_candidate",
            transition_rule_column,
        ],
    ].rename(columns={transition_rule_column: "transition_rule_candidate"}).head(
        args.sample_size
    )
    samples["as_of_time"] = samples["as_of_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "baseline_rows": len(baseline),
        "candidate_rows": len(candidate),
        "overlap_rows": len(joined),
        "stable_state_changed_rows": int(stable_changed.sum()),
        "raw_state_changed_rows": int(raw_changed.sum()),
        "baseline_switches": _switch_stats(baseline),
        "candidate_switches": _switch_stats(candidate),
        "stable_change_samples": samples.to_dict(orient="records"),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _load(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["as_of_time"] = pd.to_datetime(frame["as_of_time"], utc=True)
    return frame.sort_values("as_of_time", kind="stable").reset_index(drop=True)


def _switch_stats(frame: pd.DataFrame) -> dict[str, int]:
    state = frame["stable_state"].astype(str)
    run_ids = state.ne(state.shift()).cumsum()
    run_lengths = frame.groupby(run_ids, sort=False).size()
    return {
        "switches": int(state.ne(state.shift()).sum() - 1),
        "one_day_runs": int((run_lengths == 1).sum()),
        "two_day_runs": int((run_lengths == 2).sum()),
        "runs_at_most_two_days": int((run_lengths <= 2).sum()),
    }


if __name__ == "__main__":
    raise SystemExit(main())
