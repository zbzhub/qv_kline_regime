#!/usr/bin/env python3
"""Prepare/finalize the local stable-regime mirror without a read outage."""

from __future__ import annotations

import argparse
import json
import os

import psycopg

STATES = (
    "CHOPPY_DOWN",
    "CHOPPY_UP",
    "NARROW_RANGE",
    "UNILATERAL_DOWN",
    "UNILATERAL_UP",
    "WIDE_RANGE",
)


def required_dsn() -> str:
    dsn = os.environ.get("TARGET_RESULTS_ADMIN_DSN")
    if not dsn:
        raise RuntimeError("Missing TARGET_RESULTS_ADMIN_DSN")
    return dsn


def prepare(connection: psycopg.Connection) -> dict[str, object]:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS public.quant_btc_kline_regime_stable (
            as_of_date date PRIMARY KEY,
            symbol text NOT NULL DEFAULT 'BTCUSDT',
            market text NOT NULL DEFAULT 'spot',
            interval text NOT NULL DEFAULT '1d',
            open_time bigint,
            close_time bigint,
            open double precision,
            high double precision,
            low double precision,
            close double precision,
            volume double precision,
            quote_volume double precision,
            trade_count bigint,
            taker_buy_volume double precision,
            taker_buy_quote_volume double precision,
            is_closed boolean NOT NULL DEFAULT true,
            regime_state text CHECK (
                regime_state IN (
                    'CHOPPY_DOWN', 'CHOPPY_UP', 'NARROW_RANGE',
                    'UNILATERAL_DOWN', 'UNILATERAL_UP', 'WIDE_RANGE'
                )
            ),
            regime_ml text CONSTRAINT quant_btc_kline_regime_stable_ml_check CHECK (
                regime_ml IN (
                    'CHOPPY_DOWN', 'CHOPPY_UP', 'NARROW_RANGE',
                    'UNILATERAL_DOWN', 'UNILATERAL_UP', 'WIDE_RANGE'
                )
            ),
            regime_algorithm_1 text CONSTRAINT quant_btc_kline_regime_stable_algorithm_1_check CHECK (
                regime_algorithm_1 IN (
                    'CHOPPY_DOWN', 'CHOPPY_UP', 'NARROW_RANGE',
                    'UNILATERAL_DOWN', 'UNILATERAL_UP', 'WIDE_RANGE'
                )
            ),
            regime_algorithm_2 text CONSTRAINT quant_btc_kline_regime_stable_algorithm_2_check CHECK (
                regime_algorithm_2 IN (
                    'CHOPPY_DOWN', 'CHOPPY_UP', 'NARROW_RANGE',
                    'UNILATERAL_DOWN', 'UNILATERAL_UP', 'WIDE_RANGE'
                )
            ),
            regime_source text NOT NULL DEFAULT 'unassigned' CHECK (
                regime_source IN ('remote', 'manual', 'unassigned')
            ),
            annotated_by text,
            annotated_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        );
        ALTER TABLE public.quant_btc_kline_regime_stable
          ADD COLUMN IF NOT EXISTS symbol text NOT NULL DEFAULT 'BTCUSDT',
          ADD COLUMN IF NOT EXISTS market text NOT NULL DEFAULT 'spot',
          ADD COLUMN IF NOT EXISTS interval text NOT NULL DEFAULT '1d',
          ADD COLUMN IF NOT EXISTS open_time bigint,
          ADD COLUMN IF NOT EXISTS close_time bigint,
          ADD COLUMN IF NOT EXISTS open double precision,
          ADD COLUMN IF NOT EXISTS high double precision,
          ADD COLUMN IF NOT EXISTS low double precision,
          ADD COLUMN IF NOT EXISTS close double precision,
          ADD COLUMN IF NOT EXISTS volume double precision,
          ADD COLUMN IF NOT EXISTS quote_volume double precision,
          ADD COLUMN IF NOT EXISTS trade_count bigint,
          ADD COLUMN IF NOT EXISTS taker_buy_volume double precision,
          ADD COLUMN IF NOT EXISTS taker_buy_quote_volume double precision,
          ADD COLUMN IF NOT EXISTS is_closed boolean NOT NULL DEFAULT true,
          ADD COLUMN IF NOT EXISTS regime_ml text,
          ADD COLUMN IF NOT EXISTS regime_algorithm_1 text,
          ADD COLUMN IF NOT EXISTS regime_algorithm_2 text,
          ADD COLUMN IF NOT EXISTS regime_source text NOT NULL DEFAULT 'unassigned',
          ADD COLUMN IF NOT EXISTS annotated_by text,
          ADD COLUMN IF NOT EXISTS annotated_at timestamptz,
          ADD COLUMN IF NOT EXISTS created_at timestamptz NOT NULL DEFAULT now(),
          ADD COLUMN IF NOT EXISTS updated_at timestamptz NOT NULL DEFAULT now();
        ALTER TABLE public.quant_btc_kline_regime_stable
          ALTER COLUMN regime_state DROP NOT NULL;
        UPDATE public.quant_btc_kline_regime_stable
        SET regime_source = CASE
            WHEN regime_state IS NULL THEN 'unassigned'
            ELSE 'remote'
        END
        WHERE regime_source = 'unassigned';
        DO $migration$
        BEGIN
          IF NOT EXISTS (
            SELECT 1
            FROM pg_constraint
            WHERE conname = 'quant_btc_kline_regime_stable_source_check'
              AND conrelid = 'public.quant_btc_kline_regime_stable'::regclass
          ) THEN
            ALTER TABLE public.quant_btc_kline_regime_stable
              ADD CONSTRAINT quant_btc_kline_regime_stable_source_check
              CHECK (regime_source IN ('remote', 'manual', 'unassigned'));
          END IF;
        END
        $migration$;
        DO $migration$
        BEGIN
          IF NOT EXISTS (
            SELECT 1
            FROM pg_constraint
            WHERE conname = 'quant_btc_kline_regime_stable_ml_check'
              AND conrelid = 'public.quant_btc_kline_regime_stable'::regclass
          ) THEN
            ALTER TABLE public.quant_btc_kline_regime_stable
              ADD CONSTRAINT quant_btc_kline_regime_stable_ml_check
              CHECK (regime_ml IS NULL OR regime_ml IN (
                'CHOPPY_DOWN', 'CHOPPY_UP', 'NARROW_RANGE',
                'UNILATERAL_DOWN', 'UNILATERAL_UP', 'WIDE_RANGE'
              ));
          END IF;
          IF NOT EXISTS (
            SELECT 1
            FROM pg_constraint
            WHERE conname = 'quant_btc_kline_regime_stable_algorithm_1_check'
              AND conrelid = 'public.quant_btc_kline_regime_stable'::regclass
          ) THEN
            ALTER TABLE public.quant_btc_kline_regime_stable
              ADD CONSTRAINT quant_btc_kline_regime_stable_algorithm_1_check
              CHECK (regime_algorithm_1 IS NULL OR regime_algorithm_1 IN (
                'CHOPPY_DOWN', 'CHOPPY_UP', 'NARROW_RANGE',
                'UNILATERAL_DOWN', 'UNILATERAL_UP', 'WIDE_RANGE'
              ));
          END IF;
          IF NOT EXISTS (
            SELECT 1
            FROM pg_constraint
            WHERE conname = 'quant_btc_kline_regime_stable_algorithm_2_check'
              AND conrelid = 'public.quant_btc_kline_regime_stable'::regclass
          ) THEN
            ALTER TABLE public.quant_btc_kline_regime_stable
              ADD CONSTRAINT quant_btc_kline_regime_stable_algorithm_2_check
              CHECK (regime_algorithm_2 IS NULL OR regime_algorithm_2 IN (
                'CHOPPY_DOWN', 'CHOPPY_UP', 'NARROW_RANGE',
                'UNILATERAL_DOWN', 'UNILATERAL_UP', 'WIDE_RANGE'
              ));
          END IF;
        END
        $migration$;
        CREATE INDEX IF NOT EXISTS idx_quant_btc_regime_stable_unassigned
          ON public.quant_btc_kline_regime_stable (as_of_date DESC)
          WHERE regime_state IS NULL;
        COMMENT ON TABLE public.quant_btc_kline_regime_stable IS
          'BTCUSDT daily K-lines with manual, ML, and two algorithm labels; manual is the default.';
        COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_state IS
          'Default manual regime label used by the backtest framework.';
        COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_ml IS
          'Machine-learning regime label; not selected by default.';
        COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_algorithm_1 IS
          'Alternative algorithm 1 regime label; not selected by default.';
        COMMENT ON COLUMN public.quant_btc_kline_regime_stable.regime_algorithm_2 IS
          'Alternative algorithm 2 regime label; not selected by default.';
        REVOKE ALL ON public.quant_btc_kline_regime_stable FROM PUBLIC;
        GRANT SELECT ON public.quant_btc_kline_regime_stable
          TO quant_writer, quant_console_ro;
        GRANT SELECT, INSERT, UPDATE, DELETE
          ON public.quant_btc_kline_regime_stable TO quant_regime_sync;
        GRANT SELECT ON public.quant_btc_kline_regime_stable TO quant_console_auth;
        GRANT UPDATE (
          regime_state, regime_source, annotated_by, annotated_at, updated_at
        ) ON public.quant_btc_kline_regime_stable TO quant_console_auth;
        """
    )
    return {"status": "prepared", "target_table": "public.quant_btc_kline_regime_stable"}


def finalize(connection: psycopg.Connection) -> dict[str, object]:
    row_count, min_date, max_date, state_count = connection.execute(
        """
        SELECT count(*), min(as_of_date), max(as_of_date), count(DISTINCT regime_state)
        FROM public.quant_btc_kline_regime_stable
        """
    ).fetchone()
    if not row_count or state_count != len(STATES):
        raise RuntimeError(
            "Stable regime mirror must be populated with all six states before cutover"
        )
    old_kind = connection.execute(
        """
        SELECT relkind
        FROM pg_class
        WHERE oid = to_regclass('public.quant_btc_kline_regime')
        """
    ).fetchone()
    legacy_exists = connection.execute(
        "SELECT to_regclass('public.quant_btc_kline_regime_deprecated_20260811') IS NOT NULL"
    ).fetchone()[0]
    if old_kind and old_kind[0] in {"r", "p"}:
        if legacy_exists:
            raise RuntimeError("Deprecated regime table already exists; refusing to overwrite it")
        connection.execute(
            "ALTER TABLE public.quant_btc_kline_regime "
            "RENAME TO quant_btc_kline_regime_deprecated_20260811"
        )
    elif old_kind and old_kind[0] != "v":
        raise RuntimeError(f"Unexpected legacy regime relation kind: {old_kind[0]}")
    connection.execute(
        """
        CREATE OR REPLACE VIEW public.quant_btc_kline_regime AS
        SELECT as_of_date, regime_state AS stable_state
        FROM public.quant_btc_kline_regime_stable;
        COMMENT ON VIEW public.quant_btc_kline_regime IS
          'Deprecated compatibility view; new framework releases read quant_btc_kline_regime_stable.';
        REVOKE ALL ON public.quant_btc_kline_regime FROM PUBLIC;
        GRANT SELECT ON public.quant_btc_kline_regime TO quant_writer, quant_console_ro;
        """
    )
    legacy_exists = connection.execute(
        "SELECT to_regclass('public.quant_btc_kline_regime_deprecated_20260811') IS NOT NULL"
    ).fetchone()[0]
    if legacy_exists:
        connection.execute(
            """
            REVOKE ALL ON public.quant_btc_kline_regime_deprecated_20260811
              FROM PUBLIC, quant_writer, quant_console_ro, quant_regime_sync
            """
        )
    return {
        "status": "finalized",
        "target_table": "public.quant_btc_kline_regime_stable",
        "compatibility_view": "public.quant_btc_kline_regime",
        "deprecated_table": "public.quant_btc_kline_regime_deprecated_20260811",
        "rows": row_count,
        "min_date": min_date,
        "max_date": max_date,
        "state_count": state_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "finalize"))
    args = parser.parse_args()
    with psycopg.connect(required_dsn(), connect_timeout=15) as connection:
        result = prepare(connection) if args.phase == "prepare" else finalize(connection)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
