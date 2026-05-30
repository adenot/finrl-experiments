"""Walk-forward window iterator over the BTC/ETH dataset.

Yields rolling (train_df, test_df) tuples so a model can be retrained on
each window's training segment and backtested only on its corresponding
out-of-sample test segment. Concatenating per-window test segments gives
a single OOS-over-the-whole-period equity curve — the only honest test
of generalization.

Default cadence (matches ROADMAP 0.3): train on 2 years, test on the
following 6 months, step forward 6 months. From 2021-01 → 2026-02 this
produces ~7 windows.
"""

from __future__ import annotations

import pandas as pd
from typing import Iterator


def iter_windows(
    df: pd.DataFrame,
    train_years: int = 2,
    test_months: int = 6,
    step_months: int = 6,
    expanding: bool = False,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Yield (train_df, test_df) rolling windows over ``df['date']``.

    Both segments contain whole rows from ``df`` (preserves all tickers per
    date). Iteration stops once the test segment would extend past the last
    available date.

    ``expanding`` (E.27): when True the training segment is pinned to start at
    the first available date and grows to the test boundary each fold, so each
    model trains on *all* prior history rather than a fixed ``train_years``
    window. The **test schedule is identical** to the fixed-window run with the
    same ``train_years`` (the first test still starts at first+train_years and
    rolls by ``step_months``), so an expanding run is directly comparable to its
    fixed counterpart on the same OOS chain — only the training data differs.
    Targets the data-scarcity root cause of the regime fragility (E.18/E.25/E.26).
    """
    dates = pd.to_datetime(sorted(df["date"].unique()))
    if len(dates) == 0:
        return

    first = dates.min()
    last = dates.max()

    train_offset = pd.DateOffset(years=train_years)
    test_offset = pd.DateOffset(months=test_months)
    step_offset = pd.DateOffset(months=step_months)

    # roll_start sets the test schedule (rolls by step). The training segment
    # ends at the test boundary; its start is `first` (expanding) or rolls too.
    roll_start = pd.Timestamp(first)
    while True:
        test_start = roll_start + train_offset
        test_end = test_start + test_offset

        if test_start > last:
            return

        train_start = pd.Timestamp(first) if expanding else roll_start
        train_end = test_start

        # Cap test_end to the data we have, so the final window can be
        # partial rather than dropped entirely.
        effective_test_end = min(test_end, last + pd.Timedelta(days=1))

        train_mask = (df["date"] >= train_start.strftime("%Y-%m-%d")) & \
                     (df["date"] < train_end.strftime("%Y-%m-%d"))
        test_mask = (df["date"] >= test_start.strftime("%Y-%m-%d")) & \
                    (df["date"] < effective_test_end.strftime("%Y-%m-%d"))

        train_df = df[train_mask].copy()
        test_df = df[test_mask].copy()

        # Skip degenerate windows (env needs >= ~lookback+2 rows to step).
        if len(train_df["date"].unique()) >= 30 and len(test_df["date"].unique()) >= 5:
            yield train_df, test_df

        roll_start = roll_start + step_offset
