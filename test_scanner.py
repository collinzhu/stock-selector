import pandas as pd

from scanner import add_indicators, evaluate_conditions, normalize_tickers, parse_strategy


def test_strategy_parser_and_evaluator_match_latest_row():
    data = pd.DataFrame(
        {
            "open": range(1, 41),
            "high": range(2, 42),
            "low": range(0, 40),
            "close": range(1, 41),
            "volume": [100] * 39 + [500],
        },
        index=pd.date_range("2025-01-01", periods=40, freq="D"),
    )
    history = add_indicators(data)
    conditions = parse_strategy(
        """
        volume > sma(volume, 20) * 2
        and close >= highest(close, 20)
        and obv_slope_5 >= 0
        """
    )

    mask = evaluate_conditions(history, conditions)

    assert bool(mask.iloc[-1])
    assert not bool(mask.iloc[-2])


def test_price_crossed_above_47_week_average():
    index = pd.date_range("2024-01-05", periods=351, freq="D")
    close = [100.0] * 344 + [99.0] * 6 + [101.0]
    data = pd.DataFrame(
        {
            "open": close,
            "high": [price + 1 for price in close],
            "low": [price - 1 for price in close],
            "close": close,
            "volume": [100_000] * len(close),
        },
        index=index,
    )
    history = add_indicators(data)
    conditions = parse_strategy(
        """
        weekly_close > weekly_ma47
        and prev_weekly_close <= prev_weekly_ma47
        """
    )

    mask = evaluate_conditions(history, conditions)

    assert bool(mask.iloc[-1])
    assert not bool(mask.iloc[-2])


def test_recent_crossed_above_daily_ma():
    index = pd.date_range("2025-01-01", periods=70, freq="D")
    close = [100.0] * 65 + [99.0, 101.0, 102.0, 103.0, 104.0]
    data = pd.DataFrame(
        {
            "open": close,
            "high": [price + 1 for price in close],
            "low": [price - 1 for price in close],
            "close": close,
            "volume": [100_000] * len(close),
        },
        index=index,
    )
    history = add_indicators(data)
    conditions = parse_strategy("crossed_above(close, ma47, 5)")

    mask = evaluate_conditions(history, conditions)

    assert bool(mask.iloc[-1])


def test_normalize_tickers_deduplicates_and_converts_yahoo_symbols():
    assert normalize_tickers("brk.b, AAPL aapl") == ["BRK-B", "AAPL"]
