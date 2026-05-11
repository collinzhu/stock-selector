# US Stock Selector

A small Chartink-style scanner for US stocks. Type rules such as:

```text
volume > sma(volume, 20) * 3
and ma5 < ma10
and obv_slope_5 >= 0
and close > lowest(low, 20)
```

The app downloads daily data with `yfinance`, evaluates each rule against the latest candle for every ticker, and returns the stocks that match.

Universe:

- All US stocks: NASDAQ Trader listed symbols across NASDAQ, NYSE, NYSE American, and other US listings. ETFs are excluded by default.

The app scans the full all-US stock list by default.

The scanner downloads ticker histories in parallel using 12 workers and stores fresh results in `.cache/prices`. The first scan downloads data, then later strategies reuse local files and run much faster.
For 47-week moving average rules, use **2y** or **5y** history. `6mo` and `1y` do not provide enough weekly bars for reliable 47-week crossover checks.

Strategies can be saved from the app. Saved strategies are stored locally in `.cache/strategies.json`.

## moomoo Desktop

When you click a result row, the app copies that ticker to your clipboard, activates the moomoo desktop app, and tries to search the ticker. moomoo for macOS does not expose a stock deep-link URL scheme, so this uses keyboard automation instead of a direct URL.

macOS may ask for Accessibility permission for the terminal/Python process. This uses moomoo's search shortcut and may need adjustment if your moomoo version uses a different shortcut.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Supported Rule Syntax

Fields:

- `open`, `high`, `low`, `close`, `volume`
- `ma5`, `ma10`, `ma20`, `ma47`, `ma50`, `ma200`
- `prev_close`, `prev_ma47`, `wma47`, `prev_wma47`
- `weekly_close`, `weekly_ma47`, `prev_weekly_close`, `prev_weekly_ma47`
- `obv`, `obv_slope_5`, `obv_slope_10`

Functions:

- `sma(field, days)`
- `ema(field, days)`
- `highest(field, days)`
- `lowest(field, days)`
- `rsi(days)` or `rsi(close, days)`
- `crossed_above(left, right)` or `crossed_above(left, right, days)`

Operators:

- `>`, `>=`, `<`, `<=`, `==`, `!=`
- arithmetic: `+`, `-`, `*`, `/`
- combine conditions by putting `and` at the start of a line or between comparisons.

Example: price just crossed from below to above the 47-week moving average:

```text
weekly_close > weekly_ma47
and prev_weekly_close <= prev_weekly_ma47
```

Example: price crossed above the 47-day moving average in the last 5 trading days:

```text
crossed_above(close, ma47, 5)
```

Example: price is already above the 47-week moving average:

```text
close > wma47
```

This is for research and screening only, not financial advice.
