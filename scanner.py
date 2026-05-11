from __future__ import annotations

import ast
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import requests
import yfinance as yf


DEFAULT_TICKERS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "META",
    "GOOGL",
    "GOOG",
    "BRK-B",
    "LLY",
    "AVGO",
    "JPM",
    "TSLA",
    "UNH",
    "XOM",
    "V",
    "MA",
    "COST",
    "HD",
    "PG",
    "NFLX",
    "AMD",
    "CRM",
    "ADBE",
    "WMT",
    "BAC",
    "KO",
    "PEP",
    "TMO",
    "LIN",
    "CSCO",
    "ORCL",
    "WULF",
    "LUNR",
    "PLTR",
    "SMCI",
    "MSTR",
    "COIN",
    "HOOD",
    "SOFI",
]

CACHE_DIR = Path(".cache/prices")
CACHE_MAX_AGE = timedelta(hours=12)


class StrategyError(ValueError):
    pass


@dataclass(frozen=True)
class ScanMatch:
    ticker: str
    data_date: str
    price: float
    volume: int
    volume_ratio: float
    ma5: float
    ma10: float
    obv_slope_5: float
    score: int


@dataclass(frozen=True)
class ScanResult:
    match: ScanMatch | None
    error: str | None


def fetch_sp500_tickers() -> list[str]:
    tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
    tickers = tables[0]["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
    return sorted(tickers)


def fetch_all_us_tickers(include_etfs: bool = False) -> list[str]:
    nasdaq = _read_symbol_directory("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt")
    other = _read_symbol_directory("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt")

    nasdaq = nasdaq[nasdaq["Symbol"].ne("File Creation Time")]
    other = other[other["ACT Symbol"].ne("File Creation Time")]

    nasdaq = nasdaq[nasdaq["Test Issue"].eq("N")]
    other = other[other["Test Issue"].eq("N")]
    if not include_etfs:
        nasdaq = nasdaq[nasdaq["ETF"].eq("N")]
        other = other[other["ETF"].eq("N")]
        excluded = r"\b(?:ETF|ETN|Fund|Trust|Warrant|Warrants|Right|Rights|Unit|Units|Note|Notes|Preferred)\b"
        nasdaq = nasdaq[~nasdaq["Security Name"].str.contains(excluded, case=False, na=False, regex=True)]
        other = other[~other["Security Name"].str.contains(excluded, case=False, na=False, regex=True)]

    tickers = pd.concat([nasdaq["Symbol"], other["ACT Symbol"]], ignore_index=True)
    tickers = tickers.dropna().astype(str).str.strip().str.replace(".", "-", regex=False)
    tickers = tickers[tickers.str.match(r"^[A-Z][A-Z0-9-]*$")]
    all_tickers = sorted(dict.fromkeys(tickers.tolist()))
    starter_first = [ticker for ticker in DEFAULT_TICKERS if ticker in all_tickers]
    rest = [ticker for ticker in all_tickers if ticker not in starter_first]
    return starter_first + rest


def _read_symbol_directory(url: str) -> pd.DataFrame:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return pd.read_csv(StringIO(response.text), sep="|", dtype=str)


def normalize_tickers(raw: str) -> list[str]:
    tickers = [item.strip().upper().replace(".", "-") for item in re.split(r"[\s,]+", raw) if item.strip()]
    return list(dict.fromkeys(tickers))


def download_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    data = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=False)
    return normalize_history(data, ticker)


def normalize_history(data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if data.empty:
        return data
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.rename(columns={column: column.lower().replace(" ", "_") for column in data.columns})
    required = ["open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise StrategyError(f"{ticker}: missing columns: {', '.join(missing)}")
    return add_indicators(data[required].dropna())


def download_histories(
    tickers: list[str],
    period: str,
    max_workers: int,
    batch_size: int = 500,
    use_cache: bool = True,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    histories: dict[str, pd.DataFrame] = {}
    errors: list[str] = []
    tickers_to_download = tickers

    if use_cache:
        histories, cache_errors = read_cached_histories(tickers, period, max_workers=max_workers)
        errors.extend(cache_errors)
        tickers_to_download = [ticker for ticker in tickers if ticker not in histories]

    for batch in _chunks(tickers_to_download, batch_size):
        data = yf.download(
            batch,
            period=period,
            interval="1d",
            progress=False,
            auto_adjust=False,
            group_by="ticker",
            threads=max_workers,
        )
        if data.empty:
            errors.extend(f"{ticker}: no data returned" for ticker in batch)
            continue

        for ticker in batch:
            try:
                raw = extract_ticker_history(data, ticker)
                history = normalize_history(raw, ticker)
                histories[ticker] = history
                if use_cache and not history.empty:
                    write_cached_history(ticker, period, history)
            except Exception as exc:
                errors.append(f"{ticker}: {exc}")

    return histories, errors


def read_cached_histories(tickers: list[str], period: str, max_workers: int) -> tuple[dict[str, pd.DataFrame], list[str]]:
    histories: dict[str, pd.DataFrame] = {}
    errors: list[str] = []
    worker_count = max(1, min(max_workers, 32, len(tickers) or 1))

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(read_cached_history, ticker, period): ticker
            for ticker in tickers
        }
        for future in as_completed(futures):
            ticker = futures[future]
            try:
                history = future.result()
                if history is not None:
                    histories[ticker] = history
            except Exception as exc:
                errors.append(f"{ticker}: could not read cached data: {exc}")

    return histories, errors


def read_cached_history(ticker: str, period: str) -> pd.DataFrame | None:
    path = cache_path(ticker, period)
    if not path.exists():
        return None
    if datetime.now() - datetime.fromtimestamp(path.stat().st_mtime) > CACHE_MAX_AGE:
        return None
    return pd.read_parquet(path)


def write_cached_history(ticker: str, period: str, history: pd.DataFrame) -> None:
    path = cache_path(ticker, period)
    path.parent.mkdir(parents=True, exist_ok=True)
    history.to_parquet(path)


def cache_path(ticker: str, period: str) -> Path:
    safe_ticker = ticker.replace("/", "-")
    return CACHE_DIR / period / f"{safe_ticker}.parquet"


def extract_ticker_history(data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if not isinstance(data.columns, pd.MultiIndex):
        return data.copy()

    if ticker in data.columns.get_level_values(0):
        return data[ticker].copy()
    if ticker in data.columns.get_level_values(1):
        return data.xs(ticker, axis=1, level=1).copy()
    return pd.DataFrame()


def _chunks(items: list[str], size: int):
    for index in range(0, len(items), size):
        yield items[index : index + size]


def add_indicators(data: pd.DataFrame) -> pd.DataFrame:
    df = data.copy()
    for window in (5, 10, 20, 47, 50, 200):
        df[f"ma{window}"] = df["close"].rolling(window).mean()

    df["prev_close"] = df["close"].shift(1)
    for window in (5, 10, 20, 47, 50, 200):
        df[f"prev_ma{window}"] = df[f"ma{window}"].shift(1)

    weekly_close = df["close"].resample("W-FRI").last()
    weekly_ma47 = weekly_close.rolling(47).mean()
    weekly_features = pd.DataFrame(
        {
            "weekly_close": weekly_close,
            "weekly_ma47": weekly_ma47,
            "prev_weekly_close": weekly_close.shift(1),
            "prev_weekly_ma47": weekly_ma47.shift(1),
        }
    )
    weekly_features = weekly_features.reindex(df.index, method="ffill")
    for column in weekly_features.columns:
        df[column] = weekly_features[column]
    df["wma47"] = weekly_ma47.reindex(df.index, method="ffill")
    df["prev_wma47"] = df["wma47"].shift(1)

    direction = np.sign(df["close"].diff()).fillna(0)
    df["obv"] = (direction * df["volume"]).cumsum()
    df["obv_slope_5"] = df["obv"].diff(5) / 5
    df["obv_slope_10"] = df["obv"].diff(10) / 10
    df["volume_ratio"] = df["volume"] / df["volume"].rolling(20).mean()
    return df


def scan_tickers(
    tickers: list[str],
    strategy: str,
    period: str = "1y",
    max_workers: int = 8,
    use_cache: bool = True,
) -> tuple[list[ScanMatch], list[str]]:
    conditions = parse_strategy(strategy)
    matches: list[ScanMatch] = []
    histories, errors = download_histories(tickers, period, max_workers=max_workers, use_cache=use_cache)

    for ticker in tickers:
        history = histories.get(ticker)
        if history is None:
            continue
        result = scan_history(ticker, history, conditions)
        if result.match is not None:
            matches.append(result.match)
        if result.error is not None:
            errors.append(result.error)

    return sorted(matches, key=lambda item: item.score, reverse=True), sorted(errors)


def scan_history(ticker: str, history: pd.DataFrame, conditions: list[str]) -> ScanResult:
    try:
        if len(history) < 30:
            return ScanResult(None, f"{ticker}: not enough price history")

        mask = evaluate_conditions(history, conditions)
        latest = history.iloc[-1]
        if bool(mask.iloc[-1]) and not _row_has_nan(latest, ["close", "volume", "ma5", "ma10", "obv_slope_5"]):
            return ScanResult(
                ScanMatch(
                    ticker=ticker,
                    data_date=str(history.index[-1].date()),
                    price=float(latest["close"]),
                    volume=int(latest["volume"]),
                    volume_ratio=float(latest.get("volume_ratio", math.nan)),
                    ma5=float(latest["ma5"]),
                    ma10=float(latest["ma10"]),
                    obv_slope_5=float(latest["obv_slope_5"]),
                    score=score_stock(history),
                ),
                None,
            )
        return ScanResult(None, None)
    except Exception as exc:
        return ScanResult(None, f"{ticker}: {exc}")


def parse_strategy(strategy: str) -> list[str]:
    cleaned = []
    for line in strategy.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = re.sub(r"^(and|where)\s+", "", line, flags=re.IGNORECASE)
        cleaned.append(line)

    if not cleaned:
        raise StrategyError("Add at least one strategy condition.")

    conditions: list[str] = []
    for line in cleaned:
        parts = re.split(r"\s+and\s+", line, flags=re.IGNORECASE)
        conditions.extend(part.strip() for part in parts if part.strip())
    return conditions


def evaluate_conditions(df: pd.DataFrame, conditions: list[str]) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for condition in conditions:
        try:
            tree = ast.parse(condition, mode="eval")
        except SyntaxError as exc:
            raise StrategyError(f"Could not parse condition '{condition}': {exc.msg}") from exc

        result = _eval_node(tree.body, df)
        if not isinstance(result, pd.Series) or result.dtype != bool:
            raise StrategyError(f"Condition must return true/false values: {condition}")
        mask = mask & result.fillna(False)
    return mask


def _eval_node(node: ast.AST, df: pd.DataFrame):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)

    if isinstance(node, ast.Name):
        name = node.id.lower()
        if name not in df.columns:
            raise StrategyError(f"Unknown field '{node.id}'")
        return df[name]

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_node(node.operand, df)

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, df)
        right = _eval_node(node.right, df)
        operations: dict[type[ast.operator], Callable] = {
            ast.Add: lambda a, b: a + b,
            ast.Sub: lambda a, b: a - b,
            ast.Mult: lambda a, b: a * b,
            ast.Div: lambda a, b: a / b,
        }
        for op_type, func in operations.items():
            if isinstance(node.op, op_type):
                return func(left, right)
        raise StrategyError("Unsupported arithmetic operator")

    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, df)
        result = pd.Series(True, index=df.index)
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval_node(comparator, df)
            result = result & _compare(left, right, op)
            left = right
        return result

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise StrategyError("Unsupported function call")
        name = node.func.id.lower()
        args = [_eval_node(arg, df) for arg in node.args]
        return _call_function(name, args, df)

    raise StrategyError(f"Unsupported expression: {ast.dump(node, include_attributes=False)}")


def _compare(left, right, op: ast.cmpop) -> pd.Series:
    if isinstance(op, ast.Gt):
        return left > right
    if isinstance(op, ast.GtE):
        return left >= right
    if isinstance(op, ast.Lt):
        return left < right
    if isinstance(op, ast.LtE):
        return left <= right
    if isinstance(op, ast.Eq):
        return left == right
    if isinstance(op, ast.NotEq):
        return left != right
    raise StrategyError("Unsupported comparison operator")


def _call_function(name: str, args: list, df: pd.DataFrame):
    if name in {"sma", "ema", "highest", "lowest"}:
        if len(args) != 2:
            raise StrategyError(f"{name}() expects field and days")
        series = _expect_series(args[0], name)
        window = _expect_window(args[1], name)
        if name == "sma":
            return series.rolling(window).mean()
        if name == "ema":
            return series.ewm(span=window, adjust=False).mean()
        if name == "highest":
            return series.rolling(window).max()
        return series.rolling(window).min()

    if name == "rsi":
        if len(args) == 1:
            series = df["close"]
            window = _expect_window(args[0], name)
        elif len(args) == 2:
            series = _expect_series(args[0], name)
            window = _expect_window(args[1], name)
        else:
            raise StrategyError("rsi() expects days or field and days")
        return _rsi(series, window)

    if name == "crossed_above":
        if len(args) not in {2, 3}:
            raise StrategyError("crossed_above() expects left, right, and optional days")
        left = _expect_series(args[0], name)
        right = _expect_series(args[1], name)
        days = _expect_window(args[2], name) if len(args) == 3 else 1
        crossed = (left > right) & (left.shift(1) <= right.shift(1))
        return crossed.rolling(days).max().fillna(False).astype(bool)

    raise StrategyError(f"Unsupported function '{name}'")


def _expect_series(value, function_name: str) -> pd.Series:
    if not isinstance(value, pd.Series):
        raise StrategyError(f"{function_name}() first argument must be a field")
    return value


def _expect_window(value, function_name: str) -> int:
    if not isinstance(value, (int, float)) or int(value) != value or value <= 0:
        raise StrategyError(f"{function_name}() window must be a positive whole number")
    return int(value)


def _rsi(series: pd.Series, window: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _row_has_nan(row: pd.Series, columns: list[str]) -> bool:
    return any(pd.isna(row[column]) for column in columns)


def score_stock(df: pd.DataFrame) -> int:
    latest = df.iloc[-1]
    score = 0
    if latest["close"] > latest["ma20"]:
        score += 20
    if latest["ma5"] > latest["ma10"]:
        score += 15
    if latest["volume_ratio"] >= 2:
        score += 20
    elif latest["volume_ratio"] >= 1.5:
        score += 10
    if latest["obv_slope_5"] > 0:
        score += 20
    if len(df) >= 21 and latest["close"] >= df["close"].tail(20).max() * 0.98:
        score += 15
    return min(score, 100)
