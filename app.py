from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path

import pandas as pd
import streamlit as st

from scanner import (
    StrategyError,
    fetch_all_us_tickers,
    scan_tickers,
)


EXAMPLE_STRATEGIES = {
    "Volume breakout": """volume > sma(volume, 20) * 2
and close > ma20
and obv_slope_5 >= 0""",
    "Pullback with strength": """close > ma50
and ma5 < ma10
and rsi(14) < 55
and volume > sma(volume, 20)""",
    "Near 20-day high": """close >= highest(close, 20) * 0.98
and volume > sma(volume, 20) * 1.5
and obv_slope_5 > 0""",
    "Crossed MA47 recently": """crossed_above(close, ma47, 5)
and close > ma47""",
    "Above weekly MA47": """close > wma47""",
    "Weekly MA47 cross": """weekly_close > weekly_ma47
and prev_weekly_close <= prev_weekly_ma47""",
}

DEFAULT_PARALLEL_DOWNLOADS = 12
STRATEGIES_PATH = Path(".cache/strategies.json")
IS_LOCAL_MAC = platform.system() == "Darwin" and Path("/Applications/moomoo.app").exists()


st.set_page_config(page_title="US Stock Selector", page_icon="USD", layout="wide")

st.markdown(
    """
    <style>
    :root {
        --brand-50: #E2F5FF;
        --brand-100: #CDEEFF;
        --brand-200: #8AD1F6;
        --brand-300: #41AAE2;
        --brand-400: #1A8FCD;
        --brand-500: #0077B6;
        --brand-600: #0062A3;
        --brand-700: #005091;
        --brand-800: #033A7A;
        --brand-900: #041F56;
        --ink: #152033;
        --muted: #627086;
        --line: rgba(0, 80, 145, 0.14);
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(138, 209, 246, 0.22), transparent 34rem),
            linear-gradient(180deg, #F8FCFF 0%, #FFFFFF 42%, #F7FBFE 100%);
        color: var(--ink);
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--brand-900) 0%, var(--brand-800) 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.12);
    }

    section[data-testid="stSidebar"] * {
        color: #F3FBFF !important;
    }

    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
        color: rgba(243, 251, 255, 0.72) !important;
    }

    section[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(205, 238, 255, 0.28);
        border-radius: 8px;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }

    h1 {
        color: var(--brand-900);
        font-size: 2.35rem !important;
        line-height: 1.1 !important;
        margin-bottom: 0.25rem !important;
    }

    h2, h3 {
        color: var(--brand-800);
    }

    [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }

    div[data-testid="stTextArea"] textarea,
    div[data-testid="stTextInput"] input,
    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background: rgba(255, 255, 255, 0.86);
        border: 1px solid var(--line);
        border-radius: 8px;
        box-shadow: 0 1px 2px rgba(4, 31, 86, 0.04);
    }

    div[data-testid="stTextArea"] textarea {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
        color: var(--brand-900);
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 8px;
        border: 1px solid rgba(0, 119, 182, 0.16);
        box-shadow: 0 8px 18px rgba(0, 119, 182, 0.12);
        font-weight: 700;
    }

    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, var(--brand-500), var(--brand-600));
        color: #FFFFFF;
        border: 1px solid rgba(0, 119, 182, 0.32);
    }

    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, var(--brand-400), var(--brand-500));
        color: #FFFFFF;
        border-color: var(--brand-500);
    }

    [data-testid="stAlert"] {
        border-radius: 8px;
        border: 1px solid rgba(0, 119, 182, 0.16);
    }

    [data-testid="stStatus"] {
        border-radius: 8px;
        border-color: var(--line);
        background: rgba(226, 245, 255, 0.46);
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 14px 34px rgba(4, 31, 86, 0.08);
        background: #FFFFFF;
    }

    [data-testid="stDataFrame"] [role="columnheader"] {
        background: var(--brand-50);
        color: var(--brand-900);
    }

    code {
        color: var(--brand-700);
        background: rgba(226, 245, 255, 0.72);
        border-radius: 6px;
        padding: 0.12rem 0.34rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "scan_rows" not in st.session_state:
    st.session_state["scan_rows"] = None
if "scan_errors" not in st.session_state:
    st.session_state["scan_errors"] = []
if "scan_title" not in st.session_state:
    st.session_state["scan_title"] = None
if "strategy_text" not in st.session_state:
    st.session_state["strategy_text"] = EXAMPLE_STRATEGIES["Weekly MA47 cross"]
if "strategy_name" not in st.session_state:
    st.session_state["strategy_name"] = "Weekly MA47 cross"

st.title("US Stock Selector")
st.caption("Type a Chartink-style strategy, scan US tickers, and rank the matches.")


def load_saved_strategies() -> dict[str, str]:
    if not STRATEGIES_PATH.exists():
        return {}
    try:
        with STRATEGIES_PATH.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(name): str(text) for name, text in data.items()}


def save_saved_strategies(strategies: dict[str, str]) -> None:
    STRATEGIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with STRATEGIES_PATH.open("w", encoding="utf-8") as file:
        json.dump(strategies, file, indent=2, sort_keys=True)


with st.sidebar:
    st.header("Universe")
    st.write("All US stocks")
    period = st.selectbox("History", ["6mo", "1y", "2y", "5y"], index=1)
    max_workers = DEFAULT_PARALLEL_DOWNLOADS
    use_cache = True
    auto_open_moomoo = True
    auto_search_moomoo = True
    include_etfs = False
    st.caption("Large scans can take a long time and may hit Yahoo Finance rate limits.")

    st.divider()
    st.subheader("Strategies")
    saved_strategies = load_saved_strategies()
    all_strategies = {**EXAMPLE_STRATEGIES, **saved_strategies}
    selected_strategy = st.selectbox(
        "Load strategy",
        list(all_strategies),
        index=list(all_strategies).index(st.session_state["strategy_name"])
        if st.session_state["strategy_name"] in all_strategies
        else 0,
        label_visibility="collapsed",
    )
    if selected_strategy != st.session_state["strategy_name"]:
        st.session_state["strategy_name"] = selected_strategy
        st.session_state["strategy_text"] = all_strategies[selected_strategy]

strategy = st.text_area("Strategy", key="strategy_text", height=180)
save_left, save_right = st.columns([3, 1])
with save_left:
    strategy_save_name = st.text_input("Strategy name", value=st.session_state["strategy_name"])
with save_right:
    st.write("")
    st.write("")
    save_strategy = st.button("Save", use_container_width=True)

delete_strategy = st.button("Delete saved strategy", disabled=st.session_state["strategy_name"] not in load_saved_strategies())

if save_strategy:
    name = strategy_save_name.strip()
    if not name:
        st.error("Add a strategy name before saving.")
    else:
        saved = load_saved_strategies()
        saved[name] = st.session_state["strategy_text"]
        save_saved_strategies(saved)
        st.session_state["strategy_name"] = name
        st.success(f"Saved strategy: {name}")

if delete_strategy:
    saved = load_saved_strategies()
    name = st.session_state["strategy_name"]
    if name in saved:
        del saved[name]
        save_saved_strategies(saved)
        st.session_state["strategy_name"] = "Weekly MA47 cross"
        st.session_state["strategy_text"] = EXAMPLE_STRATEGIES["Weekly MA47 cross"]
        st.success(f"Deleted strategy: {name}")
        st.rerun()

left, right = st.columns([1, 3])
with left:
    run_scan = st.button("Run scan", type="primary", use_container_width=True)
with right:
    st.write("Supported: `sma`, `ema`, `highest`, `lowest`, `rsi`, `crossed_above`, moving averages like `ma47`, and OHLCV fields.")


@st.cache_data(ttl=60 * 60)
def cached_all_us(include_funds: bool) -> list[str]:
    return fetch_all_us_tickers(include_etfs=include_funds)


@st.cache_data(ttl=15 * 60, show_spinner=False)
def cached_scan(tickers: tuple[str, ...], strategy_text: str, history_period: str, workers: int, cache_enabled: bool):
    return scan_tickers(list(tickers), strategy_text, history_period, max_workers=workers, use_cache=cache_enabled)


def get_tickers() -> list[str]:
    return cached_all_us(include_etfs)


def validate_strategy_settings(strategy_text: str, history_period: str) -> None:
    lowered = strategy_text.lower()
    weekly_ma47_fields = ("wma47", "weekly_ma47", "prev_weekly_ma47", "prev_wma47")
    if any(field in lowered for field in weekly_ma47_fields) and history_period in {"6mo", "1y"}:
        raise StrategyError("47-week MA rules need 2y or 5y history. Change History from 6mo/1y to 2y or 5y.")
    if "ma200" in lowered and history_period == "6mo":
        raise StrategyError("MA200 rules need at least 1y history. Change History to 1y, 2y, or 5y.")


def open_moomoo_for_ticker(ticker: str, search_in_app: bool = False) -> None:
    if not IS_LOCAL_MAC:
        return
    subprocess.run(["pbcopy"], input=ticker, text=True, check=False)
    subprocess.run(["open", "-a", "moomoo"], check=False)
    if search_in_app:
        script = f'''
tell application "moomoo" to activate
delay 1.2
tell application "System Events"
    keystroke "f" using command down
    delay 0.5
    keystroke "a" using command down
    delay 0.1
    keystroke "v" using command down
    delay 0.4
    key code 36
end tell
'''
        subprocess.run(["osascript", "-e", script], check=False)


def render_results() -> None:
    rows = st.session_state.get("scan_rows")
    errors = st.session_state.get("scan_errors", [])
    scan_title = st.session_state.get("scan_title")

    if rows is None:
        st.info("Choose a universe and run the scan.")
        return

    if rows:
        df = pd.DataFrame(rows)
        st.subheader(scan_title or f"{len(df)} matches")
        event = st.dataframe(
            df,
            hide_index=True,
            use_container_width=True,
            on_select="rerun",
            selection_mode="single-row",
            column_config={
                "Price": st.column_config.NumberColumn(format="$%.2f"),
                "Volume": st.column_config.NumberColumn(format="%d"),
                "Volume Ratio": st.column_config.NumberColumn(format="%.2fx"),
                "MA5": st.column_config.NumberColumn(format="$%.2f"),
                "MA10": st.column_config.NumberColumn(format="$%.2f"),
                "OBV Slope 5": st.column_config.NumberColumn(format="%.0f"),
                "Score": st.column_config.ProgressColumn(min_value=0, max_value=100),
            },
        )
        selected_rows = event.selection.rows if event.selection else []
        if selected_rows:
            selected_ticker = str(df.iloc[selected_rows[0]]["Ticker"])
            if IS_LOCAL_MAC:
                st.caption(f"Selected {selected_ticker}. The ticker is copied before moomoo opens.")
            else:
                st.caption(f"Selected {selected_ticker}. Desktop moomoo search only works when running locally on macOS.")
            if IS_LOCAL_MAC and auto_open_moomoo and st.session_state.get("last_opened_moomoo_ticker") != selected_ticker:
                open_moomoo_for_ticker(selected_ticker, auto_search_moomoo)
                st.session_state["last_opened_moomoo_ticker"] = selected_ticker
                st.toast(f"Opened moomoo and copied {selected_ticker}")
            if IS_LOCAL_MAC and st.button("Open selected in moomoo", type="secondary"):
                open_moomoo_for_ticker(selected_ticker, auto_search_moomoo)
                st.session_state["last_opened_moomoo_ticker"] = selected_ticker
        st.download_button(
            "Download CSV",
            df.to_csv(index=False),
            file_name="stock_selector_matches.csv",
            mime="text/csv",
        )
    else:
        st.warning("No stocks matched this strategy.")

    if errors:
        with st.expander(f"{len(errors)} skipped/error tickers"):
            st.code("\n".join(errors[:100]))


if run_scan:
    try:
        validate_strategy_settings(strategy, period)
        tickers = get_tickers()
        if not tickers:
            st.error("Add at least one ticker.")
            st.stop()

        total = len(cached_all_us(include_etfs))
        st.info(
            f"Scanning {len(tickers)} of {total} US listed symbols. "
            "The starter/high-interest names are prioritized first, then the rest continue alphabetically."
        )

        with st.status(f"Scanning {len(tickers)} tickers with {max_workers} parallel downloads...", expanded=False):
            matches, errors = cached_scan(tuple(tickers), strategy, period, max_workers, use_cache)

        st.session_state["scan_rows"] = [
            {
                "Ticker": match.ticker,
                "Data Date": match.data_date,
                "Price": match.price,
                "Volume": match.volume,
                "Volume Ratio": match.volume_ratio,
                "MA5": match.ma5,
                "MA10": match.ma10,
                "OBV Slope 5": match.obv_slope_5,
                "Score": match.score,
            }
            for match in matches
        ]
        st.session_state["scan_errors"] = errors
        st.session_state["scan_title"] = f"{len(matches)} matches"
    except StrategyError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Scan failed: {exc}")

render_results()
