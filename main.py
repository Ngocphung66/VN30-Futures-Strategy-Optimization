from __future__ import annotations

"""

--------------
1. Put this file anywhere on your computer.
2. Optional: place VN30F1M_5m_data.csv in the same folder.
3. Run: python main.py
4. If the CSV is missing, the script downloads 5-minute data from DNSE automatically.
5. Results are written to VN30_research_outputs beside this file.

VN30 futures mean-reversion research pipeline using one standalone Python file
and 5-minute OHLCV input.

Research sequence
-----------------
1. Baseline in-sample backtest on 2023 with fixed parameters.
2. Optuna optimization on 2023 only across 5m/15m/30m/1h.
3. Final untouched out-of-sample backtest from 2024-01-01 to 2026-01-01.

The code does not hard-code any performance result. Every metric is calculated
from the supplied data and explicit transaction-cost assumptions.
"""

import argparse
import json
import math
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import subprocess
import sys


def _ensure_dependencies() -> None:
    """Install required packages automatically when they are missing."""
    packages = {
        "numpy": "numpy",
        "pandas": "pandas",
        "requests": "requests",
        "matplotlib": "matplotlib",
        "optuna": "optuna",
    }
    missing = []
    for module_name, package_name in packages.items():
        try:
            __import__(module_name)
        except ImportError:
            missing.append(package_name)
    if missing:
        print("[SETUP] Installing missing packages:", ", ".join(missing))
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", *missing]
        )


_ensure_dependencies()

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import requests
from optuna.importance import get_param_importances

warnings.filterwarnings("ignore", category=RuntimeWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

VN_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
TIMEFRAME_MAP = {
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "60min",
    "5min": "5min",
    "15min": "15min",
    "30min": "30min",
    "60min": "60min",
}

# ===========================================================================
# USER SETTINGS — edit only this section when needed
# ===========================================================================
SYMBOL = "VN30F1M"
DATA_FILE_NAME = "VN30F1M_5m_data.csv"
OUTPUT_FOLDER_NAME = "VN30_research_outputs"
DOWNLOAD_START = "01/01/2023"
DOWNLOAD_END = "01/01/2026"
OPTUNA_TRIALS = 100
RANDOM_SEED = 42

IN_SAMPLE_START = "2023-01-01"
IN_SAMPLE_END = "2023-12-31"       # exclusive
OUT_OF_SAMPLE_START = "2024-01-01"
OUT_OF_SAMPLE_END = "2026-01-01"   # exclusive

# Default strategy for the 2023 baseline. Raw data remain 5-minute bars.
BASELINE_TIMEFRAME = "15m"
BASELINE_BB_PERIOD = 20
BASELINE_BB_STD = 1.8
BASELINE_RSI_PERIOD = 13
BASELINE_RSI_OVERSOLD = 30
BASELINE_RSI_OVERBOUGHT = 70
BASELINE_ATR_PERIOD = 14
BASELINE_TP_ATR = 4.0
BASELINE_SL_ATR = 1.0
BASELINE_MAX_HOLDING_BARS = 8

# Execution assumptions.
INITIAL_CAPITAL_VND = 100_000_000.0
CONTRACT_MULTIPLIER_VND = 100_000.0
CONTRACTS = 1
FEE_PER_SIDE_VND = 3_000.0
SLIPPAGE_POINTS_PER_SIDE = 0.10

# Session definitions used for filtering and session-aware resampling.
SESSIONS = [
    {"name": "morning", "start": "08:45", "end": "11:30"},
    {"name": "afternoon", "start": "13:00", "end": "14:45"},
]

CONFIG: dict[str, Any] = {
    "research": {
        "title": "Parameter Optimization and Out-of-Sample Validation of a Mean-Reversion Strategy in VN30 Index Futures",
        "in_sample_start": IN_SAMPLE_START,
        "in_sample_end": IN_SAMPLE_END,
        "out_of_sample_start": OUT_OF_SAMPLE_START,
        "out_of_sample_end": OUT_OF_SAMPLE_END,
    },
    "paths": {"output_dir": OUTPUT_FOLDER_NAME},
    "data": {
        "local_path": DATA_FILE_NAME,
        "symbol": SYMBOL,
        "source_interval": "5",
        "download_start": DOWNLOAD_START,
        "download_end": DOWNLOAD_END,
        "request_delay_seconds": 0.40,
        "chunk_days": 7,
        "max_retries": 4,
        "sessions": SESSIONS,
    },
    "baseline": {
        "timeframe": BASELINE_TIMEFRAME,
        "bb_period": BASELINE_BB_PERIOD,
        "bb_std": BASELINE_BB_STD,
        "rsi_period": BASELINE_RSI_PERIOD,
        "rsi_oversold": BASELINE_RSI_OVERSOLD,
        "rsi_overbought": BASELINE_RSI_OVERBOUGHT,
        "atr_period": BASELINE_ATR_PERIOD,
        "tp_atr": BASELINE_TP_ATR,
        "sl_atr": BASELINE_SL_ATR,
        "max_holding_bars": BASELINE_MAX_HOLDING_BARS,
    },
    "optimization": {
        "trials": OPTUNA_TRIALS,
        "random_seed": RANDOM_SEED,
        "minimum_trades": 15,
        "drawdown_penalty_weight": 2.0,
        "trade_bonus_weight": 0.08,
        "search_space": {
            "timeframes": ["5m", "15m", "30m", "1h"],
            "bb_period": [10, 40],
            "bb_std": [1.2, 3.0],
            "rsi_period": [7, 21],
            "rsi_oversold": [15, 40],
            "rsi_overbought": [60, 85],
            "atr_period": [7, 28],
            "tp_atr": [1.5, 6.0],
            "sl_atr": [0.5, 3.0],
            "max_holding_bars": [4, 24],
        },
    },
    "market": {
        "initial_capital_vnd": INITIAL_CAPITAL_VND,
        "contract_multiplier_vnd": CONTRACT_MULTIPLIER_VND,
        "contracts": CONTRACTS,
        "fee_per_side_vnd": FEE_PER_SIDE_VND,
        "slippage_points_per_side": SLIPPAGE_POINTS_PER_SIDE,
    },
    "backtest": {
        "close_at_session_end": True,
        "conservative_intrabar": True,
        "signal_mode": "outside",
        "annual_trading_days": 252,
    },
}


# ---------------------------------------------------------------------------
# Configuration objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StrategyParams:
    timeframe: str = "15min"
    bb_period: int = 20
    bb_std: float = 1.8
    rsi_period: int = 13
    rsi_oversold: int = 30
    rsi_overbought: int = 70
    atr_period: int = 14
    tp_atr: float = 4.0
    sl_atr: float = 1.0
    max_holding_bars: int = 8


@dataclass(frozen=True)
class MarketConfig:
    initial_capital_vnd: float = 100_000_000.0
    contract_multiplier_vnd: float = 100_000.0
    contracts: int = 1
    fee_per_side_vnd: float = 3_000.0
    slippage_points_per_side: float = 0.10


@dataclass(frozen=True)
class BacktestConfig:
    close_at_session_end: bool = True
    conservative_intrabar: bool = True
    signal_mode: str = "outside"
    annual_trading_days: int = 252


# ---------------------------------------------------------------------------
# DNSE public Chart API crawler
# ---------------------------------------------------------------------------

class DNSEDataFetcher:
    """Download VN30 futures chart bars from DNSE Entrade's public endpoint.

    This endpoint is used as a chart-data source and has no documented SLA.
    The downloader therefore uses small date chunks, retries, delays and local
    caching. Research should run from the cached CSV, not from live requests.
    """

    def __init__(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: str,
        request_delay_seconds: float = 0.40,
        chunk_days: int = 7,
        max_retries: int = 4,
    ) -> None:
        self.symbol = symbol
        self.interval = str(interval)
        self.start_date = start_date
        self.end_date = end_date
        self.request_delay_seconds = request_delay_seconds
        self.chunk_days = chunk_days
        self.max_retries = max_retries
        self.base_url = (
            "https://services.entrade.com.vn/"
            "chart-api/v2/ohlcs/derivative"
        )

    @staticmethod
    def _parse_date(date_str: str) -> datetime:
        formats = ("%d/%m/%Y", "%Y-%m-%d")
        for fmt in formats:
            try:
                return datetime.strptime(date_str, fmt).replace(tzinfo=VN_TZ)
            except ValueError:
                continue
        raise ValueError(
            f"Unsupported date '{date_str}'. Use DD/MM/YYYY or YYYY-MM-DD."
        )

    @staticmethod
    def _to_timestamp(value: datetime) -> int:
        return int(value.timestamp())

    def _request_chunk(self, start: datetime, end: datetime) -> dict[str, Any]:
        params = {
            "symbol": self.symbol,
            "resolution": self.interval,
            "from": self._to_timestamp(start),
            "to": self._to_timestamp(end),
        }
        headers = {
            "Accept": "application/json",
            "User-Agent": "Mozilla/5.0 QuarterOscillate-Research/1.0",
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = requests.get(
                    self.base_url,
                    params=params,
                    headers=headers,
                    timeout=30,
                )
                if response.status_code == 429:
                    wait = 2 ** attempt
                    print(f"[DNSE] Rate limited. Retry after {wait}s.")
                    time.sleep(wait)
                    continue
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ValueError("DNSE response is not a JSON object.")
                return payload
            except (requests.RequestException, ValueError) as error:
                last_error = error
                wait = 2 ** attempt
                print(f"[DNSE] Attempt {attempt + 1} failed: {error}")
                time.sleep(wait)

        raise RuntimeError(f"DNSE request failed after retries: {last_error}")

    def fetch(self) -> pd.DataFrame:
        print(f"[*] Downloading {self.symbol} {self.interval}m from DNSE...")
        start = self._parse_date(self.start_date)
        end = self._parse_date(self.end_date)
        if end <= start:
            raise ValueError("end_date must be after start_date.")

        pieces: list[pd.DataFrame] = []
        current = start
        while current < end:
            chunk_end = min(current + timedelta(days=self.chunk_days), end)
            payload = self._request_chunk(current, chunk_end)

            if payload.get("s") != "no_data" and payload.get("t"):
                required = ["t", "o", "h", "l", "c"]
                missing = [key for key in required if key not in payload]
                if missing:
                    raise ValueError(f"DNSE response missing keys: {missing}")

                n = len(payload["t"])
                volume = payload.get("v", [0.0] * n)
                piece = pd.DataFrame(
                    {
                        "timestamp": payload["t"],
                        "Open": payload["o"],
                        "High": payload["h"],
                        "Low": payload["l"],
                        "Close": payload["c"],
                        "Volume": volume,
                    }
                )
                pieces.append(piece)
                print(
                    f"[DNSE] {current.date()} -> {chunk_end.date()}: "
                    f"{len(piece):,} rows"
                )
            else:
                print(
                    f"[DNSE] {current.date()} -> {chunk_end.date()}: no data"
                )

            current = chunk_end
            time.sleep(self.request_delay_seconds)

        if not pieces:
            raise RuntimeError("No data returned by DNSE for the requested period.")

        df = pd.concat(pieces, ignore_index=True)
        numeric_timestamp = pd.to_numeric(df["timestamp"], errors="coerce")
        unit = "ms" if numeric_timestamp.median() > 10**11 else "s"
        df["timestamp"] = (
            pd.to_datetime(numeric_timestamp, unit=unit, utc=True)
            .dt.tz_convert(VN_TZ)
            .dt.tz_localize(None)
        )
        for column in REQUIRED_COLUMNS:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        return (
            df.dropna(subset=["timestamp", "Open", "High", "Low", "Close"])
            .drop_duplicates("timestamp", keep="last")
            .sort_values("timestamp")
            .reset_index(drop=True)
        )


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def normalize_timeframe(value: str) -> str:
    key = str(value).strip().lower()
    if key not in TIMEFRAME_MAP:
        raise ValueError(f"Unsupported timeframe '{value}'.")
    return TIMEFRAME_MAP[key]


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}. Put your 5-minute CSV at this path "
            "or run with --download."
        )

    df = pd.read_csv(path)
    rename_map: dict[str, str] = {}
    for column in df.columns:
        lower = column.strip().lower()
        aliases = {
            "datetime": "timestamp",
            "date": "timestamp",
            "time": "timestamp",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
            "vol": "Volume",
        }
        rename_map[column] = aliases.get(lower, column)
    df = df.rename(columns=rename_map)

    if "timestamp" not in df.columns:
        unnamed = [column for column in df.columns if column.lower().startswith("unnamed")]
        if unnamed:
            df = df.rename(columns={unnamed[0]: "timestamp"})
        else:
            raise ValueError(
                "CSV must contain timestamp/datetime/date/time column. "
                f"Available columns: {df.columns.tolist()}"
            )

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing OHLCV columns: {missing}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = (
        df[["timestamp"] + REQUIRED_COLUMNS]
        .dropna(subset=["timestamp", "Open", "High", "Low", "Close"])
        .drop_duplicates("timestamp", keep="last")
        .sort_values("timestamp")
        .set_index("timestamp")
    )
    validate_ohlcv(df)
    return df


def validate_ohlcv(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("OHLCV data is empty.")
    invalid = (
        (df["High"] < df[["Open", "Close", "Low"]].max(axis=1))
        | (df["Low"] > df[["Open", "Close", "High"]].min(axis=1))
        | (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        | (df["Volume"] < 0)
    )
    if invalid.any():
        raise ValueError(f"Invalid OHLCV rows: {int(invalid.sum())}")


def assign_sessions(
    df: pd.DataFrame,
    sessions: list[dict[str, str]],
) -> pd.DataFrame:
    result = df.copy()
    result["session"] = pd.NA
    minutes = result.index.hour * 60 + result.index.minute

    for session in sessions:
        name = session["name"]
        start_h, start_m = map(int, session["start"].split(":"))
        end_h, end_m = map(int, session["end"].split(":"))
        start = start_h * 60 + start_m
        end = end_h * 60 + end_m
        mask = (minutes >= start) & (minutes <= end)
        result.loc[mask, "session"] = name

    result = result.dropna(subset=["session"]).copy()
    result["trade_date"] = result.index.normalize()
    return result


def session_aware_resample(
    raw_5m: pd.DataFrame,
    timeframe: str,
    sessions: list[dict[str, str]],
) -> pd.DataFrame:
    timeframe = normalize_timeframe(timeframe)
    data = assign_sessions(raw_5m, sessions)
    if timeframe == "5min":
        result = data[REQUIRED_COLUMNS + ["session", "trade_date"]].copy()
        validate_ohlcv(result[REQUIRED_COLUMNS])
        return result

    start_map = {session["name"]: session["start"] for session in sessions}
    pieces: list[pd.DataFrame] = []
    for (trade_date, session_name), group in data.groupby(
        ["trade_date", "session"], sort=True
    ):
        origin = pd.Timestamp(
            f"{pd.Timestamp(trade_date).date()} {start_map[str(session_name)]}"
        )
        bars = group[REQUIRED_COLUMNS].resample(
            timeframe,
            origin=origin,
            label="right",
            closed="left",
        ).agg(
            {
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum",
            }
        )
        bars = bars.dropna(subset=["Open", "High", "Low", "Close"])
        bars["session"] = str(session_name)
        bars["trade_date"] = pd.Timestamp(trade_date)
        pieces.append(bars)

    if not pieces:
        raise ValueError(f"No bars created for timeframe {timeframe}.")
    result = pd.concat(pieces).sort_index()
    validate_ohlcv(result[REQUIRED_COLUMNS])
    return result


def data_quality_report(df: pd.DataFrame) -> dict[str, Any]:
    counts = df.groupby(df.index.normalize()).size()
    diff = df.index.to_series().diff().dropna()
    return {
        "rows": int(len(df)),
        "start": str(df.index.min()),
        "end": str(df.index.max()),
        "trading_days": int(df.index.normalize().nunique()),
        "duplicates": int(df.index.duplicated().sum()),
        "missing_ohlcv_values": int(df[REQUIRED_COLUMNS].isna().sum().sum()),
        "zero_volume_bars": int((df["Volume"] == 0).sum()),
        "median_bars_per_day": float(counts.median()) if len(counts) else None,
        "minimum_bars_per_day": int(counts.min()) if len(counts) else None,
        "largest_timestamp_gap_minutes": (
            float(diff.max().total_seconds() / 60) if len(diff) else None
        ),
    }


# ---------------------------------------------------------------------------
# Indicators and signals
# ---------------------------------------------------------------------------

def calculate_rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    average_gain = gain.ewm(
        alpha=1.0 / period, adjust=False, min_periods=period
    ).mean()
    average_loss = loss.ewm(
        alpha=1.0 / period, adjust=False, min_periods=period
    ).mean()
    rs = average_gain / average_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(average_loss != 0, 100.0)
    return rsi


def calculate_atr(df: pd.DataFrame, period: int) -> pd.Series:
    previous_close = df["Close"].shift(1)
    true_range = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(
        alpha=1.0 / period, adjust=False, min_periods=period
    ).mean()


def add_indicators(
    bars: pd.DataFrame,
    params: StrategyParams,
    signal_mode: str,
) -> pd.DataFrame:
    df = bars.copy()
    df["BB_MID"] = df["Close"].rolling(params.bb_period).mean()
    std = df["Close"].rolling(params.bb_period).std(ddof=0)
    df["BB_UPPER"] = df["BB_MID"] + params.bb_std * std
    df["BB_LOWER"] = df["BB_MID"] - params.bb_std * std
    df["RSI"] = calculate_rsi(df["Close"], params.rsi_period)
    df["ATR"] = calculate_atr(df, params.atr_period)

    same_session = (
        (df["trade_date"] == df["trade_date"].shift(1))
        & (df["session"] == df["session"].shift(1))
    )

    if signal_mode == "outside":
        df["LONG_SIGNAL"] = (
            (df["Close"] < df["BB_LOWER"])
            & (df["RSI"] <= params.rsi_oversold)
        )
        df["SHORT_SIGNAL"] = (
            (df["Close"] > df["BB_UPPER"])
            & (df["RSI"] >= params.rsi_overbought)
        )
    elif signal_mode == "reentry":
        df["LONG_SIGNAL"] = (
            same_session
            & (df["Close"].shift(1) < df["BB_LOWER"].shift(1))
            & (df["Close"] >= df["BB_LOWER"])
            & (df["RSI"] <= params.rsi_oversold)
        )
        df["SHORT_SIGNAL"] = (
            same_session
            & (df["Close"].shift(1) > df["BB_UPPER"].shift(1))
            & (df["Close"] <= df["BB_UPPER"])
            & (df["RSI"] >= params.rsi_overbought)
        )
    else:
        raise ValueError("signal_mode must be 'outside' or 'reentry'.")

    return df


# ---------------------------------------------------------------------------
# Backtest engine
# ---------------------------------------------------------------------------

def _empty_metrics(initial_capital: float) -> dict[str, float]:
    return {
        "initial_capital_vnd": initial_capital,
        "final_equity_vnd": initial_capital,
        "total_return": 0.0,
        "annualized_return": 0.0,
        "sharpe": 0.0,
        "max_drawdown": 0.0,
        "win_rate": 0.0,
        "profit_factor": 0.0,
        "trades": 0.0,
        "average_trade_vnd": 0.0,
        "exposure": 0.0,
    }


def calculate_metrics(
    equity: pd.DataFrame,
    trades: pd.DataFrame,
    initial_capital: float,
    annual_trading_days: int,
    exposed_bars: int,
    total_bars: int,
) -> dict[str, float]:
    if equity.empty:
        return _empty_metrics(initial_capital)

    final_equity = float(equity["Equity"].iloc[-1])
    total_return = final_equity / initial_capital - 1.0
    daily_equity = equity["Equity"].resample("1D").last().dropna()
    daily_returns = daily_equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()

    if len(daily_returns) > 1 and daily_returns.std(ddof=1) > 0:
        sharpe = (
            math.sqrt(annual_trading_days)
            * daily_returns.mean()
            / daily_returns.std(ddof=1)
        )
    else:
        sharpe = 0.0

    years = max(
        (equity.index.max() - equity.index.min()).days / 365.25,
        1.0 / 365.25,
    )
    if final_equity > 0:
        annualized_return = (final_equity / initial_capital) ** (1.0 / years) - 1.0
    else:
        annualized_return = -1.0

    running_peak = equity["Equity"].cummax()
    drawdown = equity["Equity"] / running_peak - 1.0
    max_drawdown = float(drawdown.min())

    if trades.empty:
        win_rate = 0.0
        profit_factor = 0.0
        average_trade = 0.0
    else:
        pnl = trades["net_pnl_vnd"]
        win_rate = float((pnl > 0).mean())
        gross_profit = float(pnl[pnl > 0].sum())
        gross_loss = abs(float(pnl[pnl < 0].sum()))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
        average_trade = float(pnl.mean())

    return {
        "initial_capital_vnd": float(initial_capital),
        "final_equity_vnd": final_equity,
        "total_return": float(total_return),
        "annualized_return": float(annualized_return),
        "sharpe": float(sharpe),
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "profit_factor": float(profit_factor),
        "trades": float(len(trades)),
        "average_trade_vnd": average_trade,
        "exposure": float(exposed_bars / max(total_bars, 1)),
    }


def run_backtest(
    bars: pd.DataFrame,
    params: StrategyParams,
    market: MarketConfig,
    backtest: BacktestConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    df = add_indicators(bars, params, backtest.signal_mode)
    df = df.dropna(subset=["BB_LOWER", "BB_UPPER", "RSI", "ATR"]).copy()
    if len(df) < 20:
        return _empty_metrics(market.initial_capital_vnd), pd.DataFrame(), pd.DataFrame()

    capital = float(market.initial_capital_vnd)
    position: dict[str, Any] | None = None
    pending_signal: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []
    exposed_bars = 0

    def is_same_session(i: int, j: int) -> bool:
        return (
            df.iloc[i]["trade_date"] == df.iloc[j]["trade_date"]
            and df.iloc[i]["session"] == df.iloc[j]["session"]
        )

    def close_position(
        timestamp: pd.Timestamp,
        raw_exit: float,
        reason: str,
        bar_index: int,
    ) -> None:
        nonlocal capital, position
        if position is None:
            return

        direction = int(position["direction"])
        exit_price = (
            raw_exit - market.slippage_points_per_side
            if direction == 1
            else raw_exit + market.slippage_points_per_side
        )
        gross_points = (
            exit_price - position["entry_price"]
            if direction == 1
            else position["entry_price"] - exit_price
        )
        gross_pnl = (
            gross_points
            * market.contract_multiplier_vnd
            * market.contracts
        )
        exit_fee = market.fee_per_side_vnd * market.contracts
        net_pnl = gross_pnl - position["entry_fee"] - exit_fee
        capital += gross_pnl - exit_fee

        trades.append(
            {
                "signal_time": position["signal_time"],
                "entry_time": position["entry_time"],
                "exit_time": timestamp,
                "direction": "LONG" if direction == 1 else "SHORT",
                "timeframe": params.timeframe,
                "entry_price": position["entry_price"],
                "exit_price": exit_price,
                "stop_price": position["stop_price"],
                "target_price": position["target_price"],
                "bars_held": bar_index - position["entry_index"] + 1,
                "exit_reason": reason,
                "gross_points": gross_points,
                "gross_pnl_vnd": gross_pnl,
                "net_pnl_vnd": net_pnl,
                "atr_at_signal": position["atr"],
                "rsi_at_signal": position["rsi"],
            }
        )
        position = None

    for i, (timestamp, row) in enumerate(df.iterrows()):
        in_entry_period = start <= timestamp < end

        # Execute a signal only at the next bar open and only within the same
        # session. This removes look-ahead and overnight-entry bias.
        if pending_signal is not None and position is None:
            signal_index = int(pending_signal["signal_index"])
            if in_entry_period and is_same_session(signal_index, i):
                direction = int(pending_signal["direction"])
                raw_entry = float(row["Open"])
                entry_price = (
                    raw_entry + market.slippage_points_per_side
                    if direction == 1
                    else raw_entry - market.slippage_points_per_side
                )
                atr = float(pending_signal["atr"])
                stop = entry_price - direction * params.sl_atr * atr
                target = entry_price + direction * params.tp_atr * atr
                entry_fee = market.fee_per_side_vnd * market.contracts
                capital -= entry_fee
                position = {
                    "direction": direction,
                    "signal_time": pending_signal["signal_time"],
                    "entry_time": timestamp,
                    "entry_price": entry_price,
                    "stop_price": stop,
                    "target_price": target,
                    "entry_fee": entry_fee,
                    "entry_index": i,
                    "atr": atr,
                    "rsi": pending_signal["rsi"],
                }
            pending_signal = None

        if position is not None:
            exposed_bars += 1
            direction = int(position["direction"])
            stop = float(position["stop_price"])
            target = float(position["target_price"])
            stop_hit = float(row["Low"]) <= stop if direction == 1 else float(row["High"]) >= stop
            target_hit = float(row["High"]) >= target if direction == 1 else float(row["Low"]) <= target

            if stop_hit and target_hit:
                # OHLC does not reveal event order. The default research rule
                # assumes the adverse level is reached first.
                if backtest.conservative_intrabar:
                    close_position(
                        timestamp, stop, "SL_AND_TP_SAME_BAR_SL_FIRST", i
                    )
                else:
                    close_position(
                        timestamp, target, "SL_AND_TP_SAME_BAR_TP_FIRST", i
                    )
            elif stop_hit:
                close_position(timestamp, stop, "STOP_LOSS", i)
            elif target_hit:
                close_position(timestamp, target, "TAKE_PROFIT", i)
            elif i - int(position["entry_index"]) + 1 >= params.max_holding_bars:
                close_position(timestamp, float(row["Close"]), "TIME_EXIT", i)
            elif backtest.close_at_session_end:
                is_last_bar = i == len(df) - 1
                next_is_new_session = not is_last_bar and not is_same_session(i, i + 1)
                if is_last_bar or next_is_new_session:
                    close_position(timestamp, float(row["Close"]), "SESSION_CLOSE", i)

        if position is None and pending_signal is None and in_entry_period:
            if bool(row["LONG_SIGNAL"]):
                pending_signal = {
                    "direction": 1,
                    "signal_time": timestamp,
                    "signal_index": i,
                    "atr": float(row["ATR"]),
                    "rsi": float(row["RSI"]),
                }
            elif bool(row["SHORT_SIGNAL"]):
                pending_signal = {
                    "direction": -1,
                    "signal_time": timestamp,
                    "signal_index": i,
                    "atr": float(row["ATR"]),
                    "rsi": float(row["RSI"]),
                }

        if start <= timestamp < end:
            unrealized = 0.0
            if position is not None:
                direction = int(position["direction"])
                mark_points = (
                    float(row["Close"]) - float(position["entry_price"])
                    if direction == 1
                    else float(position["entry_price"]) - float(row["Close"])
                )
                unrealized = (
                    mark_points
                    * market.contract_multiplier_vnd
                    * market.contracts
                )
            equity_rows.append(
                {
                    "timestamp": timestamp,
                    "Equity": capital + unrealized,
                    "Cash": capital,
                    "InPosition": int(position is not None),
                }
            )

    if position is not None and equity_rows:
        last_timestamp = pd.Timestamp(equity_rows[-1]["timestamp"])
        last_close = float(df.loc[last_timestamp, "Close"])
        close_position(last_timestamp, last_close, "END_OF_SAMPLE", len(df) - 1)
        equity_rows[-1]["Equity"] = capital
        equity_rows[-1]["Cash"] = capital
        equity_rows[-1]["InPosition"] = 0

    equity_df = pd.DataFrame(equity_rows)
    if not equity_df.empty:
        equity_df = equity_df.set_index("timestamp").sort_index()
    trades_df = pd.DataFrame(trades)
    metrics = calculate_metrics(
        equity=equity_df,
        trades=trades_df,
        initial_capital=market.initial_capital_vnd,
        annual_trading_days=backtest.annual_trading_days,
        exposed_bars=exposed_bars,
        total_bars=len(equity_df),
    )
    return metrics, equity_df, trades_df


# ---------------------------------------------------------------------------
# Optuna optimization
# ---------------------------------------------------------------------------

def suggest_params(trial: optuna.Trial, optimization_cfg: dict[str, Any]) -> StrategyParams:
    search = optimization_cfg["search_space"]
    rsi_oversold = trial.suggest_int(
        "rsi_oversold", int(search["rsi_oversold"][0]), int(search["rsi_oversold"][1])
    )
    rsi_overbought = trial.suggest_int(
        "rsi_overbought", int(search["rsi_overbought"][0]), int(search["rsi_overbought"][1])
    )
    if rsi_overbought <= rsi_oversold + 20:
        raise optuna.TrialPruned()

    return StrategyParams(
        timeframe=normalize_timeframe(
            trial.suggest_categorical("timeframe", search["timeframes"])
        ),
        bb_period=trial.suggest_int(
            "bb_period", int(search["bb_period"][0]), int(search["bb_period"][1])
        ),
        bb_std=trial.suggest_float(
            "bb_std", float(search["bb_std"][0]), float(search["bb_std"][1]), step=0.1
        ),
        rsi_period=trial.suggest_int(
            "rsi_period", int(search["rsi_period"][0]), int(search["rsi_period"][1])
        ),
        rsi_oversold=rsi_oversold,
        rsi_overbought=rsi_overbought,
        atr_period=trial.suggest_int(
            "atr_period", int(search["atr_period"][0]), int(search["atr_period"][1])
        ),
        tp_atr=trial.suggest_float(
            "tp_atr", float(search["tp_atr"][0]), float(search["tp_atr"][1]), step=0.25
        ),
        sl_atr=trial.suggest_float(
            "sl_atr", float(search["sl_atr"][0]), float(search["sl_atr"][1]), step=0.25
        ),
        max_holding_bars=trial.suggest_int(
            "max_holding_bars",
            int(search["max_holding_bars"][0]),
            int(search["max_holding_bars"][1]),
        ),
    )


def optimize_strategy(
    bars_by_timeframe: dict[str, pd.DataFrame],
    market: MarketConfig,
    backtest: BacktestConfig,
    optimization_cfg: dict[str, Any],
    in_sample_start: pd.Timestamp,
    in_sample_end: pd.Timestamp,
) -> optuna.Study:
    min_trades = int(optimization_cfg.get("minimum_trades", 15))
    dd_weight = float(optimization_cfg.get("drawdown_penalty_weight", 2.0))
    trade_weight = float(optimization_cfg.get("trade_bonus_weight", 0.08))

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, optimization_cfg)
        bars = bars_by_timeframe[params.timeframe]
        metrics, _, _ = run_backtest(
            bars=bars,
            params=params,
            market=market,
            backtest=backtest,
            start=in_sample_start,
            end=in_sample_end,
        )
        trades = int(metrics["trades"])
        if trades < min_trades:
            raise optuna.TrialPruned()

        sharpe = float(metrics["sharpe"])
        drawdown = abs(float(metrics["max_drawdown"]))
        trade_bonus = math.log1p(trades)
        score = sharpe - dd_weight * drawdown + trade_weight * trade_bonus

        trial.set_user_attr("sharpe", sharpe)
        trial.set_user_attr("max_drawdown", float(metrics["max_drawdown"]))
        trial.set_user_attr("total_return", float(metrics["total_return"]))
        trial.set_user_attr("trades", trades)
        trial.set_user_attr("win_rate", float(metrics["win_rate"]))
        return float(score)

    sampler = optuna.samplers.TPESampler(
        seed=int(optimization_cfg.get("random_seed", 42))
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        objective,
        n_trials=int(optimization_cfg.get("trials", 100)),
        show_progress_bar=True,
    )
    return study


def params_from_best_trial(trial: optuna.trial.FrozenTrial) -> StrategyParams:
    values = trial.params
    return StrategyParams(
        timeframe=normalize_timeframe(str(values["timeframe"])),
        bb_period=int(values["bb_period"]),
        bb_std=float(values["bb_std"]),
        rsi_period=int(values["rsi_period"]),
        rsi_oversold=int(values["rsi_oversold"]),
        rsi_overbought=int(values["rsi_overbought"]),
        atr_period=int(values["atr_period"]),
        tp_atr=float(values["tp_atr"]),
        sl_atr=float(values["sl_atr"]),
        max_holding_bars=int(values["max_holding_bars"]),
    )


# ---------------------------------------------------------------------------
# Plotting and reporting
# ---------------------------------------------------------------------------

def _normalized_return(equity: pd.DataFrame, initial_capital: float) -> pd.Series:
    if equity.empty:
        return pd.Series(dtype=float)
    return equity["Equity"] / initial_capital - 1.0


def _drawdown(equity: pd.DataFrame) -> pd.Series:
    if equity.empty:
        return pd.Series(dtype=float)
    peak = equity["Equity"].cummax()
    return equity["Equity"] / peak - 1.0


def plot_equity_comparison(
    first: pd.DataFrame,
    second: pd.DataFrame,
    first_label: str,
    second_label: str,
    initial_capital: float,
    title: str,
    output_path: Path,
) -> None:
    plt.figure(figsize=(12, 6))
    a = _normalized_return(first, initial_capital)
    b = _normalized_return(second, initial_capital)
    if not a.empty:
        plt.plot(a.index, a * 100, label=first_label, linewidth=1.5)
    if not b.empty:
        plt.plot(b.index, b * 100, label=second_label, linewidth=1.8)
    plt.axhline(0, linewidth=0.8)
    plt.title(title)
    plt.ylabel("Cumulative return (%)")
    plt.xlabel("Date")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_drawdown_comparison(
    first: pd.DataFrame,
    second: pd.DataFrame,
    first_label: str,
    second_label: str,
    title: str,
    output_path: Path,
) -> None:
    plt.figure(figsize=(12, 5))
    a = _drawdown(first)
    b = _drawdown(second)
    if not a.empty:
        plt.plot(a.index, a * 100, label=first_label, linewidth=1.4)
    if not b.empty:
        plt.plot(b.index, b * 100, label=second_label, linewidth=1.6)
    plt.axhline(0, linewidth=0.8)
    plt.title(title)
    plt.ylabel("Drawdown (%)")
    plt.xlabel("Date")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_metric_comparison(comparison: pd.DataFrame, output_path: Path) -> None:
    stages = comparison["stage"].tolist()
    metrics = [
        ("total_return", "Total return (%)", 100.0),
        ("win_rate", "Win rate (%)", 100.0),
        ("sharpe", "Sharpe ratio", 1.0),
        ("max_drawdown", "Max drawdown (%)", 100.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for axis, (column, title, scale) in zip(axes.flatten(), metrics):
        values = comparison[column].to_numpy(dtype=float) * scale
        axis.bar(stages, values)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=18)
        axis.grid(axis="y", alpha=0.25)
        for index, value in enumerate(values):
            axis.text(index, value, f"{value:.2f}", ha="center", va="bottom" if value >= 0 else "top")
    fig.suptitle("Performance improvement across research stages", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_optimization_history(study: optuna.Study, output_path: Path) -> None:
    completed = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE and trial.value is not None
    ]
    if not completed:
        return
    trial_numbers = [trial.number for trial in completed]
    values = np.array([float(trial.value) for trial in completed])
    best_so_far = np.maximum.accumulate(values)

    plt.figure(figsize=(11, 5.5))
    plt.scatter(trial_numbers, values, s=22, alpha=0.65, label="Trial objective")
    plt.plot(trial_numbers, best_so_far, linewidth=2.0, label="Best objective so far")
    plt.title("Optuna optimization history")
    plt.xlabel("Trial")
    plt.ylabel("Objective score")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_parameter_importance(study: optuna.Study, output_path: Path) -> None:
    try:
        importance = get_param_importances(study)
    except Exception:
        return
    if not importance:
        return
    frame = pd.Series(importance).sort_values(ascending=True)
    plt.figure(figsize=(9, 6))
    plt.barh(frame.index, frame.values)
    plt.title("Optuna parameter importance")
    plt.xlabel("Importance")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_trade_pnl_distribution(
    default_trades: pd.DataFrame,
    optimized_trades: pd.DataFrame,
    output_path: Path,
) -> None:
    if default_trades.empty and optimized_trades.empty:
        return
    plt.figure(figsize=(11, 5.5))
    if not default_trades.empty:
        plt.hist(
            default_trades["net_pnl_vnd"] / 1_000_000,
            bins=30,
            alpha=0.55,
            label="Default OOS",
        )
    if not optimized_trades.empty:
        plt.hist(
            optimized_trades["net_pnl_vnd"] / 1_000_000,
            bins=30,
            alpha=0.55,
            label="Optimized OOS",
        )
    plt.axvline(0, linewidth=0.8)
    plt.title("Out-of-sample trade P&L distribution")
    plt.xlabel("Net P&L per trade (million VND)")
    plt.ylabel("Frequency")
    plt.grid(alpha=0.20)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: safe_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [safe_json(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_research_report(
    output_path: Path,
    comparison: pd.DataFrame,
    baseline_params: StrategyParams,
    optimized_params: StrategyParams,
    study: optuna.Study,
) -> None:
    indexed = comparison.set_index("stage")
    baseline_is = indexed.loc["Baseline IS"]
    optimized_is = indexed.loc["Optimized IS"]
    default_oos = indexed.loc["Default OOS benchmark"]
    optimized_oos = indexed.loc["Optimized OOS"]

    sharpe_change = optimized_oos["sharpe"] - default_oos["sharpe"]
    return_change = optimized_oos["total_return"] - default_oos["total_return"]
    win_change = optimized_oos["win_rate"] - default_oos["win_rate"]
    sharpe_relative = (
        sharpe_change / abs(default_oos["sharpe"])
        if abs(default_oos["sharpe"]) > 1e-12
        else float("nan")
    )

    text = f"""# VN30 Futures Mean-Reversion Research Results

## Research design

- In-sample baseline and optimization: 2023-01-01 to 2024-01-01.
- Final out-of-sample evaluation: 2024-01-01 to 2026-01-01.
- Raw input: five-minute OHLCV.
- Optimization: {len(study.trials)} Optuna trials across 5m, 15m, 30m and 1h.
- Objective: Sharpe ratio minus drawdown penalty plus a small trade-count bonus.
- Execution: signal at bar close, entry at next-bar open, conservative stop-first rule when TP and SL occur in the same bar.

## Default parameters

```json
{json.dumps(asdict(baseline_params), indent=2)}
```

## Optimized parameters

```json
{json.dumps(asdict(optimized_params), indent=2)}
```

## Main results

| Stage | Return | Win rate | Sharpe | Max drawdown | Trades |
|---|---:|---:|---:|---:|---:|
| Baseline IS | {baseline_is['total_return']:.2%} | {baseline_is['win_rate']:.2%} | {baseline_is['sharpe']:.3f} | {baseline_is['max_drawdown']:.2%} | {int(baseline_is['trades'])} |
| Optimized IS | {optimized_is['total_return']:.2%} | {optimized_is['win_rate']:.2%} | {optimized_is['sharpe']:.3f} | {optimized_is['max_drawdown']:.2%} | {int(optimized_is['trades'])} |
| Default OOS benchmark | {default_oos['total_return']:.2%} | {default_oos['win_rate']:.2%} | {default_oos['sharpe']:.3f} | {default_oos['max_drawdown']:.2%} | {int(default_oos['trades'])} |
| Optimized OOS | {optimized_oos['total_return']:.2%} | {optimized_oos['win_rate']:.2%} | {optimized_oos['sharpe']:.3f} | {optimized_oos['max_drawdown']:.2%} | {int(optimized_oos['trades'])} |

## OOS improvement versus default parameters

- Return difference: {return_change:+.2%}.
- Win-rate difference: {win_change:+.2%}.
- Sharpe difference: {sharpe_change:+.3f}.
- Relative Sharpe change: {sharpe_relative:+.2%} when the default Sharpe is non-zero.

## Interpretation discipline

An improved in-sample result is not evidence of a profitable strategy. The main conclusion must be based on the optimized OOS row. If OOS performance deteriorates, the correct interpretation is parameter overfitting or regime instability rather than a coding failure. The public DNSE chart endpoint, the rolling VN30F1M alias, transaction-cost uncertainty and intrabar OHLC ambiguity must remain explicit study limitations.
"""
    output_path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Synthetic smoke-test data
# ---------------------------------------------------------------------------

def generate_demo_5m(start: str, end: str, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    business_days = pd.bdate_range(start, pd.Timestamp(end) - pd.Timedelta(days=1))
    timestamps: list[pd.Timestamp] = []
    for day in business_days:
        morning = pd.date_range(
            f"{day.date()} 08:45", f"{day.date()} 11:30", freq="5min"
        )
        afternoon = pd.date_range(
            f"{day.date()} 13:00", f"{day.date()} 14:45", freq="5min"
        )
        timestamps.extend(morning.tolist())
        timestamps.extend(afternoon.tolist())

    n = len(timestamps)
    innovations = rng.normal(0, 0.75, n)
    cycle = 3.0 * np.sin(np.arange(n) / 45.0)
    close = 1100 + np.cumsum(innovations * 0.25) + cycle
    open_ = np.r_[close[0], close[:-1]] + rng.normal(0, 0.15, n)
    high = np.maximum(open_, close) + rng.uniform(0.05, 0.9, n)
    low = np.minimum(open_, close) - rng.uniform(0.05, 0.9, n)
    volume = rng.integers(20, 800, n)
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=pd.DatetimeIndex(timestamps, name="timestamp"),
    )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_research(
    data_override: str | None = None,
    force_download: bool = False,
    demo: bool = False,
    trials_override: int | None = None,
) -> dict[str, Any]:
    config = CONFIG
    project_root = Path(__file__).resolve().parent
    output_dir = project_root / config["paths"]["output_dir"]
    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    research_cfg = config["research"]
    data_cfg = config["data"]
    optimization_cfg = dict(config["optimization"])
    if trials_override is not None:
        optimization_cfg["trials"] = int(trials_override)

    in_start = pd.Timestamp(research_cfg["in_sample_start"])
    in_end = pd.Timestamp(research_cfg["in_sample_end"])
    oos_start = pd.Timestamp(research_cfg["out_of_sample_start"])
    oos_end = pd.Timestamp(research_cfg["out_of_sample_end"])
    if not (in_start < in_end <= oos_start < oos_end):
        raise ValueError(
            "Dates must satisfy in_start < in_end <= oos_start < oos_end."
        )

    local_path = project_root / (data_override or data_cfg["local_path"])
    if demo:
        raw_5m = generate_demo_5m(str(in_start.date()), str(oos_end.date()))
        demo_path = project_root / "VN30F1M_5m_demo.csv"
        raw_5m.reset_index().to_csv(demo_path, index=False)
        print(f"[DEMO] Synthetic data saved to {demo_path}")
    else:
        if force_download or not local_path.exists():
            crawler = DNSEDataFetcher(
                symbol=data_cfg["symbol"],
                interval=str(data_cfg.get("source_interval", "5")),
                start_date=data_cfg["download_start"],
                end_date=data_cfg["download_end"],
                request_delay_seconds=float(data_cfg.get("request_delay_seconds", 0.4)),
                chunk_days=int(data_cfg.get("chunk_days", 7)),
                max_retries=int(data_cfg.get("max_retries", 4)),
            )
            downloaded = crawler.fetch()
            local_path.parent.mkdir(parents=True, exist_ok=True)
            downloaded.to_csv(local_path, index=False)
            print(f"[✓] DNSE data saved to {local_path}")
        raw_5m = load_ohlcv_csv(local_path)

    raw_5m = assign_sessions(raw_5m, data_cfg["sessions"])[REQUIRED_COLUMNS]
    validate_ohlcv(raw_5m)
    quality = data_quality_report(raw_5m)
    (table_dir / "data_quality.json").write_text(
        json.dumps(safe_json(quality), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    timeframes = {
        normalize_timeframe(value)
        for value in optimization_cfg["search_space"]["timeframes"]
    }
    baseline_timeframe = normalize_timeframe(config["baseline"]["timeframe"])
    timeframes.add(baseline_timeframe)
    bars_by_timeframe = {
        timeframe: session_aware_resample(raw_5m, timeframe, data_cfg["sessions"])
        for timeframe in sorted(timeframes)
    }

    baseline_params = StrategyParams(
        timeframe=baseline_timeframe,
        bb_period=int(config["baseline"]["bb_period"]),
        bb_std=float(config["baseline"]["bb_std"]),
        rsi_period=int(config["baseline"]["rsi_period"]),
        rsi_oversold=int(config["baseline"]["rsi_oversold"]),
        rsi_overbought=int(config["baseline"]["rsi_overbought"]),
        atr_period=int(config["baseline"]["atr_period"]),
        tp_atr=float(config["baseline"]["tp_atr"]),
        sl_atr=float(config["baseline"]["sl_atr"]),
        max_holding_bars=int(config["baseline"]["max_holding_bars"]),
    )
    market = MarketConfig(**config["market"])
    backtest = BacktestConfig(**config["backtest"])

    print("=" * 78)
    print("VN30 FUTURES ONE-FILE RESEARCH PIPELINE")
    print("=" * 78)
    print(f"Raw 5m bars:       {len(raw_5m):,}")
    print(f"In-sample:         {in_start.date()} -> {in_end.date()}")
    print(f"Out-of-sample:     {oos_start.date()} -> {oos_end.date()}")
    print(f"Baseline frame:    {baseline_params.timeframe}")
    print(f"Optuna trials:     {optimization_cfg['trials']}")

    # Step 1: baseline in-sample.
    baseline_is_metrics, baseline_is_equity, baseline_is_trades = run_backtest(
        bars_by_timeframe[baseline_params.timeframe],
        baseline_params,
        market,
        backtest,
        in_start,
        in_end,
    )

    # Step 2: optimize on in-sample only.
    study = optimize_strategy(
        bars_by_timeframe=bars_by_timeframe,
        market=market,
        backtest=backtest,
        optimization_cfg=optimization_cfg,
        in_sample_start=in_start,
        in_sample_end=in_end,
    )
    completed = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    if not completed:
        raise RuntimeError(
            "No Optuna trial completed. Reduce minimum_trades or review signal frequency."
        )
    optimized_params = params_from_best_trial(study.best_trial)
    optimized_is_metrics, optimized_is_equity, optimized_is_trades = run_backtest(
        bars_by_timeframe[optimized_params.timeframe],
        optimized_params,
        market,
        backtest,
        in_start,
        in_end,
    )

    # Step 3: final OOS. Default OOS is retained only as a transparent
    # benchmark; parameter selection is based on 2023, never on OOS.
    default_oos_metrics, default_oos_equity, default_oos_trades = run_backtest(
        bars_by_timeframe[baseline_params.timeframe],
        baseline_params,
        market,
        backtest,
        oos_start,
        oos_end,
    )
    optimized_oos_metrics, optimized_oos_equity, optimized_oos_trades = run_backtest(
        bars_by_timeframe[optimized_params.timeframe],
        optimized_params,
        market,
        backtest,
        oos_start,
        oos_end,
    )

    comparison = pd.DataFrame(
        [
            {"stage": "Baseline IS", **baseline_is_metrics},
            {"stage": "Optimized IS", **optimized_is_metrics},
            {"stage": "Default OOS benchmark", **default_oos_metrics},
            {"stage": "Optimized OOS", **optimized_oos_metrics},
        ]
    )
    comparison.to_csv(table_dir / "performance_comparison.csv", index=False)

    trial_frame = study.trials_dataframe(
        attrs=("number", "value", "params", "state", "user_attrs")
    )
    trial_frame.to_csv(table_dir / "optuna_trials.csv", index=False)
    (table_dir / "best_parameters.json").write_text(
        json.dumps(asdict(optimized_params), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    stage_data = {
        "baseline_is": (baseline_is_equity, baseline_is_trades),
        "optimized_is": (optimized_is_equity, optimized_is_trades),
        "default_oos": (default_oos_equity, default_oos_trades),
        "optimized_oos": (optimized_oos_equity, optimized_oos_trades),
    }
    for name, (equity, trades) in stage_data.items():
        equity.to_csv(table_dir / f"equity_{name}.csv")
        trades.to_csv(table_dir / f"trades_{name}.csv", index=False)

    plot_equity_comparison(
        baseline_is_equity,
        optimized_is_equity,
        "Default parameters",
        "Optimized parameters",
        market.initial_capital_vnd,
        "In-sample cumulative return: baseline vs optimized (2023)",
        figure_dir / "01_in_sample_equity_comparison.png",
    )
    plot_equity_comparison(
        default_oos_equity,
        optimized_oos_equity,
        "Default parameters",
        "Optimized parameters",
        market.initial_capital_vnd,
        "Out-of-sample cumulative return: default vs optimized (2024–2025)",
        figure_dir / "02_out_of_sample_equity_comparison.png",
    )
    plot_drawdown_comparison(
        default_oos_equity,
        optimized_oos_equity,
        "Default parameters",
        "Optimized parameters",
        "Out-of-sample drawdown comparison",
        figure_dir / "03_out_of_sample_drawdown_comparison.png",
    )
    plot_metric_comparison(
        comparison,
        figure_dir / "04_performance_metrics_comparison.png",
    )
    plot_optimization_history(
        study,
        figure_dir / "05_optuna_optimization_history.png",
    )
    plot_parameter_importance(
        study,
        figure_dir / "06_optuna_parameter_importance.png",
    )
    plot_trade_pnl_distribution(
        default_oos_trades,
        optimized_oos_trades,
        figure_dir / "07_oos_trade_pnl_distribution.png",
    )

    write_research_report(
        output_dir / "research_report.md",
        comparison,
        baseline_params,
        optimized_params,
        study,
    )

    summary = {
        "research_periods": {
            "in_sample_start": str(in_start.date()),
            "in_sample_end_exclusive": str(in_end.date()),
            "out_of_sample_start": str(oos_start.date()),
            "out_of_sample_end_exclusive": str(oos_end.date()),
        },
        "baseline_parameters": asdict(baseline_params),
        "optimized_parameters": asdict(optimized_params),
        "best_objective": float(study.best_value),
        "completed_trials": len(completed),
        "metrics": {
            row["stage"]: safe_json(row.drop(labels=["stage"]).to_dict())
            for _, row in comparison.iterrows()
        },
    }
    (output_dir / "research_summary.json").write_text(
        json.dumps(safe_json(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    display_columns = [
        "stage", "total_return", "win_rate", "sharpe", "max_drawdown", "trades"
    ]
    print("\n" + "=" * 78)
    print("BEST PARAMETERS")
    print("=" * 78)
    for key, value in asdict(optimized_params).items():
        print(f"{key:24s}: {value}")
    print("\n" + "=" * 78)
    print("PERFORMANCE COMPARISON")
    print("=" * 78)
    print(comparison[display_columns].to_string(index=False))
    print(f"\nOutputs saved to: {output_dir}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "One-file VN30 futures pipeline: obtain 5m data, run the 2023 "
            "baseline, optimize with Optuna, validate on 2024-2025 and plot results."
        )
    )
    parser.add_argument(
        "--data",
        default=None,
        help=(
            "Optional path to a 5-minute CSV. When omitted, the script looks "
            f"for {DATA_FILE_NAME} beside itself and downloads it if missing."
        ),
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Download DNSE data again even when the local CSV already exists.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help=f"Override the default Optuna trial count ({OPTUNA_TRIALS}).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a synthetic smoke test instead of empirical research.",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    try:
        run_research(
            data_override=args.data,
            force_download=args.force_download,
            demo=args.demo,
            trials_override=args.trials,
        )
    except Exception as error:
        print("\n[ERROR]", error)
        print("\nHow to run:")
        print(f"  1) Put {DATA_FILE_NAME} in the same folder as this script, or let the script download it.")
        print("  2) Run: python VN30Futures_OneFile.py")
        raise
