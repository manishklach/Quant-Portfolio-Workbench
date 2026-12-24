#!/usr/bin/env python3
"""Estimate after-hours / overnight portfolio P/L from a Schwab holdings export.

For stocks/ETFs:
  P/L = shares * (after_hours_price - regular_close_price)

For options:
  - infer implied volatility from the regular-session option mark
  - reprice the option using the after-hours / overnight underlying price
  - if IV inference fails, fall back to intrinsic-change approximation
"""

from __future__ import annotations

import argparse
import json
import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

try:
    import requests
except ImportError:
    requests = None

try:
    import yfinance as yf
except ImportError:
    yf = None

from portfolio_core import clean_numeric, config_value, default_csv_path, load_schwab_holdings
from option_math import bs_price, implied_volatility


RISK_FREE_RATE = float(config_value("market.risk_free_rate", 0.045))
DIVIDEND_YIELD = float(config_value("market.dividend_yield", 0.0))
UTC = timezone.utc
EASTERN_OFFSET = ZoneInfo("America/New_York")
HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"
DRAM_HOLDINGS_URL = "https://stockanalysis.com/etf/dram/holdings/"
ROBINHOOD_QUOTE_URLS = (
    "https://robinhood.com/us/en/stocks/{ticker}/",
    "https://robinhood.com/us/en/etfs/{ticker}/",
)
DIRECT_PERP_CONFIG = {
    "DRAM": {"source": "hyperliquid", "symbol": "DRAM", "dex": "xyz"},
}
ETF_PROXY_CONFIG = {
    "DRAM": {
        "holdings_url": DRAM_HOLDINGS_URL,
        "source_label": "etf_holdings_proxy_partial",
    },
}
DRAM_PROXY_MAP = {
    "MICRON": "MU",
    "SANDISK": "SNDK",
    "SK HYNIX": "000660.KS",
    "SAMSUNG ELECTRONICS": "005930.KS",
    "KIOXIA": "285A.T",
    "SEAGATE": "STX",
    "WESTERN DIGITAL": "WDC",
    "NANYA": "2408.TW",
    "WINBOND": "2344.TW",
    "GIGADEVICE": "603986.SS",
}
LEVERAGED_PROXY_MAP = {
    "MUU": {"underlying": "MU", "leverage": 2.0, "label": "Direxion Daily MU Bull 2X ETF"},
    "QQQI": {"underlying": "QQQ", "leverage": 1.0, "label": "Estimated 1x QQQ return", "prefer_proxy": True},
    "XQQI": {"underlying": "QQQ", "leverage": 1.5, "label": "Estimated 1.5x QQQ return", "prefer_proxy": True},
}

REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)
POST_MARKET_CLOSE = time(20, 0)
OVERNIGHT_END = time(4, 0)
PREMARKET_START = time(4, 0)


def equity_close(day: date) -> time:
    # Recurring US equity half-days: Friday after Thanksgiving, and
    # July 3 / December 24 when they aren't weekend or observed holidays.
    if (day.month == 11 and day.weekday() == 4 and 23 <= day.day <= 29) or (
        (day.month, day.day) in {(7, 3), (12, 24)} and day.weekday() < 4
    ):
        return time(13)
    return REGULAR_CLOSE


def now_eastern() -> datetime:
    return datetime.now(UTC).astimezone(EASTERN_OFFSET)


def current_extended_session_bucket(now_dt: datetime | None = None) -> str | None:
    if now_dt is None:
        now_dt = now_eastern()
    local_time = now_dt.timetz().replace(tzinfo=None)
    if local_time >= POST_MARKET_CLOSE or local_time < OVERNIGHT_END:
        return "overnight"
    if PREMARKET_START <= local_time < REGULAR_OPEN:
        return "pre_market"
    if equity_close(now_dt.date()) <= local_time < POST_MARKET_CLOSE:
        return "post_market"
    return None


def year_fraction_to_expiry(expiration_text: str) -> float:
    try:
        expiry_date = datetime.strptime(str(expiration_text), "%m/%d/%Y").date()
    except Exception:
        return float("nan")

    expiry_dt = datetime.combine(expiry_date, time(16, 0), tzinfo=EASTERN_OFFSET).astimezone(UTC)
    now_dt = datetime.now(UTC)
    return max((expiry_dt - now_dt).total_seconds() / (365.0 * 24.0 * 3600.0), 1.0 / 365.0)


def classify_extended_session(timestamp_text: str | None) -> str | None:
    if not timestamp_text:
        return None
    try:
        dt = datetime.fromisoformat(str(timestamp_text).replace("Z", "+00:00")).astimezone(EASTERN_OFFSET)
    except Exception:
        return None

    ts_time = dt.timetz().replace(tzinfo=None)
    if equity_close(dt.date()) <= ts_time < POST_MARKET_CLOSE:
        return "post_market"
    if ts_time >= POST_MARKET_CLOSE or ts_time < OVERNIGHT_END:
        return "overnight"
    if OVERNIGHT_END <= ts_time < REGULAR_OPEN:
        return "pre_market"
    return None


def find_robinhood_quote_payload(node: object, ticker: str) -> dict[str, object] | None:
    if isinstance(node, dict):
        symbol = str(node.get("symbol") or "").strip().upper()
        if (
            symbol == ticker
            and (
                "last_non_reg_trade_price" in node
                or "last_extended_hours_trade_price" in node
                or "previous_close" in node
            )
        ):
            return node
        for value in node.values():
            found = find_robinhood_quote_payload(value, ticker)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = find_robinhood_quote_payload(item, ticker)
            if found is not None:
                return found
    return None


def fetch_robinhood_quote_snapshot(ticker: str) -> dict[str, float | str | None]:
    if requests is None:
        return {"regular": None, "previous_close": None, "non_regular": None, "session": None, "source": None}

    quote = None
    for url_template in ROBINHOOD_QUOTE_URLS:
        try:
            response = requests.get(
                url_template.format(ticker=ticker),
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=20,
            )
            response.raise_for_status()
        except Exception:
            continue

        match = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', response.text, re.S)
        if not match:
            continue

        try:
            payload = json.loads(match.group(1))
        except Exception:
            continue

        quote = find_robinhood_quote_payload(payload, ticker)
        if quote:
            break

    if not quote:
        return {"regular": None, "previous_close": None, "non_regular": None, "session": None, "source": None}

    non_regular = pd.to_numeric(
        quote.get("last_non_reg_trade_price", quote.get("last_extended_hours_trade_price")),
        errors="coerce",
    )
    regular = pd.to_numeric(quote.get("last_trade_price"), errors="coerce")
    previous_close = pd.to_numeric(
        quote.get("adjusted_previous_close", quote.get("previous_close")),
        errors="coerce",
    )
    timestamp_text = str(
        quote.get("venue_last_non_reg_trade_time")
        or quote.get("updated_at")
        or ""
    ).strip()
    session = classify_extended_session(timestamp_text)

    return {
        "regular": float(regular) if not pd.isna(regular) else None,
        "previous_close": float(previous_close) if not pd.isna(previous_close) else None,
        "non_regular": float(non_regular) if not pd.isna(non_regular) else None,
        "session": session,
        "source": f"robinhood_{session}" if session else None,
        "timestamp": timestamp_text or None,
    }


_BATCH_QUOTES: dict[str, dict[str, float | str | None]] = {}
_ETF_HOLDINGS_CACHE: dict[str, pd.DataFrame] = {}
_USE_ROBINHOOD = True


def set_use_robinhood(val: bool):
    global _USE_ROBINHOOD
    _USE_ROBINHOOD = val


def set_batch_quotes(quotes: dict[str, dict[str, float | str | None]]):
    _BATCH_QUOTES.clear()
    _BATCH_QUOTES.update(quotes)


def build_batch_quote_cache(tickers: list[str]) -> dict[str, dict[str, float | str | None]]:
    if yf is None:
        return {}

    valid_tickers = [ticker for ticker in tickers if re.match(r"^[A-Z][A-Z0-9.\-]*$", ticker)]
    if not valid_tickers:
        return {}
    active_session = current_extended_session_bucket()

    try:
        hist = yf.download(
            tickers=valid_tickers,
            period="2d",
            interval="1m",
            prepost=True,
            progress=False,
            auto_adjust=False,
            threads=True,
            group_by="column",
        )
    except Exception:
        return {}

    if hist.empty or "Close" not in hist.columns:
        return {}

    close_df = hist["Close"]
    if isinstance(close_df, pd.Series):
        close_df = close_df.to_frame(name=valid_tickers[0])

    out: dict[str, dict[str, float | str | None]] = {}
    for ticker in close_df.columns:
        series = close_df[ticker].dropna()
        if series.empty:
            continue

        try:
            eastern_index = series.index.tz_convert(EASTERN_OFFSET)
        except Exception:
            eastern_index = series.index

        frame = pd.DataFrame({"price": series.to_numpy()}, index=eastern_index)
        latest_date = frame.index[-1].date()
        latest_day_frame = frame[frame.index.date == latest_date]
        # Each day has its own boundary, including the prior premarket anchor.
        closes = {day: equity_close(day) for day in set(frame.index.date)}
        regular_mask = [
            REGULAR_OPEN <= stamp.time() < closes[stamp.date()] for stamp in frame.index
        ]
        any_regular_frame = frame.loc[regular_mask]
        regular_frame = any_regular_frame[any_regular_frame.index.date == latest_date]
        regular = None
        previous_close = None

        regular_dates = sorted(set(any_regular_frame.index.date)) if not any_regular_frame.empty else []
        if not regular_frame.empty:
            regular = float(regular_frame["price"].iloc[-1])
            earlier_dates = [d for d in regular_dates if d < latest_date]
            if earlier_dates:
                previous_close = float(
                    any_regular_frame[any_regular_frame.index.date == earlier_dates[-1]]["price"].iloc[-1]
                )
        elif regular_dates:
            last_regular_date = regular_dates[-1]
            last_regular_day_frame = any_regular_frame[any_regular_frame.index.date == last_regular_date]
            if not last_regular_day_frame.empty:
                regular = float(last_regular_day_frame["price"].iloc[-1])

            earlier_dates = [d for d in regular_dates if d < last_regular_date]
            if earlier_dates:
                prior_regular_day_frame = any_regular_frame[any_regular_frame.index.date == earlier_dates[-1]]
                if not prior_regular_day_frame.empty:
                    previous_close = float(prior_regular_day_frame["price"].iloc[-1])

        post = None
        post_source = None
        extended_hours_session = None
        overnight = None
        overnight_source = None
        overnight_session = None
        premarket = None
        premarket_source = None
        premarket_session = None

        # Keep the completed session's AH print after midnight ET. Its date
        # follows the regular-session anchor, not the wall-clock calendar day.
        post_day_frame = frame[frame.index.date == regular_dates[-1]] if regular_dates else frame.iloc[0:0]
        post_frame = post_day_frame[
            post_day_frame.index.map(
                lambda ts: closes[ts.date()] <= ts.time() < POST_MARKET_CLOSE
            )
        ]
        if not post_frame.empty:
            post = float(post_frame["price"].iloc[-1])
            post_source = "yahoo_post"
            extended_hours_session = "post_market"

        premarket_frame = latest_day_frame[
            latest_day_frame.index.map(
                lambda ts: PREMARKET_START <= ts.timetz().replace(tzinfo=None) < REGULAR_OPEN
            )
        ]
        if not premarket_frame.empty and latest_date == now_eastern().date():
            premarket = float(premarket_frame["price"].iloc[-1])
            premarket_source = "yahoo_pre"
            premarket_session = "overnight_pre_market"

        if active_session == "overnight":
            now_et = now_eastern()
            if now_et.timetz().replace(tzinfo=None) >= POST_MARKET_CLOSE:
                overnight_frame = latest_day_frame[
                    latest_day_frame.index.map(
                        lambda ts: ts.timetz().replace(tzinfo=None) >= POST_MARKET_CLOSE
                    )
                ]
            else:
                overnight_frame = latest_day_frame[
                    latest_day_frame.index.map(
                        lambda ts: ts.timetz().replace(tzinfo=None) < OVERNIGHT_END
                    )
                ]
        else:
            overnight_frame = latest_day_frame.iloc[0:0]
        if not overnight_frame.empty and latest_date == now_eastern().date():
            overnight = float(overnight_frame["price"].iloc[-1])
            overnight_source = "yahoo_pre"
            overnight_session = "overnight"

        out[str(ticker).upper()] = {
            "regular_date": str(regular_dates[-1]) if regular_dates else None,
            "yahoo_post_asof": post_frame.index[-1].isoformat() if post is not None else None,
            "yahoo_pre_asof": premarket_frame.index[-1].isoformat() if premarket is not None else None,
            "regular": regular,
            "previous_close": previous_close,
            "post": post,
            "post_source": post_source,
            "extended_hours_session": extended_hours_session,
            "overnight": overnight if active_session == "overnight" else None,
            "overnight_source": overnight_source if active_session == "overnight" else None,
            "overnight_session": overnight_session if active_session == "overnight" else None,
            "premarket": premarket if active_session == "pre_market" else None,
            "premarket_source": premarket_source if active_session == "pre_market" else None,
            "premarket_session": premarket_session if active_session == "pre_market" else None,
            "exchange": None,
        }
    return out


def print_final_ah_quotes() -> None:
    print("\nFinal Available After-Hours Quotes (not premarket or perps)")
    print("Change versus last regular-session bar (closing reference), per share.")
    for ticker in ("XLK", "SPY", "QQQ"):
        quote = _BATCH_QUOTES.get(ticker, {})
        price = quote.get("post")
        timestamp = quote.get("yahoo_post_asof")
        if price is None or pd.isna(price) or not timestamp:
            print(f"{ticker}: N/A (no after-hours quote available)")
        else:
            regular = quote.get("regular")
            if regular is not None and math.isfinite(regular) and regular > 0:
                change = price - regular
                move = f"{change:+,.2f} USD ({100.0 * change / regular:+.2f}%)"
            else:
                move = "N/A (no closing reference)"
            print(f"{ticker}: ${price:,.2f} | AH change: {move} | As of {timestamp}")


def fetch_quote_snapshot(ticker: str, *, allow_numeric_symbol: bool = False) -> dict[str, float | str | None]:
    if yf is None:
        raise RuntimeError("yfinance not installed. Run: pip install yfinance")
    if allow_numeric_symbol:
        is_valid = bool(re.match(r"^[A-Z0-9.\-]+$", ticker))
    else:
        is_valid = bool(re.match(r"^[A-Z][A-Z0-9.\-]*$", ticker))
    if not is_valid:
        return {"regular": None, "previous_close": None, "post": None, "post_source": None, "extended_hours_session": None, "exchange": None}

    batch_quote = _BATCH_QUOTES.get(ticker)
    if batch_quote is not None:
        regular = batch_quote.get("regular")
        previous_close = batch_quote.get("previous_close")
        post = batch_quote.get("post")
        post_source = batch_quote.get("post_source")
        extended_hours_session = batch_quote.get("extended_hours_session")
        overnight = batch_quote.get("overnight")
        overnight_source = batch_quote.get("overnight_source")
        overnight_session = batch_quote.get("overnight_session")
        premarket = batch_quote.get("premarket")
        premarket_source = batch_quote.get("premarket_source")
        premarket_session = batch_quote.get("premarket_session")
        exchange = batch_quote.get("exchange")
        tk_info_needed = False
    else:
        regular = None
        previous_close = None
        post = None
        post_source = None
        extended_hours_session = None
        overnight = None
        overnight_source = None
        overnight_session = None
        premarket = None
        premarket_source = None
        premarket_session = None
        exchange = None
        tk_info_needed = True

    if tk_info_needed:
        active_session = current_extended_session_bucket()
        tk = yf.Ticker(ticker)
        try:
            info = tk.info or {}
        except Exception:
            info = {}
        try:
            fast = dict(tk.fast_info)
        except Exception:
            fast = {}

        if regular is None:
            regular = info.get("regularMarketPrice")
            if regular is None or pd.isna(regular):
                regular = fast.get("lastPrice")
        if previous_close is None:
            previous_close = info.get("regularMarketPreviousClose")
            if previous_close is None or pd.isna(previous_close):
                previous_close = fast.get("regularMarketPreviousClose")
        post = info.get("postMarketPrice")
        post_source = "yahoo_post"
        if post is None or pd.isna(post):
            post = fast.get("postMarketPrice")
            post_source = "yahoo_post"
        if post is None or pd.isna(post):
            post = info.get("preMarketPrice")
            post_source = "yahoo_pre"
        if post is None or pd.isna(post):
            post = fast.get("preMarketPrice")
            post_source = "yahoo_pre"
        if post is None or pd.isna(post):
            post_source = None
        if post_source == "yahoo_post":
            extended_hours_session = "post_market"
        elif post_source == "yahoo_pre":
            if active_session == "pre_market":
                premarket = post
                premarket_source = post_source
                premarket_session = "overnight_pre_market"
            elif active_session == "overnight":
                overnight = post
                overnight_source = post_source
                overnight_session = "overnight"
            post = None
            post_source = None
            extended_hours_session = None
        exchange = info.get("exchange") or fast.get("exchange")
    else:
        post = batch_quote.get("post") if batch_quote else None
        post_source = batch_quote.get("post_source") if batch_quote else None
        extended_hours_session = batch_quote.get("extended_hours_session") if batch_quote else None
        if (
            (post is None or pd.isna(post) or post_source is None)
            and (overnight is None or pd.isna(overnight))
            and (premarket is None or pd.isna(premarket))
        ):
            active_session = current_extended_session_bucket()
            tk = yf.Ticker(ticker)
            try:
                fast = dict(tk.fast_info)
            except Exception:
                fast = {}
            post = fast.get("postMarketPrice")
            post_source = "yahoo_post"
            if post is None or pd.isna(post):
                post = fast.get("preMarketPrice")
                post_source = "yahoo_pre"
            if post is None or pd.isna(post):
                post_source = None
            if post_source == "yahoo_post":
                extended_hours_session = "post_market"
            elif post_source == "yahoo_pre":
                if active_session == "pre_market":
                    premarket = post
                    premarket_source = post_source
                    premarket_session = "overnight_pre_market"
                elif active_session == "overnight":
                    overnight = post
                    overnight_source = post_source
                    overnight_session = "overnight"
                post = None
                post_source = None
                extended_hours_session = None

    snapshot_pre_asof = None
    regular_date = (batch_quote or {}).get("regular_date")
    if current_extended_session_bucket() == "pre_market":
        # Intraday bars can lag the quote endpoint after a market holiday.
        try:
            snapshot = yf.Ticker(ticker).info or {}
            # The last 15:59 bar is not the exchange close on half-days.
            close_value = snapshot.get("regularMarketPrice")
            close_time = snapshot.get("regularMarketTime")
            if close_value is not None and close_time is not None:
                close_stamp = datetime.fromtimestamp(float(close_time), UTC).astimezone(EASTERN_OFFSET)
                close_value = float(close_value)
                if (math.isfinite(close_value) and close_value > 0
                        and close_stamp.date() < now_eastern().date()
                        and (not regular_date or close_stamp.date().isoformat() >= str(regular_date))):
                    regular = close_value
                    regular_date = close_stamp.date().isoformat()
                    if batch_quote is not None:
                        batch_quote["regular"] = regular
                        batch_quote["regular_date"] = regular_date
            value = float(snapshot.get("preMarketPrice"))
            stamp = datetime.fromtimestamp(float(snapshot.get("preMarketTime")), UTC).astimezone(EASTERN_OFFSET)
            age = (now_eastern() - stamp).total_seconds()
            if math.isfinite(value) and value > 0 and 0 <= age <= 900 and stamp.date() == now_eastern().date():
                bar_stamp = (batch_quote or {}).get("yahoo_pre_asof")
                if not bar_stamp or stamp >= datetime.fromisoformat(str(bar_stamp)):
                    premarket = value
                    premarket_source = "yahoo_pre"
                    premarket_session = "overnight_pre_market"
                    snapshot_pre_asof = stamp.isoformat()
        except (TypeError, ValueError, OverflowError, OSError):
            pass
        except Exception:
            pass

    # A fresh snapshot may be unavailable while an old intraday bar remains.
    # Validate the selected bar too, not just the snapshot replacement.
    if premarket is not None:
        try:
            stamp = datetime.fromisoformat(str(snapshot_pre_asof or (batch_quote or {}).get("yahoo_pre_asof")))
            age = (now_eastern() - stamp).total_seconds()
            if not 0 <= age <= 900:
                premarket = premarket_source = premarket_session = None
        except (TypeError, ValueError):
            premarket = premarket_source = premarket_session = None

    robinhood_quote = fetch_robinhood_quote_snapshot(ticker) if _USE_ROBINHOOD else {}
    if robinhood_quote.get("session") in {"overnight", "pre_market"}:
        try:
            stamp = datetime.fromisoformat(str(robinhood_quote.get("timestamp")).replace("Z", "+00:00"))
            age = (now_eastern() - stamp).total_seconds()
            if not 0 <= age <= 900:
                robinhood_quote = {}
        except (TypeError, ValueError):
            robinhood_quote = {}
    if robinhood_quote.get("session") in {"overnight", "pre_market"}:
        if robinhood_quote.get("session") == "pre_market":
            premarket = robinhood_quote.get("non_regular")
            premarket_source = robinhood_quote.get("source")
            premarket_session = "overnight_pre_market"
        else:
            overnight = robinhood_quote.get("non_regular")
            overnight_source = robinhood_quote.get("source")
            overnight_session = "overnight"

    return {
        "regular": float(regular) if regular is not None and not pd.isna(regular) else None,
        "previous_close": float(previous_close) if previous_close is not None and not pd.isna(previous_close) else None,
        "post": float(post) if post is not None and not pd.isna(post) else None,
        "post_source": post_source,
        "extended_hours_session": extended_hours_session,
        "exchange": exchange,
        "overnight": float(overnight) if overnight is not None and not pd.isna(overnight) else None,
        "overnight_source": overnight_source,
        "overnight_session": overnight_session,
        "premarket": float(premarket) if premarket is not None and not pd.isna(premarket) else None,
        "premarket_source": premarket_source,
        "premarket_session": premarket_session,
        "overnight_timestamp": robinhood_quote.get("timestamp"),
        "regular_date": regular_date,
        "yahoo_post_asof": (batch_quote or {}).get("yahoo_post_asof"),
        "yahoo_pre_asof": snapshot_pre_asof or (batch_quote or {}).get("yahoo_pre_asof"),
    }


def choose_after_hours_price(
    ticker: str,
    quote: dict[str, float | str | None],
    perp_quote: dict[str, float | str | None],
    *,
    prefer_perp: bool = False,
    overnight: bool = False,
) -> tuple[float | None, str | None]:
    if prefer_perp and perp_quote.get("synthetic_price") is not None:
        return perp_quote["synthetic_price"], perp_quote.get("price_source")

    if overnight:
        active_session = current_extended_session_bucket()
        overnight_price = quote.get("overnight")
        overnight_source = quote.get("overnight_source")
        premarket_price = quote.get("premarket")
        premarket_source = quote.get("premarket_source")
        post_price = quote.get("post")
        post_source = quote.get("post_source")

        if active_session == "pre_market":
            if premarket_price is not None:
                return premarket_price, premarket_source
            if overnight_price is not None:
                return overnight_price, overnight_source
        elif active_session == "overnight":
            if overnight_price is not None:
                return overnight_price, overnight_source
            if premarket_price is not None:
                return premarket_price, premarket_source

        # A completed after-hours print is not an overnight quote.
        return None, None

    if current_extended_session_bucket() == "pre_market":
        # Missing current premarket is not yesterday's completed AH session.
        return quote.get("premarket"), quote.get("premarket_source")
    after_hours_price = quote.get("post")
    after_hours_source = quote.get("post_source")
    if after_hours_price is None:
        premarket_price = quote.get("premarket")
        premarket_source = quote.get("premarket_source")
        if premarket_price is not None:
            return premarket_price, premarket_source
    if after_hours_price is None and perp_quote.get("synthetic_price") is not None:
        return perp_quote["synthetic_price"], perp_quote.get("price_source")
    return after_hours_price, after_hours_source


def fetch_hyperliquid_perp_snapshots(dex: str = "") -> dict[str, dict[str, float | str | None]]:
    if requests is None:
        return {}

    try:
        response = requests.post(
            HYPERLIQUID_INFO_URL,
            json={"type": "metaAndAssetCtxs", "dex": dex},
            headers={"Content-Type": "application/json"},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception:
        return {}

    out: dict[str, dict[str, float | str | None]] = {}
    metadata, contexts = payload
    for asset, context in zip(metadata.get("universe", []), contexts):
        if asset.get("isDelisted"):
            continue
        symbol = asset.get("name")
        mid = context.get("midPx")
        symbol = str(symbol or "").strip().upper()
        if not symbol:
            continue

        mid_price = pd.to_numeric(mid, errors="coerce")
        if pd.isna(mid_price) or not math.isfinite(float(mid_price)) or mid_price <= 0:
            continue
        synthetic_price = mid_price
        price_source = "hyperliquid_mid"

        out[symbol] = {
            "prev_day_price": context.get("prevDayPx"),
            "ticker": symbol,
            "symbol": symbol,
            "synthetic_price": float(synthetic_price) if not pd.isna(synthetic_price) else None,
            "mid_price": float(mid_price) if not pd.isna(mid_price) else None,
            "price_source": price_source if not pd.isna(synthetic_price) else None,
            "dex": dex,
        }
    return out


def print_index_perps():
    """Display index and oil perps without including them in portfolio valuation."""
    quotes = fetch_hyperliquid_perp_snapshots(dex="xyz")
    rows = []
    for label, symbol in (
        ("NAS PERP", "XYZ:XYZ100"),
        ("SPX PERP", "XYZ:SP500"),
        ("WTI OIL PERP", "XYZ:CL"),
        ("BRENT OIL PERP", "XYZ:BRENTOIL"),
    ):
        quote = quotes.get(symbol, {})
        price = pd.to_numeric(quote.get("mid_price"), errors="coerce")
        previous = pd.to_numeric(quote.get("prev_day_price"), errors="coerce")
        valid = pd.notna(price) and math.isfinite(price) and price > 0
        baseline_valid = pd.notna(previous) and math.isfinite(previous) and previous > 0
        change = price - previous if valid and baseline_valid else float("nan")
        rows.append({
            "market": label,
            "symbol": symbol,
            "mid": price if valid else float("nan"),
            "change_24h": change,
            "change_24h_pct": change / previous * 100 if baseline_valid else float("nan"),
            "status": "available" if valid else "unavailable",
        })
    print("\nIndex & Oil Perps (Hyperliquid xyz)")
    print("24-hour change versus venue prevDayPx; NOT exchange-close change or CME futures.")
    print(pd.DataFrame(rows).to_string(index=False, na_rep="N/A", float_format=lambda v: f"{v:,.2f}"))


def choose_direct_perp_price(
    ticker: str,
    direct_perp_cache: dict[str, dict[str, float | str | None]],
) -> tuple[float | None, str | None]:
    config = DIRECT_PERP_CONFIG.get(ticker, {})
    source = str(config.get("source") or "").strip().lower()
    symbol = str(config.get("symbol") or ticker).strip().upper()
    dex = str(config.get("dex") or "").strip().lower()
    if source != "hyperliquid":
        return None, None

    cache_key = f"{dex}:{symbol}".upper() if dex else symbol
    perp_quote = direct_perp_cache.get(cache_key, {})
    price = perp_quote.get("synthetic_price")
    source_label = perp_quote.get("price_source")
    return (price, source_label) if price is not None else (None, None)


def fetch_etf_holdings(holdings_url: str) -> pd.DataFrame:
    if holdings_url in _ETF_HOLDINGS_CACHE:
        return _ETF_HOLDINGS_CACHE[holdings_url].copy()
    if requests is None:
        return pd.DataFrame()
    try:
        html = requests.get(holdings_url, timeout=20, headers={"User-Agent": "Mozilla/5.0"}).text
        tables = pd.read_html(StringIO(html))
    except Exception:
        return pd.DataFrame()

    if not tables:
        return pd.DataFrame()
    holdings = tables[0].copy()
    expected = {"Symbol", "Name", "% Weight"}
    if not expected.issubset(set(holdings.columns)):
        return pd.DataFrame()

    holdings["weight_pct"] = pd.to_numeric(
        holdings["% Weight"].astype(str).str.replace("%", "", regex=False),
        errors="coerce",
    )
    holdings["name_upper"] = holdings["Name"].astype(str).str.upper()
    _ETF_HOLDINGS_CACHE[holdings_url] = holdings.copy()
    return holdings


def map_dram_component_ticker(symbol: str, name: str) -> str | None:
    symbol_text = str(symbol).strip().upper()
    name_text = str(name).strip().upper()

    if symbol_text in {"MU", "SNDK", "STX", "WDC"}:
        return symbol_text

    for key, proxy in DRAM_PROXY_MAP.items():
        if key in name_text:
            return proxy
    return None


def build_etf_proxy_snapshot(
    ticker: str,
    perp_cache: dict[str, dict[str, float | str | None]],
    prefer_perp: bool,
    quote_cache: dict[str, dict[str, float | str | None]],
    overnight: bool = False,
) -> dict[str, float | str | None]:
    config = ETF_PROXY_CONFIG.get(ticker, {})
    holdings_url = str(config.get("holdings_url") or "").strip()
    if not holdings_url:
        return {}

    holdings = fetch_etf_holdings(holdings_url)
    if holdings.empty:
        return {}

    rows: list[dict[str, object]] = []
    weighted_return = 0.0
    covered_weight = 0.0

    for _, row in holdings.iterrows():
        if ticker == "DRAM":
            proxy_ticker = map_dram_component_ticker(row.get("Symbol"), row.get("Name"))
        else:
            proxy_ticker = None
        weight_pct = pd.to_numeric(row.get("weight_pct"), errors="coerce")
        if proxy_ticker is None or pd.isna(weight_pct) or weight_pct <= 0:
            continue

        if proxy_ticker not in quote_cache:
            quote_cache[proxy_ticker] = fetch_quote_snapshot(
                proxy_ticker,
                allow_numeric_symbol=("." in proxy_ticker and proxy_ticker[0].isdigit()),
            )
        quote = quote_cache[proxy_ticker]
        perp_quote = perp_cache.get(proxy_ticker, {})
        regular = quote.get("regular")
        after_hours_price, after_hours_source = choose_after_hours_price(
            proxy_ticker,
            quote,
            perp_quote,
            prefer_perp=prefer_perp,
            overnight=overnight,
        )
        if regular is None or after_hours_price is None or regular == 0:
            continue

        component_return = (after_hours_price - regular) / regular
        weight_frac = float(weight_pct) / 100.0
        weighted_return += weight_frac * component_return
        covered_weight += weight_frac
        rows.append(
            {
                "component": proxy_ticker,
                "weight_pct": float(weight_pct),
                "regular": regular,
                "after_hours": after_hours_price,
                "after_hours_source": after_hours_source,
                "component_return_pct": component_return * 100.0,
            }
        )

    if not rows:
        return {}

    return {
        "weighted_return": weighted_return,
        "covered_weight": covered_weight,
        "components_used": rows,
        "source": str(config.get("source_label") or "etf_holdings_proxy_partial"),
    }


def build_leveraged_proxy_snapshot(
    ticker: str,
    perp_cache: dict[str, dict[str, float | str | None]],
    prefer_perp: bool,
    quote_cache: dict[str, dict[str, float | str | None]],
    overnight: bool = False,
) -> dict[str, float | str | None]:
    proxy_meta = LEVERAGED_PROXY_MAP.get(ticker)
    if not proxy_meta:
        return {}

    underlying = str(proxy_meta["underlying"]).upper()
    leverage = float(proxy_meta["leverage"])
    if underlying not in quote_cache:
        quote_cache[underlying] = fetch_quote_snapshot(underlying)
    quote = quote_cache[underlying]
    perp_quote = perp_cache.get(underlying, {})
    regular = quote.get("regular")
    after_hours_price, after_hours_source = choose_after_hours_price(
        underlying,
        quote,
        perp_quote,
        prefer_perp=prefer_perp,
        overnight=overnight,
    )
    if regular is None or after_hours_price is None or regular == 0:
        return {}

    if ticker in {"XQQI", "QQQI"}:
        target = quote_cache.get(ticker, {})
        session = current_extended_session_bucket()
        expected_source = "yahoo_pre" if session == "pre_market" else "yahoo_post"
        timestamp = quote.get(f"{expected_source}_asof")
        # Do not substitute a perp or yesterday's AH print for current premarket.
        if after_hours_source != expected_source or not timestamp:
            return {}
        if not target.get("regular_date") or target.get("regular_date") != quote.get("regular_date"):
            return {}
        if session == "pre_market":
            age = now_eastern() - datetime.fromisoformat(str(timestamp))
            if age.total_seconds() < 0 or age.total_seconds() > 900:
                return {}

    underlying_return = (after_hours_price - regular) / regular
    leveraged_return = leverage * underlying_return
    return {
        "ticker": ticker,
        "underlying": underlying,
        "leverage": leverage,
        "regular_underlying": regular,
        "after_hours_underlying": after_hours_price,
        "underlying_return": underlying_return,
        "leveraged_return": leveraged_return,
        "source": f"leveraged_proxy_{underlying}",
        "underlying_source": after_hours_source,
        "asof": quote.get(f"{after_hours_source}_asof"),
        "label": proxy_meta.get("label"),
    }


def fetch_equity_perp_snapshots() -> dict[str, dict[str, float | str | None]]:
    """Use active XYZ equity markets; never substitute Coinbase index prices."""
    snapshots = fetch_hyperliquid_perp_snapshots(dex="xyz")
    return {
        symbol.split(":", 1)[-1]: {
            **quote,
            "product_id": symbol,
            "ticker": symbol.split(":", 1)[-1],
        }
        for symbol, quote in snapshots.items()
    }


def estimate_option_after_hours_price(row: pd.Series, underlying_regular: float, underlying_post: float) -> tuple[float, str]:
    option_type = str(row["Opt Type"]).strip().upper()
    strike = float(row["Strike Price"])
    option_mark = clean_numeric(row.get("Price"))
    time_to_expiry = year_fraction_to_expiry(row["Expiration"])

    if option_mark <= 0 or pd.isna(time_to_expiry):
        return option_mark, "mark"

    iv = implied_volatility(
        option_mark, underlying_regular, strike, time_to_expiry,
        RISK_FREE_RATE, option_type, DIVIDEND_YIELD,
    )
    if iv is not None:
        return bs_price(underlying_post, strike, time_to_expiry, RISK_FREE_RATE, iv, option_type, DIVIDEND_YIELD), "bs_iv_hold"

    regular_intrinsic = max(underlying_regular - strike, 0.0) if option_type == "C" else max(strike - underlying_regular, 0.0)
    post_intrinsic = max(underlying_post - strike, 0.0) if option_type == "C" else max(strike - underlying_post, 0.0)
    fallback_price = max(0.0, option_mark + (post_intrinsic - regular_intrinsic))
    return fallback_price, "intrinsic_fallback"


def first_non_null(series: pd.Series):
    non_null = series.dropna()
    return non_null.iloc[0] if not non_null.empty else None


def inconsistent_option_symbols(holdings: pd.DataFrame) -> set[str]:
    """Flag contradictory same-expiry marks; do not invent replacement prices."""
    flagged: set[str] = set()
    options = holdings[holdings["Is Option"]]
    for _, group in options.groupby(["Underlying", "Expiration", "Opt Type"]):
        rows = list(group.sort_values("Strike Price").iterrows())
        for (_, low), (_, high) in zip(rows, rows[1:]):
            width = float(high["Strike Price"] - low["Strike Price"])
            if width <= 0:
                continue
            difference = float(low["Price Numeric"] - high["Price Numeric"])
            if low["Opt Type"] == "P":
                difference = -difference
            if difference < -0.01 or difference > width + 0.01:
                flagged.update([str(low["Symbol"]), str(high["Symbol"])])
    return flagged


def build_after_hours_report(
    csv_path: Path,
    prefer_perp: bool = False,
    prefer_etf_proxy: bool = False,
    overnight: bool = False,
    use_robinhood: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    holdings = load_schwab_holdings(csv_path)
    suspect_symbols = inconsistent_option_symbols(holdings)
    set_use_robinhood(use_robinhood or overnight)

    unique_tickers = {str(ticker).strip().upper() for ticker in holdings["Underlying"].dropna().astype(str)}
    unique_tickers.update({"XLK", "SPY", "QQQ"})
    unique_tickers.update(
        str(meta.get("underlying") or "").strip().upper()
        for meta in LEVERAGED_PROXY_MAP.values()
        if str(meta.get("underlying") or "").strip()
    )
    if "DRAM" in unique_tickers:
        unique_tickers.update({"MU", "SNDK", "STX", "WDC", "000660.KS", "005930.KS", "285A.T", "2408.TW", "2344.TW", "603986.SS"})
    unique_tickers.discard("SNAXX")
    batch_quotes = build_batch_quote_cache(sorted(unique_tickers))
    set_batch_quotes(batch_quotes)

    quote_cache: dict[str, dict[str, float | str | None]] = {
        "SNAXX": {"regular": 1.0, "previous_close": 1.0, "post": None, "post_source": None,
                  "extended_hours_session": None, "exchange": None}
    }
    perp_cache = fetch_equity_perp_snapshots()
    direct_perp_cache: dict[str, dict[str, float | str | None]] = {}
    for config in DIRECT_PERP_CONFIG.values():
        if str(config.get("source") or "").strip().lower() == "hyperliquid":
            dex = str(config.get("dex") or "").strip().lower()
            if dex:
                direct_perp_cache.update(fetch_hyperliquid_perp_snapshots(dex=dex))
    etf_proxy_cache: dict[str, dict[str, float | str | None]] = {}
    leveraged_proxy_cache: dict[str, dict[str, float | str | None]] = {}
    position_rows: list[dict[str, object]] = []

    for _, row in holdings.iterrows():
        ticker = str(row["Underlying"]).strip().upper()
        market_value = clean_numeric(row.get("Mkt Val (Market Value)"))
        if market_value == 0.0 and ticker not in {"SNAXX"}:
            continue

        if ticker not in quote_cache:
            try:
                quote_cache[ticker] = fetch_quote_snapshot(ticker)
            except Exception:
                quote_cache[ticker] = {"regular": None, "previous_close": None, "post": None, "post_source": None, "extended_hours_session": None, "exchange": None}
        quote = quote_cache[ticker]
        perp_quote = perp_cache.get(ticker, {})

        asset_type = str(row.get("Asset Type Normalized", "")).strip()
        is_option = bool(row.get("Is Option"))
        qty = float(row.get("Qty", 0.0))
        multiplier = 100.0 if is_option else 1.0

        regular_price = quote["regular"]
        after_hours_price, after_hours_source = choose_after_hours_price(
            ticker,
            quote,
            perp_quote,
            prefer_perp=prefer_perp,
            overnight=overnight,
        )
        if ticker in DIRECT_PERP_CONFIG and regular_price is not None:
            direct_perp_price, direct_perp_source = choose_direct_perp_price(ticker, direct_perp_cache)
            if direct_perp_price is not None and (prefer_perp or after_hours_price is None):
                after_hours_price = direct_perp_price
                after_hours_source = direct_perp_source
        if ticker in LEVERAGED_PROXY_MAP and regular_price is not None:
            if ticker not in leveraged_proxy_cache:
                leveraged_proxy_cache[ticker] = build_leveraged_proxy_snapshot(
                    ticker,
                    perp_cache,
                    prefer_perp,
                    quote_cache,
                    overnight=overnight,
                )
            leveraged_proxy = leveraged_proxy_cache.get(ticker, {})
            if leveraged_proxy:
                proxy_return = float(leveraged_proxy["leveraged_return"])

                use_proxy = prefer_perp or after_hours_price is None or LEVERAGED_PROXY_MAP[ticker].get("prefer_proxy", False)
                # A QQQ return estimate is not an executable ETF quote. Use
                # the ETF's own print unless a proxy was explicitly requested.

                if use_proxy:
                    after_hours_price = regular_price * (1.0 + proxy_return)
                    after_hours_source = str(leveraged_proxy["source"])
        if ticker in ETF_PROXY_CONFIG and regular_price is not None:
            if ticker not in etf_proxy_cache:
                etf_proxy_cache[ticker] = build_etf_proxy_snapshot(
                    ticker,
                    perp_cache,
                    prefer_perp,
                    quote_cache,
                    overnight=overnight,
                )
            etf_proxy = etf_proxy_cache.get(ticker, {})
            if etf_proxy and (prefer_etf_proxy or after_hours_price is None):
                after_hours_price = regular_price * (1.0 + float(etf_proxy["weighted_return"]))
                after_hours_source = str(etf_proxy["source"])
        pricing_method = "unchanged"

        if is_option:
            if regular_price is not None and after_hours_price is not None:
                estimated_option_price, pricing_method = estimate_option_after_hours_price(row, regular_price, after_hours_price)
                price_change = estimated_option_price - clean_numeric(row.get("Price"))
                ah_pl = qty * multiplier * price_change
                ah_mark = estimated_option_price
            else:
                ah_pl = 0.0
                ah_mark = clean_numeric(row.get("Price"))
        elif after_hours_price is not None and regular_price is not None:
            price_change = after_hours_price - regular_price
            ah_pl = qty * price_change
            ah_mark = after_hours_price
            pricing_method = "extended_hours"
        else:
            ah_pl = 0.0
            ah_mark = clean_numeric(row.get("Price")) if not is_option else clean_numeric(row.get("Price"))

        position_rows.append(
            {
                "ticker": ticker,
                "symbol": row.get("Symbol"),
                "asset_type": asset_type,
                "is_option": is_option,
                "qty": qty,
                "regular_underlying": regular_price,
                "after_hours_underlying": after_hours_price,
                "after_hours_source": after_hours_source,
                "extended_hours_session": (
                    "perp"
                    if isinstance(after_hours_source, str) and after_hours_source.startswith("hyperliquid")
                    else quote.get("overnight_session")
                    if after_hours_source == "yahoo_pre"
                    else quote.get("premarket_session")
                    if after_hours_source == "robinhood_pre_market"
                    else "overnight"
                    if isinstance(after_hours_source, str) and after_hours_source == "robinhood_overnight"
                    else "overnight_pre_market"
                    if (
                        isinstance(after_hours_source, str)
                        and after_hours_source.startswith("leveraged_proxy_")
                        and leveraged_proxy_cache.get(ticker, {}).get("underlying_source") == "yahoo_pre"
                    )
                    else "post_market"
                    if isinstance(after_hours_source, str) and after_hours_source == "robinhood_post_market"
                    else "pre_market"
                    if isinstance(after_hours_source, str) and after_hours_source == "robinhood_pre_market"
                    else quote.get("extended_hours_session")
                ),
                "perp_symbol": perp_quote.get("product_id"),
                "perp_index_price": perp_quote.get("index_price"),
                "perp_last_price": perp_quote.get("last_price"),
                "leveraged_proxy_underlying": leveraged_proxy_cache.get(ticker, {}).get("underlying") if ticker in LEVERAGED_PROXY_MAP else None,
                "bar_asof_et": leveraged_proxy_cache.get(ticker, {}).get("asof") if str(after_hours_source).startswith("leveraged_proxy_") else quote.get(f"{after_hours_source}_asof") if not overnight else None,
                "leveraged_proxy_leverage": leveraged_proxy_cache.get(ticker, {}).get("leverage") if ticker in LEVERAGED_PROXY_MAP else None,
                "etf_proxy_coverage_pct": float(etf_proxy_cache.get(ticker, {}).get("covered_weight", 0.0)) * 100.0 if ticker in ETF_PROXY_CONFIG and etf_proxy_cache.get(ticker) else None,
                "current_market_value": market_value,
                "estimated_ah_price": ah_mark,
                "estimated_ah_pl": ah_pl,
                "pricing_method": pricing_method,
                "mark_warning": "inconsistent_same_expiry_marks" if str(row.get("Symbol")) in suspect_symbols else "",
            }
        )

    positions = pd.DataFrame(position_rows)
    by_ticker = (
        positions.groupby("ticker", as_index=False)
        .agg(
            current_market_value=("current_market_value", "sum"),
            extended_price_used=("after_hours_underlying", first_non_null),
            bar_asof_et=("bar_asof_et", first_non_null),
            extended_price_source=("after_hours_source", first_non_null),
            estimated_ah_pl=("estimated_ah_pl", "sum"),
        )
        .sort_values("estimated_ah_pl", ascending=True)
    )
    return positions, by_ticker


def fetch_index_futures_snapshot() -> pd.DataFrame:
    if yf is None:
        return pd.DataFrame(columns=["label", "symbol", "last", "source"])

    contracts = [
        {"label": "NAS FUTS", "symbol": "NQ=F"},
        {"label": "SPX FUTS", "symbol": "ES=F"},
    ]
    rows: list[dict[str, object]] = []

    for contract in contracts:
        symbol = str(contract["symbol"])
        last = None
        source = None
        try:
            tk = yf.Ticker(symbol)
            fast = {}
            try:
                fast = dict(tk.fast_info)
            except Exception:
                fast = {}

            last = fast.get("lastPrice")
            if last is None or pd.isna(last):
                last = fast.get("last_price")
            if last is not None and not pd.isna(last):
                source = "yahoo_fast_info"

            if last is None or pd.isna(last):
                hist = tk.history(period="2d", interval="5m", prepost=True, auto_adjust=False)
                closes = hist["Close"].dropna() if "Close" in hist else pd.Series(dtype=float)
                if not closes.empty:
                    last = float(closes.iloc[-1])
                    source = "yahoo_5m_close"
        except Exception:
            last = None
            source = None

        rows.append(
            {
                "label": contract["label"],
                "symbol": symbol,
                "last": float(last) if last is not None and not pd.isna(last) else None,
                "source": source,
            }
        )

    return pd.DataFrame(rows)


def fetch_completed_exchange_close(ticker: str) -> tuple[float | None, str | None]:
    """Use unadjusted daily bars, never an in-progress regular-session bar."""
    try:
        instrument = yf.Ticker(ticker)
        history = instrument.history(period="1mo", interval="1d", auto_adjust=False)
        now = datetime.now(ZoneInfo("America/New_York"))
        # Yahoo's session end handles early closes; absent metadata, omit today.
        metadata = instrument.get_history_metadata() or {}
        end = (metadata.get("currentTradingPeriod", {}).get("regular", {}) or {}).get("end")
        session_end = datetime.fromtimestamp(float(end), UTC).astimezone(now.tzinfo) if end else None
        today_complete = session_end is not None and session_end.date() == now.date() and now >= session_end
        dates = history.index.date
        history = history[(dates < now.date()) | ((dates == now.date()) & today_complete)]
        closes = history["Close"].dropna()
        closes = closes[(closes > 0) & closes.map(math.isfinite)]
        if not closes.empty:
            return float(closes.iloc[-1]), closes.index[-1].date().isoformat()
    except Exception:
        pass
    return None, None


def add_perp_close_changes(out: pd.DataFrame) -> pd.DataFrame:
    out = out.copy()
    out["price_ticker"] = out.apply(
        lambda row: row["perp_symbol"] if row["perp_source"] == "proxy" else row["ticker"], axis=1
    )
    tickers = out["price_ticker"].unique()
    with ThreadPoolExecutor(max_workers=8) as executor:
        closes = dict(zip(tickers, executor.map(fetch_completed_exchange_close, tickers)))
    out["exchange_close"] = out["price_ticker"].map(lambda ticker: closes[ticker][0])
    out["close_date"] = out["price_ticker"].map(lambda ticker: closes[ticker][1])
    prices = pd.to_numeric(out["perp_price_used"], errors="coerce")
    valid = prices.map(lambda value: pd.notna(value) and math.isfinite(value) and value > 0)
    out["change_usd"] = prices.where(valid) - pd.to_numeric(out["exchange_close"], errors="coerce")
    out["change_pct"] = 100.0 * out["change_usd"] / pd.to_numeric(out["exchange_close"], errors="coerce")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate after-hours / overnight portfolio P/L from my_holdings.csv")
    parser.add_argument("csv", nargs="?", help="Optional positional path to holdings CSV")
    parser.add_argument("--file", default=None, help="Path to holdings CSV (default: my_holdings.csv next to script)")
    parser.add_argument("--output", default=None, help="Optional CSV path for position-level output")
    parser.add_argument("--list-perps", action="store_true", help="Print held tickers that have supported perp-based pricing sources")
    parser.add_argument("--prefer-perp", action="store_true", help="Prefer active Hyperliquid equity perpetual midpoints over Yahoo post/pre-market when available")
    parser.add_argument("--prefer-etf-proxy", action="store_true", help="Prefer ETF basket proxy pricing for supported ETFs like DRAM")
    parser.add_argument("--overnight", action="store_true", help="Use overnight/pre-market quotes; automatically enable Robinhood lookup. Missing quotes remain unavailable, not stale AH prints.")
    parser.add_argument("--robinhood", action="store_true", help="Enable Robinhood 24h quote scraping (slow, off by default)")
    args = parser.parse_args()

    csv_path = default_csv_path(args.file or args.csv, __file__)
    print_index_perps()
    if args.list_perps:
        holdings = load_schwab_holdings(csv_path)
        held = sorted(set(holdings["Underlying"].dropna().astype(str).str.upper()))
        equity_perps = fetch_equity_perp_snapshots()
        hyperliquid_caches: dict[str, dict[str, dict[str, float | str | None]]] = {}
        quote_cache: dict[str, dict[str, float | str | None]] = {}
        proxy_underlyings = {
            str(meta.get("underlying") or "").strip().upper()
            for meta in LEVERAGED_PROXY_MAP.values()
            if str(meta.get("underlying") or "").strip()
        }
        rows = []
        for ticker in held:
            perp = equity_perps.get(ticker)
            if perp:
                rows.append(
                    {
                        "ticker": ticker,
                        "perp_source": "hyperliquid",
                        "perp_symbol": perp.get("product_id"),
                        "price_source": perp.get("price_source"),
                        "perp_price_used": perp.get("synthetic_price"),
                    }
                )
                continue

            direct_cfg = DIRECT_PERP_CONFIG.get(ticker, {})
            if str(direct_cfg.get("source") or "").strip().lower() == "hyperliquid":
                dex = str(direct_cfg.get("dex") or "").strip().lower()
                symbol = str(direct_cfg.get("symbol") or ticker).strip().upper()
                if dex and dex not in hyperliquid_caches:
                    hyperliquid_caches[dex] = fetch_hyperliquid_perp_snapshots(dex=dex)
                cache_key = f"{dex}:{symbol}".upper() if dex else symbol
                perp = hyperliquid_caches.get(dex, {}).get(cache_key)
                if perp:
                    rows.append(
                        {
                            "ticker": ticker,
                            "perp_source": "hyperliquid",
                            "perp_symbol": cache_key,
                            "price_source": perp.get("price_source"),
                            "perp_price_used": perp.get("synthetic_price"),
                        }
                    )
                    continue

            if ticker in proxy_underlyings:
                if ticker not in quote_cache:
                    try:
                        quote_cache[ticker] = fetch_quote_snapshot(ticker)
                    except Exception:
                        quote_cache[ticker] = {"regular": None, "previous_close": None, "post": None, "exchange": None}

                anchor_quote = quote_cache.get(ticker, {})
                anchor_after_hours_price, anchor_price_source = choose_after_hours_price(
                    ticker,
                    anchor_quote,
                    equity_perps.get(ticker, {}),
                    prefer_perp=True,
                )
                if anchor_after_hours_price is not None:
                    rows.append(
                        {
                            "ticker": ticker,
                            "perp_source": "proxy_anchor",
                            "perp_symbol": ticker,
                            "price_source": anchor_price_source or "after_hours_quote",
                            "perp_price_used": anchor_after_hours_price,
                        }
                    )
                    continue

            proxy_meta = LEVERAGED_PROXY_MAP.get(ticker)
            if proxy_meta:
                underlying = str(proxy_meta.get("underlying") or "").strip().upper()
                if underlying:
                    if underlying not in quote_cache:
                        try:
                            quote_cache[underlying] = fetch_quote_snapshot(underlying)
                        except Exception:
                            quote_cache[underlying] = {"regular": None, "previous_close": None, "post": None, "post_source": None, "extended_hours_session": None, "exchange": None}

                    underlying_quote = quote_cache.get(underlying, {})
                    underlying_perp = equity_perps.get(underlying, {})
                    proxy_after_hours_price, proxy_price_source = choose_after_hours_price(
                        underlying,
                        underlying_quote,
                        underlying_perp,
                        prefer_perp=True,
                    )
                    if proxy_after_hours_price is not None:
                        rows.append(
                            {
                                "ticker": ticker,
                                "perp_source": "proxy",
                                "perp_symbol": underlying,
                                "price_source": proxy_price_source or f"proxy_{underlying}",
                                "perp_price_used": proxy_after_hours_price,
                            }
                        )
        out = pd.DataFrame(rows)
        if out.empty:
            print("No held tickers currently match the supported perp-based pricing sources.")
        else:
            out = add_perp_close_changes(out)
            print("Changes versus the last completed regular exchange close (USD).")
            print("Proxy rows compare the price_ticker, not the held ETF's own price. Missing comparisons show N/A.")
            print(out.sort_values("ticker").to_string(index=False, na_rep="N/A", float_format=lambda value: f"{value:,.2f}"))
        return 0

    positions, by_ticker = build_after_hours_report(
        csv_path,
        prefer_perp=args.prefer_perp,
        prefer_etf_proxy=args.prefer_etf_proxy,
        overnight=args.overnight,
        use_robinhood=args.robinhood,
    )

    if args.overnight:
        non_option_positions = positions[~positions["is_option"]].copy()
        if not non_option_positions.empty:
            overnight_count = int((non_option_positions["extended_hours_session"] == "overnight").sum())
            premarket_count = int(
                non_option_positions["extended_hours_session"].isin(["pre_market", "overnight_pre_market"]).sum()
            )
            post_market_count = int((non_option_positions["extended_hours_session"] == "post_market").sum())
            perp_count = int((non_option_positions["extended_hours_session"] == "perp").sum())
            missing_count = int(non_option_positions["after_hours_underlying"].isna().sum())
            print("\nOvernight Session Check")
            print(f"Robinhood/Yahoo quotes tagged as overnight: {overnight_count}")
            print(f"Robinhood/Yahoo quotes tagged as pre-market: {premarket_count}")
            print(f"Robinhood/Yahoo quotes tagged as post-market: {post_market_count}")
            print(f"Perp prices used via explicit --prefer-perp: {perp_count}")
            print(f"Positions with no usable overnight quote: {missing_count}")
            if overnight_count == 0 and post_market_count > 0 and not args.prefer_perp and premarket_count == 0:
                print(
                    "No true overnight prints were available yet for the current run. "
                    "The script used the latest Robinhood 24-hour market quote path, which is currently still tagged as post-market."
                )
            elif overnight_count == 0 and premarket_count == 0 and missing_count > 0:
                print(
                    "No usable Robinhood/Yahoo overnight quotes were available for the current run. "
                    "If you want fallback pricing, rerun with --overnight --prefer-perp where supported."
                )

    total_market_value = positions["current_market_value"].sum()
    total_ah_pl = positions["estimated_ah_pl"].sum()

    print("\nAfter-Hours / Overnight Portfolio Estimate")
    print("=" * 88)
    print("Check bar_asof_et: completed-session AH prints are not live overnight quotes.")
    print("Option P/L is modeled from the underlying move, not executable option quotes.")
    suspect = positions[positions["mark_warning"] != ""]
    if not suspect.empty:
        print("WARNING: Contradictory option marks affect: " + ", ".join(sorted(suspect["ticker"].unique()))
              + ". Their modeled P/L is unreliable; no automatic add-back is applied.")
    print("QQQI uses an estimated 1x QQQ return; XQQI uses 1.5x. Proxies, not traded ETF quotes or distribution-adjusted returns.")
    print("\nBy Ticker")
    print(by_ticker.to_string(index=False))
    missing_quotes = positions[positions["after_hours_underlying"].isna() & (positions["ticker"] != "SNAXX") & positions["ticker"].str.match(r"^[A-Z]+$")]
    if not missing_quotes.empty:
        print("WARNING: No extended quote for " + ", ".join(sorted(missing_quotes["ticker"].unique()))
              + ". Their zero P/L is a missing estimate, not a confirmed unchanged value.")
    print("\nTotals")
    print(f"Current Market Value: ${total_market_value:,.2f}")
    print(f"Estimated After-Hours P/L: ${total_ah_pl:,.2f}")
    if total_market_value:
        print(f"Estimated After-Hours Return: {100.0 * total_ah_pl / total_market_value:.4f}%")
    print_final_ah_quotes()

    futures = fetch_index_futures_snapshot()
    if not futures.empty:
        print("\nIndex Futures")
        display = futures.copy()
        for col in ["last"]:
            display[col] = pd.to_numeric(display[col], errors="coerce")
        print(display.to_string(index=False))

    if args.output:
        output_path = Path(args.output)
        positions.to_csv(output_path, index=False)
        print(f"\nPosition-level output written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
