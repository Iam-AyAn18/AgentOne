"""
Indian Stock Market Analyst Bot
Uses Agno framework with Gemini 3 Flash, yfinance data, and Discord notifications.
"""

import os
import re
from datetime import datetime
from typing import Optional

# Match UUID-like strings (e.g. 607e4b97-c84f-3948-aae5-c9214a49faea) - not useful as headline text
_UUID_PATTERN = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)

import pytz
import requests
import yfinance as yf
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from agno.agent import Agent
from agno.models.google import Gemini

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
load_dotenv()

IST = pytz.timezone("Asia/Kolkata")
DEFAULT_TICKERS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "^NSEI"]
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
DISCORD_WEBHOOK_URL = os.getenv("DISCORD_WEBHOOK_URL")

BREAKOUT_LOOKBACK_MIN = 30
BREAKOUT_ATR_WINDOW = 14
BREAKOUT_ATR_MULT = 1.2
BREAKOUT_VOL_MULT = 1.5

BIAS_NEWS_WEIGHT = 0.4
BIAS_PATTERN_WEIGHT = 0.35
BIAS_BREAKOUT_WEIGHT = 0.25
BIAS_SIGNAL_THRESHOLD = 0.2

BACKTEST_TICKER = "^NSEI"
BACKTEST_INTERVAL = "5m"
BACKTEST_PERIOD = "30d"
BACKTEST_LOOKBACK_MIN = 30
BACKTEST_HORIZON_BARS = 3


# ---------------------------------------------------------------------------
# Market hours (IST)
# ---------------------------------------------------------------------------
def is_indian_market_open() -> bool:
    """
    Return True only when Indian market is open: Monday–Friday, 09:15–15:30 IST.
    """
    now = datetime.now(IST)
    if now.weekday() >= 7:  # Saturday=5, Sunday=6
        return False
    open_time = now.replace(hour=8, minute=15, second=0, microsecond=0)
    close_time = now.replace(hour=15, minute=30, second=0, microsecond=0)
    return open_time <= now <= close_time


# ---------------------------------------------------------------------------
# Research: fetch last 30 minutes of 1m data + recent headlines
# ---------------------------------------------------------------------------
def fetch_market_data(tickers: Optional[list[str]] = None) -> str:
    """
    Fetch the last 30 minutes of 1-minute interval price data and recent
    headlines for the given tickers. Use for Indian NSE symbols.
    """
    tickers = tickers or DEFAULT_TICKERS
    ticker_list = " ".join(tickers)
    result_parts = []

    # Last 30 x 1m candles: request 1d of 1m data and take last 30 rows per ticker
    try:
        hist = yf.download(
            ticker_list,
            period="1d",
            interval="1m",
            group_by="ticker",
            progress=False,
            threads=False,
            auto_adjust=True,
        )
        if hist.empty:
            result_parts.append("Price data: unavailable (market may be closed or no data).")
        else:
            # Handle single vs multi-ticker column structure
            if len(tickers) == 1:
                hist = hist.copy()
                hist.columns = [f"{tickers[0]} {c}" for c in hist.columns]
            last_30 = hist.tail(30)
            result_parts.append("Last 30 minutes (1m candles):")
            result_parts.append(last_30.to_string())
    except Exception as e:
        result_parts.append(f"Price data error: {e}")

    # Recent headlines per ticker (up to 10 for more context)
    result_parts.append("\nRecent headlines:")
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            headlines = _news_headlines_for_ticker(tk)
            result_parts.append(f"\n{t}: " + (" | ".join(headlines) if headlines else "No headlines available"))
        except Exception as e:
            result_parts.append(f"\n{t}: headlines error: {e}")

    return "\n".join(result_parts)


def _compute_atr(df: "pd.DataFrame", window: int = 14) -> "pd.Series":
    """Average True Range (ATR) for volatility context."""
    df = _ensure_ohlc_df(df)
    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - df["Close"].shift()).abs()
    tr3 = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=window).mean()


def _ensure_ohlc_df(df: "pd.DataFrame") -> "pd.DataFrame":
    """Normalize yfinance OHLCV DataFrame to single-level columns."""
    if isinstance(df.columns, pd.MultiIndex):
        if "Ticker" in df.columns.names:
            tickers = list(dict.fromkeys(df.columns.get_level_values("Ticker")))
            if tickers:
                df = df.xs(tickers[0], level="Ticker", axis=1).copy()
        else:
            tickers = list(dict.fromkeys(df.columns.get_level_values(0)))
            if tickers:
                df = df[tickers[0]].copy()
    # Normalize column names (case-insensitive) and map Adj Close -> Close if needed
    col_map = {c.lower(): c for c in df.columns}
    if "close" not in col_map and "adj close" in col_map:
        df = df.rename(columns={col_map["adj close"]: "Close"})
        col_map = {c.lower(): c for c in df.columns}
    standard = []
    for key in ["open", "high", "low", "close", "volume"]:
        if key in col_map:
            standard.append(col_map[key])
    return df[standard].copy() if standard else df.copy()


def _candlestick_patterns(df: "pd.DataFrame") -> tuple[list[str], float]:
    """
    Detect simple candlestick patterns on the latest candles.
    Returns (patterns, score) where score in [-1, 1].
    """
    df = _ensure_ohlc_df(df)
    patterns: list[str] = []
    score = 0.0
    if len(df) < 2:
        return patterns, score

    last = df.iloc[-1]
    prev = df.iloc[-2]

    def _body(c):
        return abs(c["Close"] - c["Open"])

    def _upper_wick(c):
        return c["High"] - max(c["Open"], c["Close"])

    def _lower_wick(c):
        return min(c["Open"], c["Close"]) - c["Low"]

    body = _body(last)
    upper = _upper_wick(last)
    lower = _lower_wick(last)
    total = max(last["High"] - last["Low"], 1e-9)

    # Doji
    if body / total < 0.1:
        patterns.append("Doji")

    # Hammer (bullish)
    if lower > 2 * body and upper <= body:
        patterns.append("Hammer")
        score += 0.2

    # Shooting star (bearish)
    if upper > 2 * body and lower <= body:
        patterns.append("Shooting Star")
        score -= 0.2

    # Engulfing
    if prev["Close"] < prev["Open"] and last["Close"] > last["Open"]:
        if last["Close"] >= prev["Open"] and last["Open"] <= prev["Close"]:
            patterns.append("Bullish Engulfing")
            score += 0.3
    if prev["Close"] > prev["Open"] and last["Close"] < last["Open"]:
        if last["Open"] >= prev["Close"] and last["Close"] <= prev["Open"]:
            patterns.append("Bearish Engulfing")
            score -= 0.3

    return patterns, max(-1.0, min(1.0, score))


def analyze_news_sentiment(headlines: list[str]) -> tuple[str, float]:
    """
    Compute a sentiment score from headlines using VADER.
    Returns (label, compound_score in [-1, 1]).
    """
    if not headlines:
        return "Neutral", 0.0
    analyzer = SentimentIntensityAnalyzer()
    scores = [analyzer.polarity_scores(h)["compound"] for h in headlines]
    if not scores:
        return "Neutral", 0.0
    compound = sum(scores) / len(scores)
    label = "Bullish" if compound > 0.1 else "Bearish" if compound < -0.1 else "Neutral"
    return label, float(compound)


def detect_breakouts(tickers: Optional[list[str]] = None) -> str:
    """
    Scan recent 1m candles for simple upside/downside breakouts.
    A breakout is when the latest close exceeds the prior lookback high/low,
    with optional ATR range expansion or volume spike confirmations.
    """
    tickers = tickers or DEFAULT_TICKERS
    ticker_list = " ".join(tickers)
    parts = [
        f"Breakout scan (lookback {BREAKOUT_LOOKBACK_MIN}m, ATR {BREAKOUT_ATR_WINDOW}, "
        f"ATR mult {BREAKOUT_ATR_MULT}, Vol mult {BREAKOUT_VOL_MULT}):"
    ]

    try:
        hist = yf.download(
            ticker_list,
            period="1d",
            interval="1m",
            group_by="ticker",
            progress=False,
            threads=False,
            auto_adjust=True,
        )
    except Exception as e:
        return f"Breakout scan error: {e}"

    if hist.empty:
        return "Breakout scan: price data unavailable (market may be closed or no data)."

    def _get_df_for_ticker(ticker: str) -> "pd.DataFrame":
        if isinstance(hist.columns, pd.MultiIndex):
            return hist[ticker].dropna().copy()
        return hist.dropna().copy()

    signals = []
    for t in tickers:
        try:
            df = _get_df_for_ticker(t)
            if len(df) < BREAKOUT_LOOKBACK_MIN + 2:
                continue
            recent = df.tail(BREAKOUT_LOOKBACK_MIN + 1)
            current = recent.iloc[-1]
            prior = recent.iloc[:-1]
            recent_high = prior["High"].max()
            recent_low = prior["Low"].min()
            atr = _compute_atr(df, BREAKOUT_ATR_WINDOW).iloc[-1]
            vol_avg = prior["Volume"].mean() if "Volume" in prior.columns else None
            range_now = current["High"] - current["Low"]

            up_break = current["Close"] > recent_high
            down_break = current["Close"] < recent_low
            if not (up_break or down_break):
                continue

            confirms = []
            if pd.notna(atr) and range_now > BREAKOUT_ATR_MULT * atr:
                confirms.append("range>ATR")
            if vol_avg is not None and current["Volume"] > BREAKOUT_VOL_MULT * vol_avg:
                confirms.append("volume spike")

            direction = "UP" if up_break else "DOWN"
            reference = recent_high if up_break else recent_low
            confirm_text = ", ".join(confirms) if confirms else "no confirm"
            signals.append(
                f"{t}: {direction} breakout | close {current['Close']:.2f} vs {reference:.2f} | {confirm_text}"
            )
        except Exception:
            continue

    if not signals:
        parts.append("No breakouts detected.")
    else:
        parts.extend(signals)
    return "\n".join(parts)


def compute_bias_score(
    df: "pd.DataFrame",
    breakout_direction: Optional[str],
    sentiment_score: float,
) -> tuple[str, float, list[str]]:
    """
    Combine news sentiment + candlestick patterns + breakout into a bias score.
    Returns (bias_label, score in [-1, 1], signals list).
    """
    df = _ensure_ohlc_df(df)
    patterns, pattern_score = _candlestick_patterns(df)

    breakout_score = 0.0
    signals: list[str] = []
    if breakout_direction == "UP":
        breakout_score = 0.5
        signals.append("Breakout UP")
    elif breakout_direction == "DOWN":
        breakout_score = -0.5
        signals.append("Breakout DOWN")

    if patterns:
        signals.append("Patterns: " + ", ".join(patterns))

    score = (
        BIAS_NEWS_WEIGHT * sentiment_score
        + BIAS_PATTERN_WEIGHT * pattern_score
        + BIAS_BREAKOUT_WEIGHT * breakout_score
    )
    score = max(-1.0, min(1.0, score))

    if score >= BIAS_SIGNAL_THRESHOLD:
        label = "Bullish Bias"
    elif score <= -BIAS_SIGNAL_THRESHOLD:
        label = "Bearish Bias"
    else:
        label = "Neutral Bias"

    return label, score, signals


def _breakout_direction_from_df(df: "pd.DataFrame") -> Optional[str]:
    df = _ensure_ohlc_df(df)
    if len(df) < BREAKOUT_LOOKBACK_MIN + 2:
        return None
    recent = df.tail(BREAKOUT_LOOKBACK_MIN + 1)
    current = recent.iloc[-1]
    prior = recent.iloc[:-1]
    recent_high = prior["High"].max()
    recent_low = prior["Low"].min()
    if current["Close"] > recent_high:
        return "UP"
    if current["Close"] < recent_low:
        return "DOWN"
    return None


def _headline_text(item: dict) -> str:
    """Extract display text from a yfinance news item; handles different key names and types."""
    def _usable(s: str) -> bool:
        if not s or not s.strip():
            return False
        # Reject UUIDs and other id-like strings (not real headlines)
        if _UUID_PATTERN.match(s.strip()):
            return False
        if len(s.strip()) < 4:  # too short to be a headline
            return False
        return True

    # Normalize to dict-like (yfinance may return dict or object)
    if isinstance(item, dict):
        d = item
    elif hasattr(item, "get"):
        d = item
    elif hasattr(item, "__dict__"):
        d = getattr(item, "__dict__", {})
    else:
        return ""
    # Try common keys (yfinance / Yahoo can vary by version or region)
    for key in ("title", "linkTitle", "headline"):
        val = d.get(key) if isinstance(d, dict) else getattr(item, key, None)
        if isinstance(val, str) and _usable(val):
            return val.strip()[:200]  # cap length for display
    # "link" only if it looks like a URL (has scheme or path), not an id
    link_val = d.get("link") if isinstance(d, dict) else getattr(item, "link", None)
    if isinstance(link_val, str) and _usable(link_val) and ("/" in link_val or "." in link_val):
        return link_val.strip()[:200]
    # Fallback: first non-empty string that looks like real text (not id/uuid)
    skip_keys = {"id", "uuid", "guid", "provider", "type"}
    for k, v in (d.items() if isinstance(d, dict) else []):
        if k in skip_keys:
            continue
        if isinstance(v, str) and _usable(v) and not _UUID_PATTERN.match(v.strip()):
            return v.strip()[:200]
    return ""


def _news_headlines_for_ticker(tk) -> list[str]:
    """Get list of usable headline strings for a Ticker; tries .news and .get_news() if available."""
    for source in ("news", "get_news"):
        try:
            attr = getattr(tk, source, None)
            if attr is None:
                continue
            items = attr(10) if callable(attr) else (attr or [])
            headlines = [h for h in (_headline_text(n) for n in (items[:10] if items else [])) if h]
            if headlines:
                return headlines
        except Exception:
            continue
    return []


def get_headlines_list(tickers: Optional[list[str]] = None) -> list[str]:
    """Return a flat list of usable headlines for sentiment scoring."""
    tickers = tickers or DEFAULT_TICKERS
    headlines: list[str] = []
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            headlines.extend(_news_headlines_for_ticker(tk))
        except Exception:
            continue
    return headlines


def get_headlines_summary(tickers: Optional[list[str]] = None) -> str:
    """
    Fetch only recent headlines for the given tickers. Use for Discord / reporting.
    Yahoo Finance often returns no usable headlines for NSE symbols (.NS); the API
    may omit title fields or use a different response format.
    """
    tickers = tickers or DEFAULT_TICKERS
    parts = ["Recent headlines (sources for analysis):"]
    any_found = False
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            headlines = _news_headlines_for_ticker(tk)
            if headlines:
                any_found = True
                parts.append(f"\n{t}: " + " | ".join(headlines))
            else:
                parts.append(f"\n{t}: No headlines available")
        except Exception as e:
            parts.append(f"\n{t}: headlines error: {e}")
    if not any_found:
        parts.append(
            "\n_(Yahoo Finance often has no headline data for NSE symbols; analysis above is based on price action.)_"
        )
    return "\n".join(parts)


def backtest_bias_summary() -> str:
    """
    Quick backtest: uses price-only bias (candles + breakout) on recent data.
    News is not included because historical headlines are not available here.
    """
    try:
        hist = yf.download(
            BACKTEST_TICKER,
            period=BACKTEST_PERIOD,
            interval=BACKTEST_INTERVAL,
            progress=False,
            threads=False,
            auto_adjust=True,
        )
    except Exception as e:
        return f"Backtest summary: error fetching data ({e})."

    hist = _ensure_ohlc_df(hist)
    if hist.empty or len(hist) < BACKTEST_LOOKBACK_MIN + BACKTEST_HORIZON_BARS + 2:
        return "Backtest summary: not enough data."

    bullish_hits = bearish_hits = bullish_total = bearish_total = 0
    for i in range(BACKTEST_LOOKBACK_MIN, len(hist) - BACKTEST_HORIZON_BARS):
        window = hist.iloc[: i + 1]
        direction = _breakout_direction_from_df(window)
        label, score, _ = compute_bias_score(window, direction, 0.0)
        if label == "Bullish Bias":
            bullish_total += 1
        elif label == "Bearish Bias":
            bearish_total += 1

        if label in ("Bullish Bias", "Bearish Bias"):
            entry = window.iloc[-1]["Close"]
            future = hist.iloc[i + BACKTEST_HORIZON_BARS]["Close"]
            ret = (future - entry) / entry
            if label == "Bullish Bias" and ret > 0:
                bullish_hits += 1
            if label == "Bearish Bias" and ret < 0:
                bearish_hits += 1

    bull_rate = (bullish_hits / bullish_total * 100) if bullish_total else 0.0
    bear_rate = (bearish_hits / bearish_total * 100) if bearish_total else 0.0

    return (
        "Backtest summary (price-only bias):\n"
        f"- Bullish signals: {bullish_total}, hit rate: {bull_rate:.1f}%\n"
        f"- Bearish signals: {bearish_total}, hit rate: {bear_rate:.1f}%\n"
        f"- Data: {BACKTEST_TICKER} {BACKTEST_INTERVAL} over {BACKTEST_PERIOD}, horizon {BACKTEST_HORIZON_BARS} bars"
    )


# ---------------------------------------------------------------------------
# Analyst output schema
# ---------------------------------------------------------------------------
class StockRecommendation(BaseModel):
    ticker: str = Field(description="Stock ticker symbol e.g. RELIANCE.NS")
    action: str = Field(description="One of: BUY, SELL, HOLD, AVOID")
    entry_price: float = Field(description="Recommended entry price in INR")
    target_price: float = Field(description="Target price to book profit in INR")
    stop_loss: float = Field(description="Stop loss price in INR")
    hold_duration: str = Field(description="One of: Intraday (same day), Short (2-5 days), Medium (1-4 weeks), Long (1-3 months)")
    risk_level: str = Field(description="One of: Low, Medium, High")
    reason: str = Field(description="One sentence reason for this recommendation")


class MarketAnalysis(BaseModel):
    sentiment: str = Field(description="One of: Bullish, Bearish, Neutral")
    confidence_score: int = Field(description="Confidence as integer 0-100 (percentage)")
    reason: str = Field(description="One-sentence reason for the sentiment")
    recommendations: list[StockRecommendation] = Field(
        description="List of stock recommendations based on current market data"
    )
    market_summary: str = Field(
        description="2-3 sentence plain English summary of what is happening in the market right now and what traders should do"
    )


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------
def get_research_agent() -> Agent:
    """Research agent with tool to fetch last 30 min 1m data and headlines."""
    return Agent(
        name="ResearchAgent",
        model=Gemini(id="gemini-2.5-flash"),  # lightweight for tool use
        tools=[fetch_market_data],
        markdown=True,
        instructions=[
            "You are a market data researcher for Indian equities (NSE).",
            "When asked for market data, call fetch_market_data to get the latest 30-minute "
            "1m price data and recent headlines for the default tickers.",
            "Return the raw data in a clear, concise summary suitable for an analyst.",
        ],
    )


def get_analyst_agent() -> Agent:
    """Analyst agent using Gemini 2.5 Flash; outputs full trading recommendations."""
    return Agent(
        name="AnalystAgent",
        model=Gemini(
            id="gemini-2.5-flash",
            generation_config={"max_output_tokens": 8192},
        ),
        markdown=True,
        output_schema=MarketAnalysis,
        instructions=[
            "You are an expert Indian stock market trader and analyst.",
            "Given market data (prices, candlestick patterns, breakouts, backtest results), "
            "produce actionable trading recommendations for each ticker.",
            "For each stock provide: action (BUY/SELL/HOLD/AVOID), entry price (use latest close), "
            "target price, stop loss, hold duration (Intraday/Short/Medium/Long), risk level (Low/Medium/High), "
            "and a one-sentence reason.",
            "For BUY: set target +3% to +8% above entry, stop loss -1.5% to -3% below entry.",
            "For SELL: set target -3% to -8% below entry, stop loss +1.5% to +3% above entry.",
            "Be conservative — if data is insufficient, set action to HOLD or AVOID.",
            "Also output: overall sentiment (Bullish/Bearish/Neutral), confidence score (0-100), "
            "one-sentence reason, and a 2-3 sentence plain English market_summary for retail traders.",
        ],
    )


# ---------------------------------------------------------------------------
# Discord
# ---------------------------------------------------------------------------
_DISCORD_DESCRIPTION_MAX = 4096  # per embed
_DISCORD_EMBED_CHUNK = 4000      # leave small margin
_DISCORD_MAX_EMBEDS = 10         # max embeds per webhook message


def _chunk_text(text: str, chunk_size: int = _DISCORD_EMBED_CHUNK) -> list[str]:
    """Split text into chunks that fit in Discord embed description."""
    text = (text or "").strip()
    if not text:
        return []
    chunks = []
    while text:
        if len(text) <= chunk_size:
            chunks.append(text)
            break
        chunks.append(text[:chunk_size])
        text = text[chunk_size:]
    return chunks


def _format_recommendations_for_discord(recommendations: list) -> str:
    """Format stock recommendations as a readable Discord message."""
    if not recommendations:
        return "No recommendations available."
    action_emoji = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡", "AVOID": "⛔"}
    risk_emoji = {"Low": "🔵", "Medium": "🟠", "High": "🔴"}
    lines = []
    for r in recommendations:
        emoji = action_emoji.get(r.action, "⚪")
        risk_e = risk_emoji.get(r.risk_level, "⚪")
        lines.append(
            f"{emoji} **{r.ticker}** — {r.action}\n"
            f"  Entry: ₹{r.entry_price:.2f} | Target: ₹{r.target_price:.2f} | SL: ₹{r.stop_loss:.2f}\n"
            f"  Hold: {r.hold_duration} | Risk: {risk_e} {r.risk_level}\n"
            f"  _{r.reason}_\n"
        )
    return "\n".join(lines)


def send_discord_embed(
    title: str,
    sentiment: str,
    confidence: int,
    reason: str,
    webhook_url: Optional[str] = None,
    headlines: Optional[str] = None,
    model_input: Optional[str] = None,
    breakout_summary: Optional[str] = None,
    bias_summary: Optional[str] = None,
    backtest_summary: Optional[str] = None,
    recommendations: Optional[list] = None,
    market_summary: Optional[str] = None,
) -> None:
    webhook_url = webhook_url or DISCORD_WEBHOOK_URL
    if not webhook_url:
        print("DISCORD_WEBHOOK_URL not set; skipping Discord.")
        return
    sentiment_lower = sentiment.strip().lower()
    if "bullish" in sentiment_lower:
        color = 0x00FF00  # Green
    elif "bearish" in sentiment_lower:
        color = 0xFF0000  # Red
    else:
        color = 0x808080  # Grey (Neutral)
    footer_text = f"IST {datetime.now(IST).strftime('%Y-%m-%d %H:%M')}"

    # Embed 1: Market summary + Sentiment
    embed_sentiment = {
        "title": title,
        "color": color,
        "description": market_summary or "",
        "fields": [
            {"name": "📊 Sentiment", "value": sentiment, "inline": True},
            {"name": "🎯 Confidence", "value": f"{confidence}%", "inline": True},
            {"name": "📝 Reason", "value": reason, "inline": False},
        ],
        "footer": {"text": footer_text},
    }
    embeds = [embed_sentiment]

    # Embed 2: Stock Recommendations
    if recommendations:
        rec_text = _format_recommendations_for_discord(recommendations)
        rec_chunks = _chunk_text(rec_text, _DISCORD_EMBED_CHUNK)
        for i, chunk in enumerate(rec_chunks):
            if len(embeds) >= _DISCORD_MAX_EMBEDS:
                break
            part_title = "📈 Stock Recommendations" if len(rec_chunks) == 1 else f"📈 Stock Recommendations (part {i + 1})"
            embeds.append({
                "title": part_title,
                "color": color,
                "description": chunk or "—",
                "footer": {"text": footer_text},
            })

    # Embeds: Breakout scan summary
    if breakout_summary:
        breakout_chunks = _chunk_text(breakout_summary, _DISCORD_EMBED_CHUNK)
        for i, chunk in enumerate(breakout_chunks):
            if len(embeds) >= _DISCORD_MAX_EMBEDS:
                break
            part_title = "🚨 Breakout Scan" if len(breakout_chunks) == 1 else f"🚨 Breakout Scan (part {i + 1})"
            embeds.append({
                "title": part_title,
                "color": color,
                "description": chunk or "—",
                "footer": {"text": footer_text},
            })

    # Embeds: Bias summary
    if bias_summary:
        bias_chunks = _chunk_text(bias_summary, _DISCORD_EMBED_CHUNK)
        for i, chunk in enumerate(bias_chunks):
            if len(embeds) >= _DISCORD_MAX_EMBEDS:
                break
            part_title = "🧠 Bias Score" if len(bias_chunks) == 1 else f"🧠 Bias Score (part {i + 1})"
            embeds.append({
                "title": part_title,
                "color": color,
                "description": chunk or "—",
                "footer": {"text": footer_text},
            })

    # Embeds: Backtest summary
    if backtest_summary:
        backtest_chunks = _chunk_text(backtest_summary, _DISCORD_EMBED_CHUNK)
        for i, chunk in enumerate(backtest_chunks):
            if len(embeds) >= _DISCORD_MAX_EMBEDS:
                break
            part_title = "📋 Backtest Summary" if len(backtest_chunks) == 1 else f"📋 Backtest Summary (part {i + 1})"
            embeds.append({
                "title": part_title,
                "color": color,
                "description": chunk or "—",
                "footer": {"text": footer_text},
            })

    # Embeds: News headlines
    if headlines:
        headline_chunks = _chunk_text(headlines, _DISCORD_EMBED_CHUNK)
        for i, chunk in enumerate(headline_chunks):
            if len(embeds) >= _DISCORD_MAX_EMBEDS:
                break
            part_title = "📰 News Headlines" if len(headline_chunks) == 1 else f"📰 News Headlines (part {i + 1})"
            embeds.append({
                "title": part_title,
                "color": color,
                "description": chunk or "—",
                "footer": {"text": footer_text},
            })

    # Embeds: Data fed to model (chunked into separate embeds so nothing is truncated)
    if model_input:
        model_chunks = _chunk_text(model_input, _DISCORD_EMBED_CHUNK)
        for i, chunk in enumerate(model_chunks):
            if len(embeds) >= _DISCORD_MAX_EMBEDS:
                break
            part_title = "Data fed to model (exact input)" if len(model_chunks) == 1 else f"Data fed to model (part {i + 1} of {len(model_chunks)})"
            embeds.append({
                "title": part_title,
                "color": color,
                "description": chunk or "—",
                "footer": {"text": footer_text},
            })

    # Discord allows max 10 embeds per message; send multiple messages if needed
    for i in range(0, len(embeds), _DISCORD_MAX_EMBEDS):
        batch = embeds[i : i + _DISCORD_MAX_EMBEDS]
        payload = {"embeds": batch}
        resp = requests.post(webhook_url, json=payload, timeout=10)
        resp.raise_for_status()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    if not is_indian_market_open():
        print("Exiting: Indian market is closed (Mon–Fri 09:15–15:30 IST only).")
        return
    if not GOOGLE_API_KEY:
        print("GOOGLE_API_KEY not set. Exiting.")
        return

    # 1) Research: gather data
    research_agent = get_research_agent()
    research_response = research_agent.run(
        "Fetch the latest 30-minute 1m price data and recent headlines for "
        "RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, and ^NSEI. Summarize the data clearly."
    )
    research_content = (
        research_response.content if hasattr(research_response, "content") else str(research_response)
    )
    if not research_content:
        research_content = "No research data returned."

    # 2) Breakouts + Bias score (news sentiment + candlesticks + breakout)
    breakout_summary = detect_breakouts()

    headlines_list = get_headlines_list()
    sentiment_label, sentiment_score = analyze_news_sentiment(headlines_list)

    # Use latest ^NSEI candles for pattern detection and bias score
    bias_label = "Neutral Bias"
    bias_score = 0.0
    bias_signals: list[str] = []
    try:
        nifty_hist = yf.download(
            "^NSEI",
            period="1d",
            interval="1m",
            progress=False,
            threads=False,
            auto_adjust=True,
        )
        if not nifty_hist.empty:
            direction = _breakout_direction_from_df(nifty_hist)
            bias_label, bias_score, bias_signals = compute_bias_score(
                nifty_hist, direction, sentiment_score
            )
    except Exception:
        pass

    bias_summary = (
        "Bias score (news + candlesticks + breakout):\n"
        f"- News sentiment: {sentiment_label} ({sentiment_score:+.2f})\n"
        f"- Bias: {bias_label} (score {bias_score:+.2f})\n"
        f"- Signals: {', '.join(bias_signals) if bias_signals else 'None'}"
    )

    backtest_summary = backtest_bias_summary()

    # 3) Analyst: structured analysis with recommendations
    analyst_prompt = (
        "Based on the following Indian market data, provide structured analysis with "
        "specific BUY/SELL/HOLD/AVOID recommendations for each stock with entry price, "
        "target price, stop loss, hold duration, and risk level.\n\n"
        f"{research_content}\n\n{breakout_summary}\n\n{bias_summary}\n\n{backtest_summary}"
    )
    analyst_agent = get_analyst_agent()
    analyst_response = analyst_agent.run(analyst_prompt)
    content = getattr(analyst_response, "content", None)
    if content is None:
        content = analyst_response
    if isinstance(content, MarketAnalysis):
        analysis = content
    elif isinstance(content, dict):
        analysis = MarketAnalysis(**content)
    else:
        try:
            analysis = MarketAnalysis(
                sentiment="Neutral",
                confidence_score=50,
                reason=str(content)[:200],
                recommendations=[],
                market_summary="Analysis could not be parsed.",
            )
        except Exception:
            analysis = MarketAnalysis(
                sentiment="Neutral",
                confidence_score=50,
                reason="Analysis could not be parsed.",
                recommendations=[],
                market_summary="Analysis could not be parsed.",
            )

    # 4) Headlines for Discord
    headlines_text = get_headlines_summary()

    # 5) Console output
    print("\n--- MARKET ANALYSIS ---")
    print(f"Sentiment : {analysis.sentiment} ({analysis.confidence_score}%)")
    print(f"Summary   : {analysis.market_summary}")
    print("\n--- STOCK RECOMMENDATIONS ---")
    for r in analysis.recommendations:
        print(
            f"{r.action:4} {r.ticker:15} Entry: ₹{r.entry_price:.2f} "
            f"Target: ₹{r.target_price:.2f} SL: ₹{r.stop_loss:.2f} "
            f"Hold: {r.hold_duration} Risk: {r.risk_level}"
        )
        print(f"     → {r.reason}")

    # 6) Discord
    send_discord_embed(
        title="🇮🇳 Indian Market Analysis",
        sentiment=analysis.sentiment,
        confidence=analysis.confidence_score,
        reason=analysis.reason,
        headlines=headlines_text,
        model_input=analyst_prompt,
        breakout_summary=breakout_summary,
        bias_summary=bias_summary,
        backtest_summary=backtest_summary,
        recommendations=analysis.recommendations,
        market_summary=analysis.market_summary,
    )


if __name__ == "__main__":
    main()
